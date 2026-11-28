"""Stage D/E - structure learning on the windowed feature table.

INTRA (within one window). pgmpy hill-climb with BIC. Four role constraints, each stated with
its reason, and nothing else:

  1. a symptom may not parent a non-symptom. Symptoms are outcomes of the window, not causes
     of the alarms in it.
  2. symptom -> symptom only forward along SYMPTOM_ORDER. Both symptoms aggregate the same
     interval, so their mutual direction is not identifiable from data; left free in v4 the
     hill-climb chose scrap -> cycle_slow, which is backwards.
  3. an alarm feature may not parent `state`. Within one window the machine's operating state
     is the regime the alarms occur IN. An alarm can of course drive a state change, but not
     within the window that contains both, where the direction is unidentifiable for the same
     reason as (2). state -> alarm is left open, so "Fault makes this alarm likelier" is
     learnable; the reverse is not.
  4. dur(a) may not parent freq(a). See FORCE_FEATURE_COUPLING below.

FORCE_FEATURE_COUPLING. freq(a) and dur(a) are two measurements of the same episode structure.
Neither causes the other, but they are strongly dependent, and the two available alternatives
are both worse than fixing it: forbidding the edge entirely declares them conditionally
independent, which is false, and pushes the learner to invent cross-alarm edges to carry the
correlation; leaving it free spends search budget rediscovering the same within-alarm edge once
per alarm. So freq(a) -> dur(a) is required, the reverse forbidden. The DIRECTION IS ARBITRARY
and is a representational choice, not a causal claim.

Because the in-degree cap is per node, the required edge consumes one of dur(a)'s four parent
slots, leaving three for cross-alarm parents. freq(a) keeps all four.

INTER (window t -> window t+1). PCMCI with ParCorr, as in v4. Two differences from v4, both
improvements the windowed representation makes possible:

  - freq and dur are ORDINAL (none < single < multi, none < partial < dominant), so they map
    to 0/1/2 in physical order. In v4 only `dwell` got this treatment.
  - lag now has a wall-clock meaning. On a fixed grid lag tau is exactly tau * WINDOW_S
    seconds, where under event slicing it was "tau alarm-configuration changes later" and had
    no fixed duration. This is what makes a 10-minute horizon expressible at all.

`state` stays one-hot: it is unordered with 6 levels, and the v4 audit measured sign flips in
~52% of random relabelings when it was fed in as integer codes.
"""
from __future__ import annotations
import json

import numpy as np
import pandas as pd
from wdbn.pgmpy_compat import ExpertKnowledge, hill_climb

import wconfig

STATE_PREFIX = "state="


def split_node(n: str) -> tuple[str | None, str | None]:
    """'clamp__dur' -> ('clamp', 'dur'); 'state' -> (None, None)."""
    if "__" in n:
        a, f = n.rsplit("__", 1)
        if f in wconfig.FEATURES_ACTIVE():
            return a, f
    return None, None


def alarm_of(n: str) -> str | None:
    return split_node(n)[0]


# ----------------------------------------------------------------------------------
# intra
# ----------------------------------------------------------------------------------
def intra_constraints(nodes: list[str]) -> tuple[list[tuple], list[tuple]]:
    sym = [s for s in wconfig.SYMPTOMS if s in nodes]
    # measurement channels are context in the same sense `state` is: within one
    # window the direction between an alarm and a dimensional deviation is not
    # identifiable, so the alarm->measurement direction is closed and the
    # measurement->alarm / ->symptom direction, the leading-indicator one, is left open
    ctx = [c for c in list(wconfig.CONTEXT_NODES) + list(wconfig.MEAS_NODES) if c in nodes]
    feats = [n for n in nodes if alarm_of(n) is not None]

    forbidden: list[tuple] = []
    # (1) symptoms do not parent non-symptoms
    forbidden += [(s, x) for s in sym for x in nodes if x not in sym]
    # (2) symptom -> symptom forward only
    rank = {s: i for i, s in enumerate(wconfig.SYMPTOM_ORDER)}
    forbidden += [(a, b) for a in sym for b in sym
                  if a != b and rank.get(a, 0) >= rank.get(b, 0)]
    # (3) alarm features do not parent the context/state node
    forbidden += [(f, c) for f in feats for c in ctx]

    required: list[tuple] = []
    if wconfig.FORCE_FEATURE_COUPLING and {"freq", "dur"} <= set(wconfig.FEATURES):
        for a in sorted({alarm_of(n) for n in feats} - {None}):
            fq, du = f"{a}__freq", f"{a}__dur"
            if fq in nodes and du in nodes:
                required.append((fq, du))
                forbidden.append((du, fq))                       # (4)

    # dedupe while keeping order, and never forbid something we also require
    req = set(required)
    seen, fb = set(), []
    for e in forbidden:
        if e not in seen and e not in req:
            seen.add(e)
            fb.append(e)
    return fb, required


def learn_intra(df: pd.DataFrame, nodes: list[str]) -> dict:
    data = df[nodes].astype(str)
    forbidden, required = intra_constraints(nodes)
    ek = ExpertKnowledge(forbidden_edges=forbidden, required_edges=required)
    dag = hill_climb(
        data,
        scoring_method=wconfig.INTRA_SCORE,
        max_indegree=wconfig.INTRA_MAX_INDEGREE,
        expert_knowledge=ek,
    )
    edges = [list(e) for e in dag.edges()]

    # the constraints are asserted, then checked against the result rather than assumed
    got = {tuple(e) for e in edges}
    violated = sorted(set(forbidden) & got)
    missing = sorted(set(required) - got)
    cross = [e for e in edges if alarm_of(e[0]) and alarm_of(e[1])
             and alarm_of(e[0]) != alarm_of(e[1])]
    within = [e for e in edges if alarm_of(e[0]) and alarm_of(e[0]) == alarm_of(e[1])]
    return {
        "edges": edges,
        "n_edges": len(edges),
        "n_cross_alarm": len(cross),
        "n_within_alarm": len(within),
        "cross_alarm_edges": cross,
        "n_forbidden": len(forbidden),
        "n_required": len(required),
        "violated_forbidden": [list(e) for e in violated],
        "missing_required": [list(e) for e in missing],
    }


# ----------------------------------------------------------------------------------
# inter
# ----------------------------------------------------------------------------------
def _ordinal_maps(levels: int) -> dict[str, dict]:
    f = wconfig.FREQ_LABELS_2 if levels == 2 else wconfig.FREQ_LABELS_3
    d = wconfig.DUR_LABELS_2 if levels == 2 else wconfig.DUR_LABELS_3
    sym = {wconfig.SYMPTOM_STATE_NONE: 0, wconfig.SYMPTOM_STATE_OK: 1,
           wconfig.SYMPTOM_STATE_HIGH: 2}
    g = wconfig.AGE_LABELS_2 if levels == 2 else wconfig.AGE_LABELS_3
    return {"freq": {lab: i for i, lab in enumerate(f)},
            "dur": {lab: i for i, lab in enumerate(d)},
            wconfig.AGE_FEATURE: {lab: i for i, lab in enumerate(g)},
            "sym": sym,
            # measurement nodes are observability-gated like the symptoms: "none" is
            # unobserved, not good, so it sorts below the observed levels rather than
            # being treated as a zero reading
            "meas_dev": {lab: i for i, lab in enumerate(wconfig.MEAS_DEV_LABELS)},
            "dmc": {lab: i for i, lab in enumerate(wconfig.DMC_LABELS)}}


def to_numeric(df: pd.DataFrame, nodes: list[str], levels: int) -> pd.DataFrame:
    """Encode for ParCorr. Ordinal variables keep their physical order; state is one-hot."""
    maps = _ordinal_maps(levels)
    d = pd.DataFrame(index=df.index)
    for n in nodes:
        a, f = split_node(n)
        if f in maps:
            d[n] = df[n].map(maps[f]).astype(float)
        elif n in wconfig.SYMPTOMS:
            d[n] = df[n].map(maps["sym"]).astype(float)
        elif n in maps:                               # meas_dev, dmc
            d[n] = df[n].map(maps[n]).astype(float)
        elif n in wconfig.CONTEXT_NODES:
            continue                                  # handled below
        else:
            d[n] = pd.to_numeric(df[n], errors="coerce").astype(float)

    if "state" in nodes:
        if wconfig.INTER_ONEHOT_STATE:
            for v in sorted(df["state"].astype(str).unique()):
                d[f"{STATE_PREFIX}{v}"] = (df["state"].astype(str) == v).astype(float)
        else:
            d["state"] = df["state"].astype("category").cat.codes.astype(float)

    if d.isna().any().any():
        bad = d.columns[d.isna().any()].tolist()
        raise ValueError(f"unmapped categorical level in {bad}; check FEATURE_LEVELS vs table")
    return d


def _fold_state(recs: list[dict]) -> list[dict]:
    """Map state=<level> variables back to `state`, keeping the strongest level per
    (src,dst,lag). Same helper as v4, reproduced so the two pipelines stay independent."""
    out, best = [], {}
    for r in recs:
        s, t, lvl = r["src"], r["dst"], None
        if s.startswith(STATE_PREFIX):
            lvl, s = s[len(STATE_PREFIX):], "state"
        if t.startswith(STATE_PREFIX):
            lvl, t = t[len(STATE_PREFIX):], "state"
        if lvl is None:
            out.append(r)
            continue
        if s == t:
            continue
        k = (s, t, r["lag"])
        if abs(r["val"]) > abs(best.get(k, {"val": 0.0})["val"]):
            best[k] = {**r, "src": s, "dst": t, "level": lvl}
    return out + list(best.values())


def learn_inter(df: pd.DataFrame, nodes: list[str], levels: int, window_s: float) -> dict:
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    d = to_numeric(df, nodes, levels)

    never_drop = set(wconfig.SYMPTOMS) | {c for c in d.columns if c.startswith(STATE_PREFIX)}
    # "active" for an ordinal feature means "not at its base level"
    act = {c: float((d[c] > 0).mean()) for c in d.columns if c not in never_drop}
    keep = [c for c in d.columns
            if c in never_drop or act.get(c, 0.0) >= wconfig.INTER_MIN_ACTIVE]
    dropped = [c for c in d.columns if c not in keep]

    arr = d[keep].to_numpy()[:wconfig.INTER_MAX_SAMPLES]
    pc = PCMCI(dataframe=pp.DataFrame(arr, var_names=keep),
               cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
    res = pc.run_pcmci(tau_min=1, tau_max=wconfig.TAU_MAX, pc_alpha=wconfig.PC_ALPHA,
                       max_conds_dim=wconfig.INTER_MAX_CONDS_DIM)
    g, val = res["graph"], res["val_matrix"]

    edges, loops = [], []
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            for t in range(1, g.shape[2]):
                if g[i, j, t] == "-->":
                    rec = {"src": keep[i], "dst": keep[j], "lag": int(t),
                           "val": round(float(val[i, j, t]), 4),
                           "lag_s": round(t * window_s, 1)}
                    (loops if i == j else edges).append(rec)

    edges = [e for e in edges if abs(e["val"]) >= wconfig.INTER_MIN_ABS_VAL]
    edges = _fold_state(edges)
    loops = [e for e in _fold_state(loops) if e["src"] == e["dst"]]
    edges.sort(key=lambda r: -abs(r["val"]))

    cross = [e for e in edges if alarm_of(e["src"]) and alarm_of(e["dst"])
             and alarm_of(e["src"]) != alarm_of(e["dst"])]
    return {
        "nodes": keep, "edges": edges, "self_loops": loops,
        "n_edges": len(edges), "n_self_loops": len(loops),
        "n_cross_alarm": len(cross),
        "n_samples": int(arr.shape[0]),
        "dropped_sparse": dropped,
        "onehot_state": bool(wconfig.INTER_ONEHOT_STATE),
        "window_s": window_s,
        # on a fixed grid this is exact, not a median over unequal widths
        "lag_seconds": {f"lag{t}": round(t * window_s, 1)
                        for t in range(1, wconfig.TAU_MAX + 1)},
        "horizon_steps": int(np.ceil(wconfig.HORIZON_S / window_s)),
    }


# ----------------------------------------------------------------------------------
def run(df: pd.DataFrame, nodes: list[str], levels: int, window_s: float, out_dir) -> dict:
    intra = learn_intra(df, nodes)
    inter = learn_inter(df, nodes, levels, window_s)
    json.dump(intra, open(out_dir / "intra.json", "w"), indent=1)
    json.dump(inter, open(out_dir / "inter.json", "w"), indent=1)
    return {"intra": intra, "inter": inter}
