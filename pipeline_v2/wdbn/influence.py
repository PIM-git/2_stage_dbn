"""Stage A - rank the source pipeline's alarm nodes by influence, three independent ways.

This is the hand-off point between the two pipelines. The event-sliced run (config.py) ended
with a fitted 2-TBN over 19 merged alarm nodes. This stage asks of each of those 19: how much
does it matter? Three answers, because "influential" is not one thing:

  posterior_shift  the only measure that uses the LEARNED CPTs. Set alarm@t0 = 1 as evidence
                   in the source 2-TBN and measure how far it drags each of state@t1,
                   cycle_slow@t1 and scrap@t1 away from that node's own prior, as a KL
                   divergence in bits, summed over the three. An alarm that is on half the
                   time and barely shifts anything scores near zero however frequent it is.

  composite       the Stage-3 score, which is a blend of six criteria (frequency, intensity,
                  f1, relevance, lift, prec_lo) computed on raw episodes BEFORE any structure
                  was learned. Aggregated from member codes to the merged node by max, since
                  a family is as interesting as its most interesting member.

  structural      graph position rather than effect size: total |partial correlation| on the
                  PCMCI inter-slice edges incident on the node, and its intra-slice degree.
                  The two are combined by averaging their percentile ranks, which is the same
                  device Stage 3 uses for `composite`, so no arbitrary unit conversion is done.

All three are computed on every run and written out together. None is privileged; which one
drives the top-K cut is the INFLUENCE_METRIC hyperparameter.

KL is reported in bits (log2) so "1.0" reads as one bit of information about the target.
"""
from __future__ import annotations
import json
import pickle

import numpy as np
import pandas as pd
from pgmpy.inference import VariableElimination

import wconfig


def _kl_bits(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) in bits. q is the prior and comes from the same fitted model with a BDeu
    prior, so it has no exact zeros; the mask is belt and braces."""
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    m = p > 0
    return float(np.sum(p[m] * np.log2(p[m] / np.maximum(q[m], 1e-300))))


def _tv(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance, as a second opinion on KL with a bounded scale."""
    return float(0.5 * np.abs(np.asarray(p, float) - np.asarray(q, float)).sum())


def _dist(ve: VariableElimination, node: str, evidence: dict | None) -> tuple[np.ndarray, list]:
    f = ve.query([node], evidence=evidence or None, show_progress=False)
    return np.asarray(f.values, float), list(f.state_names[node])


def posterior_shift(model, alarm_nodes: list[str], targets: list[str]) -> pd.DataFrame:
    """For each alarm: the information its activation carries about each target, in bits.

    Both the prior and the posterior are read out of the SAME network, so this is purely a
    statement about the fitted model, not about the raw data. An alarm whose node was dropped
    from a target's Markov blanket during structure learning will score ~0 here by
    construction, which is the correct reading: the model learned it tells you nothing more
    once its neighbours are known.
    """
    ve = VariableElimination(model)
    nodes = set(model.nodes())

    priors: dict[str, np.ndarray] = {}
    for t in targets:
        tn = f"{t}@t1"
        if tn in nodes:
            priors[tn], _ = _dist(ve, tn, None)

    rows = []
    for a in alarm_nodes:
        an = f"{a}@t0"
        if an not in nodes:
            rows.append({"alarm": a, "posterior_shift": np.nan, "note": "absent from model"})
            continue
        st = list(model.get_cpds(an).state_names[an])
        on = "1" if "1" in st else st[-1]              # alarm active level
        rec: dict = {"alarm": a, "on_state": on}
        total_kl = total_tv = 0.0
        ok = True
        for tn, pri in priors.items():
            try:
                post, _ = _dist(ve, tn, {an: on})
            except Exception as exc:                    # noqa: BLE001 - recorded, not swallowed
                rec[f"kl_{tn}"] = np.nan
                rec["note"] = f"query failed: {type(exc).__name__}"
                ok = False
                continue
            kl, tv = _kl_bits(post, pri), _tv(post, pri)
            rec[f"kl_{tn}"] = round(kl, 6)
            rec[f"tv_{tn}"] = round(tv, 6)
            total_kl += kl
            total_tv += tv
        rec["posterior_shift"] = round(total_kl, 6) if ok else np.nan
        rec["posterior_shift_tv"] = round(total_tv, 6) if ok else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def composite_score(scores: pd.DataFrame, alarm_defs: list[dict]) -> pd.DataFrame:
    """Lift the Stage-3 per-code composite up to the merged node by max over its members."""
    by_code = scores.set_index(scores["code"].astype(str))
    rows = []
    for nd in alarm_defs:
        mem = [m for m in map(str, nd["members"]) if m in by_code.index]
        sub = by_code.loc[mem] if mem else None
        rows.append({
            "alarm": nd["name"],
            "family": nd["family"],
            "n_codes": len(nd["members"]),
            "composite": round(float(sub["composite"].max()), 6) if sub is not None and len(sub) else np.nan,
            "events": int(sub["events"].sum()) if sub is not None and len(sub) else 0,
            "occupancy": round(float(sub["occupancy"].max()), 6) if sub is not None and len(sub) else np.nan,
            "best_code": str(sub["composite"].idxmax()) if sub is not None and len(sub) else "",
            "text": str(sub.loc[sub["composite"].idxmax(), "text"]) if sub is not None and len(sub) else "",
        })
    return pd.DataFrame(rows)


def structural_score(inter: dict, intra_edges: list, alarm_nodes: list[str]) -> pd.DataFrame:
    """Graph position. Two components, combined by mean percentile rank.

    inter_strength  sum |val| over PCMCI inter-slice edges incident on the node, either
                    direction. Multi-lag edges for one (src,dst) pair are collapsed to the
                    strongest, matching how Stage 7 wires the network - the v4 audit found
                    that taking the wrong one per pair flipped 30 signs.
    intra_degree    number of intra-slice edges touching the node.
    """
    best: dict[tuple, float] = {}
    for e in inter.get("edges", []):
        k = (e["src"], e["dst"])
        if abs(e["val"]) > abs(best.get(k, 0.0)):
            best[k] = float(e["val"])

    strength: dict[str, float] = {a: 0.0 for a in alarm_nodes}
    out_s: dict[str, float] = {a: 0.0 for a in alarm_nodes}
    for (u, v), val in best.items():
        if u in strength:
            strength[u] += abs(val)
            out_s[u] += abs(val)
        if v in strength:
            strength[v] += abs(val)

    deg: dict[str, int] = {a: 0 for a in alarm_nodes}
    for u, v in (tuple(e) for e in intra_edges):
        if u in deg:
            deg[u] += 1
        if v in deg:
            deg[v] += 1

    df = pd.DataFrame({
        "alarm": alarm_nodes,
        "inter_strength": [round(strength[a], 6) for a in alarm_nodes],
        "inter_out_strength": [round(out_s[a], 6) for a in alarm_nodes],
        "intra_degree": [deg[a] for a in alarm_nodes],
    })
    # percentile rank, ties averaged; mean of the two gives the combined score
    r1 = df["inter_strength"].rank(pct=True)
    r2 = df["intra_degree"].rank(pct=True)
    df["structural"] = ((r1 + r2) / 2).round(6)
    return df


def _support(src, alarm_nodes: list[str]) -> pd.DataFrame:
    """How many source slices each alarm was actually active in.

    posterior_shift is read off the fitted CPTs, and a CPT cell backed by 25 observations is
    mostly the BDeu prior. Such a node can post a large KL that is an artifact of the prior
    rather than a learned effect, so the support is carried alongside the score and anything
    under LOW_SUPPORT_SLICES is flagged rather than silently trusted. The sweep then settles
    the question empirically: if these alarms are noise, dropping them will not cost accuracy.
    """
    s = pd.read_parquet(src / "slices_event.parquet")
    n = len(s)
    rows = []
    for a in alarm_nodes:
        k = int(pd.to_numeric(s[a], errors="coerce").fillna(0).gt(0).sum()) if a in s.columns else 0
        rows.append({"alarm": a, "n_active_slices": k,
                     "active_frac": round(k / max(n, 1), 6),
                     "low_support": bool(k < LOW_SUPPORT_SLICES)})
    return pd.DataFrame(rows)


LOW_SUPPORT_SLICES = 50     # below this the node's CPT is prior-dominated; flag, do not drop


def build(src_dir=None) -> dict:
    """Read the source run, compute all three rankings, return a single table plus metadata."""
    src = wconfig.SRC_DIR if src_dir is None else src_dir

    varset = json.load(open(src / "varset.json"))
    inter = json.load(open(src / "inter.json"))
    intra = json.load(open(src / "intra.json"))
    scores = pd.read_parquet(src / "code_scores.parquet")
    with open(src / "dbn_2tbn.pkl", "rb") as fh:
        model = pickle.load(fh)

    alarm_defs = varset["alarm_nodes"]
    alarm_nodes = [n["name"] for n in alarm_defs]

    # intra.json is keyed by slice width as a string; the event run has a single key
    intra_edges = next(iter(intra.values())) if isinstance(intra, dict) else intra

    ps = posterior_shift(model, alarm_nodes, wconfig.INFLUENCE_TARGETS)
    cs = composite_score(scores, alarm_defs)
    ss = structural_score(inter, intra_edges, alarm_nodes)
    sup = _support(src, alarm_nodes)

    tbl = (cs.merge(ps, on="alarm", how="left")
             .merge(ss, on="alarm", how="left")
             .merge(sup, on="alarm", how="left"))
    for m in wconfig.INFLUENCE_METRICS:
        tbl[f"rank_{m}"] = tbl[m].rank(ascending=False, method="min").astype("Int64")

    meta = {
        "source_run": str(src),
        "n_alarm_nodes": len(alarm_nodes),
        "n_codes_covered": int(sum(len(n["members"]) for n in alarm_defs)),
        "targets": wconfig.INFLUENCE_TARGETS,
        "metrics": wconfig.INFLUENCE_METRICS,
        "kl_units": "bits",
    }
    return {"table": tbl, "meta": meta}


def top_k(tbl: pd.DataFrame, k: int, metric: str) -> list[str]:
    """The k highest-scoring alarms under `metric`.

    Ties and NaNs are broken deterministically by (metric desc, composite desc, alarm name)
    so a sweep is reproducible and two metrics that happen to tie do not silently reorder.
    """
    if metric not in tbl.columns:
        raise KeyError(f"unknown influence metric {metric!r}; have {wconfig.INFLUENCE_METRICS}")
    d = tbl.copy()
    d[metric] = d[metric].fillna(-np.inf)
    d = d.sort_values([metric, "composite", "alarm"], ascending=[False, False, True])
    return list(d["alarm"].head(k))


def run(out_dir=None, src_dir=None) -> dict:
    out = wconfig.WOUT_DIR if out_dir is None else out_dir
    out.mkdir(parents=True, exist_ok=True)
    res = build(src_dir)
    tbl, meta = res["table"], res["meta"]

    tbl.to_parquet(out / "influence.parquet")
    tbl.to_csv(out / "influence.csv", index=False)

    sel = {m: {str(k): top_k(tbl, k, m) for k in wconfig.TOP_K_GRID}
           for m in wconfig.INFLUENCE_METRICS}

    # how much the three metrics actually disagree - this is a headline result, not a diagnostic
    agree = {}
    for i, a in enumerate(wconfig.INFLUENCE_METRICS):
        for b in wconfig.INFLUENCE_METRICS[i + 1:]:
            sp = tbl[[a, b]].dropna()
            agree[f"{a}~{b}"] = {
                "spearman": round(float(sp[a].corr(sp[b], method="spearman")), 4) if len(sp) > 2 else None,
                **{f"jaccard_top{k}": round(
                    len(set(sel[a][str(k)]) & set(sel[b][str(k)])) /
                    len(set(sel[a][str(k)]) | set(sel[b][str(k)])), 4) for k in wconfig.TOP_K_GRID},
            }

    payload = {**meta, "selections": sel, "metric_agreement": agree,
               "table": json.loads(tbl.to_json(orient="records"))}
    json.dump(payload, open(out / "influence.json", "w"), indent=1)
    return {"table": tbl, "selections": sel, "agreement": agree, "meta": meta}
