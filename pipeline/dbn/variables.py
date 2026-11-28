"""Stage 3 - variable selection (data-driven, multi-criteria).

Flow:  score every code on all criteria  ->  support guard  ->  rank by the chosen criterion
       ->  Jaccard merge of collinear codes  ->  top-N.

The old pipeline used a hard "fired >= 20 times" floor, which is a frequency criterion in
disguise and throws away rare-but-informative alarms. Here frequency is just one of four
rankings; MIN_CODE_EVENTS drops to a bare statistical-support guard. The variable set each
criterion *would* have chosen is recorded too, so the effect of the choice is inspectable.
"""
from __future__ import annotations
import json
import networkx as nx, numpy as np, pandas as pd

import config
from dbn.common import build_grid, alarm_matrix, state_on_grid, cycle_features_on_grid, span, log
from dbn.scoring import score_codes, criterion_table, duration_coupling


def merge_collinear(activity: pd.DataFrame, threshold: float) -> list[list[str]]:
    """Group codes whose on/off slice sets overlap at Jaccard >= threshold.
    J = |A and B| / |A or B| - built for binary data, ignores the many slices where both are off."""
    cols = list(activity.columns)
    A = activity.to_numpy().astype(np.int32)
    inter = A.T @ A
    csum = A.sum(0)
    G = nx.Graph()
    G.add_nodes_from(cols)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            u = csum[i] + csum[j] - inter[i, j]
            if u and inter[i, j] / u >= threshold:
                G.add_edge(cols[i], cols[j])
    return [sorted(c) for c in nx.connected_components(G)]


def _uniquify(names) -> list[str]:
    """Make names unique without colliding with a name that already exists in the list.
    A naive counter produced two nodes both called `delivery_1` when the incoming list was
    [delivery, delivery_1, delivery]; duplicate node names would silently corrupt the slice
    table's columns and the network."""
    used, out = set(), []
    for n in names:
        if n not in used:
            used.add(n)
            out.append(n)
            continue
        i = 1
        while f"{n}_{i}" in used or f"{n}_{i}" in names:
            i += 1
        used.add(f"{n}_{i}")
        out.append(f"{n}_{i}")
    return out


def _name_clusters(clusters, famof, scoreof) -> pd.DataFrame:
    """Cluster -> node name (from the dominant alarm family) and cluster score (max of members)."""
    rows = []
    for mem in clusters:
        fs = [famof.get(x, "other") for x in mem]
        f = max(set(fs), key=fs.count)
        rows.append({"node": f if f != "other" else f"code_{mem[0]}", "family": f, "members": mem,
                     "score": float(max(scoreof.get(x, 0.0) for x in mem))})
    V = pd.DataFrame(rows)
    V["node"] = _uniquify(list(V["node"]))
    return V


def _funnel(S, act, criterion, n_final, pool=None):
    """Support guard -> top-K by `criterion` -> Jaccard merge -> top n_final clusters."""
    sup = S[S["events"] >= config.MIN_CODE_EVENTS]
    cand = pool if pool is not None else \
        sup.nlargest(min(config.PRE_MERGE_TOP_K, len(sup)), criterion)["code"].tolist()
    cand = [c for c in cand if c in act.columns]
    clusters = merge_collinear(act[cand], config.JACCARD_MERGE)
    famof = dict(zip(S["code"], S["family"]))
    scoreof = dict(zip(S["code"], S[criterion]))
    evof = dict(zip(S["code"], S["events"]))
    V = _name_clusters(clusters, famof, scoreof)
    V["events"] = [int(sum(evof.get(m, 0) for m in mem)) for mem in V["members"]]
    return V.nlargest(n_final, "score").sort_values("events", ascending=False).reset_index(drop=True)


def select(S: pd.DataFrame, act: pd.DataFrame, criterion: str, n_final: int) -> pd.DataFrame:
    """Run the funnel for one criterion and return the chosen cluster table.

    `union` is handled specially: it reserves part of the variable budget for the
    high-precision/low-occupancy class that any single ranking buries (see config).
    """
    if criterion != "union":
        return _funnel(S, act, criterion, n_final)

    k = min(config.UNION_LIFT_SLOTS, n_final - 1)
    main = _funnel(S, act, "composite", n_final - k)
    taken = {m for mem in main["members"] for m in mem}
    sup = S[(S["events"] >= config.MIN_CODE_EVENTS) & (~S["code"].isin(taken))]
    lift_pool = sup.nlargest(min(config.PRE_MERGE_TOP_K, len(sup)), "lift")["code"].tolist()
    extra = _funnel(S, act, "lift", k, pool=lift_pool)
    extra = extra[~extra["members"].apply(lambda m: bool(set(m) & taken))]
    V = pd.concat([main, extra], ignore_index=True)
    # cluster names are assigned per-funnel, so de-duplicate across the two halves
    V["node"] = _uniquify(list(V["node"]))
    return V.sort_values("events", ascending=False).reset_index(drop=True)


def run(tables):
    alarms, states, qty, cyc = tables["alarms"], tables["states"], tables["qty"], tables["cycles"]

    # fixed 30 s scoring grid, independent of SLICING_MODE, so selection is identical in
    # both modes and the fixed-vs-event comparison isolates the slicing change
    lo, hi = span(alarms, states, qty)
    grid = build_grid(lo, hi, config.CYCLE_S)
    all_codes = sorted(alarms["code"].dropna().unique())
    act = alarm_matrix(grid, alarms, all_codes, config.CYCLE_S)
    fault_vec = (state_on_grid(grid, states) == "Fault").astype(int).to_numpy()
    scrap_vec = cycle_features_on_grid(grid, cyc, qty.loc[qty["is_scrap"], "t"], config.CYCLE_S)["scrap"].to_numpy()

    S = score_codes(alarms, states, qty, cyc, grid, act, fault_vec, scrap_vec)
    S.to_parquet(config.OUT_DIR / "code_scores.parquet")
    S.to_csv(config.OUT_DIR / "code_scores.csv", index=False)

    n_final = config.TOP_N_VARIABLES - 3   # state + cycle_slow + scrap are always kept
    chosen = select(S, act, config.SELECTION_CRITERION, n_final)

    # what every other criterion would have picked - for the comparison report
    alt = {}
    for c in config.CRITERIA + config.DERIVED_CRITERIA:
        V = select(S, act, c, n_final)
        alt[c] = {"nodes": V["node"].tolist(),
                  "codes": sorted({m for mem in V["members"] for m in mem})}

    alarm_nodes = [{"name": r.node, "family": r.family, "members": r.members} for r in chosen.itertuples()]
    nodes = [n["name"] for n in alarm_nodes] + ["state", "cycle_slow", "scrap"]
    dc = duration_coupling(S)
    out = {"criterion": config.SELECTION_CRITERION, "alarm_nodes": alarm_nodes, "nodes": nodes,
           "n_codes_total": len(all_codes), "n_after_support": int((S["events"] >= config.MIN_CODE_EVENTS).sum()),
           "pre_merge_top_k": config.PRE_MERGE_TOP_K, "by_criterion": alt,
           "duration_coupling_spearman": dc}
    json.dump(out, open(config.OUT_DIR / "varset.json", "w"), indent=1)
    json.dump(criterion_table(S), open(config.OUT_DIR / "criterion_tops.json", "w"), indent=1)

    log.info("variables: %d codes -> %d clear support (>=%d events) -> top %d by '%s' -> %d merged clusters -> %d (+3 = %d)",
             len(all_codes), out["n_after_support"], config.MIN_CODE_EVENTS, config.PRE_MERGE_TOP_K,
             config.SELECTION_CRITERION, len(chosen), len(alarm_nodes), len(nodes))
    for c in config.CRITERIA + config.DERIVED_CRITERIA:
        log.info("  %-10s (duration r=%+.2f) would pick: %s", c, dc.get(c, float("nan")),
                 ", ".join(alt[c]["nodes"][:8]) + (" ..." if len(alt[c]["nodes"]) > 8 else ""))
    return out
