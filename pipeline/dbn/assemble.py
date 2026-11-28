"""Stage 7 - assemble the 2-TBN and fit CPTs. The two-slice network is represented as an unrolled
discrete BN (nodes v@t0, v@t1): intra edges replicated in both slices, inter edges + persistence
t0 -> t1. CPTs are fit from consecutive slice pairs with a BDeu prior (no empty cells)."""
from __future__ import annotations
import json, pickle
import pandas as pd
from dbn.pgmpy_compat import DiscreteBayesianNetwork, fit_cpds
import config
from dbn.common import node_list, strongest_per_pair, log


def _collapse_inter(inter):
    """One edge per (src,dst) at the strongest lag, then bound the number of inter parents per
    target node so CPT cell counts stay estimable (see config.INTER_MAX_PARENTS)."""
    best = {k: e["val"] for k, e in strongest_per_pair(inter).items()}

    by_dst: dict[str, list] = {}
    for (u, v), val in best.items():
        by_dst.setdefault(v, []).append((u, val))
    kept, dropped = [], 0
    for v, cands in by_dst.items():
        cands.sort(key=lambda p: -abs(p[1]))
        keep = cands[:config.INTER_MAX_PARENTS]
        dropped += len(cands) - len(keep)
        kept += [(u, v) for u, _ in keep]

    loops = sorted({e["src"] for e in inter["self_loops"]
                    if not config.ASSEMBLE_LAG1_ONLY or e["lag"] == 1})
    if dropped:
        log.info("  inter in-degree bound: kept %d, dropped %d weak inter parents (max %d per node)",
                 len(kept), dropped, config.INTER_MAX_PARENTS)
    return kept + [(v, v) for v in loops]


def cpt_occupancy(model, data) -> dict:
    """How much of each CPT the data actually fills. A near-empty CPT means the node's
    conditional table is mostly the BDeu prior, so any query through it is weakly supported."""
    import numpy as np
    cells = occ = 0
    worst = []
    for n in model.nodes():
        cpd = model.get_cpds(n)
        par = [v for v in cpd.variables if v != n]
        if not par:
            continue
        c = int(np.prod([len(cpd.state_names[p]) for p in par]))
        o = data.groupby(par, observed=True).ngroups
        cells += c
        occ += o
        worst.append({"node": n, "n_parents": len(par), "cells": c, "occupied": o,
                      "occupancy": round(o / c, 5)})
    worst.sort(key=lambda r: r["occupancy"])
    return {"total_cells": cells, "total_occupied": occ,
            "overall_occupancy": round(occ / max(cells, 1), 5),
            "max_parents": max((w["n_parents"] for w in worst), default=0),
            "least_filled": worst[:6]}


def _two_slice(df, nodes):
    d = df[nodes].astype(str).reset_index(drop=True)
    t0 = d.iloc[:-1].add_suffix("@t0").reset_index(drop=True)
    t1 = d.iloc[1:].add_suffix("@t1").reset_index(drop=True)
    return pd.concat([t0, t1], axis=1)


def run(slices, intra, inter, var_set):
    nodes = node_list(var_set, slices[config.CYCLE_S])
    intra_edges = [tuple(e) for e in intra[config.CYCLE_S]]
    inter_cross = _collapse_inter(inter)
    e = []
    for u, v in intra_edges:
        e += [(f"{u}@t0", f"{v}@t0"), (f"{u}@t1", f"{v}@t1")]
    for u, v in inter_cross:
        e.append((f"{u}@t0", f"{v}@t1"))
    model = DiscreteBayesianNetwork()
    model.add_nodes_from([f"{n}@t0" for n in nodes] + [f"{n}@t1" for n in nodes])
    model.add_edges_from(e)
    data = _two_slice(slices[config.CYCLE_S], nodes)
    model.add_cpds(*fit_cpds(model, data, equivalent_sample_size=5))
    ok = model.check_model()
    with open(config.OUT_DIR / "dbn_2tbn.pkl", "wb") as fh:
        pickle.dump(model, fh)
    occ = cpt_occupancy(model, data)
    summary = {"nodes": model.number_of_nodes(), "edges": model.number_of_edges(), "valid": bool(ok),
               "slicing_mode": config.SLICING_MODE, "n_intra": len(intra_edges),
               "n_inter_collapsed": len(inter_cross), "variables": nodes, "cpt": occ}
    json.dump(summary, open(config.OUT_DIR / "assemble.json", "w"), indent=1)
    log.info("2-TBN: %d nodes, %d edges, valid=%s", summary["nodes"], summary["edges"], ok)
    log.info("  CPT occupancy %.2f%% (%d/%d cells), max in-degree %d%s",
             100 * occ["overall_occupancy"], occ["total_occupied"], occ["total_cells"],
             occ["max_parents"],
             "" if occ["overall_occupancy"] >= config.CPT_MIN_OCCUPANCY else "  <-- BELOW THRESHOLD")
    return summary
