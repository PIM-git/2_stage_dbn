"""Stage F - assemble the windowed 2-TBN and fit its CPTs.

The two-slice network is held as an unrolled discrete BN over nodes v@t0 and v@t1: intra edges
replicated in both slices, inter edges and persistence self-loops running t0 -> t1. CPTs are fit
from consecutive window pairs with a BDeu prior, so no cell is empty.

Two bounds are enforced here rather than hoped for, both inherited from the v4 audit:

  INTER_MAX_PARENTS   PCMCI happily returns 15 inter parents for a popular node. With four
                      intra parents already allowed, the CPT for such a node reached 737,280
                      cells at 0.14% occupancy, which means the table IS the prior. Inter
                      parents are kept strongest-first up to this bound.

  ASSEMBLE_LAG1_ONLY  a 2-TBN fits CPTs on CONSECUTIVE windows, so wiring a lag-3 relationship
                      as t0 -> t1 fits it at the wrong time offset. Only lag 1 enters the
                      transition model. Higher lags stay in inter.json and are reported as
                      early-warning findings instead, which on a fixed grid now have an exact
                      wall-clock reading (lag tau = tau * WINDOW_S seconds).
"""
from __future__ import annotations
import json
import pickle

import numpy as np
import pandas as pd
from wdbn.pgmpy_compat import DiscreteBayesianNetwork, fit_cpds

import wconfig
from wdbn.wstructure import alarm_of


def strongest_per_pair(inter: dict, lag1_only: bool | None = None) -> dict:
    """One record per (src,dst), keeping the LARGEST |val|.

    The v4 audit found this built with a dict comprehension over a descending-sorted list,
    which keeps the LAST = weakest entry per pair: wrong strength for half the pairs and the
    wrong sign for 30 of them. Written out explicitly here for that reason.
    """
    if lag1_only is None:
        lag1_only = wconfig.ASSEMBLE_LAG1_ONLY
    best: dict[tuple, dict] = {}
    for e in inter["edges"]:
        if lag1_only and e["lag"] != 1:
            continue
        k = (e["src"], e["dst"])
        if abs(e["val"]) > abs(best.get(k, {"val": 0.0})["val"]):
            best[k] = e
    return best


def collapse_inter(inter: dict) -> tuple[list[tuple], dict]:
    best = strongest_per_pair(inter)
    by_dst: dict[str, list] = {}
    for (u, v), e in best.items():
        by_dst.setdefault(v, []).append((u, e["val"]))

    kept, dropped = [], 0
    for v, cands in by_dst.items():
        cands.sort(key=lambda p: -abs(p[1]))
        keep = cands[:wconfig.INTER_MAX_PARENTS]
        dropped += len(cands) - len(keep)
        kept += [(u, v) for u, _ in keep]

    loops = sorted({e["src"] for e in inter["self_loops"]
                    if not wconfig.ASSEMBLE_LAG1_ONLY or e["lag"] == 1})
    edges = kept + [(v, v) for v in loops]
    info = {"n_pairs_lag1": len(best), "n_inter_kept": len(kept),
            "n_inter_dropped_indegree": dropped, "n_persistence": len(loops),
            "persistence_nodes": loops}
    return edges, info


def cpt_occupancy(model, data: pd.DataFrame) -> dict:
    """How much of each CPT the data actually fills. A near-empty CPT means the node's table
    is mostly the BDeu prior, so any query routed through it is weakly supported."""
    cells = occ = 0
    rows = []
    for n in model.nodes():
        cpd = model.get_cpds(n)
        par = [v for v in cpd.variables if v != n]
        if not par:
            continue
        c = int(np.prod([len(cpd.state_names[p]) for p in par]))
        o = int(data.groupby(par, observed=True).ngroups)
        cells += c
        occ += o
        rows.append({"node": n, "n_parents": len(par), "cells": c, "occupied": o,
                     "occupancy": round(o / c, 6)})
    rows.sort(key=lambda r: r["occupancy"])
    return {"total_cells": cells, "total_occupied": occ,
            "overall_occupancy": round(occ / max(cells, 1), 6),
            "max_parents": max((r["n_parents"] for r in rows), default=0),
            "least_filled": rows[:8]}


def two_slice(df: pd.DataFrame, nodes: list[str]) -> pd.DataFrame:
    """Consecutive window pairs. The grid is contiguous and gap-free by construction, so
    row i and row i+1 really are WINDOW_S apart; that is what lets lag carry wall-clock
    meaning and is the property event slicing did not have."""
    d = df[nodes].astype(str).reset_index(drop=True)
    t0 = d.iloc[:-1].add_suffix("@t0").reset_index(drop=True)
    t1 = d.iloc[1:].add_suffix("@t1").reset_index(drop=True)
    return pd.concat([t0, t1], axis=1)


def build(df: pd.DataFrame, nodes: list[str], intra: dict, inter: dict) -> dict:
    inter_edges, inter_info = collapse_inter(inter)

    e: list[tuple] = []
    for u, v in (tuple(x) for x in intra["edges"]):
        e += [(f"{u}@t0", f"{v}@t0"), (f"{u}@t1", f"{v}@t1")]
    for u, v in inter_edges:
        e.append((f"{u}@t0", f"{v}@t1"))

    model = DiscreteBayesianNetwork()
    model.add_nodes_from([f"{n}@t0" for n in nodes] + [f"{n}@t1" for n in nodes])
    model.add_edges_from(e)

    data = two_slice(df, nodes)
    model.add_cpds(*fit_cpds(model, data, equivalent_sample_size=wconfig.BDEU_ESS))
    valid = bool(model.check_model())

    occ = cpt_occupancy(model, data)
    cross_inter = [(u, v) for u, v in inter_edges
                   if alarm_of(u) and alarm_of(v) and alarm_of(u) != alarm_of(v)]
    summary = {
        "n_nodes": model.number_of_nodes(), "n_edges": model.number_of_edges(),
        "valid": valid, "variables": nodes, "n_variables": len(nodes),
        "n_intra_edges": len(intra["edges"]), "n_inter_wired": len(inter_edges),
        "n_cross_alarm_inter_wired": len(cross_inter),
        "cross_alarm_inter_wired": [list(x) for x in cross_inter],
        **inter_info,
        "cpt": occ,
        "cpt_below_threshold": bool(occ["overall_occupancy"] < wconfig.CPT_MIN_OCCUPANCY),
    }
    return {"model": model, "data": data, "summary": summary, "inter_edges": inter_edges}


def run(df, nodes, intra, inter, out_dir) -> dict:
    res = build(df, nodes, intra, inter)
    with open(out_dir / "dbn_2tbn.pkl", "wb") as fh:
        pickle.dump(res["model"], fh)
    json.dump(res["summary"], open(out_dir / "assemble.json", "w"), indent=1)
    return res
