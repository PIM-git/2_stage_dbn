"""Stage 8 - non-stationarity. A separate intra-slice structure per observed machine state
(Producing vs Fault); state is constant within a regime and dropped. Supervised segmentation.

Note on event slicing: slices are created where something changes, and alarm transitions are
far more frequent under Fault than under Producing. The regime sample sizes therefore differ
much more than they do on a fixed grid (where they track wall-clock time). Both the slice count
and the wall-clock time per regime are recorded so an edge-count difference is not mistaken
for a structural difference when it is really a sample-size difference.
"""
from __future__ import annotations
import json

import config
from dbn.common import node_list, log
from dbn.intra import learn


def run(slices, var_set):
    df = slices[config.CYCLE_S]
    nodes = [n for n in node_list(var_set, df) if n != "state"]
    per, esets = {}, {}
    for rg in config.REGIME_STATES:
        sub = df[df["state"] == rg]
        edges = learn(sub, nodes)
        hours = float(sub["dt_s"].sum()) / 3600 if "dt_s" in sub.columns else float("nan")
        per[rg] = {"n": int(len(sub)), "hours": round(hours, 1), "edges": edges}
        esets[rg] = set(map(tuple, edges))
        log.info("regime %-10s %7d slices  %8.1f h  %d edges", rg, len(sub), hours, len(edges))

    a, b = config.REGIME_STATES
    cmp = {"shared": sorted(map(list, esets[a] & esets[b])),
           f"only_{a}": sorted(map(list, esets[a] - esets[b])),
           f"only_{b}": sorted(map(list, esets[b] - esets[a]))}
    out = {"per": per, "cmp": cmp, "slicing_mode": config.SLICING_MODE}
    json.dump(out, open(config.OUT_DIR / "regimes.json", "w"), indent=1)
    log.info("regime compare: %d shared, %d only-%s, %d only-%s",
             len(cmp["shared"]), len(cmp[f"only_{a}"]), a, len(cmp[f"only_{b}"]), b)
    return out
