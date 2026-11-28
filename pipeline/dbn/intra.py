"""Stage 5 - intra-slice structure. Discrete BN structure learning (pgmpy hill-climb + BIC) over
the per-slice snapshot. No external dictionary.

The only prior is a causal-role constraint, stated precisely:
  - a symptom may not be the parent of a NON-symptom (symptoms are outcomes, not causes)
  - a symptom MAY be the parent of another symptom, because "a slow cycle yields a bad part"
    is a finding worth having, but only forward along config.SYMPTOM_ORDER, since within one
    slice both symptoms aggregate the same interval and their direction is not identifiable
    from data (left free, hill-climb chose scrap -> cycle_slow, which is backwards)

Mode-agnostic: it learns over whatever columns node_list reports, so the same code runs on the
fixed grid and on event (alarm-duration) slices. In event mode the node set also contains
`dwell`, the binned slice duration, left unconstrained so the data decides its direction.
"""
from __future__ import annotations
import json
import pandas as pd
from dbn.pgmpy_compat import ExpertKnowledge, hill_climb

import config
from dbn.common import node_list, log


def learn(df, nodes):
    data = df[nodes].astype(str)
    sym = [s for s in config.SYMPTOMS if s in nodes]
    others = [x for x in nodes if x not in sym]
    forbidden = [(s, x) for s in sym for x in others]
    # symptom -> symptom only forward along SYMPTOM_ORDER
    rank = {s: i for i, s in enumerate(config.SYMPTOM_ORDER)}
    forbidden += [(a, b) for a in sym for b in sym
                  if a != b and rank.get(a, 0) >= rank.get(b, 0)]
    ek = ExpertKnowledge(forbidden_edges=forbidden)
    dag = hill_climb(data, scoring_method=config.INTRA_SCORE,
                     max_indegree=config.INTRA_MAX_INDEGREE, expert_knowledge=ek)
    return [list(e) for e in dag.edges()]


def run(slices, var_set):
    out = {}
    for d, df in slices.items():
        nodes = node_list(var_set, df)
        out[d] = learn(df, nodes)
        log.info("intra %s: %d nodes -> %d edges",
                 "event" if config.SLICING_MODE == "event" else f"dt={d:g}s", len(nodes), len(out[d]))
    json.dump({f"{k:g}": v for k, v in out.items()}, open(config.OUT_DIR / "intra.json", "w"), indent=1)
    return out
