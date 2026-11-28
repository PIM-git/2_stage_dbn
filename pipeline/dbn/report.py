"""Stage 10 - parent / child relationship report.

What the earlier pipeline produced was an edge list, which does not actually answer "what are
this node's parents, and how do they change its probability". This stage reads the fitted 2-TBN
and writes that out explicitly:

  nodes.csv      per node: parents, children, in/out degree, edge types
  edges.csv      every edge, typed (intra-t0 / intra-t1 / inter / persistence) and with the
                 PCMCI strength and lag where the edge came from the inter stage
  cpt_*.csv      for each symptom / state node: P(child | parent configuration), ranked, with
                 the number of slices supporting each row, so a high probability resting on
                 four observations is visible as such
  report.json    the same content machine-readable, plus the Markov blanket of each symptom
"""
from __future__ import annotations
import json, pickle
import numpy as np, pandas as pd

import config
from dbn.common import node_list, strongest_per_pair, log


def _edge_type(u: str, v: str) -> str:
    us, vs = u.rsplit("@", 1)[-1], v.rsplit("@", 1)[-1]
    if us == vs:
        return f"intra-{us}"
    return "persistence" if u.rsplit("@", 1)[0] == v.rsplit("@", 1)[0] else "inter"


def node_table(model) -> pd.DataFrame:
    rows = []
    for n in sorted(model.nodes()):
        par = sorted(model.get_parents(n))
        ch = sorted(model.get_children(n))
        rows.append({"node": n, "base": n.rsplit("@", 1)[0], "slice": n.rsplit("@", 1)[-1],
                     "in_degree": len(par), "out_degree": len(ch),
                     "parents": "|".join(par), "children": "|".join(ch)})
    return pd.DataFrame(rows).sort_values(["slice", "in_degree"], ascending=[True, False])


def edge_table(model, inter) -> pd.DataFrame:
    # strongest lag per pair, from the helper shared with Stage 7 (see common.strongest_per_pair)
    strength = {k: (e["val"], e["lag"], e.get("level"))
                for k, e in strongest_per_pair(inter).items()}
    for e in inter["self_loops"]:
        if not config.ASSEMBLE_LAG1_ONLY or e["lag"] == 1:
            k = (e["src"], e["dst"])
            if abs(e["val"]) > abs(strength.get(k, (0,))[0]):
                strength[k] = (e["val"], e["lag"], None)
    rows = []
    for u, v in model.edges():
        bu, bv = u.rsplit("@", 1)[0], v.rsplit("@", 1)[0]
        val, lag, lvl = strength.get((bu, bv), (None, None, None))
        rows.append({"parent": u, "child": v, "type": _edge_type(u, v),
                     "parent_var": bu, "child_var": bv,
                     "pcmci_val": val, "pcmci_lag": lag, "state_level": lvl})
    df = pd.DataFrame(rows)
    order = {"inter": 0, "persistence": 1, "intra-t0": 2, "intra-t1": 3}
    return df.sort_values(["type", "pcmci_val"], key=lambda s: s.map(order) if s.name == "type" else s,
                          ascending=[True, False], na_position="last")


def cpt_frame(model, data: pd.DataFrame, child: str, target_state: str = "1",
              min_support: int = 20, top: int = 25) -> pd.DataFrame:
    """P(child = target_state | parent configuration), with the empirical support of each row."""
    if child not in model.nodes():
        return pd.DataFrame()
    cpd = model.get_cpds(child)
    par = [v for v in cpd.variables if v != child]
    if not par:
        return pd.DataFrame()
    states = cpd.state_names
    if target_state not in states[child]:
        target_state = states[child][-1]
    ci = states[child].index(target_state)

    vals = cpd.get_values()                      # shape (|child|, prod(|parents|))
    grids = np.meshgrid(*[range(len(states[p])) for p in par], indexing="ij")
    flat = [g.ravel() for g in grids]

    sup = data.groupby(par, observed=True).size() if set(par) <= set(data.columns) else None
    rows = []
    for k in range(vals.shape[1]):
        conf = {p: states[p][flat[i][k]] for i, p in enumerate(par)}
        key = tuple(conf[p] for p in par)
        n = int(sup.get(key if len(par) > 1 else key[0], 0)) if sup is not None else -1
        rows.append({**conf, f"P({child}={target_state})": round(float(vals[ci, k]), 4), "n_slices": n})
    df = pd.DataFrame(rows)
    df = df[df["n_slices"] >= min_support] if (df["n_slices"] >= 0).all() else df
    return df.sort_values(f"P({child}={target_state})", ascending=False).head(top)


def markov_blanket(model, n: str) -> list[str]:
    if n not in model.nodes():
        return []
    mb = set(model.get_parents(n)) | set(model.get_children(n))
    for c in model.get_children(n):
        mb |= set(model.get_parents(c))
    return sorted(mb - {n})


def run(slices, inter, var_set):
    with open(config.OUT_DIR / "dbn_2tbn.pkl", "rb") as fh:
        model = pickle.load(fh)

    nodes = node_list(var_set, slices[config.CYCLE_S])
    df = slices[config.CYCLE_S][nodes].astype(str)
    t0 = df.iloc[:-1].add_suffix("@t0").reset_index(drop=True)
    t1 = df.iloc[1:].add_suffix("@t1").reset_index(drop=True)
    pair = pd.concat([t0, t1], axis=1)

    NT = node_table(model)
    ET = edge_table(model, inter)
    NT.to_csv(config.OUT_DIR / "nodes.csv", index=False)
    ET.to_csv(config.OUT_DIR / "edges.csv", index=False)

    cpts, blankets = {}, {}
    for base in list(config.SYMPTOMS) + ["state"]:
        child = f"{base}@t1"
        if base == "state":
            tgt = "Fault"
        elif config.EVENT_SYMPTOM_MODE == "ternary" and config.SLICING_MODE == "event":
            tgt = config.SYMPTOM_STATE_HIGH
        else:
            tgt = "1"
        c = cpt_frame(model, pair, child, target_state=tgt)
        if len(c):
            c.to_csv(config.OUT_DIR / f"cpt_{base}.csv", index=False)
            cpts[child] = c.to_dict("records")
        blankets[child] = markov_blanket(model, child)

    hubs = (ET.groupby("parent_var").size().sort_values(ascending=False).head(10).to_dict())
    sinks = (ET.groupby("child_var").size().sort_values(ascending=False).head(10).to_dict())

    out = {"slicing_mode": config.SLICING_MODE, "criterion": var_set.get("criterion"),
           "n_nodes": int(model.number_of_nodes()), "n_edges": int(model.number_of_edges()),
           "edge_type_counts": ET["type"].value_counts().to_dict(),
           "variables": nodes,
           "top_parents": hubs, "top_children": sinks,
           "markov_blankets": blankets,
           "nodes": NT.to_dict("records"), "cpts": cpts}
    json.dump(out, open(config.OUT_DIR / "report.json", "w"), indent=1)

    log.info("report: %d nodes / %d edges  %s", out["n_nodes"], out["n_edges"], out["edge_type_counts"])
    log.info("  busiest parents: %s", ", ".join(f"{k}({v})" for k, v in list(hubs.items())[:6]))
    for c, mb in blankets.items():
        log.info("  Markov blanket %-14s %d nodes: %s", c, len(mb), ", ".join(mb[:8]) + (" ..." if len(mb) > 8 else ""))
    return out
