"""Stage 6 - inter-slice structure (leads-to). Lagged PCMCI (Tigramite). ParCorr on the 0/1 series
is used as a scalable proxy for the exact categorical CI test, which is intractable at this
conditioning dimensionality; it still conditions out autocorrelation and confounders.

Irregular time axis: under event slicing the slices have unequal width, so "lag 1" means
"one alarm-configuration change later", not "30 seconds later". The wall-clock distance that
each lag actually corresponds to is measured and reported in `lag_seconds` so the edges stay
interpretable.
"""
from __future__ import annotations
import json
import numpy as np, pandas as pd
from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

import config
from dbn.common import node_list, log


STATE_PREFIX = "state="


def _numeric(df, nodes):
    """Encode the node columns as floats for ParCorr.

    `dwell` is ordinal, so it is mapped in physical order rather than by alphabetical code.

    `state` is UNORDERED with 6 levels. Integer codes would make every correlation depend on
    the arbitrary label order (measured: sign flips in ~52 % of random relabelings), so it is
    one-hot expanded into `state=<level>` binary indicators, where ParCorr's sign is
    meaningful. The resulting edges are mapped back to `state` in `_fold_state`.

    Ternary symptoms are ordered none < normal < high, so they map ordinally too.
    """
    d = df[nodes].copy()
    if "dwell" in d.columns:
        order = {lab: i for i, lab in enumerate(config.DWELL_BIN_LABELS)}
        d["dwell"] = d["dwell"].map(order).astype(float)

    sym_order = {config.SYMPTOM_STATE_NONE: 0, config.SYMPTOM_STATE_OK: 1, config.SYMPTOM_STATE_HIGH: 2}
    for s in config.SYMPTOMS:
        if s in d.columns and not pd.api.types.is_numeric_dtype(d[s]):
            if set(d[s].unique()) <= set(sym_order):
                d[s] = d[s].map(sym_order).astype(float)

    if config.INTER_ONEHOT_STATE and "state" in d.columns:
        lv = sorted(df["state"].astype(str).unique())
        for v in lv:
            d[f"{STATE_PREFIX}{v}"] = (df["state"].astype(str) == v).astype(float)
        d = d.drop(columns=["state"])

    for c in d.columns:
        if not pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].astype("category").cat.codes
    return d.astype(float)


def _fold_state(recs):
    """Map `state=<level>` variables back to `state`, keeping the strongest level per
    (src,dst,lag) and recording which level drove it."""
    out, best = [], {}
    for r in recs:
        s, t = r["src"], r["dst"]
        lvl = None
        if s.startswith(STATE_PREFIX):
            lvl, s = s[len(STATE_PREFIX):], "state"
        if t.startswith(STATE_PREFIX):
            lvl, t = t[len(STATE_PREFIX):], "state"
        if lvl is None:
            out.append(r)
            continue
        if s == t:                              # state=A -> state=B is within-variable, drop
            continue
        k = (s, t, r["lag"])
        if abs(r["val"]) > abs(best.get(k, {"val": 0})["val"]):
            best[k] = {**r, "src": s, "dst": t, "level": lvl}
    return out + list(best.values())


def lag_seconds(df, tau_max):
    """What each lag means in wall-clock terms on this slice sequence."""
    if "dt_s" not in df.columns:
        return {}
    w = df["dt_s"].to_numpy(float)
    out = {}
    for t in range(1, tau_max + 1):
        # distance from slice i to slice i+t = sum of widths of slices i .. i+t-1
        c = np.convolve(w, np.ones(t), mode="valid")
        out[f"lag{t}"] = {"median_s": round(float(np.median(c)), 1),
                          "mean_s": round(float(c.mean()), 1),
                          "p90_s": round(float(np.percentile(c, 90)), 1)}
    return out


def learn(df, nodes):
    d = _numeric(df, nodes)
    never_drop = set(config.SYMPTOMS) | {"dwell"} | {c for c in d.columns if c.startswith(STATE_PREFIX)}
    alarm_cols = [n for n in nodes if n not in never_drop and n in d.columns and n != "state"]
    act = d[alarm_cols].mean()
    keep = [c for c in d.columns if c in never_drop or act.get(c, 0) >= config.INTER_MIN_ACTIVE]
    arr = d[keep].to_numpy()[:config.INTER_MAX_SAMPLES]

    pc = PCMCI(dataframe=pp.DataFrame(arr, var_names=keep),
               cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
    res = pc.run_pcmci(tau_min=1, tau_max=config.TAU_MAX, pc_alpha=config.PC_ALPHA,
                       max_conds_dim=config.INTER_MAX_CONDS_DIM)
    g, val = res["graph"], res["val_matrix"]
    edges, loops = [], []
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            for t in range(1, g.shape[2]):
                if g[i, j, t] == "-->":
                    rec = {"src": keep[i], "dst": keep[j], "lag": int(t),
                           "val": round(float(val[i, j, t]), 4)}
                    (loops if i == j else edges).append(rec)
    edges = [e for e in edges if abs(e["val"]) >= config.INTER_MIN_ABS_VAL]
    edges = _fold_state(edges)
    loops = [e for e in _fold_state(loops) if e["src"] == e["dst"]]
    edges.sort(key=lambda r: -abs(r["val"]))
    folded = sorted({e["src"] for e in edges} | {e["dst"] for e in edges})
    return {"nodes": keep, "folded_nodes": folded, "edges": edges, "self_loops": loops,
            "n_samples": int(arr.shape[0]),
            "dropped_sparse": [n for n in nodes if n not in keep and n != "state"],
            "onehot_state": bool(config.INTER_ONEHOT_STATE),
            "lag_seconds": lag_seconds(df.iloc[:config.INTER_MAX_SAMPLES], config.TAU_MAX)}


def run(slices, var_set):
    df = slices[config.CYCLE_S]
    out = learn(df, node_list(var_set, df))
    out["slicing_mode"] = config.SLICING_MODE
    json.dump(out, open(config.OUT_DIR / "inter.json", "w"), indent=1)
    log.info("inter: %d cross-edges, %d persistence self-loops (N=%d, %d sparse nodes dropped)",
             len(out["edges"]), len(out["self_loops"]), out["n_samples"], len(out["dropped_sparse"]))
    if out["lag_seconds"]:
        l1 = out["lag_seconds"]["lag1"]
        log.info("  lag 1 = %.1fs median / %.1fs mean wall-clock", l1["median_s"], l1["mean_s"])
    return out
