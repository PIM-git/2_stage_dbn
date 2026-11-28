"""Stage I - does the horizon model actually predict anything?

A structure-learning result is not a claim until it is scored out of sample, so everything here
runs on a CHRONOLOGICAL split: the first 60% of windows to fit, the next 15% to calibrate, the
last 25% to score. Chronological and not random, because adjacent windows are strongly
autocorrelated and a random split would put a window's own neighbours in the training set,
which inflates every metric.

What is re-derived on the training window only: the intra structure, the lag-k parent screen
and all CPTs. What is NOT: the top-K alarm selection, which comes from the source pipeline fit
on the whole record. That is a real residual leakage and it biases these numbers OPTIMISTICALLY.
Its size is bounded by how much the selection could have differed - the alarms being chosen
from are 19, the cut keeps 5 to 15, and the influence ranking is dominated by alarms that are
active in a quarter of all windows, so it is unlikely to be large, but it is not zero and it is
not measured here. Removing it means re-running the whole event-sliced pipeline on the training
window, which is a separate job.

Baselines, so the headline AUC has something to beat:
  prior        always predict the base rate. AUC 0.5 by construction; fixes the AP floor.
  persistence  predict the target's own present value. On autocorrelated machine data this is
               a strong baseline and the one worth beating; v4 found it reached 0.872 on Fault.
"""
from __future__ import annotations
import json

import networkx as nx
import numpy as np
import pandas as pd

import wconfig
from wdbn import exact, horizon, wstructure


# ----------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------
def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank-based ROC AUC, ties averaged. Equivalent to the Mann-Whitney statistic."""
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(p).rank().to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, bool)
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-p)
    ys = y[o]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float((prec * ys).sum() / ys.sum())


def lift_at(y: np.ndarray, p: np.ndarray, frac: float = 0.10) -> float:
    """Precision in the top `frac` of scores, over the base rate."""
    y = np.asarray(y, bool)
    base = y.mean()
    if base == 0:
        return float("nan")
    m = max(1, int(round(frac * len(y))))
    top = np.argsort(-p)[:m]
    return float(y[top].mean() / base)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - np.asarray(y, float)) ** 2))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error on equal-width probability bins."""
    y = np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {"n": int(len(y)), "n_pos": int(np.asarray(y, bool).sum()),
            "base_rate": round(float(np.mean(y)), 6),
            "auc": round(auc(y, p), 4), "ap": round(average_precision(y, p), 4),
            "lift_top10": round(lift_at(y, p, 0.10), 3),
            "brier": round(brier(y, p), 6), "ece": round(ece(y, p), 5)}


def isotonic(p_cal: np.ndarray, y_cal: np.ndarray):
    """Isotonic regression by pool-adjacent-violators, for fixing the probability scale.

    A note on what this does and does not preserve, because the obvious claim is false and
    the verifier caught it. The fitted map is non-decreasing, so it preserves the ORDER of
    distinct scores - but it is not STRICTLY increasing: pooling collapses ranges of input
    onto one output value, which creates TIES. Rank-based AUC credits a tie as half a
    concordant pair, so AUC can move, and in EITHER direction: collapsing a block whose raw
    scores had positives below negatives removes that penalty and raises AUC, while
    collapsing a correctly ordered block lowers it. Measured here: up 0.0002 on state=Fault
    at lag 10, down 0.046 on cycle_slow at lag 1.

    The effect is large on this data for a specific reason. `predict_target` groups rows by
    their relevant t0 configuration and gives every row in a group the identical probability,
    so the raw scores take few distinct values and pooling bites hard. `tie_stats` reports
    that directly.

    So: read AUC and AP off the RAW scores, which is what ranking quality means, and read
    Brier and ECE off the CALIBRATED ones, which is what this function is for.
    """
    o = np.argsort(p_cal)
    x, y = np.asarray(p_cal, float)[o], np.asarray(y_cal, float)[o]
    v = y.copy()
    w = np.ones_like(v)
    i = 0
    while i < len(v) - 1:
        if v[i] <= v[i + 1] + 1e-12:
            i += 1
            continue
        nv = (v[i] * w[i] + v[i + 1] * w[i + 1]) / (w[i] + w[i + 1])
        nw = w[i] + w[i + 1]
        v = np.concatenate([v[:i], [nv], v[i + 2:]])
        w = np.concatenate([w[:i], [nw], w[i + 2:]])
        x = np.concatenate([x[:i], [x[i]], x[i + 2:]])
        i = max(i - 1, 0)

    def f(q: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(q, float), x, v, left=v[0], right=v[-1])
    return f


def tie_stats(p_raw: np.ndarray, p_cal: np.ndarray) -> dict:
    """How much the calibration map collapsed, which is what explains any AUC movement."""
    n = len(p_raw)
    dr = int(len(np.unique(np.round(p_raw, 12))))
    dc = int(len(np.unique(np.round(p_cal, 12))))
    return {"n": n, "n_distinct_raw": dr, "n_distinct_calibrated": dc,
            "collapsed_levels": dr - dc,
            "distinct_frac_raw": round(dr / max(n, 1), 6),
            "distinct_frac_calibrated": round(dc / max(n, 1), 6)}


def is_nondecreasing(f, p: np.ndarray, tol: float = 1e-9) -> bool:
    """The invariant that actually holds: the map is non-decreasing on the scores it is
    applied to. Checked on the real predictions, not a synthetic grid."""
    q = np.unique(np.asarray(p, float))
    if len(q) < 2:
        return True
    return bool(np.all(np.diff(f(q)) >= -tol))


# ----------------------------------------------------------------------------------
# prediction
# ----------------------------------------------------------------------------------
def _relevant(model, target_node: str) -> tuple[list[str], list[str]]:
    """The factors and t0 variables a query for `target_node` actually depends on.

    Everything outside the target's ancestor closure marginalises to 1 and cannot change the
    answer, so restricting to it is exact, not an approximation. It is also what makes
    per-row scoring affordable: the closure is typically a handful of nodes, not 66.
    """
    g = nx.DiGraph(model.edges())
    g.add_nodes_from(model.nodes())
    anc = nx.ancestors(g, target_node) | {target_node}
    t0 = sorted(n for n in anc if n.endswith("@t0"))
    return sorted(anc), t0


def predict_target(model, df_rows: pd.DataFrame, target: str, level: str) -> np.ndarray:
    """P(target@t1 = level | every variable at t0), one value per row.

    Rows sharing the relevant t0 configuration give the identical answer, so they are grouped
    and queried once. On this data that collapses tens of thousands of rows to hundreds of
    distinct configurations.
    """
    tn = f"{target}@t1"
    anc, t0_rel = _relevant(model, tn)
    facs = [exact.from_cpd(model.get_cpds(n)) for n in anc]
    eng = exact.Engine(facs)

    states = {n: list(model.get_cpds(n).state_names[n]) for n in t0_rel}
    tgt_states = list(model.get_cpds(tn).state_names[tn])
    if level not in tgt_states:
        return np.full(len(df_rows), np.nan)
    li = tgt_states.index(level)

    base_cols = [n.rsplit("@", 1)[0] for n in t0_rel]
    key = df_rows[base_cols].astype(str) if base_cols else pd.DataFrame(index=df_rows.index)
    out = np.full(len(df_rows), np.nan)

    if not base_cols:
        return np.full(len(df_rows), float(eng.query(tn)[li]))

    for cfg, grp in key.groupby(list(key.columns), observed=True):
        cfg = cfg if isinstance(cfg, tuple) else (cfg,)
        ev = {}
        ok = True
        for n, val in zip(t0_rel, cfg):
            if val not in states[n]:
                ok = False
                break
            ev[n] = states[n].index(val)
        if not ok:
            continue
        out[df_rows.index.get_indexer(grp.index)] = float(eng.query(tn, evidence=ev)[li])
    return out


# ----------------------------------------------------------------------------------
def split_bounds(n: int) -> dict:
    a = int(n * wconfig.EVAL_TRAIN_FRAC)
    b = a + int(n * wconfig.EVAL_CALIB_FRAC)
    return {"train": (0, a), "calib": (a, b), "test": (b, n)}


def rolling_splits(n: int, folds: int) -> list[dict]:
    """Chronological rolling-origin folds with an expanding training window.

    The record is cut into `folds + 2` equal blocks. Fold i trains on blocks 0..i, calibrates
    on block i+1 and tests on block i+2, so training always precedes calibration which always
    precedes test, and no fold ever sees its own future. The last fold is close to the single
    60/15/25 split, which is why that one is kept alongside for continuity.

    This exists because one split is fragile here: the middle of this month is an extended
    fault stretch, so a single choice of boundary can put a 77%-Fault window where the
    calibrator is fitted. Several origins make that visible as spread instead of hiding it in
    a point estimate.
    """
    if folds <= 0:
        return []
    nb = folds + 2
    edges = [int(round(i * n / nb)) for i in range(nb + 1)]
    out = []
    for i in range(folds):
        tr = (0, edges[i + 1])
        ca = (edges[i + 1], edges[i + 2])
        te = (edges[i + 2], edges[i + 3])
        if min(tr[1] - tr[0], ca[1] - ca[0], te[1] - te[0]) < 200:
            continue
        out.append({"fold": i, "train": tr, "calib": ca, "test": te})
    return out


def split_audit(df: pd.DataFrame, bounds: dict) -> dict:
    """How comparable the three windows actually are.

    A model scored across a regime change is being asked a different question than the one it
    was fitted on, and the metrics cannot say so by themselves. This reports the base rate of
    every evaluation target and every state level in each window, plus the worst ratio, so a
    regime shift shows up next to the AUC it affects instead of being discovered later.
    """
    rec: dict = {"bounds": {k: {"from": v[0], "to": v[1], "n": v[1] - v[0]}
                            for k, v in bounds.items() if k in ("train", "calib", "test")}}
    worst = 0.0
    tgt: dict = {}
    for spec in wconfig.HORIZON_EVAL_TARGETS:
        v, lev = parse_target(spec)
        if v not in df.columns:
            continue
        rates = {}
        for name in ("train", "calib", "test"):
            a, b = bounds[name]
            s = df[v].astype(str).iloc[a:b]
            rates[name] = round(float((s == lev).mean()), 6)
        hi, lo = max(rates.values()), min(rates.values())
        ratio = hi / lo if lo > 0 else float("inf")
        worst = max(worst, ratio if np.isfinite(ratio) else 1e9)
        tgt[spec] = {**rates, "max_over_min": (round(ratio, 2)
                                               if np.isfinite(ratio) else None)}
    rec["target_base_rates"] = tgt

    st: dict = {}
    if "state" in df.columns:
        levels = sorted(df["state"].astype(str).unique())
        for name in ("train", "calib", "test"):
            a, b = bounds[name]
            vc = df["state"].astype(str).iloc[a:b].value_counts(normalize=True)
            st[name] = {L: round(float(vc.get(L, 0.0)), 5) for L in levels}
        # a level common in test but rare in train means extrapolation, not prediction
        unseen = {L: {"train": st["train"][L], "test": st["test"][L]}
                  for L in levels
                  if st["test"][L] >= 0.05 and st["train"][L] < st["test"][L] / 5}
        rec["state_shares"] = st
        rec["test_regimes_underrepresented_in_train"] = unseen
    rec["worst_target_ratio"] = round(worst, 2) if worst < 1e9 else None
    rec["regime_shift"] = bool(worst > 3.0 or rec.get(
        "test_regimes_underrepresented_in_train"))
    return rec


def parse_target(spec: str) -> tuple[str, str]:
    v, _, lev = spec.partition("=")
    return v, lev


def evaluate_one(df: pd.DataFrame, nodes: list[str], levels: int, window_s: float,
                 k: int, bounds: dict, also_lag1: bool | None = None) -> dict:
    """Fit on train, calibrate on calib, score on test. Structure and CPTs from train only."""
    also_lag1 = wconfig.EVAL_ALSO_LAG1 if also_lag1 is None else also_lag1
    sp = bounds
    tr = df.iloc[sp["train"][0]:sp["train"][1]].reset_index(drop=True)
    ca = df.iloc[sp["calib"][0]:sp["calib"][1]].reset_index(drop=True)
    te = df.iloc[sp["test"][0]:sp["test"][1]].reset_index(drop=True)

    intra_tr = wstructure.learn_intra(tr, nodes)
    out: dict = {"split": {kk: {"from": v[0], "to": v[1], "n": v[1] - v[0]}
                           for kk, v in sp.items() if kk in ("train", "calib", "test")},
                 "fold": sp.get("fold", -1),
                 "audit": split_audit(df, sp),
                 "window_s": window_s, "k": k, "horizon_s": k * window_s,
                 "intra_train_edges": intra_tr["n_edges"],
                 "leakage_note": "top-K alarm selection came from a model fit on all data",
                 "targets": {}}

    lags = [k] + ([1] if also_lag1 and k != 1 else [])
    models = {}
    for L in lags:
        built = horizon.build_direct(tr, nodes, intra_tr, L, levels, window_s)
        models[L] = built["model"]
        out.setdefault("models", {})[str(L)] = {
            "n_cross_wired": built["summary"]["n_cross_wired"],
            "n_cross_alarm": built["summary"]["n_cross_alarm"],
            "cpt_occupancy": built["summary"]["cpt"]["overall_occupancy"],
        }

    for spec in wconfig.HORIZON_EVAL_TARGETS:
        var, lev = parse_target(spec)
        if var not in nodes:
            continue
        rec: dict = {}
        for L in lags:
            m = models[L]
            # y is the actual value L windows later, so the row budget shrinks by L
            def ytrue(d: pd.DataFrame) -> np.ndarray:
                return (d[var].astype(str).to_numpy()[L:] == lev)

            p_ca = predict_target(m, ca.iloc[:len(ca) - L], var, lev)
            p_te = predict_target(m, te.iloc[:len(te) - L], var, lev)
            y_ca, y_te = ytrue(ca), ytrue(te)

            good = ~np.isnan(p_te)
            raw = metrics(y_te[good], p_te[good])

            gc = ~np.isnan(p_ca)
            cal = None
            ties = None
            mono = None
            if gc.sum() > 50 and y_ca[gc].sum() > 5:
                f = isotonic(p_ca[gc], y_ca[gc].astype(float))
                pc = np.clip(f(p_te[good]), 0, 1)
                cal = metrics(y_te[good], pc)
                ties = tie_stats(p_te[good], pc)
                mono = is_nondecreasing(f, p_te[good])

            # baselines on the same rows
            persist = (te[var].astype(str).to_numpy()[:len(te) - L] == lev).astype(float)
            base = {
                "persistence": metrics(y_te[good], persist[good]),
                "prior": metrics(y_te[good],
                                 np.full(int(good.sum()), float(y_ca[gc].mean() if gc.any() else 0.5))),
            }
            rec[f"lag{L}"] = {"raw": raw, "calibrated": cal, "baselines": base,
                              "horizon_s": L * window_s,
                              "calibration_ties": ties,
                              "calibration_nondecreasing": mono,
                              "auc_shift_from_ties": (None if cal is None else
                                                      round(cal["auc"] - raw["auc"], 5)),
                              "ece_improved": (None if cal is None else
                                               bool(cal["ece"] <= raw["ece"])),
                              "n_unscored_rows": int((~good).sum()),
                              "beats_persistence": bool(
                                  not np.isnan(raw["auc"])
                                  and not np.isnan(base["persistence"]["auc"])
                                  and raw["auc"] > base["persistence"]["auc"])}
        out["targets"][spec] = rec
    return out


def evaluate(df: pd.DataFrame, nodes: list[str], levels: int, window_s: float,
             k: int) -> dict:
    """The single 60/15/25 split plus rolling-origin folds, aggregated.

    The headline figure is the across-fold spread, not any one fold: on this record a single
    boundary can land on a 77%-Fault stretch, and a point estimate from that is not a
    property of the model. The single split is kept as fold -1 for continuity with v4.
    """
    n = len(df)
    folds = [{"fold": -1, **{kk: v for kk, v in split_bounds(n).items()}}]
    folds += rolling_splits(n, wconfig.EVAL_FOLDS)

    per_fold = []
    for b in folds:
        try:
            per_fold.append(evaluate_one(df, nodes, levels, window_s, k, b))
        except Exception as exc:                                # noqa: BLE001
            per_fold.append({"fold": b.get("fold"), "error": f"{type(exc).__name__}: {exc}"})

    # aggregate the raw (uncalibrated) AUC/AP/lift across the rolling folds only; fold -1 is
    # a different split of the same data and would double-count
    agg: dict = {}
    roll = [f for f in per_fold if f.get("fold", -1) >= 0 and "targets" in f]
    for spec in wconfig.HORIZON_EVAL_TARGETS:
        lags = sorted({lag for f in roll for lag in f["targets"].get(spec, {})})
        for lag in lags:
            vals = {m: [f["targets"][spec][lag]["raw"][m] for f in roll
                        if spec in f["targets"] and lag in f["targets"][spec]
                        and not np.isnan(f["targets"][spec][lag]["raw"][m])]
                    for m in ("auc", "ap", "lift_top10")}
            pers = [f["targets"][spec][lag]["baselines"]["persistence"]["auc"] for f in roll
                    if spec in f["targets"] and lag in f["targets"][spec]]
            pers = [x for x in pers if not np.isnan(x)]
            if not vals["auc"]:
                continue
            agg.setdefault(spec, {})[lag] = {
                "n_folds": len(vals["auc"]),
                **{f"{m}_mean": round(float(np.mean(v)), 4) for m, v in vals.items() if v},
                **{f"{m}_min": round(float(np.min(v)), 4) for m, v in vals.items() if v},
                **{f"{m}_max": round(float(np.max(v)), 4) for m, v in vals.items() if v},
                "auc_sd": round(float(np.std(vals["auc"])), 4),
                "persistence_auc_mean": round(float(np.mean(pers)), 4) if pers else None,
                "beats_persistence_in_folds": int(sum(
                    1 for f in roll if spec in f["targets"] and lag in f["targets"][spec]
                    and f["targets"][spec][lag]["beats_persistence"])),
            }

    any_shift = [f["audit"] for f in per_fold if "audit" in f and f["audit"]["regime_shift"]]
    return {"folds": per_fold, "rolling_summary": agg,
            "n_folds_run": len(roll), "n_folds_with_regime_shift": len(any_shift),
            "single_split": next((f for f in per_fold if f.get("fold") == -1), None),
            "calibration_note": (
                "isotonic is fit on the calib window and checked on test; where "
                "ece_improved is false the calibrator did not transfer and the RAW "
                "probabilities are the ones to read")}


def run(df, nodes, levels, window_s, k, out_dir) -> dict:
    res = evaluate(df, nodes, levels, window_s, k)
    json.dump(res, open(out_dir / "evaluation.json", "w"), indent=1)
    return res
