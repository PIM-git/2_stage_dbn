"""Stage 12 - held-out temporal evaluation.

Every check up to Stage 10 is internal consistency: the structure is self-consistent, the
CPTs are filled, causes precede effects. None of it says whether the model PREDICTS anything.
This stage answers that with a number.

Protocol, and the leakage traps it avoids:

  * The split is CHRONOLOGICAL, never random. Adjacent slices are strongly autocorrelated,
    so a shuffled split lets the model see the answer either side of each test point and
    would report a flattering, meaningless score.
  * Variable selection is re-run on the TRAIN WINDOW ONLY. The criteria use mutual
    information and precision/recall against Fault and scrap, so selecting on the full month
    would leak the test targets into the choice of variables - the subtlest trap here.
  * Structure (intra + inter) and CPTs are also learned on train only.
  * The only thing shared across the split is each variable's STATE ALPHABET (which values
    exist), never any distribution over it. Without that, a test value the train window never
    saw cannot be used as evidence at all.

Baselines, because an AUC means nothing on its own:
  base_rate    predict the train frequency for every slice (AUC 0.5 by construction)
  persistence  predict the target's own value in the previous slice. On autocorrelated
               machine data this is the baseline that actually has to be beaten.
  marginal     the model's own prior, with no evidence
"""
from __future__ import annotations
import json, pickle, time
from contextlib import contextmanager

import numpy as np, pandas as pd
from dbn.pgmpy_compat import DiscreteBayesianNetwork, fit_cpds

import config
from dbn import intra as intra_stage, inter as inter_stage, slices as slice_stage, variables as var_stage
from dbn.assemble import _collapse_inter
from dbn.common import node_list, ns, log
from dbn.infer import DBNQuery, T0, T1


# ------------------------------------------------------------------ split
def _tcol(k: str) -> str:
    return {"alarms": "start", "states": "state_t"}.get(k, "t")


def split_tables(tables: dict, fracs: list[float]):
    """Chronological split of the raw tables at the given cumulative fractions of the span.
    fracs=[0.6, 0.75] gives three windows: train / calibration / test."""
    al = tables["alarms"]
    lo, hi = al["start"].min(), al["end"].max()
    cuts = [lo + (hi - lo) * f for f in fracs]
    edges = [lo] + cuts + [hi]
    parts = []
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        p = {}
        for k, df in tables.items():
            c = _tcol(k)
            if c not in df.columns:
                p[k] = df
                continue
            m = (df[c] > a) if i else (df[c] >= a)
            p[k] = df[m & (df[c] <= b)].copy()
        parts.append(p)
    return parts, cuts


# ------------------------------------------------------------------ fit
def _state_domain(*frames) -> dict:
    """Union of observed values per column across the given frames - the alphabet only."""
    dom = {}
    for df in frames:
        for c in df.columns:
            if df[c].dtype.kind in "biufc" and c not in ("dt_s",):
                vals = {str(v) for v in pd.unique(df[c])}
            elif c in ("t", "dt_s"):
                continue
            else:
                vals = {str(v) for v in pd.unique(df[c])}
            dom.setdefault(c, set()).update(vals)
    return {k: sorted(v) for k, v in dom.items()}


@contextmanager
def _scratch_outdir():
    """Stages 3-7 write their artefacts to config.OUT_DIR. This stage re-runs them on the
    train window, so without redirecting them it overwrites the real varset.json and slice
    table with train-only versions - which it did, leaving the tagged run internally
    inconsistent. Point them at a scratch directory instead."""
    real = config.OUT_DIR
    scratch = real / "_eval_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    config.OUT_DIR = scratch
    try:
        yield scratch
    finally:
        config.OUT_DIR = real


def fit_on_train(train_tables, other_tables: list):
    """Run Stages 3-7 on the train window only.
    Returns (DBNQuery, var_set, train_slices, [slices for each of other_tables], inter)."""
    with _scratch_outdir():
        vs = var_stage.run(train_tables)                  # selection on train only
        tr = slice_stage.run(train_tables, vs)[config.CYCLE_S]
        others = [slice_stage.run(t, vs)[config.CYCLE_S] for t in other_tables]
    nodes = node_list(vs, tr)

    e_intra = [tuple(x) for x in intra_stage.learn(tr, nodes)]
    e_inter = inter_stage.learn(tr, nodes)
    cross = _collapse_inter(e_inter)

    edges = []
    for u, v in e_intra:
        edges += [(f"{u}{T0}", f"{v}{T0}"), (f"{u}{T1}", f"{v}{T1}")]
    for u, v in cross:
        edges.append((f"{u}{T0}", f"{v}{T1}"))

    model = DiscreteBayesianNetwork()
    model.add_nodes_from([f"{n}{T0}" for n in nodes] + [f"{n}{T1}" for n in nodes])
    model.add_edges_from(edges)

    # state alphabet shared across the split (values only, no distribution)
    dom = _state_domain(tr[nodes].astype(str), *[o[nodes].astype(str) for o in others])
    state_names = {}
    for n in nodes:
        for suf in (T0, T1):
            state_names[f"{n}{suf}"] = dom.get(n, sorted(tr[n].astype(str).unique()))

    d = tr[nodes].astype(str).reset_index(drop=True)
    pair = pd.concat([d.iloc[:-1].add_suffix(T0).reset_index(drop=True),
                      d.iloc[1:].add_suffix(T1).reset_index(drop=True)], axis=1)
    model.add_cpds(*fit_cpds(model, pair, state_names=state_names,
                             equivalent_sample_size=5))
    if not model.check_model():
        raise RuntimeError("train-fitted model failed check_model()")
    return DBNQuery(model, nodes), vs, tr, others, e_inter


# ------------------------------------------------------------------ scoring
def _pairs(df, nodes):
    d = df[nodes].astype(str).reset_index(drop=True)
    return pd.concat([d.iloc[:-1].add_suffix(T0).reset_index(drop=True),
                      d.iloc[1:].add_suffix(T1).reset_index(drop=True)], axis=1)


def score_target(q: DBNQuery, pair: pd.DataFrame, target: str, state: str, nodes) -> dict:
    """Predict P(target = state | all @t0 evidence) for every test slice pair.

    Identical evidence vectors are cached: most slices are all-zero, so this turns tens of
    thousands of exact inferences into a few hundred.
    """
    ev_cols = [f"{n}{T0}" for n in nodes if f"{n}{T0}" in q.nodes and f"{n}{T0}" != target]
    y = (pair[target].astype(str) == state).astype(int).to_numpy()
    cache, p = {}, np.empty(len(pair))
    t0 = time.time()
    for i, row in enumerate(pair[ev_cols].itertuples(index=False, name=None)):
        if row not in cache:
            cache[row] = q.predict(target, dict(zip(ev_cols, map(str, row))), state)
        p[i] = cache[row]
    return {"y": y, "p": p, "n": len(y), "n_distinct_evidence": len(cache),
            "seconds": round(time.time() - t0, 1)}


def _auc(y, p) -> float:
    """ROC AUC via rank statistic (no sklearn dependency on ties handling surprises)."""
    y = np.asarray(y); p = np.asarray(p, float)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(p).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _ap(y, p) -> float:
    """Average precision (area under precision-recall)."""
    y = np.asarray(y); p = np.asarray(p, float)
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-p); ys = y[o]
    tp = np.cumsum(ys); k = np.arange(1, len(ys) + 1)
    prec, rec = tp / k, tp / y.sum()
    return float(np.sum(np.diff(np.concatenate([[0], rec])) * prec))


def _calibration(y, p, bins=5) -> list:
    y = np.asarray(y); p = np.asarray(p, float)
    qs = np.quantile(p, np.linspace(0, 1, bins + 1))
    qs = np.unique(qs)
    out = []
    for i in range(len(qs) - 1):
        m = (p >= qs[i]) & (p <= qs[i + 1] if i == len(qs) - 2 else p < qs[i + 1])
        if m.sum() == 0:
            continue
        out.append({"bin": f"{qs[i]:.4f}-{qs[i+1]:.4f}", "n": int(m.sum()),
                    "mean_predicted": round(float(p[m].mean()), 4),
                    "observed_rate": round(float(y[m].mean()), 4)})
    return out


def _lift_at(y, p, frac=0.10) -> float:
    y = np.asarray(y); p = np.asarray(p, float)
    if y.sum() == 0:
        return float("nan")
    k = max(1, int(len(p) * frac))
    top = np.argsort(-p)[:k]
    return round(float(y[top].mean() / y.mean()), 3)


def fit_calibrator(y_cal, p_cal):
    """Isotonic regression mapping raw model probability -> observed frequency, fit on the
    calibration window only. Monotone, so it cannot change AUC or lift; it corrects the
    magnitudes. Falls back to the identity if the window has no positives to learn from."""
    y_cal = np.asarray(y_cal); p_cal = np.asarray(p_cal, float)
    if y_cal.sum() == 0 or len(np.unique(p_cal)) < 3:
        log.info("     (calibration window has too little signal; leaving probabilities raw)")
        return lambda p: np.asarray(p, float)
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p_cal, y_cal)
    return lambda p: np.clip(iso.predict(np.asarray(p, float)), 0.0, 1.0)


def metrics(y, p, label: str) -> dict:
    y = np.asarray(y); p = np.asarray(p, float)
    return {"model": label, "n": int(len(y)), "positives": int(y.sum()),
            "base_rate": round(float(y.mean()), 5),
            "roc_auc": round(_auc(y, p), 4), "pr_auc": round(_ap(y, p), 4),
            "brier": round(float(np.mean((p - y) ** 2)), 5),
            "lift_at_10pct": _lift_at(y, p)}


# ------------------------------------------------------------------ stage entry
def run(tables, train_frac: float | None = None, calib_frac: float | None = None):
    tf = train_frac if train_frac is not None else config.EVAL_TRAIN_FRAC
    cf = calib_frac if calib_frac is not None else config.EVAL_CALIB_FRAC
    (tr_t, ca_t, te_t), cuts = split_tables(tables, [tf, tf + cf])
    log.info("chronological split at %s and %s", cuts[0], cuts[1])
    log.info("  alarms train %d / calib %d / test %d",
             len(tr_t["alarms"]), len(ca_t["alarms"]), len(te_t["alarms"]))

    q, vs, tr, (ca, te), e_inter = fit_on_train(tr_t, [ca_t, te_t])
    nodes = node_list(vs, tr)
    pair_tr, pair_ca, pair_te = _pairs(tr, nodes), _pairs(ca, nodes), _pairs(te, nodes)
    log.info("slices train %d / calib %d / test %d | %d variables",
             len(tr), len(ca), len(te), len(nodes))

    targets = []
    for s in config.SYMPTOMS:
        n = f"{s}{T1}"
        if n in q.nodes:
            st = config.SYMPTOM_STATE_HIGH if config.SYMPTOM_STATE_HIGH in q.states(n) else "1"
            if st in q.states(n):
                targets.append((n, st))
    n = f"state{T1}"
    if n in q.nodes and "Fault" in q.states(n):
        targets.append((n, "Fault"))

    report = {"train_frac": tf, "calib_frac": cf, "cuts": [str(c) for c in cuts],
              "n_train_slices": int(len(tr)), "n_calib_slices": int(len(ca)),
              "n_test_slices": int(len(te)),
              "variables_selected_on_train": vs["nodes"],
              "results": {}}

    for target, state in targets:
        rc = score_target(q, pair_ca, target, state, nodes)      # calibration window
        rt = score_target(q, pair_te, target, state, nodes)      # test window
        y, p = rt["y"], rt["p"]

        cal = fit_calibrator(rc["y"], rc["p"])
        p_cal = cal(p)

        base = f"{target.rsplit('@',1)[0]}{T0}"
        persist = ((pair_te[base].astype(str) == state).astype(float).to_numpy()
                   if base in pair_te.columns else np.full(len(y), np.nan))
        train_rate = float((pair_tr[target].astype(str) == state).mean())
        marginal = q.prior(target).get(state, train_rate)

        rows = [metrics(y, p, "dbn_raw"), metrics(y, p_cal, "dbn_calibrated"),
                metrics(y, np.full(len(y), train_rate), "baseline_train_base_rate"),
                metrics(y, np.full(len(y), marginal), "baseline_model_marginal")]
        if not np.isnan(persist).all():
            rows.append(metrics(y, persist, "baseline_persistence"))

        report["results"][f"{target}={state}"] = {
            "table": rows,
            "calibration_raw": _calibration(y, p),
            "calibration_after": _calibration(y, p_cal),
            "inference": {"n_queries_test": rt["n"], "n_queries_calib": rc["n"],
                          "distinct_evidence_vectors": rt["n_distinct_evidence"],
                          "seconds": rt["seconds"] + rc["seconds"]},
        }
        d, c = rows[0], rows[1]
        log.info("eval %-18s n=%d pos=%d (%.2f%%)", f"{target}={state}", d["n"],
                 d["positives"], 100 * d["base_rate"])
        log.info("     dbn raw        AUC %.3f  PR-AUC %.3f  Brier %.5f  lift@10%% %s",
                 d["roc_auc"], d["pr_auc"], d["brier"], d["lift_at_10pct"])
        log.info("     dbn calibrated AUC %.3f  PR-AUC %.3f  Brier %.5f  lift@10%% %s",
                 c["roc_auc"], c["pr_auc"], c["brier"], c["lift_at_10pct"])
        for b in rows[2:]:
            log.info("     vs %-26s AUC %.3f  PR-AUC %.3f  Brier %.5f",
                     b["model"], b["roc_auc"], b["pr_auc"], b["brier"])

    json.dump(report, open(config.OUT_DIR / "evaluation.json", "w"), indent=1)
    with open(config.OUT_DIR / "dbn_2tbn_trainonly.pkl", "wb") as fh:
        pickle.dump(q.model, fh)
    return report
