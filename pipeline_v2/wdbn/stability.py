"""Is the alarm ranking a measurement or an assertion?

The deliverable of this project is a list of the most influential alarms. Every
number supporting that list was validated hard -- chronological splits, per-fold
structure and CPTs, 300-odd invariant checks -- and the list itself never was. It
is a point estimate from one fit on one month, reported without an interval, and
the sweep quietly argues against it: K=5 and K=15 predict identically, so whatever
separates rank 5 from rank 15 is not predictive information.

This module supplies the three things that were missing.

BLOCK BOOTSTRAP. Resample the event-slice record in contiguous blocks, refit, and
re-rank. Blocks rather than independent draws because the series is autocorrelated;
an iid bootstrap would break the dependence it is supposed to preserve and return
intervals that are far too narrow. Pairs are formed WITHIN blocks only, so a
spliced join never becomes a fake transition. The output is per-alarm selection
frequency: "clamp is in the top 5 in 97% of resamples" is a claim that survives
contact with a project lead; a bare ordering is not.

PERMUTATION FLOOR. Circularly shift each alarm's own series against the outcomes.
That destroys the alarm-outcome relationship while preserving the alarm's marginal
rate AND its autocorrelation, which an iid shuffle would not. Rescoring on shifted
data gives the influence score a random alarm earns on this record, so the ranking
finally has a null to be compared against. Without it there is no way to say that
rank 9 differs from noise.

FOLD-WISE SELECTION. The known leakage: the top-K comes from a model fitted on the
whole record, while everything downstream is re-derived per fold. Re-running the
selection inside each training fold measures how much that costs. If the top-5 is
identical in every fold, the leakage is harmless and can be stated as such. If it
churns, the churn is the finding and the headline list needs the caveat.

All three bootstrap and permute the PRIMARY metric only. `composite` and
`structural` are left as point estimates on purpose: composite is computed per raw
code upstream of the slice table, and structural needs the structure re-learned per
replicate rather than just the CPTs refitted. Resampling those honestly is a larger
job than resampling this one, and claiming an interval for them from this machinery
would be worse than admitting they do not have one.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
from wdbn.pgmpy_compat import DiscreteBayesianNetwork, fit_cpds

import wconfig
from wdbn import influence


# ----------------------------------------------------------------------------------
# refitting
# ----------------------------------------------------------------------------------
def _pairs_within_blocks(df: pd.DataFrame, nodes: list[str],
                         block_bounds: list[tuple[int, int]]) -> pd.DataFrame:
    """(t0, t1) pairs built inside each block, never across a splice."""
    t0s, t1s = [], []
    d = df[nodes].astype(str).reset_index(drop=True)
    for a, b in block_bounds:
        if b - a < 2:
            continue
        blk = d.iloc[a:b]
        t0s.append(blk.iloc[:-1].reset_index(drop=True))
        t1s.append(blk.iloc[1:].reset_index(drop=True))
    if not t0s:
        return pd.DataFrame()
    t0 = pd.concat(t0s, ignore_index=True).add_suffix("@t0")
    t1 = pd.concat(t1s, ignore_index=True).add_suffix("@t1")
    return pd.concat([t0, t1], axis=1)


def _state_names(model) -> dict:
    return {n: [str(s) for s in model.get_cpds(n).state_names[n]] for n in model.nodes()}


def refit(template, data: pd.DataFrame, state_names: dict):
    """Refit CPTs on `data`, holding the template's structure fixed.

    Structure is held because re-learning it per replicate would mix two sources of
    variability that need separating, and because the question here is whether the
    RANKING is stable, which is read off the CPTs.
    """
    m = DiscreteBayesianNetwork()
    m.add_nodes_from(list(template.nodes()))
    m.add_edges_from(list(template.edges()))
    m.add_cpds(*fit_cpds(m, data, state_names=state_names,
                         equivalent_sample_size=wconfig.BDEU_ESS))
    return m


def _score(model, alarm_nodes: list[str]) -> pd.Series:
    ps = influence.posterior_shift(model, alarm_nodes, wconfig.INFLUENCE_TARGETS)
    return ps.set_index("alarm")["posterior_shift"]


# ----------------------------------------------------------------------------------
# block bootstrap
# ----------------------------------------------------------------------------------
def block_bootstrap(src_dir, B: int | None = None, block: int | None = None,
                    seed: int = 0, ks: list[int] | None = None,
                    progress=None) -> dict:
    B = wconfig.BOOT_REPLICATES if B is None else B
    block = wconfig.BOOT_BLOCK if block is None else block
    ks = wconfig.TOP_K_GRID if ks is None else ks

    sl = pd.read_parquet(src_dir / "slices_event.parquet")
    with open(src_dir / "dbn_2tbn.pkl", "rb") as fh:
        template = pickle.load(fh)
    varset = json.load(open(src_dir / "varset.json"))
    alarm_nodes = [n["name"] for n in varset["alarm_nodes"]]
    nodes = [n.rsplit("@", 1)[0] for n in template.nodes() if n.endswith("@t0")]
    nodes = [n for n in nodes if n in sl.columns]
    sn = _state_names(template)

    n = len(sl)
    nblk = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)

    rows, failed = [], 0
    for b in range(B):
        starts = rng.integers(0, max(1, n - block), size=nblk)
        pieces, bounds, cur = [], [], 0
        for s in starts:
            piece = sl.iloc[s:s + block]
            pieces.append(piece)
            bounds.append((cur, cur + len(piece)))
            cur += len(piece)
        rs = pd.concat(pieces, ignore_index=True)
        data = _pairs_within_blocks(rs, nodes, bounds)
        try:
            m = refit(template, data, sn)
            rows.append(_score(m, alarm_nodes))
        except Exception:                                        # noqa: BLE001
            failed += 1
        if progress:
            progress(b + 1, B)

    if not rows:
        return {"applied": False, "reason": "every replicate failed"}

    S = pd.DataFrame(rows)                   # replicates x alarms
    point = influence.build(src_dir)["table"].set_index("alarm")["posterior_shift"]

    out = {}
    for k in ks:
        sel = S.rank(axis=1, ascending=False, method="min") <= k
        out[str(k)] = sel.mean(0).sort_values(ascending=False).round(4).to_dict()

    summary = []
    for a in S.columns:
        v = S[a].dropna()
        summary.append({
            "alarm": a,
            "point": round(float(point.get(a, np.nan)), 6),
            "boot_median": round(float(v.median()), 6),
            "ci_lo": round(float(v.quantile(0.025)), 6),
            "ci_hi": round(float(v.quantile(0.975)), 6),
            "rank_median": float(S.rank(axis=1, ascending=False,
                                        method="min")[a].median()),
            **{f"freq_top{k}": out[str(k)].get(a, 0.0) for k in ks},
        })
    summary.sort(key=lambda r: -r["freq_top5"] if "freq_top5" in r else 0)

    return {"applied": True, "replicates": int(len(S)), "failed": failed,
            "block_slices": block, "metric": wconfig.INFLUENCE_PRIMARY,
            "selection_frequency": out, "per_alarm": summary}


# ----------------------------------------------------------------------------------
# permutation floor
# ----------------------------------------------------------------------------------
def permutation_floor(src_dir, B: int | None = None, seed: int = 0,
                      progress=None) -> dict:
    """Null influence scores from circularly shifted alarm series.

    A circular shift keeps each alarm's rate and autocorrelation intact and destroys
    only its alignment with the outcomes, which is exactly the null wanted here. An
    iid shuffle would also destroy the autocorrelation and so would understate the
    score a persistent-but-irrelevant alarm can reach by chance.
    """
    B = wconfig.PERM_REPLICATES if B is None else B
    sl = pd.read_parquet(src_dir / "slices_event.parquet")
    with open(src_dir / "dbn_2tbn.pkl", "rb") as fh:
        template = pickle.load(fh)
    varset = json.load(open(src_dir / "varset.json"))
    alarm_nodes = [n["name"] for n in varset["alarm_nodes"]]
    nodes = [n.rsplit("@", 1)[0] for n in template.nodes() if n.endswith("@t0")]
    nodes = [n for n in nodes if n in sl.columns]
    sn = _state_names(template)
    shiftable = [a for a in alarm_nodes if a in sl.columns]

    n = len(sl)
    rng = np.random.default_rng(seed)
    null = []
    for b in range(B):
        d = sl.copy()
        for a in shiftable:
            d[a] = np.roll(sl[a].to_numpy(), int(rng.integers(1, n)))
        data = _pairs_within_blocks(d, nodes, [(0, n)])
        try:
            m = refit(template, data, sn)
            null.append(_score(m, alarm_nodes))
        except Exception:                                        # noqa: BLE001
            pass
        if progress:
            progress(b + 1, B)

    if not null:
        return {"applied": False, "reason": "every permutation failed"}

    vals = pd.DataFrame(null)[shiftable].to_numpy().ravel()
    vals = vals[np.isfinite(vals)]
    floor95 = float(np.quantile(vals, 0.95))
    floor99 = float(np.quantile(vals, 0.99))

    tbl = influence.build(src_dir)["table"].set_index("alarm")["posterior_shift"]
    above = {a: bool(v > floor95) for a, v in tbl.items() if np.isfinite(v)}
    return {
        "applied": True, "replicates": int(len(null)),
        "null_samples": int(vals.size),
        "null_median": round(float(np.median(vals)), 6),
        "floor_p95": round(floor95, 6), "floor_p99": round(floor99, 6),
        "n_above_p95": int(sum(above.values())),
        "n_alarms": int(len(above)),
        "above_floor": above,
    }


# ----------------------------------------------------------------------------------
# fold-wise selection
# ----------------------------------------------------------------------------------
def foldwise_selection(src_dir, folds: int | None = None,
                       ks: list[int] | None = None) -> dict:
    """Re-select inside each training fold and measure the churn vs the whole record."""
    folds = wconfig.EVAL_FOLDS if folds is None else folds
    ks = wconfig.TOP_K_GRID if ks is None else ks
    from wdbn.wevaluate import rolling_splits

    sl = pd.read_parquet(src_dir / "slices_event.parquet")
    with open(src_dir / "dbn_2tbn.pkl", "rb") as fh:
        template = pickle.load(fh)
    varset = json.load(open(src_dir / "varset.json"))
    alarm_nodes = [n["name"] for n in varset["alarm_nodes"]]
    nodes = [n.rsplit("@", 1)[0] for n in template.nodes() if n.endswith("@t0")]
    nodes = [n for n in nodes if n in sl.columns]
    sn = _state_names(template)

    whole = influence.build(src_dir)["table"]
    whole_top = {str(k): influence.top_k(whole, k, wconfig.INFLUENCE_PRIMARY) for k in ks}

    per_fold, scores = [], {}
    for f in rolling_splits(len(sl), folds):
        a, b = f["train"]
        data = _pairs_within_blocks(sl.iloc[a:b], nodes, [(0, b - a)])
        try:
            m = refit(template, data, sn)
            s = _score(m, alarm_nodes)
        except Exception as exc:                                 # noqa: BLE001
            per_fold.append({"fold": f["fold"], "error": str(exc)})
            continue
        scores[f["fold"]] = s
        rank = s.rank(ascending=False, method="min")
        entry = {"fold": f["fold"], "train_slices": int(b - a)}
        for k in ks:
            top = list(rank[rank <= k].sort_values().index)
            w = set(whole_top[str(k)])
            entry[f"top{k}"] = top
            entry[f"jaccard_vs_whole_top{k}"] = round(
                len(w & set(top)) / max(1, len(w | set(top))), 4)
        per_fold.append(entry)

    freq = {}
    for k in ks:
        cnt: dict[str, int] = {}
        nf = 0
        for e in per_fold:
            if f"top{k}" not in e:
                continue
            nf += 1
            for a in e[f"top{k}"]:
                cnt[a] = cnt.get(a, 0) + 1
        freq[str(k)] = {a: round(c / max(1, nf), 4)
                        for a, c in sorted(cnt.items(), key=lambda x: -x[1])}

    jac = [e[f"jaccard_vs_whole_top5"] for e in per_fold if "jaccard_vs_whole_top5" in e]
    return {
        "applied": True, "folds": len(per_fold),
        "metric": wconfig.INFLUENCE_PRIMARY,
        "whole_record_top": whole_top,
        "per_fold": per_fold,
        "fold_selection_frequency": freq,
        "mean_jaccard_top5_vs_whole": round(float(np.mean(jac)), 4) if jac else None,
        "min_jaccard_top5_vs_whole": round(float(np.min(jac)), 4) if jac else None,
    }


def run(out_dir, src_dir=None, log=None) -> dict:
    src = wconfig.SRC_DIR if src_dir is None else src_dir
    say = log or (lambda *_a, **_k: None)

    say("   bootstrap: %d replicates", wconfig.BOOT_REPLICATES)
    boot = block_bootstrap(src)
    say("   permutation: %d replicates", wconfig.PERM_REPLICATES)
    perm = permutation_floor(src)
    say("   fold-wise selection")
    fold = foldwise_selection(src)

    payload = {"bootstrap": boot, "permutation": perm, "foldwise": fold}
    json.dump(payload, open(out_dir / "stability.json", "w"), indent=1)
    if boot.get("applied"):
        pd.DataFrame(boot["per_alarm"]).to_csv(out_dir / "stability_alarms.csv", index=False)
    return payload
