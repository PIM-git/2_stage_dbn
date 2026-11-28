"""Stage H - how the alarms interact with each other. The headline output.

The learned graph gives directed edges but only for the alarms dense enough for PCMCI to have
power, and on a fixed grid most alarms are at their base level in almost every window. So the
interaction picture is assembled from three views that fail in different places, and the
report carries all three rather than one:

  STRUCTURAL   alarm-to-alarm edges actually wired into the model: intra (same window,
               direction fixed by the role constraints) and inter (across windows, direction
               fixed by time). Sparse on rare alarms, because that is where the CI tests are
               underpowered.

  LIFT         P(b active | a active) / P(b active), at lag 0 and at lag 1..TAU_MAX. Needs no
               CI test, so it still speaks about rare alarms, but it is a marginal association
               and will happily report a pair that a common cause explains. Reported with a
               Wilson lower bound so a lift of 9.0 on seven windows is visibly not a lift
               of 9.0 on seven hundred.

  PRECEDENCE   the asymmetry between lift(a at t -> b at t+1) and lift(b at t -> a at t+1).
               A pair that fires together tells you nothing about order; a pair where one
               direction's lagged lift clearly exceeds the other does. This is the view that
               answers "which alarm leads" without requiring the structure learner to have
               had enough data to orient the edge.

An alarm counts as ACTIVE in a window when either feature is off its base level, so a
sustained episode with no onset still counts. The lift tables are computed on that indicator.
"""
from __future__ import annotations
import json
import logging
from itertools import permutations

import numpy as np
import pandas as pd

import wconfig
from wdbn.wstructure import alarm_of

log = logging.getLogger("wdbn")


def wilson_lower(k: int, n: int, z: float = 1.96) -> float:
    """Lower end of the Wilson interval for k successes in n trials.

    Used so support is visible in the number itself: 3/3 and 300/300 both have a point
    estimate of 1.0, and the Wilson bound separates them (0.31 vs 0.99).
    """
    if n <= 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float(max(0.0, (c - r) / d))


def active_matrix(df: pd.DataFrame, alarms: list[str], levels: int) -> pd.DataFrame:
    """Boolean active-in-window per alarm: either feature off its base level."""
    base_f = (wconfig.FREQ_LABELS_2 if levels == 2 else wconfig.FREQ_LABELS_3)[0]
    base_d = (wconfig.DUR_LABELS_2 if levels == 2 else wconfig.DUR_LABELS_3)[0]
    out = {}
    for a in alarms:
        f, d = f"{a}__freq", f"{a}__dur"
        act = np.zeros(len(df), bool)
        if f in df.columns:
            act |= (df[f].astype(str) != base_f).to_numpy()
        if d in df.columns:
            act |= (df[d].astype(str) != base_d).to_numpy()
        out[a] = act
    return pd.DataFrame(out, index=df.index)


def lift_table(act: pd.DataFrame, alarms: list[str], lag: int) -> list[dict]:
    """Directed lift from a at window t to b at window t+lag (lag 0 = same window)."""
    n = len(act)
    A = act[alarms].to_numpy()
    if lag == 0:
        X = Y = A
    else:
        X, Y = A[:n - lag], A[lag:]
    m = len(X)
    base = Y.mean(0)                        # P(b active), measured on the same aligned rows
    idx = {a: i for i, a in enumerate(alarms)}

    rows = []
    for a, b in permutations(alarms, 2):
        i, j = idx[a], idx[b]
        xa = X[:, i]
        na = int(xa.sum())
        if na < wconfig.INTERACT_MIN_SUPPORT:
            continue
        k = int(Y[xa, j].sum())
        p_cond = k / na
        p_base = float(base[j])
        if p_base <= 0:
            continue
        rows.append({
            "src": a, "dst": b, "lag": lag,
            "n_src_active": na, "n_both": k,
            "p_cond": round(p_cond, 6), "p_base": round(p_base, 6),
            "lift": round(p_cond / p_base, 4),
            "lift_lo": round(wilson_lower(k, na) / p_base, 4),
            "excess": round(p_cond - p_base, 6),
        })
    rows.sort(key=lambda r: -r["lift_lo"])
    return rows


def precedence(act: pd.DataFrame, alarms: list[str], lag: int = 1,
               valid=None) -> list[dict]:
    """Which way round a lag-1 pair runs, from the two cross-lagged co-occurrence counts.

    NOT from comparing the two lifts, which was the first attempt and was wrong. Writing out
    the definition shows why:

        lift(a->b) = P(a_t, b_{t+1}) / (P(a) P(b))
        lift(b->a) = P(b_t, a_{t+1}) / (P(a) P(b))

    The DENOMINATORS ARE IDENTICAL, so all directional information sits in the two numerator
    counts and the lift ratio carries none of its own. Comparing the Wilson-BOUNDED lifts, as
    the first version did, is worse than useless: those bounds are computed at different
    sample sizes, so the comparison reports a support difference as a precedence difference.
    Measured on this data, laser_2 / code_702002 have lifts equal to four decimal places
    (15.1081 both ways, since both cross-lagged counts are 527), yet their lower bounds differ
    14.53 against 14.01 purely because n is 639 one way and 2289 the other.

    The statistic used instead. Let

        N_f = #(a active at t AND b active at t+lag)
        N_r = #(b active at t AND a active at t+lag)

    Under time-reversal symmetry these have the same expectation, so N_f ~ Binomial(N_f + N_r,
    1/2) and the question "does a lead b" becomes "is the forward share above one half". The
    share gets a Wilson interval, and a pair is only called `ordered` when that interval
    excludes 0.5 - so support enters as interval width, where it belongs, rather than as a
    fake direction.
    """
    n = len(act)
    A = act[alarms].to_numpy()
    idx = {a: i for i, a in enumerate(alarms)}
    X, Y = A[:n - lag], A[lag:]

    # `valid` marks windows the order may be read from. A lag-1 pair is counted only when
    # BOTH of its windows are valid, so excluding windows never joins two non-adjacent ones.
    if valid is None:
        pair_ok = np.ones(n - lag, dtype=bool)
    else:
        v = np.asarray(valid, dtype=bool)
        pair_ok = v[:n - lag] & v[lag:]

    seen, out = set(), []
    for a, b in permutations(alarms, 2):
        key = tuple(sorted((a, b)))
        if key in seen:
            continue
        seen.add(key)
        i, j = idx[a], idx[b]
        n_f = int((X[:, i] & Y[:, j] & pair_ok).sum())
        n_r = int((X[:, j] & Y[:, i] & pair_ok).sum())
        tot = n_f + n_r
        if tot < wconfig.INTERACT_MIN_SUPPORT:
            continue
        share = n_f / tot
        lo = wilson_lower(n_f, tot)
        hi = 1.0 - wilson_lower(tot - n_f, tot)      # upper end, by symmetry of the interval
        ordered = lo > 0.5 or hi < 0.5
        # name the larger count as the leader; when that is b, the reported interval has to be
        # the one for B'S share, which is the reflection of a's interval, not a's interval
        if share >= 0.5:
            lead, follow, s_lead, ci = a, b, share, (lo, hi)
        else:
            lead, follow, s_lead, ci = b, a, 1 - share, (1 - hi, 1 - lo)
        out.append({
            "leads": lead, "follows": follow, "lag": lag,
            "n_forward": n_f if lead == a else n_r,
            "n_reverse": n_r if lead == a else n_f,
            "n_total": tot,
            "forward_share": round(s_lead, 4),
            "share_ci": [round(ci[0], 4), round(ci[1], 4)],
            "count_ratio": round((max(n_f, n_r) + 1e-9) / (min(n_f, n_r) + 1e-9), 3),
            "verdict": "ordered" if ordered else "simultaneous",
        })
    out.sort(key=lambda r: (-(r["verdict"] == "ordered"), -r["forward_share"]))
    return out


def structural_pairs(intra: dict, inter: dict) -> dict:
    """Alarm-to-alarm edges that are actually in the model."""
    intra_e = [{"src": u, "dst": v, "slice": "same"}
               for u, v in (tuple(e) for e in intra["edges"])
               if alarm_of(u) and alarm_of(v) and alarm_of(u) != alarm_of(v)]
    inter_e = [{"src": e["src"], "dst": e["dst"], "lag": e["lag"],
                "lag_s": e.get("lag_s"), "val": e["val"]}
               for e in inter["edges"]
               if alarm_of(e["src"]) and alarm_of(e["dst"])
               and alarm_of(e["src"]) != alarm_of(e["dst"])]
    inter_e.sort(key=lambda r: -abs(r["val"]))

    pair_count: dict[tuple, int] = {}
    for e in intra_e:
        k = tuple(sorted((alarm_of(e["src"]), alarm_of(e["dst"]))))
        pair_count[k] = pair_count.get(k, 0) + 1
    for e in inter_e:
        k = tuple(sorted((alarm_of(e["src"]), alarm_of(e["dst"]))))
        pair_count[k] = pair_count.get(k, 0) + 1

    return {"intra_edges": intra_e, "inter_edges": inter_e,
            "n_intra": len(intra_e), "n_inter": len(inter_e),
            "n_distinct_alarm_pairs": len(pair_count),
            "busiest_pairs": sorted(({"pair": list(k), "n_feature_edges": v}
                                     for k, v in pair_count.items()),
                                    key=lambda r: -r["n_feature_edges"])[:15]}


def run(df: pd.DataFrame, alarms: list[str], levels: int, intra: dict, inter: dict,
        out_dir) -> dict:
    act = active_matrix(df, alarms, levels)
    lags = [0] + list(range(1, wconfig.TAU_MAX + 1))
    lifts = {str(L): lift_table(act, alarms, L) for L in lags}

    excl = list(wconfig.PRECEDENCE_EXCLUDE_STATES)
    valid = None
    if excl and "state" in df.columns:
        valid = ~df["state"].isin(excl).to_numpy()
        log.info("   precedence reads the order from %d of %d windows (excluding %s)",
                 int(valid.sum()), len(valid), ", ".join(excl))
    prec = precedence(act, alarms, lag=1, valid=valid)
    struct = structural_pairs(intra, inter)

    payload = {
        "alarms": alarms,
        "activity": {a: {"n_active": int(act[a].sum()),
                         "frac_active": round(float(act[a].mean()), 6)} for a in alarms},
        "min_support": wconfig.INTERACT_MIN_SUPPORT,
        "precedence_excluded_states": excl,
        "precedence_windows_used": int(valid.sum()) if valid is not None else len(act),
        "structural": struct,
        "lift": {k: v[:wconfig.INTERACT_TOP_N] for k, v in lifts.items()},
        "precedence": prec[:wconfig.INTERACT_TOP_N],
        "n_ordered_pairs": sum(1 for p in prec if p["verdict"] == "ordered"),
    }
    json.dump(payload, open(out_dir / "interaction.json", "w"), indent=1)
    pd.DataFrame(lifts["0"]).to_csv(out_dir / "lift_lag0.csv", index=False)
    pd.DataFrame(lifts["1"]).to_csv(out_dir / "lift_lag1.csv", index=False)
    pd.DataFrame(prec).to_csv(out_dir / "precedence.csv", index=False)
    return payload
