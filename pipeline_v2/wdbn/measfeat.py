"""Measurement and DMC channels as windowed features.

The 14,890 measurement rows were parsed by v4 stage 1 and then discarded by every
implementation since. They are the only process variables in the record: eight
dimensional deviation channels and two data-matrix read grades, one row per part
measured. An alarm is a thresholded signal that fires after a condition has already
crossed a limit, so these are the natural place to look for something that LEADS
the alarms rather than coinciding with them.

Two design choices, both deliberate.

EIGHT CHANNELS BECOME ONE NODE. The channels are deviations from nominal on the
same part, strongly correlated, and individually near zero for almost every row.
Eight nodes would be eight copies of one fact at an eighth of the support each,
which on a discrete DBN is the worst of both worlds. They reduce to the worst
absolute deviation in the window, which is the quantity a quality engineer would
actually look at.

OBSERVABILITY IS A STATE, NOT A GAP. Measurement rows are sparse relative to
windows: at 60 s only about a third of windows contain one. Encoding "no part was
measured" as 0 deviation would say the part was perfect when in fact nothing was
checked -- the same mistake the event-sliced run made with scrap, and the reason
the symptoms use a ternary none/normal/high encoding. These features copy that:
"none" means unobserved, and it keeps its own state at every FEATURE_LEVELS
setting, because collapsing it is what the length-bias defect was.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import wconfig


def _ns(x) -> np.ndarray:
    i = pd.DatetimeIndex(x)
    if i.tz is not None:
        i = i.tz_convert("UTC").tz_localize(None)
    return i.to_numpy("datetime64[ns]").astype("int64")


def _worst_per_window(bounds: np.ndarray, t: np.ndarray,
                      value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Max `value` among rows falling in each window, plus the row count."""
    idx = np.searchsorted(bounds, t, side="right") - 1
    ok = (idx >= 0) & (idx < len(bounds) - 1)
    idx, value = idx[ok], value[ok]
    n = len(bounds) - 1
    # seed with -inf, not NaN: np.maximum propagates NaN, so a NaN seed would make
    # every window NaN and silently turn the whole feature into "unobserved"
    worst = np.full(n, -np.inf)
    count = np.zeros(n, dtype="int32")
    if len(idx):
        np.maximum.at(worst, idx, value)
        np.add.at(count, idx, 1)
    worst[count == 0] = np.nan
    return worst, count


def build(bounds: np.ndarray, meas: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """meas_dev and dmc per window, already discretised, plus a report."""
    n = len(bounds) - 1
    chans = [c for c in wconfig.MEAS_CHANNELS if c in meas.columns]
    if not len(meas) or not chans:
        empty = pd.DataFrame({
            "meas_dev": np.full(n, wconfig.MEAS_STATE_NONE),
            "dmc": np.full(n, wconfig.MEAS_STATE_NONE)})
        return empty, {"applied": False, "reason": "no measurement rows"}

    t = _ns(meas["created_at"])
    dev = np.nanmax(np.abs(meas[chans].to_numpy(dtype="float64")), axis=1)

    # DMC: 0 = every read good, 1 = any read degraded or missing
    grades = []
    for col in ("dmc_left_q", "dmc_right_q"):
        if col in meas.columns:
            grades.append(~meas[col].astype(str).isin(wconfig.DMC_GOOD))
    bad = (np.logical_or.reduce([g.to_numpy() for g in grades])
           if grades else np.zeros(len(meas), bool))

    worst_dev, n_rows = _worst_per_window(bounds, t, dev)
    worst_bad, _ = _worst_per_window(bounds, t, bad.astype("float64"))

    observed = n_rows > 0
    cover = float(observed.mean())

    # A node that is "unobserved" in almost every window is not a leading indicator,
    # it is a constant with a rare exception, and its CPT would be the prior wearing a
    # variable's name. Measured on this export the measurement log covers 19-22 July
    # while the alarm log ends 21 July, so the two barely overlap. Rather than add a
    # degenerate node, refuse and say why -- the fix is a re-export, not a model change.
    if cover < wconfig.MEAS_MIN_COVERAGE:
        empty = pd.DataFrame({
            "meas_dev": np.full(n, wconfig.MEAS_STATE_NONE),
            "dmc": np.full(n, wconfig.MEAS_STATE_NONE)})
        return empty, {
            "applied": False,
            "reason": "measurement log overlaps too little of the window span",
            "observed_fraction": round(cover, 5),
            "min_coverage": wconfig.MEAS_MIN_COVERAGE,
            "windows_observed": int(observed.sum()), "windows_total": n,
            "meas_span": [str(meas["created_at"].min()), str(meas["created_at"].max())],
        }

    seen = worst_dev[observed]
    thr = float(np.quantile(seen, wconfig.MEAS_DEV_QUANTILE)) if seen.size else np.inf

    L = wconfig.MEAS_DEV_LABELS
    meas_dev = np.where(~observed, L[0], np.where(worst_dev > thr, L[2], L[1]))
    D = wconfig.DMC_LABELS
    dmc = np.where(~observed, D[0], np.where(worst_bad > 0, D[2], D[1]))

    out = pd.DataFrame({"meas_dev": meas_dev, "dmc": dmc})
    rep = {
        "applied": True,
        "rows_used": int(observed.sum() and n_rows.sum()),
        "windows_observed": int(observed.sum()),
        "windows_total": n,
        "observed_fraction": round(float(observed.mean()), 4),
        "dev_split": round(thr, 6),
        "dev_quantile": wconfig.MEAS_DEV_QUANTILE,
        "channels": chans,
        "marginals": {
            "meas_dev": {str(k): int(v) for k, v in pd.Series(meas_dev).value_counts().items()},
            "dmc": {str(k): int(v) for k, v in pd.Series(dmc).value_counts().items()},
        },
    }
    return out, rep


def raw_age(bounds: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Seconds since the current episode began, at each window END; 0 if not running.

    `starts`/`ends` are the MERGED intervals for one alarm family, so "the current
    episode" means the family is continuously raised. Age is read at the window end
    rather than the start, so a window that opens mid-episode reports the age the
    episode has reached by the time that window closes.
    """
    w_end = bounds[1:]
    age_s = np.zeros(len(w_end), dtype="float64")
    if not len(starts):
        return age_s
    j = np.searchsorted(starts, w_end, side="right") - 1
    ok = j >= 0
    inside = np.zeros(len(w_end), dtype=bool)
    inside[ok] = w_end[ok] < ends[j[ok]]
    age_s[inside] = (w_end[inside] - starts[j[inside]]) / 1e9
    return age_s


def bin_age(age_s: np.ndarray, levels: int) -> tuple[np.ndarray, dict]:
    """Discretise episode age. The split is the median age among running windows."""
    labs = wconfig.AGE_LABELS_2 if levels == 2 else wconfig.AGE_LABELS_3
    running = age_s > 0
    nz = age_s[running]
    thr = float(np.quantile(nz, wconfig.AGE_SPLIT_QUANTILE)) if nz.size else 0.0

    if levels == 2:
        # persistence, not presence: a short episode is not "sustained", because
        # presence is already what dur reports
        out = np.where(running & (age_s > thr), labs[1], labs[0])
    else:
        out = np.where(~running, labs[0], np.where(age_s > thr, labs[2], labs[1]))

    diag = {
        "windows_running": int(running.sum()),
        "age_split_s": round(thr, 3),
        "max_age_s": round(float(age_s.max()), 1) if len(age_s) else 0.0,
        "balance": {str(k): int(v) for k, v in pd.Series(out).value_counts().items()},
    }
    return out, diag
