"""Stage 4 - time-slice construction, in two modes.

FIXED  (original)  a regular grid of CYCLE_S seconds. An alarm is active in a slice if its
                   [start,end] interval overlaps the slice. A 2-day alarm therefore occupies
                   ~5 700 consecutive identical rows, which is what inflates co-occurrence
                   counts and autocorrelation.

EVENT  (new)       slice boundaries are the alarm start/end instants and the state-change
                   instants. Inside a slice the alarm configuration is constant by
                   construction, and the slice WIDTH IS THAT CONFIGURATION'S DURATION.
                   One alarm episode = one row, whatever its length. Slice duration becomes
                   an observable variable ("dwell").

Boundaries closer together than MIN_SLICE_S are coalesced rather than dropped, so the slice
sequence stays contiguous - "lag 1" must mean "the next slice", with no holes.
"""
from __future__ import annotations
import numpy as np, pandas as pd

import config
from dbn.common import build_grid, alarm_matrix, state_on_grid, cycle_features_on_grid, span, ns, log


# ----------------------------------------------------------------------------------
# fixed grid (unchanged behaviour)
# ----------------------------------------------------------------------------------
def build_fixed(dt_s, tables, var_set) -> pd.DataFrame:
    alarms, states, qty, cyc = tables["alarms"], tables["states"], tables["qty"], tables["cycles"]
    lo, hi = span(alarms, states, qty)
    grid = build_grid(lo, hi, dt_s)
    mem = sorted({m for n in var_set["alarm_nodes"] for m in n["members"]})
    am = alarm_matrix(grid, alarms, mem, dt_s)
    cols = {n["name"]: (am[n["members"]].sum(1) > 0).astype("int8") for n in var_set["alarm_nodes"]}
    df = pd.DataFrame(cols, index=grid)
    df["state"] = state_on_grid(grid, states).fillna("Unknown").values
    f = cycle_features_on_grid(grid, cyc, qty.loc[qty["is_scrap"], "t"], dt_s)
    df["cycle_slow"] = f["cycle_slow"].values
    df["scrap"] = f["scrap"].values
    df["dt_s"] = float(dt_s)
    df.index.name = "t"
    return df.reset_index()


# ----------------------------------------------------------------------------------
# event-driven slicing
# ----------------------------------------------------------------------------------
def _coalesce(b: np.ndarray, min_gap_ns: int) -> np.ndarray:
    """Keep the first boundary, then any boundary at least min_gap_ns after the last kept one.
    Always keep the final boundary so the span is covered."""
    if len(b) < 2:
        return b
    keep = [b[0]]
    for x in b[1:-1]:
        if x - keep[-1] >= min_gap_ns:
            keep.append(x)
    if b[-1] - keep[-1] >= min_gap_ns:
        keep.append(b[-1])
    else:
        keep[-1] = b[-1]
    return np.array(keep, dtype="int64")


def event_boundaries(tables) -> np.ndarray:
    """Every instant at which the alarm configuration or the machine state can change.

    The span endpoints are included explicitly. Without them the boundary array stopped at the
    last alarm/state event, while the Qty log runs ~24 h further: 1 643 qty rows, 1 495 cycles
    and 148 scrap events fell outside the slices and were silently dropped by
    _counts_in_slices. That lost 4 % of the production record and meant the fixed-vs-event
    comparison was not comparing the same data.
    """
    alarms, states, qty = tables["alarms"], tables["states"], tables["qty"]
    lo, hi = span(alarms, states, qty)
    raw = np.unique(np.concatenate([
        ns(alarms["start"]), ns(alarms["end"]), ns(states["state_t"]),
        ns(pd.Series([lo, hi])),
    ]))
    return _coalesce(raw, int(config.MIN_SLICE_S * 1e9))


def _alarm_on_slices(bounds: np.ndarray, alarms: pd.DataFrame, codes: list[str]) -> pd.DataFrame:
    """Binary active-in-slice per code. Slice i is [bounds[i], bounds[i+1])."""
    n = len(bounds) - 1
    out = {}
    for c in codes:
        a = alarms.loc[alarms["code"] == c]
        arr = np.zeros(n, np.int8)
        s, e = ns(a["start"]), ns(a["end"])
        # slice i overlaps [s,e] iff bounds[i] < e and bounds[i+1] > s
        i0 = np.searchsorted(bounds, s, side="right") - 1          # slice containing s
        i1 = np.searchsorted(bounds, e, side="left")               # first boundary >= e
        for lo, hi in zip(i0, i1):
            lo = max(0, min(lo, n - 1))
            hi = max(lo + 1, min(hi, n))                           # instants mark >=1 slice
            arr[lo:hi] = 1
        out[c] = arr
    return pd.DataFrame(out)


def _counts_in_slices(bounds: np.ndarray, times: np.ndarray) -> np.ndarray:
    """How many of `times` fall in each slice.

    Slices are half-open [b[i], b[i+1]) so they do not double-count, but that leaves the final
    boundary belonging to no slice: an event landing exactly on it was dropped (it cost exactly
    one qty record). The last slice is therefore treated as closed on the right.
    """
    n = len(bounds) - 1
    if len(times) == 0:
        return np.zeros(n, np.int32)
    idx = np.searchsorted(bounds, np.sort(times), side="right") - 1
    idx = np.where(idx == n, n - 1, idx)        # final boundary belongs to the last slice
    idx = idx[(idx >= 0) & (idx < n)]
    return np.bincount(idx, minlength=n).astype(np.int32)


def build_event(tables, var_set) -> pd.DataFrame:
    alarms, states, qty, cyc = tables["alarms"], tables["states"], tables["qty"], tables["cycles"]
    bounds = event_boundaries(tables)
    n = len(bounds) - 1

    mem = sorted({m for nd in var_set["alarm_nodes"] for m in nd["members"]})
    am = _alarm_on_slices(bounds, alarms, mem)
    df = pd.DataFrame({nd["name"]: (am[nd["members"]].sum(1) > 0).astype("int8")
                       for nd in var_set["alarm_nodes"]})

    start = pd.to_datetime(bounds[:-1]).tz_localize("UTC").tz_convert(config.TZ)
    df.insert(0, "t", start)
    df["dt_s"] = (np.diff(bounds) / 1e9).astype(float)

    # state is constant within a slice because state changes are boundaries.
    # searchsorted on int64 ns rather than merge_asof: immune to datetime resolution mismatches.
    st = states[["state_t", "state"]].sort_values("state_t")
    st_ns, st_val = ns(st["state_t"]), st["state"].to_numpy()
    j = np.searchsorted(st_ns, bounds[:-1], side="right") - 1
    df["state"] = np.where(j >= 0, st_val[np.clip(j, 0, len(st_val) - 1)], "Unknown")

    # --- symptoms -----------------------------------------------------------------
    # counts of what happened during this configuration
    n_scrap = _counts_in_slices(bounds, ns(qty.loc[qty["is_scrap"], "t"]))
    n_parts = _counts_in_slices(bounds, ns(qty["t"]))                      # every qty event
    n_slow = _counts_in_slices(bounds, ns(cyc.loc[cyc["cycle_slow"] == 1, "t"]))
    n_cyc = _counts_in_slices(bounds, ns(cyc["t"]))                        # completed cycles
    df["n_scrap"], df["n_parts"] = n_scrap, n_parts
    df["n_slow"], df["n_cyc"] = n_slow, n_cyc

    # raw presence (comparable with fixed mode, but length-biased on unequal slices)
    df["scrap_any"] = (n_scrap > 0).astype("int8")
    df["slow_any"] = (n_slow > 0).astype("int8")

    # rate exceedance among the cycles in the slice
    base_scrap = float(qty["is_scrap"].mean())
    base_slow = float((cyc["cycle_slow"] == 1).mean())
    with np.errstate(divide="ignore", invalid="ignore"):
        r_scrap = np.where(n_parts > 0, n_scrap / np.maximum(n_parts, 1), 0.0)
        r_slow = np.where(n_cyc > 0, n_slow / np.maximum(n_cyc, 1), 0.0)
    df["scrap_hi"] = ((n_parts > 0) & (r_scrap > base_scrap)).astype("int8")
    df["slow_hi"] = ((n_cyc > 0) & (r_slow > base_slow)).astype("int8")

    # ternary: make "the symptom could not be observed here" its own state instead of
    # scoring it 0 alongside "observed and fine" (see config.EVENT_SYMPTOM_MODE)
    NONE, OK, HI = config.SYMPTOM_STATE_NONE, config.SYMPTOM_STATE_OK, config.SYMPTOM_STATE_HIGH
    df["scrap_t3"] = np.where(n_parts == 0, NONE, np.where(r_scrap > base_scrap, HI, OK))
    df["slow_t3"] = np.where(n_cyc == 0, NONE, np.where(r_slow > base_slow, HI, OK))

    mode = config.EVENT_SYMPTOM_MODE
    if mode == "ternary":
        df["scrap"], df["cycle_slow"] = df["scrap_t3"], df["slow_t3"]
    elif mode == "rate":
        df["scrap"], df["cycle_slow"] = df["scrap_hi"], df["slow_hi"]
    else:
        df["scrap"], df["cycle_slow"] = df["scrap_any"], df["slow_any"]
    df["observable"] = (n_parts > 0).astype("int8")   # diagnostics only, not a model node

    if config.EVENT_ADD_DWELL:
        df["dwell"] = pd.cut(df["dt_s"], bins=config.DWELL_BIN_EDGES,
                             labels=config.DWELL_BIN_LABELS, right=False,
                             include_lowest=True).astype(str)
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------------
def run(tables, var_set):
    out = {}
    if config.SLICING_MODE == "fixed":
        for mult in config.SLICE_MULTIPLIERS:
            d = mult * config.CYCLE_S
            df = build_fixed(d, tables, var_set)
            df.to_parquet(config.OUT_DIR / f"slices_{d:g}.parquet")
            out[d] = df
            log.info("fixed slices dt=%4.0fs  %7d rows", d, len(df))
    else:
        df = build_event(tables, var_set)
        df.to_parquet(config.OUT_DIR / "slices_event.parquet")
        out[config.CYCLE_S] = df          # keyed by CYCLE_S so downstream stages are unchanged
        w = df["dt_s"]
        log.info("event slices  %7d rows | width s: med %.1f mean %.1f p90 %.1f max %.0f",
                 len(df), w.median(), w.mean(), w.quantile(.9), w.max())
        if config.EVENT_ADD_DWELL:
            log.info("  dwell: %s", df["dwell"].value_counts().to_dict())
    return out
