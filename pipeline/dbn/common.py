"""Shared helpers: paths, timestamps, grid, and the alarm/state/cycle projections onto a grid."""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np, pandas as pd
import config

log = logging.getLogger("dbn")


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s", datefmt="%H:%M:%S")


def ensure_dirs():
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_raw(kind: str) -> Path:
    needle = config.RAW_FILES[kind].lower()
    for p in sorted(Path(config.RAW_DIR).glob("*.csv")):
        if needle in p.name.lower():
            return p
    raise FileNotFoundError(f"no raw csv matching '{needle}' in {config.RAW_DIR}")


def to_dt(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce").dt.tz_localize(config.TZ, ambiguous="NaT", nonexistent="NaT")


def ns(x) -> np.ndarray:
    """Datetime series/index -> int64 nanoseconds (UTC), pandas-3 safe."""
    i = pd.DatetimeIndex(x)
    if i.tz is not None:
        i = i.tz_convert("UTC").tz_localize(None)
    return i.to_numpy("datetime64[ns]").astype("int64")


def strongest_per_pair(inter, lag1_only=None):
    """Collapse multi-lag PCMCI results to one record per (src,dst), keeping the LARGEST |val|.

    Shared by Stage 7 (which wires the network) and Stage 10 (which reports it) so the two
    cannot disagree. They used to: Stage 10 built this with a dict comprehension over a list
    already sorted by descending |val|, which keeps the LAST = weakest entry per pair. That
    reported the wrong strength for half the pairs and the wrong sign for 30 of them.

    lag1_only: a 2-TBN pairs slice t with slice t+1 and fits CPTs on consecutive slices, so a
    lag>1 relationship wired as t0->t1 is fit at the wrong time offset. Default (from
    config.ASSEMBLE_LAG1_ONLY) keeps only lag 1 for the transition model; higher lags stay in
    inter.json and are reported as early-warning findings instead.
    """
    if lag1_only is None:
        lag1_only = config.ASSEMBLE_LAG1_ONLY
    best = {}
    for e in inter["edges"]:
        if lag1_only and e["lag"] != 1:
            continue
        k = (e["src"], e["dst"])
        if abs(e["val"]) > abs(best.get(k, {"val": 0})["val"]):
            best[k] = e
    return best


def node_list(var_set, df=None):
    """The DBN's variable list: alarm nodes + state + the two symptoms, plus `dwell` when
    event-mode slicing has produced it. Taking it from the slice table keeps Stages 5-8
    identical under both slicing modes."""
    base = [n["name"] for n in var_set["alarm_nodes"]] + ["state"] + list(config.SYMPTOMS)
    if df is not None and config.EVENT_ADD_DWELL and "dwell" in df.columns:
        base.append("dwell")
    return base


def span(alarms, states, qty):
    lo = min(alarms["start"].min(), states["state_t"].min(), qty["t"].min())
    hi = max(alarms["end"].max(), states["state_t"].max(), qty["t"].max())
    return lo, hi


def build_grid(lo, hi, dt_s):
    return pd.date_range(lo.floor("s"), hi.ceil("s"), freq=f"{dt_s}s")


def alarm_matrix(grid, alarms, codes, dt_s):
    """Binary active-in-slice per code, by interval overlap (report-by-exception)."""
    t0 = grid[0].value; step = int(dt_s * 1e9); n = len(grid); out = {}
    for c in codes:
        a = alarms[alarms["code"] == c]; arr = np.zeros(n, np.int8)
        for s, e in zip(ns(a["start"]), ns(a["end"])):
            i0 = max(0, (s - t0) // step); i1 = min(n - 1, (e - t0) // step)
            if i1 >= i0:
                arr[i0:i1 + 1] = 1
        out[c] = arr
    return pd.DataFrame(out, index=grid)


def state_on_grid(grid, states):
    iv = states[["state_t", "state"]].sort_values("state_t")
    g = pd.DataFrame({"t": grid})
    m = pd.merge_asof(g, iv.rename(columns={"state_t": "t"}), on="t", direction="backward")
    return pd.Series(m["state"].to_numpy(), index=grid)


def cycle_features_on_grid(grid, cycles, scrap_times, dt_s):
    t0 = grid[0].value; step = int(dt_s * 1e9); n = len(grid)

    def stamp(times):
        arr = np.zeros(n, np.int8); idx = (ns(times) - t0) // step
        idx = idx[(idx >= 0) & (idx < n)]; arr[idx.astype(int)] = 1; return arr

    return pd.DataFrame({"cycle_slow": stamp(cycles.loc[cycles["cycle_slow"] == 1, "t"]),
                         "scrap": stamp(scrap_times)}, index=grid)
