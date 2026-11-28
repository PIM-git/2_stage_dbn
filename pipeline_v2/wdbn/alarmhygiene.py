"""Alarm-log hygiene: chattering suppression and flood detection.

Two things every alarm-management standard asks for before anyone mines an alarm
log, and which the pipeline previously did not do.

CHATTERING. ISA-18.2 and EEMUA 191 call an alarm "chattering" when it repeatedly
transitions in and out within seconds. The standard remedy is an off-delay (also
called a deadband or a debounce): consecutive activations of the SAME code
separated by less than the delay are one episode, not several. This matters here
because four of the six v4 selection criteria are frequency or duration proxies,
so a chattering code is inflated on exactly the axes that decide selection. The
encoding already distinguishes a chatterer from a long episode (freq >= 2 with
small dur), but distinguishing is not suppressing: nothing ever merged them.

The filter is deliberately conservative. It merges only within one code, never
across codes, and it reports what it absorbed per code so the effect on selection
is auditable rather than silent. Merging never deletes active time: the merged
interval spans from the first start to the last end, so occupancy is preserved or
grows slightly (by the bridged gaps), and never shrinks.

FLOODS. ISA-18.2 defines an alarm flood as a period where the alarm rate exceeds
roughly 10 per 10 minutes per operator. Floods are a confounder for anything that
mines co-occurrence: during a flood every code co-occurs with every other code
because the plant is in upset, not because of any mechanism between them. The
Jaccard merge in v4 absorbs some of this bluntly. Here floods are identified
explicitly so they can be reported as a regime, and so influence can be re-scored
with them excluded to see which rankings survive.

Neither step is applied silently. Both return a report, both are switchable from
wconfig, and the manifest records which was in force.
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


def dechatter(alarms: pd.DataFrame, gap_s: float | None = None,
              min_dur_s: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Merge same-code episodes separated by less than `gap_s`.

    Returns the cleaned frame and a per-code report. `min_dur_s` additionally
    drops episodes shorter than that AFTER merging, which removes transients that
    never became a real condition; it is applied second on purpose, so a burst of
    short activations becomes one real episode rather than nothing.
    """
    gap_s = wconfig.CHATTER_GAP_S if gap_s is None else gap_s
    min_dur_s = wconfig.CHATTER_MIN_DUR_S if min_dur_s is None else min_dur_s
    if gap_s <= 0 and min_dur_s <= 0:
        return alarms.copy(), {"applied": False}

    gap_ns = int(gap_s * 1e9)
    df = alarms.sort_values(["code", "start"]).reset_index(drop=True)
    s, e = _ns(df["start"]), _ns(df["end"])
    code = df["code"].astype(str).to_numpy()

    keep_idx: list[int] = []
    new_end: list[int] = []
    absorbed: dict[str, int] = {}

    i = 0
    n = len(df)
    while i < n:
        j = i
        end = e[i]
        while j + 1 < n and code[j + 1] == code[i] and s[j + 1] - end <= gap_ns:
            j += 1
            end = max(end, e[j])
        keep_idx.append(i)
        new_end.append(end)
        if j > i:
            absorbed[code[i]] = absorbed.get(code[i], 0) + (j - i)
        i = j + 1

    out = df.iloc[keep_idx].copy().reset_index(drop=True)
    out["end"] = pd.to_datetime(np.array(new_end), utc=True).tz_convert(
        alarms["start"].dt.tz if hasattr(alarms["start"], "dt") else wconfig.TZ)
    out["dur_s"] = (_ns(out["end"]) - _ns(out["start"])) / 1e9

    n_before = len(df)
    dropped_short = 0
    if min_dur_s > 0:
        short = out["dur_s"] < min_dur_s
        dropped_short = int(short.sum())
        out = out.loc[~short].reset_index(drop=True)

    per_code = []
    raw_counts = df["code"].astype(str).value_counts()
    new_counts = out["code"].astype(str).value_counts()
    for c in raw_counts.index:
        raw, new = int(raw_counts[c]), int(new_counts.get(c, 0))
        if raw != new:
            per_code.append({"code": c, "raw_episodes": raw, "merged_episodes": new,
                             "absorbed": raw - new,
                             "chatter_ratio": round(1 - new / raw, 4)})
    per_code.sort(key=lambda r: -r["absorbed"])

    rep = {
        "applied": True, "gap_s": gap_s, "min_dur_s": min_dur_s,
        "episodes_before": n_before, "episodes_after": int(len(out)),
        "absorbed_by_merge": int(n_before - len(df.iloc[keep_idx])),
        "dropped_short": dropped_short,
        "codes_affected": len(per_code),
        "worst": per_code[:15],
        # active seconds must not fall: merging bridges gaps, it never deletes time
        "active_s_before": float(df["dur_s"].sum()),
        "active_s_after": float(out["dur_s"].sum()),
    }
    return out.sort_values("start").reset_index(drop=True), rep


def flood_periods(alarms: pd.DataFrame, window_s: float | None = None,
                  threshold: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Label flood intervals by alarm-onset rate (ISA-18.2 style).

    Counts onsets in consecutive `window_s` bins and marks a bin as flooded when
    it holds at least `threshold` onsets. Adjacent flooded bins are merged into
    one period so the report counts episodes rather than bins.
    """
    window_s = wconfig.FLOOD_WINDOW_S if window_s is None else window_s
    threshold = wconfig.FLOOD_THRESHOLD if threshold is None else threshold

    t = np.sort(_ns(alarms["start"]))
    if not len(t):
        return pd.DataFrame(columns=["start_ns", "end_ns", "n_onsets"]), {"applied": False}
    step = int(window_s * 1e9)
    t0, t1 = t[0], t[-1] + 1
    edges = np.arange(t0, t1 + step, step, dtype="int64")
    counts = np.histogram(t, bins=edges)[0]
    hot = counts >= threshold

    periods = []
    i = 0
    while i < len(hot):
        if not hot[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(hot) and hot[j + 1]:
            j += 1
        periods.append({"start_ns": int(edges[i]), "end_ns": int(edges[j + 1]),
                        "n_onsets": int(counts[i:j + 1].sum())})
        i = j + 1

    per = pd.DataFrame(periods)
    total_ns = float(t1 - t0)
    flooded_ns = float(per["end_ns"].sub(per["start_ns"]).sum()) if len(per) else 0.0
    rep = {
        "applied": True, "window_s": window_s, "threshold": threshold,
        "n_periods": int(len(per)),
        "flooded_fraction_of_record": round(flooded_ns / total_ns, 5) if total_ns else 0.0,
        "onsets_in_floods": int(per["n_onsets"].sum()) if len(per) else 0,
        "onsets_total": int(len(t)),
        "onset_share_in_floods": round(
            (per["n_onsets"].sum() / len(t)) if len(per) else 0.0, 4),
        "peak_onsets_in_one_window": int(counts.max()),
    }
    return per, rep


def flood_mask(times_ns: np.ndarray, periods: pd.DataFrame) -> np.ndarray:
    """True where a timestamp falls inside any flood period."""
    out = np.zeros(len(times_ns), dtype=bool)
    if periods is None or not len(periods):
        return out
    s = periods["start_ns"].to_numpy()
    e = periods["end_ns"].to_numpy()
    idx = np.searchsorted(s, times_ns, side="right") - 1
    ok = idx >= 0
    out[ok] = times_ns[ok] < e[idx[ok]]
    return out


def run(alarms: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Full hygiene pass: returns (clean alarms, flood periods, report)."""
    clean, chat = (dechatter(alarms) if wconfig.CHATTER_ENABLED
                   else (alarms.copy(), {"applied": False}))
    per, fl = (flood_periods(clean) if wconfig.FLOOD_ENABLED
               else (pd.DataFrame(columns=["start_ns", "end_ns", "n_onsets"]),
                     {"applied": False}))
    return clean, per, {"chatter": chat, "flood": fl}
