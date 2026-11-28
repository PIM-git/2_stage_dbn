"""Stage B/C - fixed-width windows, and two features per alarm on them.

WHY A FIXED GRID AFTER ALL. The event-sliced pipeline put the slice boundaries at the alarm
transitions, which made the slice width equal the alarm configuration's duration. That answered
"what does this alarm configuration do" but made two things impossible: an alarm is on for the
whole slice by construction, so within-slice intensity is not representable, and "lag 1" means
"one configuration change later", which is not a wall-clock quantity, so a 10-minute horizon
cannot be expressed. A fixed grid gives both back, at the price of re-introducing the length
bias the event slicing was built to remove. The bias is handled the same way as before: by
keeping "nothing was produced here" as its own symptom state rather than scoring it zero.

THE TWO FEATURES, and why they are not the same number twice:

    freq  how many times the alarm went from clear to raised inside the window.
    dur   how many seconds the alarm was raised inside the window.

The SEMA3 log is report-by-exception with an explicit start and end per episode, so an episode
that began in an earlier window and has not yet cleared contributes dur > 0 with freq = 0. An
alarm that chatters contributes freq >= 2 with small dur. Those are different machine
behaviours and a single "was it on" bit cannot tell them apart. features.json carries the
joint contingency of the two per run, so the claim is checkable rather than asserted.

MERGED NODES. A node such as `clamp` stands for four PLC codes. Both features are computed on
the UNION of its members' intervals, so freq counts episodes of "the family is raised" and dur
measures those same episodes. The per-code episode count is also recorded as
`raw_episodes` for comparison, since the two differ exactly when two codes in one family
overlap.
"""
from __future__ import annotations
import json

import numpy as np
import pandas as pd

import wconfig
from wdbn import alarmhygiene, measfeat


# ----------------------------------------------------------------------------------
# interval helpers
# ----------------------------------------------------------------------------------
def ns(x) -> np.ndarray:
    """Datetime series/index -> int64 nanoseconds (UTC)."""
    i = pd.DatetimeIndex(x)
    if i.tz is not None:
        i = i.tz_convert("UTC").tz_localize(None)
    return i.to_numpy("datetime64[ns]").astype("int64")


def merge_intervals(s: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort and union overlapping/touching intervals.

    Guards the one known data defect: the source CSV contains an alarm whose end precedes its
    start by 1.0 s. The v4 ingest repaired it; repeating the guard here means this module is
    correct on raw input too, and a negative length can never silently become negative
    coverage.
    """
    if len(s) == 0:
        return s.astype("int64"), e.astype("int64")
    e = np.maximum(e, s)
    o = np.argsort(s, kind="stable")
    s, e = s[o], e[o]
    ks, ke = [s[0]], [e[0]]
    for i in range(1, len(s)):
        if s[i] <= ke[-1]:
            if e[i] > ke[-1]:
                ke[-1] = e[i]
        else:
            ks.append(s[i])
            ke.append(e[i])
    return np.asarray(ks, "int64"), np.asarray(ke, "int64")


def coverage_per_window(bounds: np.ndarray, s: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Nanoseconds covered by the merged intervals inside each window [bounds[i], bounds[i+1]).

    Evaluated as the difference of a cumulative-coverage step function at the window edges,
    which is O((n_intervals + n_windows) log n) rather than the O(n_intervals * n_windows) of
    pairwise overlap, and is exact.
    """
    n = len(bounds) - 1
    if len(s) == 0:
        return np.zeros(n, "float64")
    length = (e - s).astype("float64")
    cum = np.concatenate([[0.0], np.cumsum(length)])        # cum[i] = coverage before interval i

    i = np.searchsorted(s, bounds, side="right") - 1
    c = np.zeros(len(bounds), "float64")
    m = i >= 0
    ii = i[m]
    c[m] = cum[ii] + np.clip(bounds[m].astype("float64") - s[ii].astype("float64"), 0.0, length[ii])
    return np.diff(c)


def counts_per_window(bounds: np.ndarray, t: np.ndarray) -> np.ndarray:
    """How many instants fall in each window. Half-open, with the final boundary folded into
    the last window so an event landing exactly on it is not dropped (the v4 audit found this
    cost one qty record)."""
    n = len(bounds) - 1
    if len(t) == 0:
        return np.zeros(n, "int32")
    idx = np.searchsorted(bounds, np.sort(t), side="right") - 1
    idx = np.where(idx == n, n - 1, idx)
    idx = idx[(idx >= 0) & (idx < n)]
    return np.bincount(idx, minlength=n).astype("int32")


# ----------------------------------------------------------------------------------
# grid
# ----------------------------------------------------------------------------------
def make_bounds(tables, window_s: float) -> np.ndarray:
    """Window edges spanning the whole record, inclusive of the tail.

    The span is taken over alarms, states AND qty. Taking it over alarms and states alone is
    what dropped 1,643 qty rows in the v4 event-slicing bug, because the production log runs
    about a day past the last alarm.
    """
    a, st, q = tables["alarms"], tables["states"], tables["qty"]
    lo = min(a["start"].min(), st["state_t"].min(), q["t"].min())
    hi = max(a["end"].max(), st["state_t"].max(), q["t"].max())
    lo_ns = int(ns(pd.Series([lo.floor("s")]))[0])
    hi_ns = int(ns(pd.Series([hi.ceil("s")]))[0])
    step = int(round(window_s * 1e9))
    n = int(np.ceil((hi_ns - lo_ns) / step))
    return lo_ns + step * np.arange(n + 1, dtype="int64")


# ----------------------------------------------------------------------------------
# features
# ----------------------------------------------------------------------------------
def alarm_features(bounds, alarms: pd.DataFrame, alarm_defs: list[dict],
                   selected: list[str], window_s: float) -> tuple[pd.DataFrame, dict]:
    """Raw (pre-discretisation) freq and dur per selected alarm node."""
    by_name = {d["name"]: d for d in alarm_defs}
    code = alarms["code"].astype(str).to_numpy()
    s_all, e_all = ns(alarms["start"]), ns(alarms["end"])

    out: dict[str, np.ndarray] = {}
    diag: dict[str, dict] = {}
    for a in selected:
        mem = set(map(str, by_name[a]["members"]))
        m = np.isin(code, list(mem))
        s, e = merge_intervals(s_all[m], e_all[m])
        dur_s = coverage_per_window(bounds, s, e) / 1e9
        freq = counts_per_window(bounds, s)
        out[f"{a}__dur_s"] = dur_s
        out[f"{a}__freq_n"] = freq.astype("int32")
        if wconfig.AGE_ENABLED:
            # the hidden duration the first-order Markov test says is missing
            out[f"{a}__age_s"] = measfeat.raw_age(bounds, s, e)
        diag[a] = {
            "members": sorted(mem),
            "raw_episodes": int(m.sum()),
            "merged_episodes": int(len(s)),
            "total_active_s": round(float(dur_s.sum()), 1),
            "windows_with_dur": int((dur_s >= wconfig.DUR_MIN_S).sum()),
            "windows_with_freq": int((freq > 0).sum()),
            # the orthogonality evidence: windows where the alarm was active but did not start
            "windows_dur_no_onset": int(((dur_s >= wconfig.DUR_MIN_S) & (freq == 0)).sum()),
            "windows_onset_no_dur": int(((dur_s < wconfig.DUR_MIN_S) & (freq > 0)).sum()),
        }
    return pd.DataFrame(out), diag


def state_features(bounds, states: pd.DataFrame) -> tuple[pd.Series, pd.Series, list[str]]:
    """Time-weighted modal state per window, plus whether the window straddled a change.

    A fixed window can contain a state transition, which an event slice could not. The state
    assigned is the one holding the most seconds of the window; `state_mixed` records that the
    window was not pure. The mixed fraction rises with window width and is one of the things
    the width sweep is meant to expose.
    """
    st = states[["state_t", "state"]].dropna().sort_values("state_t")
    t = ns(st["state_t"])
    lab = st["state"].astype(str).to_numpy()
    levels = sorted(set(lab.tolist()) | {"Unknown"})

    # the state holds from t[i] until t[i+1]; the last one holds to the end of the record
    seg_s = t
    seg_e = np.concatenate([t[1:], [bounds[-1]]])

    cov = np.zeros((len(bounds) - 1, len(levels)), "float64")
    for j, L in enumerate(levels):
        m = lab == L
        if not m.any():
            continue
        s, e = merge_intervals(seg_s[m], seg_e[m])
        cov[:, j] = coverage_per_window(bounds, s, e)

    tot = cov.sum(1)
    j = cov.argmax(1)
    state = pd.Series(np.where(tot > 0, np.asarray(levels)[j], "Unknown"), name="state")
    mixed = pd.Series(((cov > 0).sum(1) > 1).astype("int8"), name="state_mixed")
    return state, mixed, levels


def symptom_features(bounds, qty: pd.DataFrame, cycles: pd.DataFrame) -> pd.DataFrame:
    """Ternary cycle_slow and scrap, carried over from the v4 encoding.

    none    the window contains no completed cycle / no produced part, so the symptom was not
            observable here. This is NOT "fine"; conflating the two is what made the first
            length-bias fix a mirage.
    normal  observed, at or below the global base rate.
    high    observed, above the global base rate.
    """
    NONE, OK, HI = (wconfig.SYMPTOM_STATE_NONE, wconfig.SYMPTOM_STATE_OK,
                    wconfig.SYMPTOM_STATE_HIGH)
    n_scrap = counts_per_window(bounds, ns(qty.loc[qty["is_scrap"], "t"]))
    n_parts = counts_per_window(bounds, ns(qty["t"]))
    n_slow = counts_per_window(bounds, ns(cycles.loc[cycles["cycle_slow"] == 1, "t"]))
    n_cyc = counts_per_window(bounds, ns(cycles["t"]))

    base_scrap = float(qty["is_scrap"].mean())
    base_slow = float((cycles["cycle_slow"] == 1).mean())
    with np.errstate(divide="ignore", invalid="ignore"):
        r_scrap = np.where(n_parts > 0, n_scrap / np.maximum(n_parts, 1), 0.0)
        r_slow = np.where(n_cyc > 0, n_slow / np.maximum(n_cyc, 1), 0.0)

    return pd.DataFrame({
        "n_scrap": n_scrap, "n_parts": n_parts, "n_slow": n_slow, "n_cyc": n_cyc,
        "scrap": np.where(n_parts == 0, NONE, np.where(r_scrap > base_scrap, HI, OK)),
        "cycle_slow": np.where(n_cyc == 0, NONE, np.where(r_slow > base_slow, HI, OK)),
    })


# ----------------------------------------------------------------------------------
# discretisation
# ----------------------------------------------------------------------------------
def discretise(raw: pd.DataFrame, selected: list[str], levels: int,
               window_s: float) -> tuple[pd.DataFrame, dict]:
    """Turn raw freq/dur into the model's categorical features.

    freq uses natural counts, so its cut points need no data and mean the same thing at every
    window width: 0 | >=1 at two levels, 0 | 1 | >=2 at three.

    dur is cut on OCCUPANCY = active_seconds / window_seconds rather than raw seconds, so a
    level means the same share of the window at 30 s and at 90 s. The three-level split point
    is the median occupancy among windows where the alarm was active at all - data-driven per
    alarm, clamped away from 0 and 1 so neither bin can come out empty, and recorded here.
    """
    if levels not in (2, 3):
        raise ValueError(f"FEATURE_LEVELS must be 2 or 3, got {levels}")
    f_lab = wconfig.FREQ_LABELS_2 if levels == 2 else wconfig.FREQ_LABELS_3
    d_lab = wconfig.DUR_LABELS_2 if levels == 2 else wconfig.DUR_LABELS_3

    out: dict[str, np.ndarray] = {}
    cuts: dict[str, dict] = {}
    for a in selected:
        fr = raw[f"{a}__freq_n"].to_numpy()
        du = raw[f"{a}__dur_s"].to_numpy()
        occ = du / float(window_s)
        active = du >= wconfig.DUR_MIN_S

        if levels == 2:
            out[f"{a}__freq"] = np.where(fr >= 1, f_lab[1], f_lab[0])
            out[f"{a}__dur"] = np.where(active, d_lab[1], d_lab[0])
            cuts[a] = {"freq": ">=1", "dur_occ_min": round(wconfig.DUR_MIN_S / window_s, 6)}
        else:
            out[f"{a}__freq"] = np.where(fr >= 2, f_lab[2], np.where(fr == 1, f_lab[1], f_lab[0]))
            nz = occ[active]
            thr = float(np.quantile(nz, wconfig.DUR_SPLIT_QUANTILE)) if nz.size else 0.5
            thr = float(np.clip(thr, wconfig.DUR_SPLIT_FLOOR, wconfig.DUR_SPLIT_CEIL))
            out[f"{a}__dur"] = np.where(~active, d_lab[0],
                                        np.where(occ > thr, d_lab[2], d_lab[1]))
            cuts[a] = {"freq": "0 | 1 | >=2", "dur_occ_split": round(thr, 6),
                       "dur_split_capped": bool(thr >= wconfig.DUR_SPLIT_CEIL),
                       "dur_nonzero_windows": int(active.sum())}

        # bin balance, measured among the windows where the alarm was active at all: a bin
        # holding almost nothing means that level cannot be estimated, whatever the cut rule
        # intended. Flagged, not silently accepted.
        n_act = int(active.sum())
        bal = {str(k): int(v) for k, v in pd.Series(out[f"{a}__dur"]).value_counts().items()}
        act_bins = {k: v for k, v in bal.items() if k != d_lab[0]}
        cuts[a]["bin_balance_dur"] = bal
        cuts[a]["bin_balance_freq"] = {str(k): int(v) for k, v
                                       in pd.Series(out[f"{a}__freq"]).value_counts().items()}
        cuts[a]["degenerate_dur"] = bool(
            n_act > 0 and any(v / n_act < wconfig.DUR_BIN_MIN_ACTIVE_FRAC
                              for v in act_bins.values())
        ) or len(act_bins) < (levels - 1)

        if wconfig.AGE_ENABLED and f"{a}__age_s" in raw.columns:
            aged, adiag = measfeat.bin_age(raw[f"{a}__age_s"].to_numpy(), levels)
            out[f"{a}__{wconfig.AGE_FEATURE}"] = aged
            cuts[a]["age"] = adiag
    return pd.DataFrame(out), cuts


def contingency(raw: pd.DataFrame, disc: pd.DataFrame, selected: list[str]) -> dict:
    """Evidence that freq and dur are not the same variable twice.

    Reported per alarm as the 2x2 (or 3x3) joint of the discretised pair, plus Cramer's V. If
    V were 1.0 the second feature would carry nothing; the interesting cell is
    (freq=none, dur>none), which is an episode still running from an earlier window.
    """
    out = {}
    for a in selected:
        f, d = disc[f"{a}__freq"], disc[f"{a}__dur"]
        ct = pd.crosstab(f, d)
        n = int(ct.to_numpy().sum())
        if n == 0 or ct.shape[0] < 2 or ct.shape[1] < 2:
            v = 0.0
        else:
            obs = ct.to_numpy(float)
            exp = np.outer(obs.sum(1), obs.sum(0)) / n
            chi2 = float(np.nansum((obs - exp) ** 2 / np.where(exp > 0, exp, np.nan)))
            v = float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))
        out[a] = {"table": {str(k): {str(k2): int(v2) for k2, v2 in row.items()}
                            for k, row in ct.to_dict("index").items()},
                  "cramers_v": round(v, 4),
                  "corr_raw": round(float(pd.Series(raw[f"{a}__freq_n"]).corr(
                      pd.Series(raw[f"{a}__dur_s"]))), 4)}
    return out


# ----------------------------------------------------------------------------------
def build(tables, alarm_defs, selected: list[str], window_s: float,
          levels: int) -> tuple[pd.DataFrame, dict]:
    """The window table the rest of the pipeline learns from."""
    bounds = make_bounds(tables, window_s)

    # Hygiene runs BEFORE features, because it changes the counts that selection and
    # every frequency-based statistic are computed from. Both steps report what they
    # did; neither is silent.
    alarms = tables["alarms"]
    hygiene = {"chatter": {"applied": False}, "flood": {"applied": False}}
    floods = pd.DataFrame(columns=["start_ns", "end_ns", "n_onsets"])
    if wconfig.CHATTER_ENABLED or wconfig.FLOOD_ENABLED:
        alarms, floods, hygiene = alarmhygiene.run(alarms)

    raw, diag = alarm_features(bounds, alarms, alarm_defs, selected, window_s)
    disc, cuts = discretise(raw, selected, levels, window_s)
    state, mixed, levels_state = state_features(bounds, tables["states"])
    sym = symptom_features(bounds, tables["qty"], tables["cycles"])

    parts = [disc, sym, state, mixed]
    meas_rep = {"applied": False}
    if wconfig.MEAS_ENABLED and "meas" in tables:
        meas_df, meas_rep = measfeat.build(bounds, tables["meas"])
        parts.append(meas_df)

    # whether each window sat inside an alarm flood: a regime marker, carried so the
    # evaluation and the influence re-scoring can condition on it
    in_flood = alarmhygiene.flood_mask(bounds[:-1], floods).astype("int8")
    parts.append(pd.Series(in_flood, name="in_flood"))

    df = pd.concat(parts, axis=1)

    # A feature that never varies is not a variable. The measurement nodes are refused
    # when their log barely overlaps the record, and a constant column would otherwise
    # reach the structure learner, where it contributes a degenerate CPT and breaks the
    # partial-correlation screen. Dropped here, by name, and reported.
    model_cols = [c for c in feature_nodes(selected) if c in df.columns]
    constant = [c for c in model_cols if df[c].astype(str).nunique(dropna=False) < 2]
    if constant:
        df = df.drop(columns=constant)
    variables = [c for c in model_cols if c not in constant]

    df.insert(0, "t", pd.to_datetime(bounds[:-1]).tz_localize("UTC").tz_convert(wconfig.TZ))
    df["dt_s"] = float(window_s)
    raw = raw.copy()
    raw.insert(0, "t", df["t"])

    meta = {
        "window_s": window_s,
        "feature_levels": levels,
        "n_windows": int(len(df)),
        "span_days": round(float((bounds[-1] - bounds[0]) / 1e9 / 86400), 3),
        "selected_alarms": selected,
        "n_alarm_nodes": len(wconfig.FEATURES_ACTIVE()) * len(selected),
        "variables": variables,
        "dropped_constant": constant,
        "hygiene": hygiene,
        "measurement": meas_rep,
        "flood_window_frac": round(float(in_flood.mean()), 5),
        "state_levels": levels_state,
        "state_mixed_frac": round(float(df["state_mixed"].mean()), 5),
        "alarm_diag": diag,
        "cuts": cuts,
        "contingency": contingency(raw, disc, selected),
        "symptom_marginals": {c: {str(k): int(v) for k, v in df[c].value_counts().items()}
                              for c in wconfig.SYMPTOMS},
        "state_marginals": {str(k): int(v) for k, v in df["state"].value_counts().items()},
    }
    return df, meta


def feature_nodes(selected: list[str]) -> list[str]:
    """Model variable names, in a stable order: every feature of each alarm, then context."""
    out = []
    for a in selected:
        for f in wconfig.FEATURES_ACTIVE():
            out.append(f"{a}__{f}")
    meas = list(wconfig.MEAS_NODES) if wconfig.MEAS_ENABLED else []
    return out + list(wconfig.CONTEXT_NODES) + meas + list(wconfig.SYMPTOMS)


def load_tables(src_dir=None) -> dict:
    src = wconfig.SRC_DIR if src_dir is None else src_dir
    return {k: pd.read_parquet(src / f"{k}.parquet")
            for k in ("alarms", "states", "qty", "cycles", "meas")
            if (src / f"{k}.parquet").exists()}


def run(selected: list[str], window_s: float, levels: int, out_dir,
        src_dir=None) -> tuple[pd.DataFrame, dict]:
    import json as _json
    tables = load_tables(src_dir)
    alarm_defs = _json.load(open((wconfig.SRC_DIR if src_dir is None else src_dir)
                                 / "varset.json"))["alarm_nodes"]
    df, meta = build(tables, alarm_defs, selected, window_s, levels)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "windows.parquet")
    json.dump(meta, open(out_dir / "features.json", "w"), indent=1)
    return df, meta
