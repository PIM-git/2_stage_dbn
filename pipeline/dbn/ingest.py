"""Stage 1 - ingest & repair. Parse JSON columns, fix the MeasurementData decimal-comma split,
localise timestamps; write clean parquet. Originals are never modified."""
from __future__ import annotations
import json, re
import numpy as np, pandas as pd
import config
from dbn.common import find_raw, to_dt, log


def ingest_alarms():
    df = pd.read_csv(find_raw("alarms"), dtype=str)
    o = df["msgObj"].apply(lambda x: json.loads(x) if isinstance(x, str) and x.strip() else {})
    out = pd.DataFrame({
        "start": to_dt(df["startTimestamp"]), "end": to_dt(df["endTimestamp"]),
        "code": o.apply(lambda d: d.get("nr")), "atype": o.apply(lambda d: d.get("type")),
        "part": o.apply(lambda d: d.get("part")), "text": o.apply(lambda d: d.get("msg", "")),
    }).dropna(subset=["start", "code"])
    out["end"] = out["end"].fillna(out["start"])
    # The raw log contains occasional rows whose end precedes their start (PLC clock glitch).
    # The old code hid these behind .clip(lower=0) on the duration, which left a malformed
    # interval in the table - harmless on a fixed grid, but event slicing takes [start,end]
    # literally. Repair the interval itself and say how many.
    bad = out["end"] < out["start"]
    if bad.any():
        log.info("alarm repair: %d row(s) with end < start (worst %.1fs) clamped to end = start",
                 int(bad.sum()),
                 float((out.loc[bad, "end"] - out.loc[bad, "start"]).dt.total_seconds().min()))
        out.loc[bad, "end"] = out.loc[bad, "start"]
    out["dur_s"] = (out["end"] - out["start"]).dt.total_seconds()
    return out.sort_values("start").reset_index(drop=True)


def ingest_states():
    df = pd.read_csv(find_raw("states"), dtype=str)
    out = pd.DataFrame({"t": to_dt(df["eventTimeStamp"]), "state_t": to_dt(df["stateTimeStamp"]),
                        "state": df["state"].str.strip()}).dropna(subset=["state_t", "state"])
    return out.sort_values("state_t").reset_index(drop=True)


def ingest_qty():
    df = pd.read_csv(find_raw("qty"), dtype=str)
    m = df["metadata"].apply(lambda x: json.loads(x) if isinstance(x, str) and x.strip() else {})
    out = pd.DataFrame({"t": to_dt(df["qtyTimeStamp"]), "dur_s": pd.to_numeric(df["qtyDuration"], errors="coerce") / 1000,
                        "task": m.apply(lambda d: d.get("taskCmd")), "article": m.apply(lambda d: d.get("article", ""))})
    out["is_scrap"] = out["task"].eq("scrap")
    return out.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)


_LEAD, _TAIL = 8, 2
_MANT = re.compile(r"^\d{3,}(?:[Ee][+-]?\d+)?$")
_MCOLS = [f"meas{i}" for i in range(1, 9)]


def _walk(mid):
    vals, i = [], 0
    while i < len(mid) and len(vals) < 8:
        if i + 1 < len(mid) and _MANT.match(mid[i + 1]):
            vals.append(float(f"{mid[i]}.{mid[i + 1]}")); i += 2
        else:
            try: vals.append(float(mid[i]))
            except ValueError: return None
            i += 1
    return vals if (len(vals) == 8 and i == len(mid)) else None


def ingest_meas():
    path = find_raw("meas"); rows, bad = [], 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        next(fh)
        for line in fh:
            f = line.rstrip("\r\n").split(",")
            if len(f) < _LEAD + _TAIL:
                bad += 1; continue
            v = _walk(f[_LEAD:-_TAIL])
            if v is None:
                bad += 1; continue
            rec = {"id": f[0], "created_at": f[1], "dmc_left_q": f[3], "dmc_right_q": f[6]}
            rec.update(dict(zip(_MCOLS, v)))
            rows.append(rec)
    out = pd.DataFrame(rows); out["created_at"] = to_dt(out["created_at"])
    log.info("measurement repair: %d recovered, %d unparseable", len(out), bad)
    return out.dropna(subset=["created_at"]).reset_index(drop=True)


def cycles(qty):
    c = qty[qty["task"].eq("qty")].copy()
    nom = c[(c.dur_s > 5) & (c.dur_s < 300)].groupby("article")["dur_s"].median().rename("nom")
    c = c.merge(nom, on="article", how="left"); c["nom"] = c["nom"].fillna(config.CYCLE_S)
    c["cycle_slow"] = (c.dur_s > 1.2 * c["nom"]).astype(int)
    return c[["t", "article", "dur_s", "nom", "cycle_slow"]]


def prefilter(alarms, states):
    """Optional alarm pre-filtering (config.DROP_*). Returns (table, report).

    Off by default. Everything downstream — scoring, selection, structure, the windowed
    pipeline — sees the filtered table, so a run under a filter is a genuine end-to-end
    comparison rather than a post-hoc edit.
    """
    n0 = len(alarms)
    rep = {"n_before": n0, "dropped_type": 0, "dropped_type_during_state": 0,
           "dropped_short": 0}
    a = alarms

    if config.DROP_MESSAGE_TYPES:
        m = a["atype"].isin(config.DROP_MESSAGE_TYPES)
        rep["dropped_type"] = int(m.sum())
        a = a[~m]

    if config.DROP_TYPE_DURING_STATE:
        want_type, want_state = config.DROP_TYPE_DURING_STATE
        stcol = "state_t" if "state_t" in states.columns else "t"
        st = states.dropna(subset=[stcol]).sort_values(stcol).reset_index(drop=True)
        idx = np.searchsorted(st[stcol].values, a["start"].values, side="right") - 1
        at = np.array([None] * len(a), dtype=object)
        ok = idx >= 0
        at[ok] = st["state"].values[idx[ok]]
        m = (a["atype"] == want_type) & (pd.Series(at, index=a.index) == want_state)
        rep["dropped_type_during_state"] = int(m.sum())
        a = a[~m]

    if config.MIN_EPISODE_S > 0:
        m = a["dur_s"] < config.MIN_EPISODE_S
        rep["dropped_short"] = int(m.sum())
        a = a[~m]

    rep["n_after"] = len(a)
    rep["pct_removed"] = round(100 * (n0 - len(a)) / max(n0, 1), 2)
    if len(a) != n0:
        log.info("prefilter: %d -> %d episodes (%.2f%% removed) %s",
                 n0, len(a), rep["pct_removed"],
                 {k: v for k, v in rep.items() if k.startswith("dropped") and v})
    return a.reset_index(drop=True), rep


def run():
    from dbn.common import ensure_dirs
    ensure_dirs()
    t = {"alarms": ingest_alarms(), "states": ingest_states(), "qty": ingest_qty(), "meas": ingest_meas()}
    t["alarms"], rep = prefilter(t["alarms"], t["states"])
    json.dump(rep, open(config.OUT_DIR / "prefilter.json", "w"), indent=1)
    t["cycles"] = cycles(t["qty"])
    for k, df in t.items():
        df.to_parquet(config.OUT_DIR / f"{k}.parquet")
        log.info("wrote %-10s %7d rows", k, len(df))
    return t


if __name__ == "__main__":
    from dbn.common import setup_logging; setup_logging(); run()
