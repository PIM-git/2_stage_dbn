"""Stage 9 - validation & analysis (data-internal; no external ground truth).

Checks, in order of how much they could embarrass us:
  slicing integrity   event slices contiguous, fully covering the span, all >= MIN_SLICE_S
  length bias         on unequal slices, is a symptom just a function of slice duration?
  precedence          every cause -> symptom inter edge has a positive lag
  lag interpretation  what "lag 1" means in seconds on this slice sequence
  stability           fixed mode only: intra-edge overlap across slice widths
  regime consistency  edge counts plus the wall-clock time behind each regime
"""
from __future__ import annotations
import json
import numpy as np

import config
from dbn.common import ns, log

SYM = set(config.SYMPTOMS) | {"state"}


def slicing_integrity(df) -> dict:
    if "dt_s" not in df.columns:
        return {}
    t = ns(df["t"])
    w = df["dt_s"].to_numpy(float)
    gap = t[1:] - (t[:-1] + (w[:-1] * 1e9).astype("int64"))
    return {"n_slices": int(len(df)),
            "contiguous_max_gap_ns": int(np.abs(gap).max()) if len(gap) else 0,
            "covered_days": round(float(w.sum()) / 86400, 3),
            "min_width_s": round(float(w.min()), 3),
            "median_width_s": round(float(np.median(w)), 2),
            "max_width_s": round(float(w.max()), 1),
            "passes": bool((np.abs(gap).max() if len(gap) else 0) <= 1000
                           and w.min() >= config.MIN_SLICE_S - 1e-6)}


def length_bias(df) -> dict:
    """Unequal slice widths make 'did it happen in this slice' length-dependent.

    The honest accounting needs three numbers, not one. Rate exceedance looks like it removes
    the bias (correlation roughly halves) but most of that gain comes from scoring the 91.7 %
    of slices with no production as 0. `corr_rate_producing_only` is the number that matters:
    among slices that actually produced something, is the symptom still a function of width?
    `p_observable_by_dwell` shows the mechanism directly.
    """
    if "dt_s" not in df.columns or config.SLICING_MODE != "event":
        return {}
    out = {"symptom_mode": config.EVENT_SYMPTOM_MODE}
    if "observable" in df.columns:
        prod = df[df["observable"] == 1]
        out["frac_slices_with_no_production"] = round(float((df["observable"] == 0).mean()), 4)
        if "dwell" in df.columns:
            out["p_observable_by_dwell"] = {
                lab: round(float((df.loc[df["dwell"] == lab, "observable"] == 1).mean()), 4)
                for lab in config.DWELL_BIN_LABELS if (df["dwell"] == lab).any()}
    else:
        prod = df
    for raw, hi, name in (("scrap_any", "scrap_hi", "scrap"), ("slow_any", "slow_hi", "cycle_slow")):
        if raw in df.columns and hi in df.columns:
            out[name] = {
                "corr_presence_vs_duration": round(float(df["dt_s"].corr(df[raw])), 4),
                "corr_rate_vs_duration_all_slices": round(float(df["dt_s"].corr(df[hi])), 4),
                "corr_rate_producing_only": (round(float(prod["dt_s"].corr(prod[hi])), 4)
                                             if len(prod) > 2 else None),
            }
    return out


def cpt_health() -> dict:
    """Read back Stage 7's CPT occupancy and judge it."""
    p = config.OUT_DIR / "assemble.json"
    if not p.exists():
        return {}
    a = json.load(open(p))
    occ = a.get("cpt", {})
    if not occ:
        return {}
    return {**{k: occ[k] for k in ("overall_occupancy", "total_cells", "total_occupied", "max_parents")},
            "threshold": config.CPT_MIN_OCCUPANCY,
            "passes": bool(occ["overall_occupancy"] >= config.CPT_MIN_OCCUPANCY),
            "least_filled": occ.get("least_filled", [])[:3]}


def run(intra, inter, regimes, slices=None):
    isets = {d: set(map(tuple, e)) for d, e in intra.items()}
    base = isets[config.CYCLE_S]
    counts = {f"{d:g}": len(s) for d, s in isets.items()}
    stability = ({f"{d:g}s": round(len(base & s) / max(len(base | s), 1), 3) for d, s in isets.items()}
                 if config.SLICING_MODE == "fixed" else
                 {"note": "slice-width sweep is a fixed-grid check; event slicing has one, data-defined width"})

    precedence = [e for e in inter["edges"] if e["dst"] in SYM]
    df = slices[config.CYCLE_S] if slices else None

    report = {
        "slicing_mode": config.SLICING_MODE,
        "selection_criterion": config.SELECTION_CRITERION,
        "slicing_integrity": slicing_integrity(df) if df is not None else {},
        "length_bias": length_bias(df) if df is not None else {},
        "cpt_health": cpt_health(),
        "intra_edge_counts": counts,
        "stability_jaccard_vs_30s": stability,
        "lag_seconds": inter.get("lag_seconds", {}),
        "n_cause_to_symptom": len(precedence),
        "precedence_cause_to_symptom": sorted(precedence, key=lambda r: -abs(r["val"]))[:12],
        "all_cause_to_symptom_positive_lag": all(e["lag"] >= 1 for e in precedence),
        "regime_counts": {k: len(v) for k, v in regimes["cmp"].items()},
        "regime_support": {k: {"slices": v["n"], "hours": v.get("hours")} for k, v in regimes["per"].items()},
    }
    json.dump(report, open(config.OUT_DIR / "validation.json", "w"), indent=1)

    si = report["slicing_integrity"]
    if si:
        log.info("validate slicing: %d slices, %.3f days covered, gap<=%dns, widths %.1f..%.0fs -> %s",
                 si["n_slices"], si["covered_days"], si["contiguous_max_gap_ns"],
                 si["min_width_s"], si["max_width_s"], "PASS" if si["passes"] else "FAIL")
    lb = report["length_bias"]
    if lb.get("frac_slices_with_no_production") is not None:
        log.info("validate length-bias: %.1f%% of slices produced nothing; P(observable) by dwell %s",
                 100 * lb["frac_slices_with_no_production"], lb.get("p_observable_by_dwell"))
    for k in ("scrap", "cycle_slow"):
        v = lb.get(k)
        if v:
            log.info("validate length-bias %-11s presence r=%+.3f | rate r=%+.3f all | r=%+.3f producing-only",
                     k, v["corr_presence_vs_duration"], v["corr_rate_vs_duration_all_slices"],
                     v["corr_rate_producing_only"] if v["corr_rate_producing_only"] is not None else float("nan"))
    ch = report["cpt_health"]
    if ch:
        log.info("validate CPT health: occupancy %.2f%% (threshold %.0f%%), max in-degree %d -> %s",
                 100 * ch["overall_occupancy"], 100 * ch["threshold"], ch["max_parents"],
                 "PASS" if ch["passes"] else "FAIL")
    log.info("validate precedence: %d cause->symptom lagged edges, all positive lag=%s",
             len(precedence), report["all_cause_to_symptom_positive_lag"])
    return report
