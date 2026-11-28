#!/usr/bin/env python3
"""Hyperparameter sweep for the windowed DBN.

    python3 wsweep.py --plan                 # print what would run, run nothing
    python3 wsweep.py --grid main            # K x levels x window, one influence metric
    python3 wsweep.py --grid metric          # influence metric at one operating point
    python3 wsweep.py --grid all             # both
    python3 wsweep.py --collect              # gather finished runs into one table

TWO GRIDS, NOT ONE FULL FACTORIAL. The full cross of 3 K x 2 levels x 3 windows x 3 metrics is
54 fits, and the metric axis only changes WHICH alarms are selected, so crossing it with
everything else mostly re-measures the same effect. Instead:

  main    3 K x 2 levels x 3 windows = 18 runs at a fixed influence metric. Answers how the
          model responds to the three hyperparameters the task actually asked about.
  metric  3 K x 3 metrics at levels=3, window=60 = 9 runs, 3 shared with `main`, so 6 extra.
          Answers whether the choice of influence definition matters, which it may well, since
          the three rankings agree only weakly (Spearman 0.32 between posterior_shift and
          composite, top-5 Jaccard 0.43).

A WARNING ABOUT TAGS, learned the hard way. A run's tag IS its output directory, and the
sweep writes to `default_tag(k, levels, window, metric)`. So a one-off run saved under a tag
that happens to match a point on the grid WILL BE OVERWRITTEN when the sweep reaches it. That
happened here: a headline run made with PCMCI sat at `k10_l3_w60_posterior_shift`, and the
sweep's `--skip-inter` run of the same point replaced its 145-edge PCMCI structure with the
57-edge screen version. Keep one-off runs under a name that does not match TAG_RE below
(`headline_pcmci`, not `k10_l3_w60_...`), which also keeps them out of the comparison table.

PCMCI is off by default in the sweep (`--skip-inter`), which replaces the lag-1 PCMCI edge set
with the lag-1 partial-correlation screen. That is a 190 s to 0.1 s difference per run and the
only reason a sweep of this size is affordable. It is a measured substitution rather than a
shortcut: `--compare-inter` runs one config both ways and reports how far the two edge sets
and the resulting metrics actually diverge, so the sweep's numbers can be read with that
difference in hand.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time

import pandas as pd

import wconfig
import run_wpipeline


def plan(grid: str) -> list[dict]:
    runs: list[dict] = []
    seen = set()

    def add(k, lv, w, m):
        tag = run_wpipeline.default_tag(k, lv, w, m)
        if tag in seen:
            return
        seen.add(tag)
        runs.append({"k": k, "levels": lv, "window": w, "metric": m, "tag": tag})

    if grid in ("main", "all"):
        for k in wconfig.TOP_K_GRID:
            for lv in wconfig.FEATURE_LEVELS_GRID:
                for w in wconfig.WINDOW_S_GRID:
                    add(k, lv, w, wconfig.INFLUENCE_METRIC)
    if grid in ("metric", "all"):
        for k in wconfig.TOP_K_GRID:
            for m in wconfig.INFLUENCE_METRICS:
                add(k, wconfig.FEATURE_LEVELS, wconfig.WINDOW_S, m)
    return runs


def run_one(r: dict, skip_inter: bool, extra: list[str]) -> dict:
    cmd = [sys.executable, "-W", "ignore", "run_wpipeline.py",
           "--k", str(r["k"]), "--levels", str(r["levels"]),
           "--window", str(r["window"]), "--metric", r["metric"],
           "--tag", r["tag"], "--reuse-influence"]
    if skip_inter:
        cmd.append("--skip-inter")
    cmd += extra
    if "--no-factored-check" not in cmd and "--skip-horizon" not in cmd:
        cmd.append("--no-factored-check")
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(wconfig.ROOT))
    el = time.time() - t0
    ok = p.returncode == 0 and (wconfig.WOUT_DIR / r["tag"] / "manifest.json").exists()
    if not ok:
        (wconfig.WOUT_DIR / "sweep_failures").mkdir(parents=True, exist_ok=True)
        (wconfig.WOUT_DIR / "sweep_failures" / f"{r['tag']}.log").write_text(
            (p.stdout or "") + "\n--- stderr ---\n" + (p.stderr or ""))
    return {**r, "ok": ok, "secs": round(el, 1), "returncode": p.returncode}


TAG_RE = __import__("re").compile(r"^k\d+_l[23]_w\d+_[a-z_]+$")


def collect(all_tags: bool = False) -> pd.DataFrame:
    """One row per finished run, flattening the manifest into comparable columns.

    Scratch runs made while developing (`dev_fast`, `recal`, `_dev`) sit in the same output
    directory and some were run with stages skipped, so they appear with missing columns and
    would quietly land in the comparison table next to real results. Only tags matching the
    sweep's own naming are included unless `all_tags` is set.
    """
    rows = []
    for d in sorted(wconfig.WOUT_DIR.glob("*/manifest.json")):
        if not all_tags and not TAG_RE.match(d.parent.name):
            continue
        try:
            m = json.load(open(d))
        except Exception:
            continue
        hp = m.get("hyperparameters", {})
        st = m.get("stages", {})
        row = {
            "tag": m.get("tag"),
            "K": hp.get("top_k"), "levels": hp.get("feature_levels"),
            "window_s": hp.get("window_s"), "metric": hp.get("influence_metric"),
            "horizon_steps": hp.get("horizon_steps"),
            "n_windows": st.get("BC_windows", {}).get("n_windows"),
            "n_variables": st.get("BC_windows", {}).get("n_variables"),
            "state_mixed": st.get("BC_windows", {}).get("state_mixed_frac"),
            "cramers_v_med": (st.get("BC_windows", {}).get("cramers_v") or {}).get("median"),
            "n_degenerate_dur": len(st.get("BC_windows", {}).get("degenerate_dur") or []),
            "intra_edges": st.get("D_intra", {}).get("n_edges"),
            "intra_cross_alarm": st.get("D_intra", {}).get("n_cross_alarm"),
            "inter_method": st.get("E_inter", {}).get("method"),
            "inter_edges": st.get("E_inter", {}).get("n_edges"),
            "inter_cross_alarm": st.get("E_inter", {}).get("n_cross_alarm"),
            "cpt_occupancy": (st.get("F_assemble", {}).get("cpt") or {}).get(
                "overall_occupancy"),
            "max_indegree": (st.get("F_assemble", {}).get("cpt") or {}).get("max_parents"),
            "mc_final_drift": st.get("G_horizon", {}).get("mc_final_drift"),
            "off_support_at_k": st.get("G_horizon", {}).get("off_support_at_k"),
            "markov_violations": st.get("G_horizon", {}).get("markov_violations"),
            "markov_max_partial": st.get("G_horizon", {}).get("markov_max_partial"),
            "exact_step_ok": st.get("G_horizon", {}).get("exact_step_ok"),
            "n_ordered_pairs": st.get("H_interact", {}).get("n_ordered_pairs"),
            "n_alarm_pairs": st.get("H_interact", {}).get("n_distinct_alarm_pairs"),
            "total_secs": m.get("total_secs"),
        }
        ev = st.get("I_evaluate", {})
        row["n_folds"] = ev.get("n_folds_run")
        row["regime_shift"] = ev.get("regime_shift")
        row["worst_base_rate_ratio"] = ev.get("worst_target_base_rate_ratio")
        row["n_calibration_failures"] = len(ev.get("calibration_failed_for") or [])

        # The rolling-origin figures are the ones to compare across the sweep: a single
        # chronological split on this record can straddle an extended fault stretch, so its
        # point estimate is not a property of the hyperparameters. The single split is kept
        # under a `_1split_` prefix for continuity with the v4 numbers, not for comparison.
        # Normalise the lag label. The 10-minute horizon is 20 steps at a 30 s window, 10 at
        # 60 s and 7 at 90 s, so keying columns by the raw step count would scatter the SAME
        # question across three column names and make the window sweep incomparable - which
        # is the one comparison HP3 exists for. `lag1` means one window ahead, `horizon`
        # means 600 s ahead whatever that costs in steps.
        ksteps = hp.get("horizon_steps")

        def lag_label(lag: str) -> str:
            n = int(str(lag).replace("lag", ""))
            if n == ksteps:
                return "horizon"
            return "lag1" if n == 1 else f"lag{n}"

        for spec, per in (ev.get("rolling_summary") or {}).items():
            short = spec.replace("=", "_")
            for raw_lag, v in per.items():
                lag = lag_label(raw_lag)
                row[f"{short}_{lag}_steps"] = int(str(raw_lag).replace("lag", ""))
                row[f"{short}_{lag}_auc"] = v.get("auc_mean")
                row[f"{short}_{lag}_auc_sd"] = v.get("auc_sd")
                row[f"{short}_{lag}_auc_min"] = v.get("auc_min")
                row[f"{short}_{lag}_auc_max"] = v.get("auc_max")
                row[f"{short}_{lag}_ap"] = v.get("ap_mean")
                row[f"{short}_{lag}_lift10"] = v.get("lift_top10_mean")
                row[f"{short}_{lag}_persist_auc"] = v.get("persistence_auc_mean")
                row[f"{short}_{lag}_beats_folds"] = v.get("beats_persistence_in_folds")
                row[f"{short}_{lag}_n_folds"] = v.get("n_folds")
        for spec, per in (ev.get("single_split") or {}).items():
            short = spec.replace("=", "_")
            for raw_lag, v in per.items():
                row[f"_1split_{short}_{lag_label(raw_lag)}_auc"] = v.get("auc")
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["metric", "K", "levels", "window_s"],
                                          na_position="last")


def compare_inter(r: dict) -> dict:
    """Run one config with PCMCI and with the screen, and measure the difference.

    Without this the sweep's use of the screen would be an unquantified substitution. The
    comparison reports edge-set overlap and, more importantly, whether the out-of-sample
    metrics move, since that is what the sweep is actually reading off.
    """
    out = {}
    for mode, flag in (("pcmci", False), ("screen", True)):
        rr = {**r, "tag": f"{r['tag']}__{mode}"}
        out[mode] = run_one(rr, skip_inter=flag, extra=["--skip-horizon"])
    res: dict = {"runs": out}
    try:
        a = json.load(open(wconfig.WOUT_DIR / f"{r['tag']}__pcmci" / "inter.json"))
        b = json.load(open(wconfig.WOUT_DIR / f"{r['tag']}__screen" / "inter.json"))
        ea = {(e["src"], e["dst"]) for e in a["edges"] if e["lag"] == 1}
        eb = {(e["src"], e["dst"]) for e in b["edges"] if e["lag"] == 1}
        res["lag1_edges"] = {"pcmci": len(ea), "screen": len(eb),
                             "shared": len(ea & eb),
                             "jaccard": round(len(ea & eb) / max(len(ea | eb), 1), 4)}
        for mode in ("pcmci", "screen"):
            ev = wconfig.WOUT_DIR / f"{r['tag']}__{mode}" / "evaluation.json"
            if ev.exists():
                e = json.load(open(ev))
                res.setdefault("metrics", {})[mode] = {
                    spec: {lag: v["raw"]["auc"] for lag, v in per.items()}
                    for spec, per in e["targets"].items()}
    except Exception as exc:                                    # noqa: BLE001
        res["error"] = f"{type(exc).__name__}: {exc}"
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", choices=["main", "metric", "all"], default="all")
    p.add_argument("--plan", action="store_true", help="print the plan and exit")
    p.add_argument("--collect", action="store_true", help="only gather finished runs")
    p.add_argument("--all-tags", action="store_true",
                   help="include scratch/dev run directories in the collected table")
    p.add_argument("--compare-inter", action="store_true",
                   help="quantify PCMCI vs the lag-1 screen at the default operating point")
    p.add_argument("--with-inter", action="store_true",
                   help="run PCMCI in every sweep run (~190s each, much slower)")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--skip-horizon", action="store_true")
    a = p.parse_args(argv)

    if a.collect:
        df = collect(all_tags=a.all_tags)
        df.to_csv(wconfig.WOUT_DIR / "sweep_results.csv", index=False)
        print(df.to_string(index=False))
        print(f"\n{len(df)} runs -> {wconfig.WOUT_DIR / 'sweep_results.csv'}")
        return 0

    runs = plan(a.grid)
    print(f"{len(runs)} runs planned (grid={a.grid}, PCMCI={'on' if a.with_inter else 'off'})")
    for r in runs:
        print(f"   K={r['k']:2d} levels={r['levels']} window={r['window']:4.0f}s "
              f"metric={r['metric']:16s} -> {r['tag']}")
    if a.plan:
        return 0

    extra = []
    if a.skip_eval:
        extra.append("--skip-eval")
    if a.skip_horizon:
        extra.append("--skip-horizon")

    if a.compare_inter:
        r = {"k": wconfig.TOP_K, "levels": wconfig.FEATURE_LEVELS,
             "window": wconfig.WINDOW_S, "metric": wconfig.INFLUENCE_METRIC,
             "tag": "cmp_inter"}
        res = compare_inter(r)
        json.dump(res, open(wconfig.WOUT_DIR / "compare_inter.json", "w"), indent=1)
        print(json.dumps(res, indent=1))
        return 0

    done = []
    for i, r in enumerate(runs, 1):
        print(f"\n[{i}/{len(runs)}] {r['tag']}", flush=True)
        res = run_one(r, skip_inter=not a.with_inter, extra=extra)
        done.append(res)
        print(f"   {'ok' if res['ok'] else 'FAILED rc=' + str(res['returncode'])}"
              f"  {res['secs']}s", flush=True)
        json.dump(done, open(wconfig.WOUT_DIR / "sweep_log.json", "w"), indent=1)

    df = collect()
    df.to_csv(wconfig.WOUT_DIR / "sweep_results.csv", index=False)
    n_ok = sum(1 for d in done if d["ok"])
    print(f"\n{n_ok}/{len(done)} runs ok -> {wconfig.WOUT_DIR / 'sweep_results.csv'}")
    return 0 if n_ok == len(done) else 1


if __name__ == "__main__":
    sys.exit(main())
