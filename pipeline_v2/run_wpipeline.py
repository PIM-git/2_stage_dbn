#!/usr/bin/env python3
"""Windowed multi-feature DBN - end-to-end runner.

    python3 run_wpipeline.py --k 10 --levels 3 --window 60 --metric posterior_shift

Stages, in order, each writing its own artefact into data/wout/<tag>/:

  A  influence   rank the source pipeline's 19 alarm nodes three ways, take the top K
  B  windows     fixed grid at --window seconds over the whole 29.12-day record
  C  features    freq and dur per selected alarm, discretised to --levels values
  D  intra       within-window structure, alarm interaction given the in-degree budget
  E  inter       lag 1..TAU_MAX structure by PCMCI, lag now exact wall-clock
  F  assemble    the lag-1 2-TBN, CPTs fit on consecutive window pairs
  G  horizon     the 10-minute horizon, direct and iterated, with both validation checks
  H  interact    alarm-to-alarm interaction: structural, lift, precedence
  I  evaluate    chronological out-of-sample scoring against persistence and prior
  J  manifest    every hyperparameter and every stage summary in one file

Stage A is shared across runs and cached; --reuse-influence skips recomputing it.
"""
from __future__ import annotations
import argparse
import json
import logging
import pickle
import shutil
import sys
import time

import numpy as np
import pandas as pd

import wconfig
from wdbn import (horizon, influence, interact, stability, wassemble, wevaluate,
                  windows, wstructure)

log = logging.getLogger("wdbn")


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)-5s %(message)s", datefmt="%H:%M:%S")
    # pgmpy re-prints its inferred datatype map for all 46 nodes on every estimator call,
    # which buries this pipeline's own log lines
    for n in ("pgmpy", "tigramite"):
        logging.getLogger(n).setLevel(logging.WARNING)


def default_tag(k: int, levels: int, window: float, metric: str) -> str:
    return f"k{k}_l{levels}_w{window:g}_{metric}"


def jsonable(o):
    """numpy scalars and arrays are not JSON-serialisable; convert rather than crash at the
    very end of a long run."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return [jsonable(x) for x in o.tolist()]
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(x) for x in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--k", type=int, default=wconfig.TOP_K,
                   help=f"alarms kept (HP1). grid {wconfig.TOP_K_GRID}")
    p.add_argument("--levels", type=int, default=wconfig.FEATURE_LEVELS,
                   choices=[2, 3], help=f"values per feature (HP2). grid {wconfig.FEATURE_LEVELS_GRID}")
    p.add_argument("--window", type=float, default=wconfig.WINDOW_S,
                   help=f"window width in seconds (HP3). grid {wconfig.WINDOW_S_GRID}")
    p.add_argument("--metric", default=wconfig.INFLUENCE_METRIC,
                   choices=wconfig.INFLUENCE_METRICS, help="which influence ranking drives top-K")
    p.add_argument("--tag", default=None, help="output subdirectory name")
    p.add_argument("--reuse-influence", action="store_true",
                   help="reuse data/wout/influence.json instead of recomputing stage A")
    p.add_argument("--skip-inter", action="store_true",
                   help="skip PCMCI; the lag-1 transition model then uses the lag-1 screen")
    p.add_argument("--precedence-exclude-state", default=None, metavar="STATE[,STATE]",
                   help="leave these machine states out of the precedence counts only; "
                        "scoring, selection and the CPTs still use every window")
    p.add_argument("--skip-eval", action="store_true", help="skip stage I")
    p.add_argument("--stability", action="store_true",
                   help="stage A2: bootstrap + permutation floor + fold-wise selection "
                        "(refits the source model ~300x; run once, not per sweep point)")
    p.add_argument("--skip-horizon", action="store_true", help="skip stage G")
    p.add_argument("--no-factored-check", action="store_true",
                   help="skip the factored-vs-MC comparison in stage G. Its cost depends on "
                        "the learned structure (9.6s with PCMCI edges, 171s with screen "
                        "edges), and repeating the same comparison across a sweep adds "
                        "nothing once it has been measured for the headline run")
    a = p.parse_args(argv)
    if a.precedence_exclude_state:
        wconfig.PRECEDENCE_EXCLUDE_STATES = [x.strip()
                                            for x in a.precedence_exclude_state.split(",")
                                            if x.strip()]

    setup_logging()
    t_start = time.time()
    tag = a.tag or default_tag(a.k, a.levels, a.window, a.metric)
    out = wconfig.WOUT_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    k_steps = horizon.steps_for(a.window)

    log.info("=" * 78)
    log.info("windowed DBN | K=%d  levels=%d  window=%gs  metric=%s", a.k, a.levels,
             a.window, a.metric)
    log.info("horizon %gs = %d steps of %gs", wconfig.HORIZON_S, k_steps, a.window)
    log.info("out: %s", out)
    log.info("=" * 78)

    man: dict = {
        "tag": tag,
        "hyperparameters": {"top_k": a.k, "feature_levels": a.levels, "window_s": a.window,
                            "influence_metric": a.metric, "horizon_s": wconfig.HORIZON_S,
                            "horizon_steps": k_steps},
        "grids": {"top_k": wconfig.TOP_K_GRID, "feature_levels": wconfig.FEATURE_LEVELS_GRID,
                  "window_s": wconfig.WINDOW_S_GRID,
                  "influence_metric": wconfig.INFLUENCE_METRICS},
        "source_run": str(wconfig.SRC_DIR),
        "stages": {},
    }

    # --- A influence ---------------------------------------------------------
    t = time.time()
    cache = wconfig.WOUT_DIR / "influence.json"
    if a.reuse_influence and cache.exists():
        inf = json.load(open(cache))
        tbl = pd.DataFrame(inf["table"])
        log.info("A influence   reused cache (%d alarms)", len(tbl))
    else:
        res = influence.run()
        tbl, inf = res["table"], json.load(open(cache))
        log.info("A influence   %d alarms scored 3 ways (%.1fs)", len(tbl), time.time() - t)

    # keep a per-run copy: the shared cache is overwritten by the next run
    for ext in ("csv", "json"):
        src = wconfig.WOUT_DIR / f"influence.{ext}"
        if src.exists():
            shutil.copy(src, out / f"influence.{ext}")

    selected = inf["selections"][a.metric][str(a.k)]
    if len(selected) != a.k:
        log.warning("requested K=%d but only %d alarms available", a.k, len(selected))
    log.info("   top-%d by %s: %s", a.k, a.metric, ", ".join(selected))
    man["stages"]["A_influence"] = {
        "selected": selected, "metric": a.metric,
        "primary_metric": wconfig.INFLUENCE_PRIMARY,
        "metric_is_primary": a.metric == wconfig.INFLUENCE_PRIMARY,
        "metric_agreement": inf["metric_agreement"],
        "n_candidates": inf["n_alarm_nodes"],
        "low_support_selected": [r["alarm"] for r in inf["table"]
                                 if r["alarm"] in selected and r.get("low_support")],
        "secs": round(time.time() - t, 1),
    }

    # --- A2 stability of the selection ---------------------------------------
    # Off by default because it refits the source model a few hundred times, which is
    # pointless at every sweep point: the selection depends on the source run, not on
    # this run's K/levels/window. Run it once for the headline configuration.
    if a.stability:
        t = time.time()
        log.info("A2 stability  bootstrap + permutation + fold-wise selection")
        st = stability.run(out, log=lambda m, *ar: log.info(m, *ar))
        b, p, f = st["bootstrap"], st["permutation"], st["foldwise"]
        if b.get("applied"):
            top = b["selection_frequency"][str(a.k)]
            firm = [x for x, v in top.items() if v >= 0.9]
            log.info("   top-%d membership is firm (>=0.9) for %d of %d: %s",
                     a.k, len(firm), len(top), ", ".join(firm[:8]))
        if p.get("applied"):
            log.info("   permutation floor p95 = %.5f; %d of %d alarms clear it",
                     p["floor_p95"], p["n_above_p95"], p["n_alarms"])
        if f.get("applied"):
            log.info("   fold-wise top-5 vs whole record: mean Jaccard %.3f (min %.3f)",
                     f["mean_jaccard_top5_vs_whole"], f["min_jaccard_top5_vs_whole"])
        man["stages"]["A2_stability"] = {
            "bootstrap_replicates": b.get("replicates"),
            "permutation_replicates": p.get("replicates"),
            "permutation_floor_p95": p.get("floor_p95"),
            "n_above_floor": p.get("n_above_p95"),
            "mean_jaccard_top5_vs_whole": f.get("mean_jaccard_top5_vs_whole"),
            "min_jaccard_top5_vs_whole": f.get("min_jaccard_top5_vs_whole"),
            "selection_frequency": b.get("selection_frequency"),
            "secs": round(time.time() - t, 1),
        }

    # --- B/C windows + features ---------------------------------------------
    t = time.time()
    df, fmeta = windows.run(selected, a.window, a.levels, out)
    # the built table is authoritative: a refused or constant feature is not a node
    nodes = fmeta.get("variables") or windows.feature_nodes(selected)
    log.info("B/C windows   %d windows x %d variables (%.1fs)", len(df), len(nodes),
             time.time() - t)
    log.info("   state mixed in %.2f%% of windows | degenerate dur bins: %s",
             100 * fmeta["state_mixed_frac"],
             [x for x in selected if fmeta["cuts"][x].get("degenerate_dur")] or "none")
    cv = [fmeta["contingency"][x]["cramers_v"] for x in selected]
    log.info("   freq~dur Cramer's V  min %.2f  median %.2f  max %.2f", min(cv),
             float(np.median(cv)), max(cv))
    man["stages"]["BC_windows"] = {
        "n_windows": fmeta["n_windows"], "n_variables": len(nodes),
        "variables": nodes,
        "dropped_constant": fmeta.get("dropped_constant", []),
        "span_days": fmeta["span_days"], "state_mixed_frac": fmeta["state_mixed_frac"],
        "degenerate_dur": [x for x in selected if fmeta["cuts"][x].get("degenerate_dur")],
        "cramers_v": {"min": round(min(cv), 4), "median": round(float(np.median(cv)), 4),
                      "max": round(max(cv), 4)},
        "symptom_marginals": fmeta["symptom_marginals"],
        "secs": round(time.time() - t, 1),
    }

    # --- D intra -------------------------------------------------------------
    t = time.time()
    intra = wstructure.learn_intra(df, nodes)
    json.dump(intra, open(out / "intra.json", "w"), indent=1)
    log.info("D intra       %d edges (%d cross-alarm, %d forced within-alarm) (%.1fs)",
             intra["n_edges"], intra["n_cross_alarm"], intra["n_within_alarm"],
             time.time() - t)
    if intra["violated_forbidden"] or intra["missing_required"]:
        log.error("   CONSTRAINT VIOLATION violated=%s missing=%s",
                  intra["violated_forbidden"], intra["missing_required"])
    man["stages"]["D_intra"] = {kk: v for kk, v in intra.items()
                                if kk not in ("edges", "cross_alarm_edges")}
    man["stages"]["D_intra"]["secs"] = round(time.time() - t, 1)

    # --- E inter -------------------------------------------------------------
    t = time.time()
    if a.skip_inter:
        scr = horizon.lagk_parents(df, nodes, 1, a.levels, a.window)
        folded = horizon.fold_screen_edges(scr["edges"])
        persist = sorted({("state" if v.startswith(wstructure.STATE_PREFIX) else v)
                          for v in scr["persistence"]})
        inter = {"edges": [{"src": e["src"], "dst": e["dst"], "lag": 1,
                            "val": e["pcorr"], "lag_s": e["lag_s"]} for e in folded],
                 "self_loops": [{"src": v, "dst": v, "lag": 1,
                                 "val": scr["self_corr"].get(v, 0.0)}
                                for v in persist],
                 "nodes": nodes, "dropped_sparse": [], "window_s": a.window,
                 "method": "lag1_screen (PCMCI skipped)",
                 "lag_seconds": {"lag1": a.window},
                 "n_edges": len(folded), "n_self_loops": len(persist),
                 "n_cross_alarm": sum(1 for e in folded
                                      if wstructure.alarm_of(e["src"])
                                      and wstructure.alarm_of(e["dst"])
                                      and wstructure.alarm_of(e["src"]) != wstructure.alarm_of(e["dst"]))}
        log.info("E inter       SKIPPED PCMCI, using lag-1 screen: %d edges (%.1fs)",
                 inter["n_edges"], time.time() - t)
    else:
        inter = wstructure.learn_inter(df, nodes, a.levels, a.window)
        inter["method"] = "PCMCI/ParCorr"
        log.info("E inter       %d edges (%d cross-alarm), %d persistence, %d sparse dropped (%.1fs)",
                 inter["n_edges"], inter["n_cross_alarm"], inter["n_self_loops"],
                 len(inter["dropped_sparse"]), time.time() - t)
        log.info("   lag 1 = %gs ... lag %d = %gs", a.window, wconfig.TAU_MAX,
                 wconfig.TAU_MAX * a.window)
    json.dump(inter, open(out / "inter.json", "w"), indent=1)
    man["stages"]["E_inter"] = {kk: v for kk, v in inter.items()
                                if kk not in ("edges", "self_loops", "nodes")}
    man["stages"]["E_inter"]["secs"] = round(time.time() - t, 1)

    # --- F assemble ----------------------------------------------------------
    t = time.time()
    asm = wassemble.run(df, nodes, intra, inter, out)
    s = asm["summary"]
    log.info("F assemble    2-TBN %d nodes %d edges valid=%s (%.1fs)",
             s["n_nodes"], s["n_edges"], s["valid"], time.time() - t)
    log.info("   CPT occupancy %.2f%% (%d/%d cells), max in-degree %d%s",
             100 * s["cpt"]["overall_occupancy"], s["cpt"]["total_occupied"],
             s["cpt"]["total_cells"], s["cpt"]["max_parents"],
             "  <-- BELOW THRESHOLD" if s["cpt_below_threshold"] else "")
    man["stages"]["F_assemble"] = {kk: v for kk, v in s.items()
                                   if kk not in ("variables", "cross_alarm_inter_wired")}
    man["stages"]["F_assemble"]["secs"] = round(time.time() - t, 1)

    # --- G horizon -----------------------------------------------------------
    if not a.skip_horizon:
        t = time.time()
        direct = horizon.build_direct(df, nodes, intra, k_steps, a.levels, a.window)
        with open(out / f"dbn_direct_k{k_steps}.pkl", "wb") as fh:
            pickle.dump(direct["model"], fh)
        ds = direct["summary"]
        log.info("G horizon     direct lag-%d model (%gs ahead): %d cross edges, %d cross-alarm",
                 k_steps, ds["lag_s"], ds["n_cross_wired"], ds["n_cross_alarm"])

        it = horizon.Iterated(asm["model"], nodes)
        val = it.validate(df, k_steps, two_slice=asm["data"], levels=a.levels,
                          compare_factored=False if a.no_factored_check else None)
        log.info("   iterated (%s): clusters %s", val["method"], [len(c) for c in it.clusters])
        log.info("   k=1 MC vs exact VE %.4f vs 3se %.4f (%s)",
                 val["mc_step_checks"][0]["max_abs_dev"],
                 val["mc_step_checks"][0]["three_se"],
                 "OK" if val["mc_step_ok"] else "FAIL")
        if not val["mc_step_ok"]:
            log.error("   MC SAMPLER k=1 CHECK FAILED - the reported trajectory is not "
                      "trustworthy; this is a bug, not an approximation")
        if val["exact_step_ok"] is None:
            log.info("   k=1 factored check skipped: %s", val["exact_step_skipped"])
        else:
            log.info("   k=1 factored vs exact VE %.2e (%s)",
                     val["exact_step_checks"][0]["max_abs_dev"],
                     "OK" if val["exact_step_ok"] else "FAIL")
            if not val["exact_step_ok"]:
                log.error("   FACTORED k=1 CHECK FAILED - this is a bug, not an approximation")
        log.info("   at k=%d: MC drift from data %.4f%s", k_steps, val["mc_final_drift"],
                 f" | factored drift {val['factored_final_drift']:.4f}"
                 if val["factored_final_drift"] is not None else "")
        if "support_audit" in val:
            sa = val["support_audit"]
            log.info("   support audit: %.1f%% of rollout mass in unobserved CPT cells at k=%d"
                     " (step 1: %.1f%%)",
                     100 * sa["final_mean_off_support"], k_steps,
                     100 * sa["per_step"][0]["mean_off_support"])
        if "markov_order_audit" in val:
            mo = val["markov_order_audit"]
            log.info("   markov order: %d/%d variables fail the first-order test"
                     " (max |partial r(t,t+2 | t+1)| = %.3f vs 3se %.4f) -> %s",
                     mo["n_violating_first_order"], mo["n_variables_tested"],
                     mo["max_abs_partial"], mo["three_se"], mo["verdict"])

        traj = it.trajectory(df, k_steps)
        steps = [s2 for s2 in wconfig.HORIZON_REPORT_STEPS if s2 <= k_steps]
        if k_steps not in steps:
            steps.append(k_steps)
        trace = {str(s2): {v: {st: round(float(traj[s2 - 1][v][i]), 6)
                               for i, st in enumerate(it.states[v])}
                           for v in (wconfig.CONTEXT_NODES + wconfig.SYMPTOMS) if v in nodes}
                 for s2 in steps}
        hz = {"direct": ds, "iterated_validation": val, "trajectory": trace,
              "steps_reported": steps, "secs": round(time.time() - t, 1)}
        json.dump(jsonable(hz), open(out / "horizon.json", "w"), indent=1)
        man["stages"]["G_horizon"] = {
            "k": k_steps, "lag_s": ds["lag_s"],
            "direct_n_cross_wired": ds["n_cross_wired"],
            "direct_n_cross_alarm": ds["n_cross_alarm"],
            "direct_cpt_occupancy": ds["cpt"]["overall_occupancy"],
            "iterated_method": val["method"],
            "exact_step_ok": val["exact_step_ok"],
            "exact_step_skipped": val["exact_step_skipped"],
            "exact_step_max_dev": (val["exact_step_checks"][0]["max_abs_dev"]
                                   if val["exact_step_checks"] else None),
            "mc_step_ok": val["mc_step_ok"], "mc_3se": val["mc_3se"],
            "mc_final_drift": val["mc_final_drift"],
            "factored_final_drift": val["factored_final_drift"],
            "off_support_at_k": (val.get("support_audit") or {}).get("final_mean_off_support"),
            "markov_violations": (val.get("markov_order_audit") or {}).get(
                "n_violating_first_order"),
            "markov_max_partial": (val.get("markov_order_audit") or {}).get("max_abs_partial"),
            "markov_verdict": (val.get("markov_order_audit") or {}).get("verdict"),
            "clusters": [len(c) for c in it.clusters],
            "secs": round(time.time() - t, 1),
        }
        log.info("   horizon done (%.1fs)", time.time() - t)

    # --- H interact ----------------------------------------------------------
    t = time.time()
    inter_act = interact.run(df, selected, a.levels, intra, inter, out)
    log.info("H interact    %d structural alarm-pair edges, %d distinct pairs, %d ordered by precedence (%.1fs)",
             inter_act["structural"]["n_intra"] + inter_act["structural"]["n_inter"],
             inter_act["structural"]["n_distinct_alarm_pairs"],
             inter_act["n_ordered_pairs"], time.time() - t)
    top = inter_act["lift"]["1"][:3]
    for r in top:
        log.info("   lag-1 lift  %s -> %s  %.2fx (lower bound %.2fx, n=%d)",
                 r["src"], r["dst"], r["lift"], r["lift_lo"], r["n_src_active"])
    man["stages"]["H_interact"] = {
        "n_structural_intra": inter_act["structural"]["n_intra"],
        "n_structural_inter": inter_act["structural"]["n_inter"],
        "n_distinct_alarm_pairs": inter_act["structural"]["n_distinct_alarm_pairs"],
        "n_ordered_pairs": inter_act["n_ordered_pairs"],
        "top_lag1_lift": top,
        "secs": round(time.time() - t, 1),
    }

    # --- I evaluate ----------------------------------------------------------
    if not a.skip_eval:
        t = time.time()
        ev = wevaluate.run(df, nodes, a.levels, a.window, k_steps, out)
        log.info("I evaluate    single split + %d rolling-origin folds (%.1fs)",
                 ev["n_folds_run"], time.time() - t)
        if ev["n_folds_with_regime_shift"]:
            log.warning("   %d of %d splits straddle a regime change; see evaluation.json "
                        "audit -- read the fold spread, not any single number",
                        ev["n_folds_with_regime_shift"], len(ev["folds"]))
        aud = (ev["single_split"] or {}).get("audit", {})
        for spec, r in (aud.get("target_base_rates") or {}).items():
            if r.get("max_over_min") and r["max_over_min"] > 3:
                log.warning("   base rate of %s varies %.1fx across windows "
                            "(train %.3f / calib %.3f / test %.3f)",
                            spec, r["max_over_min"], r["train"], r["calib"], r["test"])
        for L, v in (aud.get("test_regimes_underrepresented_in_train") or {}).items():
            log.warning("   state=%s is %.1f%% of test but %.1f%% of train -- "
                        "the model is extrapolating there", L,
                        100 * v["test"], 100 * v["train"])

        log.info("   rolling-origin summary (mean [min..max] over %d folds):",
                 ev["n_folds_run"])
        for spec, per in ev["rolling_summary"].items():
            for lag, s in per.items():
                log.info("   %-18s %-6s AUC %.3f [%.3f..%.3f] sd %.3f  AP %.3f  "
                         "lift@10%% %.2fx  (persistence %.3f)  beats in %d/%d folds",
                         spec, lag, s["auc_mean"], s["auc_min"], s["auc_max"], s["auc_sd"],
                         s.get("ap_mean", float("nan")),
                         s.get("lift_top10_mean", float("nan")),
                         s["persistence_auc_mean"] or float("nan"),
                         s["beats_persistence_in_folds"], s["n_folds"])

        ss = ev["single_split"] or {}
        bad_cal = [f"{spec}/{lag}" for spec, rec in (ss.get("targets") or {}).items()
                   for lag, r in rec.items() if r.get("ece_improved") is False]
        if bad_cal:
            log.warning("   calibration did not transfer for %s -- report the RAW "
                        "probabilities", ", ".join(bad_cal))

        man["stages"]["I_evaluate"] = {
            "n_folds_run": ev["n_folds_run"],
            "n_folds_with_regime_shift": ev["n_folds_with_regime_shift"],
            "regime_shift": aud.get("regime_shift"),
            "worst_target_base_rate_ratio": aud.get("worst_target_ratio"),
            "test_regimes_underrepresented_in_train": list(
                (aud.get("test_regimes_underrepresented_in_train") or {}).keys()),
            "calibration_failed_for": bad_cal,
            "rolling_summary": ev["rolling_summary"],
            "single_split": {spec: {lag: {"auc": r["raw"]["auc"], "ap": r["raw"]["ap"],
                                          "lift_top10": r["raw"]["lift_top10"],
                                          "ece_raw": r["raw"]["ece"],
                                          "ece_calibrated": (r["calibrated"] or {}).get("ece"),
                                          "persistence_auc":
                                              r["baselines"]["persistence"]["auc"],
                                          "beats_persistence": r["beats_persistence"]}
                                    for lag, r in rec.items()}
                             for spec, rec in (ss.get("targets") or {}).items()},
            "secs": round(time.time() - t, 1),
        }

    # --- J manifest ----------------------------------------------------------
    man["total_secs"] = round(time.time() - t_start, 1)
    json.dump(jsonable(man), open(out / "manifest.json", "w"), indent=1)
    log.info("=" * 78)
    log.info("done in %.1fs -> %s", man["total_secs"], out)
    return man


if __name__ == "__main__":
    main()
