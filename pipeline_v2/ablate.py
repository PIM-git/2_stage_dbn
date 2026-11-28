#!/usr/bin/env python3
"""Does each enhancement earn its place? Four runs, one knob at a time.

Adding a feature and reporting that the pipeline still works is not evidence. The
only honest test of `age` and of de-chattering is to turn each off and measure what
changes, on the same source run, same K, same window, same folds.

    python3 ablate.py                  # all four cells
    python3 ablate.py --collect        # table from whatever has finished

Cells:
    base        no de-chatter, no age      <- should reproduce the published run
    chatter     de-chatter only
    age         age feature only
    both        de-chatter + age           <- the enhanced pipeline
"""
from __future__ import annotations
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import wconfig

CELLS = {
    "base":    {"CHATTER_ENABLED": False, "AGE_ENABLED": False},
    "chatter": {"CHATTER_ENABLED": True,  "AGE_ENABLED": False},
    "age":     {"CHATTER_ENABLED": False, "AGE_ENABLED": True},
    "both":    {"CHATTER_ENABLED": True,  "AGE_ENABLED": True},
}
K, LEVELS, WINDOW, METRIC = 10, 3, 60.0, "posterior_shift"


def reset_logging() -> None:
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)


def collect() -> None:
    rows = []
    for name in CELLS:
        mf = wconfig.WOUT_DIR / f"ablate_{name}" / "manifest.json"
        if not mf.exists():
            continue
        m = json.load(open(mf))
        st, ev = m["stages"], m["stages"].get("I_evaluate", {})
        roll = ev.get("rolling_summary", {})
        g = st.get("G_horizon", {})
        r = {"cell": name,
             "vars": st["BC_windows"]["n_variables"],
             "intra": st["D_intra"]["n_edges"],
             "inter": st["E_inter"]["n_edges"],
             "cpt_occ": round(st["F_assemble"]["cpt"]["overall_occupancy"], 4),
             "mc_drift": g.get("mc_final_drift"),
             "markov_fail": g.get("markov_violations"),
             "secs": m.get("total_secs")}
        for spec, per in roll.items():
            tag = spec.replace("=", "").replace("_high", "").replace("state", "st")
            for lag, v in per.items():
                lab = "lag1" if lag == "lag1" else "hz"
                r[f"{tag}_{lab}"] = round(v.get("auc_mean", float("nan")), 4)
        rows.append(r)
    if not rows:
        print("nothing collected yet")
        return
    import pandas as pd
    df = pd.DataFrame(rows).set_index("cell")
    order = [c for c in ("base", "chatter", "age", "both") if c in df.index]
    df = df.loc[order]
    df.to_csv(wconfig.WOUT_DIR / "ablation.csv")
    print(df.to_string())
    print(f"\n-> {wconfig.WOUT_DIR / 'ablation.csv'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--only", default=None, help="run one cell by name")
    a = ap.parse_args(argv)
    if a.collect:
        collect()
        return 0

    import run_wpipeline
    cells = {a.only: CELLS[a.only]} if a.only else CELLS
    for name, flags in cells.items():
        tag = f"ablate_{name}"
        if (wconfig.WOUT_DIR / tag / "manifest.json").exists():
            print(f"[{name}] already done, skipping", flush=True)
            continue
        for k, v in flags.items():
            setattr(wconfig, k, v)
        print(f"\n[{name}] chatter={flags['CHATTER_ENABLED']} "
              f"age={flags['AGE_ENABLED']}", flush=True)
        reset_logging()
        t = time.time()
        try:
            run_wpipeline.main(["--k", str(K), "--levels", str(LEVELS),
                                "--window", str(WINDOW), "--metric", METRIC,
                                "--tag", tag, "--skip-inter", "--no-factored-check"])
            print(f"[{name}] ok {time.time()-t:.0f}s", flush=True)
        except Exception as exc:                                  # noqa: BLE001
            print(f"[{name}] FAILED {type(exc).__name__}: {exc}", flush=True)
    collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
