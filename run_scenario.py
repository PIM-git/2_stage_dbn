#!/usr/bin/env python3
"""Run one filtering scenario end to end and print the top-5 influential alarms.

    python3 run_scenario.py base
    python3 run_scenario.py info_prod   --drop-type-during-state INFORMATION:Producing
    python3 run_scenario.py no_info     --drop-types INFORMATION
    python3 run_scenario.py no_info_d5  --drop-types INFORMATION --min-episode-s 5

    python3 run_scenario.py --compare          # table of every scenario run so far

Chains pipeline -> pipeline_v2 so both see the same filtered data. Results for a scenario
called NAME end up in pipeline/data/out/NAME and pipeline_v2/data/wout/NAME.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
P1, P2 = ROOT / "pipeline", ROOT / "pipeline_v2"
FILTER_FLAGS = {"--drop-types", "--drop-type-during-state", "--min-episode-s"}


def sh(cmd, cwd):
    print(f"\n$ {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode:
        sys.exit(f"failed: {' '.join(cmd)}")


def top5(name):
    f = P2 / "data" / "wout" / name / "influence.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f).sort_values("posterior_shift", ascending=False).head(5)
    return d[["alarm", "posterior_shift", "n_active_slices", "low_support"]].reset_index(drop=True)


def run(name, flags, k, window, levels, full_pcmci):
    sh([sys.executable, "run_pipeline.py", "--mode", "event", "--tag", name] + flags, P1)

    src = P1 / "data" / "out" / name
    dst = P2 / "data" / "out" / "event_union"
    if not src.exists():
        sys.exit(f"pipeline produced no {src}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)
    print(f"\ncopied {src.name} -> pipeline_v2/data/out/event_union")

    cmd = [sys.executable, "run_wpipeline.py", "--k", str(k), "--levels", str(levels),
           "--window", str(window), "--metric", "posterior_shift", "--tag", name]
    if not full_pcmci:
        cmd.append("--skip-inter")
    sh(cmd, P2)

    t = top5(name)
    print(f"\n=== {name}: top 5 by posterior shift ===")
    print("no influence.csv produced" if t is None else t.to_string())


def compare():
    rows = []
    for d in sorted((P2 / "data" / "wout").glob("*/influence.csv")):
        name = d.parent.name
        t = top5(name)
        if t is None:
            continue
        for i, r in t.iterrows():
            rows.append({"scenario": name, "rank": i + 1, "alarm": r["alarm"],
                         "shift": round(r["posterior_shift"], 3),
                         "slices": int(r["n_active_slices"]),
                         "low_support": bool(r["low_support"])})
    if not rows:
        sys.exit("no scenarios found - run some first")
    df = pd.DataFrame(rows)
    print(df.pivot(index="rank", columns="scenario", values="alarm").to_string())
    print()
    out = ROOT / "scenario_comparison.csv"
    df.to_csv(out, index=False)
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", help="scenario name, used as the output tag")
    ap.add_argument("--compare", action="store_true", help="tabulate scenarios already run")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--window", type=float, default=60)
    ap.add_argument("--levels", type=int, default=3)
    ap.add_argument("--full-pcmci", action="store_true",
                    help="use PCMCI for across-window structure (slow; default is the screen)")
    a, rest = ap.parse_known_args()

    if a.compare:
        return compare()
    if not a.name:
        ap.error("give a scenario name, or --compare")

    bad = [x for x in rest if x.startswith("--") and x not in FILTER_FLAGS]
    if bad:
        ap.error(f"unknown flag(s): {bad}. Filter flags are {sorted(FILTER_FLAGS)}")
    run(a.name, rest, a.k, a.window, a.levels, a.full_pcmci)


if __name__ == "__main__":
    main()
