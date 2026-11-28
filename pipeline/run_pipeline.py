"""Run the full ReMAIntAIn DBN pipeline (SEMA3, data-driven, no external dictionary).

    python run_pipeline.py                        # uses config.py as-is
    python run_pipeline.py --mode event           # alarm-duration slices
    python run_pipeline.py --mode fixed           # original 15/30/60 s grid
    python run_pipeline.py --criterion intensity  # frequency|intensity|f1|relevance|composite
    python run_pipeline.py --tag run1             # copy results to data/out/run1/

Each stage is also importable and runnable on its own (python -m dbn.<stage>).
"""
from __future__ import annotations
import argparse, shutil, time

import config
from dbn import (common, ingest, variables, slices, intra, inter, assemble, regimes,
                 validate, report, infer, evaluate)
from dbn.common import log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fixed", "event"], default=None)
    ap.add_argument("--criterion", choices=config.CRITERIA + config.DERIVED_CRITERIA, default=None)
    ap.add_argument("--tag", default=None, help="also copy data/out/* into data/out/<tag>/")
    ap.add_argument("--reuse-ingest", action="store_true", help="skip Stage 1, read existing parquet")
    ap.add_argument("--skip-eval", action="store_true", help="skip Stage 12 (it re-learns on the train split)")
    ap.add_argument("--drop-types", default=None,
                    help="comma-separated message types to drop entirely, e.g. INFORMATION,WARNING")
    ap.add_argument("--drop-type-during-state", default=None, metavar="TYPE:STATE",
                    help="drop episodes of TYPE only while the machine is in STATE, "
                         "e.g. INFORMATION:Producing")
    ap.add_argument("--min-episode-s", type=float, default=None,
                    help="drop alarm episodes shorter than this many seconds")
    a = ap.parse_args()
    if a.mode:
        config.SLICING_MODE = a.mode
    if a.criterion:
        config.SELECTION_CRITERION = a.criterion
    if a.drop_types:
        config.DROP_MESSAGE_TYPES = [s.strip().upper() for s in a.drop_types.split(",") if s.strip()]
    if a.drop_type_during_state:
        ty, _, stt = a.drop_type_during_state.partition(":")
        if not stt:
            ap.error("--drop-type-during-state needs the form TYPE:STATE, e.g. INFORMATION:Producing")
        config.DROP_TYPE_DURING_STATE = (ty.strip().upper(), stt.strip())
    if a.min_episode_s is not None:
        config.MIN_EPISODE_S = a.min_episode_s
    if a.reuse_ingest and (a.drop_types or a.drop_type_during_state or a.min_episode_s):
        ap.error("--reuse-ingest skips the prefilter; drop the reuse flag when filtering")

    common.setup_logging()
    common.ensure_dirs()
    t0 = time.time()
    log.info("=== slicing=%s  criterion=%s ===", config.SLICING_MODE, config.SELECTION_CRITERION)

    if a.reuse_ingest:
        import pandas as pd
        log.info("STAGE 1  ingest (reused)")
        tables = {k: pd.read_parquet(config.OUT_DIR / f"{k}.parquet")
                  for k in ["alarms", "states", "qty", "meas", "cycles"]}
    else:
        log.info("STAGE 1  ingest & repair");            tables = ingest.run()
    log.info("STAGE 3  variable selection");             vs = variables.run(tables)
    log.info("STAGE 4  time slices");                    sl = slices.run(tables, vs)
    log.info("STAGE 5  intra-slice structure");          it = intra.run(sl, vs)
    log.info("STAGE 6  inter-slice structure");          itr = inter.run(sl, vs)
    log.info("STAGE 7  assemble 2-TBN + CPTs");          assemble.run(sl, it, itr, vs)
    log.info("STAGE 8  regime segmentation");            rg = regimes.run(sl, vs)
    log.info("STAGE 9  validation");                     validate.run(it, itr, rg, sl)
    log.info("STAGE 10 parent/child report");            report.run(sl, itr, vs)
    log.info("STAGE 11 inference / diagnostic queries");  infer.run(sl, vs)
    if not a.skip_eval:
        log.info("STAGE 12 held-out temporal evaluation"); evaluate.run(tables)

    if a.tag:
        d = config.OUT_DIR / a.tag
        d.mkdir(parents=True, exist_ok=True)
        for p in config.OUT_DIR.glob("*"):
            if p.is_file():
                shutil.copy2(p, d / p.name)
        log.info("results copied to %s", d)

    log.info("pipeline complete in %.0fs -> %s", time.time() - t0, config.OUT_DIR)


if __name__ == "__main__":
    main()
