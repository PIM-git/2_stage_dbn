#!/usr/bin/env python3
"""Export fitted runs to JSON for the explorer page.

Reads the runs under a sweep directory and writes one JSON per run plus an
index.json, into a folder explorer.html can load.

A run can be exported for either structure learner. When both a screen sweep and
a PCMCI sweep are given, the PCMCI copies are namespaced `<tag>__pcmci` and every
payload carries `coord` (the shared hyperparameter point) and `learner`, so the
page can offer a screen/PCMCI switch at each coordinate. That switch is the point:
PCMCI roughly doubles the drawn inter-slice edges and barely moves the posteriors,
and a reader can only check that by flipping between them on the same node.

Paths default to this pipeline's own data directory, so the usual call is:

    python export_explorer.py

To include a second sweep that was run with full PCMCI:

    python export_explorer.py --pcmci data/wout_pcmci
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import wconfig
import wexport_models as W

ROOT = Path(__file__).resolve().parent


def _resolve(value: str | None, default: Path) -> Path:
    """Accept an absolute path or one relative to this pipeline's directory."""
    if value is None:
        return default
    p = Path(value).expanduser()
    return p if p.is_absolute() else (ROOT / p)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--screen", default=None,
                   help="sweep directory of lag-1 screen runs (default: data/wout)")
    p.add_argument("--pcmci", default=None,
                   help="sweep directory of full-PCMCI runs; omit to export the screen only")
    p.add_argument("--src", default=None,
                   help="the pipeline/ run these were built from (default: data/out/event_union)")
    p.add_argument("--out", default=None,
                   help="where to write the explorer payloads (default: data/explorer)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    screen = _resolve(a.screen, wconfig.WOUT_DIR)
    pcmci = _resolve(a.pcmci, None) if a.pcmci else None
    src = _resolve(a.src, wconfig.SRC_DIR)
    out = _resolve(a.out, ROOT / "data" / "explorer")

    for label, path in (("--src", src), ("--screen", screen)):
        if not path.exists():
            print(f"error: {label} not found: {path}", file=sys.stderr)
            return 2
    if pcmci and not pcmci.exists():
        print(f"error: --pcmci not found: {pcmci}", file=sys.stderr)
        return 2

    out.mkdir(parents=True, exist_ok=True)
    wconfig.SRC_DIR = src
    meta = W._alarm_meta(src)
    tmp = Path(tempfile.mkdtemp(prefix="explorer_"))

    sweeps = [("screen", screen)] + ([("pcmci", pcmci)] if pcmci else [])
    rows, failed = [], []
    for learner, base in sweeps:
        wconfig.WOUT_DIR = base
        tags = sorted(x.parent.name for x in base.glob("*/manifest.json"))
        print(f"\n=== {learner}: {len(tags)} runs from {base} ===", flush=True)
        for t in tags:
            name = t + ("" if learner == "screen" else "__pcmci")
            try:
                r = W.export_run(t, tmp, src, meta)
                d = json.loads((tmp / f"{t}.json").read_text())
                d.update(tag=name, learner=learner, coord=t)
                txt = json.dumps(d, separators=(",", ":"))
                (out / f"{name}.json").write_text(txt)
                (tmp / f"{t}.json").unlink()
                summary = d["stageSummary"]
                rows.append({"tag": name, "coord": t, "learner": learner, **r["hp"],
                             "bytes": len(txt), "nodes": r["nodes"], "models": r["models"],
                             "interEdges": summary["interEdges"],
                             "interCrossAlarm": summary["interCrossAlarm"],
                             "interMethod": summary["interMethod"],
                             "intraEdges": summary["intraEdges"],
                             "nWindows": d["nWindows"]})
                print(f"  {name:40s} {len(txt)/1024:7.0f} KB  {r['nodes']:2d} nodes  "
                      f"inter={summary['interEdges']:4d}  "
                      f"cpt-layout {'OK' if r['verify_ok'] else 'FAIL'}", flush=True)
                if not r["verify_ok"]:
                    failed.append(name)
            except Exception as exc:                              # noqa: BLE001
                print(f"  {name:40s} FAILED {type(exc).__name__}: {exc}", flush=True)
                failed.append(name)

    shutil.rmtree(tmp, ignore_errors=True)

    # coordinates carrying both learners are the ones where the toggle is offered
    by_coord: dict[str, dict] = {}
    for r in rows:
        by_coord.setdefault(r["coord"], {})[r["learner"]] = r["tag"]
    both = sorted(c for c, v in by_coord.items() if len(v) == 2)

    index = {
        "runs": rows,
        "byCoord": by_coord,
        "coordsWithBothLearners": both,
        "learners": {"screen": "lag-1 partial-correlation screen",
                     "pcmci": "PCMCI / ParCorr (full conditional-independence search)"},
        "grids": {"top_k": wconfig.TOP_K_GRID,
                  "feature_levels": wconfig.FEATURE_LEVELS_GRID,
                  "window_s": wconfig.WINDOW_S_GRID,
                  "influence_metric": wconfig.INFLUENCE_METRICS},
        "horizon_s": wconfig.HORIZON_S,
        "symptoms": wconfig.SYMPTOMS,
        "contextNodes": wconfig.CONTEXT_NODES,
        "symptomStates": [wconfig.SYMPTOM_STATE_NONE, wconfig.SYMPTOM_STATE_OK,
                          wconfig.SYMPTOM_STATE_HIGH],
    }
    (out / "index.json").write_text(json.dumps(index, separators=(",", ":")))

    total = sum(r["bytes"] for r in rows)
    print(f"\n{len(rows)} runs exported, {total/1024/1024:.2f} MB -> {out}")
    if both:
        print(f"coordinates with both learners: {len(both)}")
    if failed:
        print(f"FAILED / layout-check failures: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
