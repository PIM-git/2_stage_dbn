#!/usr/bin/env python3
"""Export every fitted windowed-DBN run to JSON for the interactive explorer.

One file per run, written to data/wout/export/<tag>.json, plus an index.json
listing the configurations so the page can offer them as hyperparameter choices.

Each file carries what the browser needs to do exact inference by itself: the node
set with its states, the parent lists in CPT axis order, and the flattened CPT
values. It also carries what the page needs to EXPLAIN a node rather than just
draw it -- the PLC alarm text behind a merged family, which codes it covers, the
feature's meaning, and the data marginal each prior should be read against.

TWO MODELS PER RUN. The lag-1 transition model answers "one window ahead"; the
direct lag-k model answers "ten minutes ahead" and is a separately fitted network,
not an unrolling of the first. Carrying both is the point: the horizon story in
this project is that those two are different models and the second is the one to
believe, which a reader can only check by switching between them.

The CPT axis convention (pgmpy's `.values` is shaped (card[node], card[parent_0],
...) in `cpd.variables` order) is verified against the slice table on every run
rather than assumed, because every probability the page shows depends on it.
"""
from __future__ import annotations
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import wconfig
from wdbn import exact, horizon, windows, wstructure
from wdbn.wstructure import alarm_of, split_node

ROUND = 6          # CPT precision; 1e-6 is far below any probability the page shows


def _alarm_meta(src_dir: Path) -> dict:
    """PLC text and member codes per merged alarm family, from the source run."""
    varset = json.load(open(src_dir / "varset.json"))
    scores = pd.read_parquet(src_dir / "code_scores.parquet")
    by_code = scores.set_index(scores["code"].astype(str))
    out = {}
    for nd in varset["alarm_nodes"]:
        mem = [str(m) for m in nd["members"] if str(m) in by_code.index]
        sub = by_code.loc[mem] if mem else None
        best = str(sub["composite"].idxmax()) if sub is not None and len(sub) else ""
        out[nd["name"]] = {
            "family": nd["family"],
            "codes": [str(m) for m in nd["members"]],
            "text": str(sub.loc[best, "text"]) if best else "",
            "atype": str(sub.loc[best, "atype"]) if best else "",
            "events": int(sub["events"].sum()) if sub is not None and len(sub) else 0,
        }
    return out


def _kind(base: str) -> str:
    if base in wconfig.SYMPTOMS:
        return "symptom"
    if base in wconfig.CONTEXT_NODES:
        return "state"
    return "alarm"


def export_model(model, nodes: list[str], tag_slice=("@t0", "@t1")) -> dict:
    """Node records with states, parents in axis order, and flattened CPTs."""
    out = []
    for n in model.nodes():
        cpd = model.get_cpds(n)
        f = exact.from_cpd(cpd)
        parents = [p for p in f.vars if p != n]
        # reorder axes to (node, *parents) so the flattening is unambiguous
        order = [f.vars.index(n)] + [f.vars.index(p) for p in parents]
        arr = np.transpose(f.values, order)
        base, _, slc = n.rpartition("@")
        a, feat = split_node(base)
        out.append({
            "id": n,
            "base": base,
            "slice": slc,
            "kind": _kind(base),
            "alarm": a,
            "feature": feat,
            "states": [str(s) for s in cpd.state_names[n]],
            "parents": parents,
            "parentCards": [len(cpd.state_names[p]) for p in parents],
            "cpt": [round(float(x), ROUND) for x in arr.ravel()],
        })
    return out


def verify_cpt_layout(model, data: pd.DataFrame, max_nodes: int = 8) -> dict:
    """Empirically confirm the CPT axis convention on this run's own data.

    Every probability the explorer renders is read out of these arrays, so a wrong
    axis order would be silently wrong everywhere. Checked on nodes with a small
    parent set, where the data has enough rows per configuration for BDeu
    smoothing to be a small perturbation.
    """
    cands = [n for n in model.nodes()
             if 1 <= len([p for p in model.get_cpds(n).variables if p != n]) <= 2]
    checked, matched, worst = 0, 0, 0.0
    for n in cands[:max_nodes]:
        r = exact.check_cpd_layout(model, data, n)
        if r.get("checked"):
            checked += r["checked"]
            matched += r["matched"]
            worst = max(worst, r["max_abs_dev"])
    return {"configurations_checked": checked, "matched": matched,
            "max_abs_dev": round(worst, 5),
            "ok": bool(checked == 0 or matched / max(checked, 1) >= 0.85)}


def edge_records(model, intra: dict, inter: dict) -> list[dict]:
    """Edges typed as intra / inter / persistence, carrying strength and lag."""
    intra_pairs = {(u, v) for u, v in (tuple(e) for e in intra["edges"])}
    inter_by_pair = {}
    for e in inter.get("edges", []):
        k = (e["src"], e["dst"])
        if abs(e["val"]) > abs(inter_by_pair.get(k, {"val": 0.0})["val"]):
            inter_by_pair[k] = e

    out = []
    for u, v in model.edges():
        ub, _, us = u.rpartition("@")
        vb, _, vs = v.rpartition("@")
        if us == vs:
            rec = {"from": u, "to": v, "type": "intra"}
            rec["forced"] = bool(alarm_of(ub) and alarm_of(ub) == alarm_of(vb))
        elif ub == vb:
            rec = {"from": u, "to": v, "type": "persistence"}
        else:
            e = inter_by_pair.get((ub, vb))
            rec = {"from": u, "to": v, "type": "inter",
                   "val": e["val"] if e else None,
                   "lag": e.get("lag") if e else None,
                   "lagS": e.get("lag_s") if e else None,
                   "level": e.get("level") if e else None}
        out.append(rec)
    return out


def data_marginals(df: pd.DataFrame, nodes: list[str], model) -> dict:
    """What each variable actually does in the data, for the tick on each bar."""
    out = {}
    for v in nodes:
        n0 = f"{v}@t0"
        if n0 not in model.nodes():
            continue
        states = [str(s) for s in model.get_cpds(n0).state_names[n0]]
        vc = df[v].astype(str).value_counts(normalize=True)
        out[v] = [round(float(vc.get(s, 0.0)), ROUND) for s in states]
    return out


def sample_windows(df: pd.DataFrame, nodes: list[str], n_each: int = 2) -> list[dict]:
    """A handful of real observed windows, for loading as a complete scenario.

    Pinning every t0 variable is not only the most informative thing a reader can
    do, it is also the regime the pipeline itself queries in: with a full window
    observed, every t0 factor collapses to a point mass and the whole network
    answers in milliseconds, where an unconditioned marginal on these models can
    exceed any sane factor budget. Windows are chosen to span the regimes that
    matter rather than taken from the front of the record.
    """
    picks: list[dict] = []
    seen: set[int] = set()

    def take(mask, label):
        idx = np.flatnonzero(mask.to_numpy())
        if not len(idx):
            return
        # spread the picks across the record instead of clustering at the start
        for i in np.unique(np.linspace(0, len(idx) - 1, n_each).round().astype(int)):
            r = int(idx[i])
            if r in seen:
                continue
            seen.add(r)
            picks.append({
                "label": label,
                "t": str(df["t"].iloc[r]),
                "values": {v: str(df[v].iloc[r]) for v in nodes},
            })

    st = df["state"].astype(str)
    take(st == "Producing", "producing")
    take(st == "Fault", "fault")
    if "scrap" in df.columns:
        take(df["scrap"].astype(str) == wconfig.SYMPTOM_STATE_HIGH, "scrap high")
    if "cycle_slow" in df.columns:
        take(df["cycle_slow"].astype(str) == wconfig.SYMPTOM_STATE_HIGH, "slow cycles")
    take(st == "StartUp", "startup")
    return picks


def _influence_rows(run_dir: Path, selected: list[str]) -> list[dict]:
    """Per-alarm influence scores for the explorer, in stage-A order."""
    f = run_dir / "influence.csv"
    if not f.exists():
        return []
    cols = ["alarm", "best_code", "text", "posterior_shift", "composite", "structural",
            "n_active_slices", "low_support", "events"]
    df = pd.read_csv(f)
    keep = [c for c in cols if c in df.columns]
    df = df[df["alarm"].isin(selected)][keep]
    return json.loads(df.to_json(orient="records"))


def export_run(tag: str, out_dir: Path, src_dir: Path, meta: dict) -> dict:
    d = wconfig.WOUT_DIR / tag
    man = json.load(open(d / "manifest.json"))
    hp = man["hyperparameters"]
    sel = man["stages"]["A_influence"]["selected"]
    df = pd.read_parquet(d / "windows.parquet")
    # feature_nodes() lists every node the config asks for; the run itself drops
    # any that came out constant (stage B/C records them as dropped_constant), so
    # export only what the window table actually holds.
    nodes = [n for n in windows.feature_nodes(sel) if n in df.columns]
    intra = json.load(open(d / "intra.json"))
    inter = json.load(open(d / "inter.json"))
    feats = json.load(open(d / "features.json"))
    interact = json.load(open(d / "interaction.json"))
    k = hp["horizon_steps"]

    with open(d / "dbn_2tbn.pkl", "rb") as fh:
        m1 = pickle.load(fh)
    pair1 = pd.concat([df[nodes].astype(str).iloc[:-1].add_suffix("@t0").reset_index(drop=True),
                       df[nodes].astype(str).iloc[1:].add_suffix("@t1").reset_index(drop=True)],
                      axis=1)

    payload = {
        "tag": tag,
        "hyperparameters": hp,
        "selected": sel,
        "variables": nodes,
        "alarmMeta": {a: meta[a] for a in sel if a in meta},
        # the three influence measures per alarm, so the page can rank by any of them
        "influence": _influence_rows(d, sel),
        "featureCuts": {a: feats["cuts"].get(a, {}) for a in sel},
        "contingency": {a: feats["contingency"].get(a, {}) for a in sel},
        "stateLevels": feats["state_levels"],
        "nWindows": feats["n_windows"],
        "spanDays": feats["span_days"],
        "stateMixedFrac": feats["state_mixed_frac"],
        "dataMarginals": data_marginals(df, nodes, m1),
        "sampleWindows": sample_windows(df, nodes),
        "models": {},
        "interaction": {
            "activity": interact["activity"],
            "precedence": interact["precedence"],
            "liftLag0": interact["lift"].get("0", [])[:30],
            "liftLag1": interact["lift"].get("1", [])[:30],
            "structural": {kk: interact["structural"][kk]
                           for kk in ("n_intra", "n_inter", "n_distinct_alarm_pairs")},
            "nOrdered": interact["n_ordered_pairs"],
        },
        "stageSummary": {
            "intraEdges": man["stages"]["D_intra"]["n_edges"],
            "intraCrossAlarm": man["stages"]["D_intra"]["n_cross_alarm"],
            "interEdges": man["stages"]["E_inter"]["n_edges"],
            "interCrossAlarm": man["stages"]["E_inter"].get("n_cross_alarm"),
            "interMethod": man["stages"]["E_inter"].get("method"),
            "cptOccupancy": man["stages"]["F_assemble"]["cpt"]["overall_occupancy"],
            "maxInDegree": man["stages"]["F_assemble"]["cpt"]["max_parents"],
            "cramersV": man["stages"]["BC_windows"]["cramers_v"],
        },
    }

    g = man["stages"].get("G_horizon", {})
    payload["horizonDiag"] = {
        "k": g.get("k"), "lagS": g.get("lag_s"),
        "mcFinalDrift": g.get("mc_final_drift"),
        "offSupport": g.get("off_support_at_k"),
        "markovViolations": g.get("markov_violations"),
        "markovMaxPartial": g.get("markov_max_partial"),
    }
    ev = man["stages"].get("I_evaluate", {})
    payload["evaluation"] = {
        "rolling": ev.get("rolling_summary", {}),
        "regimeShift": ev.get("regime_shift"),
        "calibrationFailedFor": ev.get("calibration_failed_for", []),
    }

    payload["models"]["lag1"] = {
        "label": f"one window ahead ({hp['window_s']:g}s)",
        "nodes": export_model(m1, nodes),
        "edges": edge_records(m1, intra, inter),
        "verify": verify_cpt_layout(m1, pair1),
    }

    dk = d / f"dbn_direct_k{k}.pkl"
    if dk.exists():
        with open(dk, "rb") as fh:
            mk = pickle.load(fh)
        pairk = horizon.pairs_at_lag(df, nodes, k)
        hz = json.load(open(d / "horizon.json"))
        scr = {}
        for e in hz["direct"].get("screen_top", []):
            key = (e["src"], e["dst"])
            if abs(e["pcorr"]) > abs(scr.get(key, {"pcorr": 0})["pcorr"]):
                scr[key] = e
        fake_inter = {"edges": [{"src": s, "dst": t, "val": e["pcorr"],
                                 "lag": e["lag"], "lag_s": e["lag_s"]}
                                for (s, t), e in scr.items()]}
        payload["models"]["horizon"] = {
            "label": f"{k * hp['window_s']:g}s ahead ({k} steps)",
            "nodes": export_model(mk, nodes),
            "edges": edge_records(mk, intra, fake_inter),
            "verify": verify_cpt_layout(mk, pairk),
        }

    p = out_dir / f"{tag}.json"
    txt = json.dumps(payload, separators=(",", ":"))
    p.write_text(txt)
    return {"tag": tag, "bytes": len(txt),
            "hp": hp,
            "nodes": len(payload["models"]["lag1"]["nodes"]),
            "models": list(payload["models"]),
            "verify_ok": all(v["verify"]["ok"] for v in payload["models"].values()),
            "verify_dev": max(v["verify"]["max_abs_dev"] for v in payload["models"].values())}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(wconfig.WOUT_DIR / "export"))
    p.add_argument("--tag", default=None, help="export only this run")
    a = p.parse_args(argv)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = _alarm_meta(wconfig.SRC_DIR)

    tags = ([a.tag] if a.tag else
            sorted(x.parent.name for x in wconfig.WOUT_DIR.glob("*/manifest.json")))
    rows = []
    for t in tags:
        try:
            r = export_run(t, out_dir, wconfig.SRC_DIR, meta)
            rows.append(r)
            print(f"  {t:32s} {r['bytes']/1024:7.0f} KB  {r['nodes']:2d} nodes  "
                  f"{','.join(r['models']):14s} cpt-layout {'OK' if r['verify_ok'] else 'FAIL'}"
                  f" (dev {r['verify_dev']})", flush=True)
        except Exception as exc:                                # noqa: BLE001
            print(f"  {t:32s} FAILED {type(exc).__name__}: {exc}", flush=True)

    index = {
        "runs": [{"tag": r["tag"], **r["hp"], "bytes": r["bytes"],
                  "nodes": r["nodes"], "models": r["models"]} for r in rows],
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
    (out_dir / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    total = sum(r["bytes"] for r in rows)
    bad = [r["tag"] for r in rows if not r["verify_ok"]]
    print(f"\n{len(rows)} runs exported, {total/1024/1024:.2f} MB total -> {out_dir}")
    if bad:
        print(f"CPT LAYOUT CHECK FAILED for: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
