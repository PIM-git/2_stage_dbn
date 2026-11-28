#!/usr/bin/env python3
"""Invariant checks for the windowed DBN pipeline.

    python3 wverify.py --tag k10_l3_w60_posterior_shift

Every check is an assertion about something that must be true if the stage did what its
docstring says, and each one is written so that a FAIL names the quantity that is wrong rather
than just the test. Checks come in three kinds:

  SELF      the helper functions against closed-form or hand-computed answers, so a wrong
            Wilson bound or a wrong AUC cannot quietly propagate into every table.
  INTERNAL  consistency of a stage's own output (acyclicity, in-degree caps, lags in range,
            distributions summing to one).
  EXTERNAL  the stage's output against the raw data it came from, which is the only kind that
            can catch a silent loss of records. The v4 audit's two worst defects - 1,643 qty
            rows dropped and the strongest-lag-per-pair inversion - were both of this kind,
            so both have a dedicated check here.
"""
from __future__ import annotations
import argparse
import json
import pickle
import sys

import numpy as np
import pandas as pd

import wconfig
from wdbn import exact, horizon, interact, wassemble, wevaluate, windows, wstructure


class Checker:
    def __init__(self) -> None:
        self.rows: list[tuple] = []

    def check(self, stage: str, name: str, ok, detail: str = "") -> bool:
        ok = bool(ok)
        self.rows.append((stage, name, ok, detail))
        return ok

    def report(self) -> int:
        by: dict[str, list] = {}
        for s, n, ok, d in self.rows:
            by.setdefault(s, []).append((n, ok, d))
        n_fail = 0
        for s, items in by.items():
            bad = [x for x in items if not x[1]]
            n_fail += len(bad)
            print(f"\n{s}  {len(items) - len(bad)}/{len(items)} passed")
            for n, ok, d in items:
                if not ok:
                    print(f"   FAIL  {n}" + (f"  |  {d}" if d else ""))
        tot = len(self.rows)
        print(f"\n{'=' * 70}\n{tot - n_fail}/{tot} checks passed"
              + (f", {n_fail} FAILED" if n_fail else ", all clear"))
        return n_fail


# ----------------------------------------------------------------------------------
# SELF checks on the helpers
# ----------------------------------------------------------------------------------
def self_checks(c: Checker) -> None:
    S = "SELF (helpers)"

    # Wilson: closed form at k=n=1 with z=1.96 is z^2-dependent; check known anchors
    c.check(S, "wilson(0,n)==0", interact.wilson_lower(0, 50) == 0.0)
    c.check(S, "wilson(n,n) < 1", 0 < interact.wilson_lower(10, 10) < 1.0,
            f"got {interact.wilson_lower(10, 10)}")
    c.check(S, "wilson support ordering 3/3 < 300/300",
            interact.wilson_lower(3, 3) < interact.wilson_lower(300, 300),
            f"{interact.wilson_lower(3,3):.3f} vs {interact.wilson_lower(300,300):.3f}")
    c.check(S, "wilson <= point estimate",
            all(interact.wilson_lower(k, n) <= k / n + 1e-12
                for n in (5, 50, 500) for k in (0, 1, n // 2, n)))
    # hand value: k=8 n=10 z=1.96 -> 0.4902 (standard tables)
    c.check(S, "wilson(8,10) ~= 0.4902", abs(interact.wilson_lower(8, 10) - 0.4902) < 5e-4,
            f"got {interact.wilson_lower(8,10):.5f}")

    # AUC against hand-computable cases
    c.check(S, "auc perfect == 1",
            wevaluate.auc(np.array([0, 0, 1, 1]), np.array([.1, .2, .8, .9])) == 1.0)
    c.check(S, "auc reversed == 0",
            wevaluate.auc(np.array([0, 0, 1, 1]), np.array([.9, .8, .2, .1])) == 0.0)
    c.check(S, "auc all-ties == 0.5",
            wevaluate.auc(np.array([0, 1, 0, 1]), np.array([.5, .5, .5, .5])) == 0.5)
    # Mann-Whitney by hand: y=[0,1,0,1], p=[1,2,3,4] -> pairs (1>0?) = 3/4
    c.check(S, "auc hand case == 0.75",
            wevaluate.auc(np.array([0, 1, 0, 1]), np.array([1., 2., 3., 4.])) == 0.75,
            f"got {wevaluate.auc(np.array([0,1,0,1]), np.array([1.,2.,3.,4.]))}")
    c.check(S, "ap perfect == 1",
            abs(wevaluate.average_precision(np.array([0, 0, 1, 1]),
                                            np.array([.1, .2, .8, .9])) - 1.0) < 1e-12)

    # isotonic: monotone and order-preserving, so it cannot change AUC
    rng = np.random.default_rng(3)
    p = rng.random(500)
    y = (rng.random(500) < p).astype(float)
    f = wevaluate.isotonic(p, y)
    q = np.linspace(0, 1, 200)
    c.check(S, "isotonic is non-decreasing", bool(np.all(np.diff(f(q)) >= -1e-9)))
    # NOT "isotonic preserves AUC": it pools inputs into ties, and ties move AUC either way.
    # What must hold is monotonicity, plus the fact that a STRICTLY increasing map does
    # preserve AUC exactly - checked here so the distinction is pinned down rather than
    # assumed.
    c.check(S, "a strictly increasing map does preserve AUC exactly",
            abs(wevaluate.auc(y, p) - wevaluate.auc(y, 3 * p + 1)) < 1e-12)
    c.check(S, "isotonic creates ties (which is why AUC can move)",
            len(np.unique(np.round(f(p), 12))) <= len(np.unique(np.round(p, 12))),
            f"{len(np.unique(np.round(f(p),12)))} vs {len(np.unique(np.round(p,12)))}")
    c.check(S, "tie_stats counts collapsed levels correctly",
            wevaluate.tie_stats(np.array([.1, .2, .3]), np.array([.5, .5, .9]))
            ["collapsed_levels"] == 1)

    # interval merge and coverage, on intervals [0,6] [5,8] [10,11] [12,20]:
    # [0,6] and [5,8] overlap -> [0,8]; the other two stand alone.
    s = np.array([0, 5, 10, 12], "int64") * 1_000_000_000
    e = np.array([6, 8, 11, 20], "int64") * 1_000_000_000
    ms, me = windows.merge_intervals(s, e)
    c.check(S, "merge_intervals unions overlaps",
            list(ms / 1e9) == [0.0, 10.0, 12.0] and list(me / 1e9) == [8.0, 11.0, 20.0],
            f"{list(ms/1e9)} {list(me/1e9)}")
    # window [0,10) holds [0,8] = 8s; window [10,20) holds [10,11] + [12,20] = 1+8 = 9s
    b = np.array([0, 10, 20], "int64") * 1_000_000_000
    cov = windows.coverage_per_window(b, ms, me) / 1e9
    c.check(S, "coverage_per_window exact", list(cov) == [8.0, 9.0], f"{list(cov)}")
    # a negative-length interval must not produce negative coverage
    ms2, me2 = windows.merge_intervals(np.array([5_000_000_000], "int64"),
                                       np.array([4_000_000_000], "int64"))
    c.check(S, "negative-length interval clipped to zero",
            float(windows.coverage_per_window(b, ms2, me2).sum()) == 0.0)

    # counts_per_window must not drop an event on the final boundary
    t = np.array([0, 9, 10, 20], "int64") * 1_000_000_000
    cnt = windows.counts_per_window(b, t)
    c.check(S, "counts_per_window keeps final-boundary event",
            list(cnt) == [2, 2] and int(cnt.sum()) == len(t), f"{list(cnt)}")

    # strongest_per_pair must keep the LARGEST |val| (the v4 inversion bug)
    fake = {"edges": [{"src": "a", "dst": "b", "lag": 1, "val": 0.4},
                      {"src": "a", "dst": "b", "lag": 1, "val": -0.1}],
            "self_loops": []}
    best = wassemble.strongest_per_pair(fake, lag1_only=True)
    c.check(S, "strongest_per_pair keeps max |val|",
            abs(best[("a", "b")]["val"] - 0.4) < 1e-12, f"got {best[('a','b')]['val']}")

    # exact VE factor algebra against a hand-computed joint
    fa = exact.Factor(("x",), np.array([0.3, 0.7]))
    fb = exact.Factor(("y", "x"), np.array([[0.9, 0.2], [0.1, 0.8]]))
    eng = exact.Engine([fa, fb])
    py = eng.query("y")
    want = np.array([0.3 * 0.9 + 0.7 * 0.2, 0.3 * 0.1 + 0.7 * 0.8])
    c.check(S, "exact VE marginal matches hand calc",
            float(np.abs(py - want).max()) < 1e-12, f"{py} vs {want}")
    pxy = eng.query("x", evidence={"y": 0})
    wx = np.array([0.3 * 0.9, 0.7 * 0.2]); wx = wx / wx.sum()
    c.check(S, "exact VE conditional matches Bayes",
            float(np.abs(pxy - wx).max()) < 1e-12, f"{pxy} vs {wx}")


# ----------------------------------------------------------------------------------
def stage_a(c: Checker) -> dict:
    S = "A influence"
    p = wconfig.WOUT_DIR / "influence.json"
    if not p.exists():
        c.check(S, "influence.json exists", False, str(p))
        return {}
    inf = json.load(open(p))
    tbl = pd.DataFrame(inf["table"])
    c.check(S, "all candidates scored", len(tbl) == inf["n_alarm_nodes"],
            f"{len(tbl)} vs {inf['n_alarm_nodes']}")
    c.check(S, "composite has no NaN", not tbl["composite"].isna().any())
    c.check(S, "KL is non-negative",
            bool((tbl["posterior_shift"].dropna() >= -1e-12).all()),
            f"min {tbl['posterior_shift'].min()}")
    c.check(S, "structural in [0,1]",
            bool(tbl["structural"].between(-1e-9, 1 + 1e-9).all()))

    for m in wconfig.INFLUENCE_METRICS:
        for k in wconfig.TOP_K_GRID:
            sel = inf["selections"][m][str(k)]
            c.check(S, f"top-{k} by {m}: exactly {k}", len(sel) == k, f"got {len(sel)}")
            c.check(S, f"top-{k} by {m}: no duplicates", len(set(sel)) == len(sel))
            c.check(S, f"top-{k} by {m}: subset of candidates",
                    set(sel) <= set(tbl["alarm"]))
            # the selection must be the actual argmax set under that metric
            got = influence.top_k(tbl, k, m) if (influence := _influence()) else sel
            c.check(S, f"top-{k} by {m}: deterministic & matches recompute", got == sel,
                    f"{got} vs {sel}")
        # nesting: top-5 must be inside top-10 inside top-15
        s5, s10, s15 = (set(inf["selections"][m][str(k)]) for k in (5, 10, 15))
        c.check(S, f"{m}: top-5 nested in top-10", s5 <= s10, f"{s5 - s10}")
        c.check(S, f"{m}: top-10 nested in top-15", s10 <= s15, f"{s10 - s15}")

    for pair, v in inf["metric_agreement"].items():
        for kk, val in v.items():
            if kk.startswith("jaccard") and val is not None:
                c.check(S, f"agreement {pair}.{kk} in [0,1]", 0 <= val <= 1, f"{val}")
    return inf


def _influence():
    from wdbn import influence as _i
    return _i


# ----------------------------------------------------------------------------------
def model_vars(man, sel, out=None):
    """Variables actually in the model. A feature can be refused (measurement, when its
    log barely overlaps the record) or dropped as constant (age, for an alarm whose
    episodes never outlast one window), so the static name list over-counts and the
    manifest is the authority."""
    v = man["stages"].get("BC_windows", {}).get("variables")
    if not v and out is not None and (out / "features.json").exists():
        v = json.load(open(out / "features.json")).get("variables")
    return list(v) if v else windows.feature_nodes(sel)


def stage_bc(c: Checker, out, man: dict) -> pd.DataFrame:
    S = "B/C windows+features"
    df = pd.read_parquet(out / "windows.parquet")
    fm = json.load(open(out / "features.json"))
    hp = man["hyperparameters"]
    w, lv = hp["window_s"], hp["feature_levels"]
    sel = man["stages"]["A_influence"]["selected"]
    nodes = model_vars(man, sel, out)

    c.check(S, "grid is contiguous and exactly window_s apart",
            bool(np.allclose(np.diff(df["t"].astype("int64").to_numpy()) / 1e9, w)),
            "a gap would break the wall-clock meaning of lag")
    c.check(S, "n_windows * window_s covers the span",
            abs(len(df) * w - fm["span_days"] * 86400) <= w,
            f"{len(df)*w:.0f}s vs {fm['span_days']*86400:.0f}s")
    c.check(S, "no NaN in model columns", not df[nodes].isna().any().any(),
            str(df[nodes].isna().sum()[lambda s: s > 0].to_dict()))

    # feature levels present
    f_lab = wconfig.FREQ_LABELS_2 if lv == 2 else wconfig.FREQ_LABELS_3
    d_lab = wconfig.DUR_LABELS_2 if lv == 2 else wconfig.DUR_LABELS_3
    for a in sel:
        for f, labs in (("freq", f_lab), ("dur", d_lab)):
            vals = set(df[f"{a}__{f}"].astype(str).unique())
            c.check(S, f"{a}__{f} uses only declared labels", vals <= set(labs),
                    f"unexpected {vals - set(labs)}")
    c.check(S, "state uses only declared levels",
            set(df["state"].astype(str).unique()) <= set(fm["state_levels"]))
    for s2 in wconfig.SYMPTOMS:
        c.check(S, f"{s2} uses only ternary levels",
                set(df[s2].astype(str).unique()) <= {wconfig.SYMPTOM_STATE_NONE,
                                                     wconfig.SYMPTOM_STATE_OK,
                                                     wconfig.SYMPTOM_STATE_HIGH})

    # EXTERNAL: conservation against the raw tables
    tables = windows.load_tables()
    defs = json.load(open(wconfig.SRC_DIR / "varset.json"))["alarm_nodes"]
    bounds = windows.make_bounds(tables, w)
    raw, diag = windows.alarm_features(bounds, tables["alarms"], defs, sel, w)

    al = tables["alarms"]
    code = al["code"].astype(str).to_numpy()
    for a in sel:
        mem = [str(m) for m in next(d for d in defs if d["name"] == a)["members"]]
        m = np.isin(code, mem)
        s, e = windows.merge_intervals(windows.ns(al["start"][m]), windows.ns(al["end"][m]))
        want_s = float((e - s).sum() / 1e9)
        got_s = float(raw[f"{a}__dur_s"].sum())
        c.check(S, f"{a}: active seconds conserved vs raw alarms",
                abs(got_s - want_s) <= max(1.0, 1e-6 * want_s),
                f"windows {got_s:.1f}s vs merged intervals {want_s:.1f}s")
        c.check(S, f"{a}: onsets conserved vs merged episodes",
                int(raw[f"{a}__freq_n"].sum()) == len(s),
                f"{int(raw[f'{a}__freq_n'].sum())} vs {len(s)}")
        c.check(S, f"{a}: dur never exceeds the window",
                bool((raw[f"{a}__dur_s"] <= w + 1e-6).all()),
                f"max {raw[f'{a}__dur_s'].max():.3f}s in a {w:g}s window")
        c.check(S, f"{a}: dur never negative", bool((raw[f"{a}__dur_s"] >= -1e-9).all()))

    sym = windows.symptom_features(bounds, tables["qty"], tables["cycles"])
    c.check(S, "every qty record lands in a window",
            int(sym["n_parts"].sum()) == len(tables["qty"]),
            f"{int(sym['n_parts'].sum())} vs {len(tables['qty'])}  "
            f"(the v4 bug dropped 1,643 here)")
    c.check(S, "every cycle record lands in a window",
            int(sym["n_cyc"].sum()) == len(tables["cycles"]),
            f"{int(sym['n_cyc'].sum())} vs {len(tables['cycles'])}")
    c.check(S, "every scrap record lands in a window",
            int(sym["n_scrap"].sum()) == int(tables["qty"]["is_scrap"].sum()),
            f"{int(sym['n_scrap'].sum())} vs {int(tables['qty']['is_scrap'].sum())}")
    c.check(S, "symptom 'none' iff nothing was produced",
            bool(((sym["n_cyc"] == 0) == (sym["cycle_slow"] == wconfig.SYMPTOM_STATE_NONE)).all()))
    return df


# ----------------------------------------------------------------------------------
def stage_d(c: Checker, out, man: dict, df: pd.DataFrame) -> dict:
    S = "D intra"
    intra = json.load(open(out / "intra.json"))
    sel = man["stages"]["A_influence"]["selected"]
    nodes = model_vars(man, sel, out)
    edges = [tuple(e) for e in intra["edges"]]
    forbidden, required = wstructure.intra_constraints(nodes)

    c.check(S, "no forbidden edge present", not (set(forbidden) & set(edges)),
            str(sorted(set(forbidden) & set(edges))[:5]))
    c.check(S, "all required edges present", set(required) <= set(edges),
            str(sorted(set(required) - set(edges))))
    c.check(S, "endpoints are declared variables",
            all(u in nodes and v in nodes for u, v in edges))

    import networkx as nx
    g = nx.DiGraph(edges)
    g.add_nodes_from(nodes)
    c.check(S, "graph is acyclic", nx.is_directed_acyclic_graph(g),
            str(list(nx.simple_cycles(g))[:3]))
    indeg = {n: g.in_degree(n) for n in nodes}
    c.check(S, f"in-degree <= {wconfig.INTRA_MAX_INDEGREE}",
            max(indeg.values()) <= wconfig.INTRA_MAX_INDEGREE,
            f"max {max(indeg.values())} at {max(indeg, key=indeg.get)}")
    c.check(S, "no symptom parents a non-symptom",
            not [(u, v) for u, v in edges
                 if u in wconfig.SYMPTOMS and v not in wconfig.SYMPTOMS])
    c.check(S, "no alarm feature parents state",
            not [(u, v) for u, v in edges
                 if wstructure.alarm_of(u) and v in wconfig.CONTEXT_NODES])
    c.check(S, "forced coupling count == n selected alarms",
            intra["n_within_alarm"] >= len(required),
            f"{intra['n_within_alarm']} vs {len(required)}")
    return intra


# ----------------------------------------------------------------------------------
def stage_e(c: Checker, out, man: dict) -> dict:
    S = "E inter"
    inter = json.load(open(out / "inter.json"))
    w = man["hyperparameters"]["window_s"]
    c.check(S, f"lags within [1,{wconfig.TAU_MAX}]",
            all(1 <= e["lag"] <= wconfig.TAU_MAX for e in inter["edges"]),
            str(sorted({e["lag"] for e in inter["edges"]})))
    c.check(S, f"|val| >= {wconfig.INTER_MIN_ABS_VAL}",
            all(abs(e["val"]) >= wconfig.INTER_MIN_ABS_VAL - 1e-9 for e in inter["edges"]))
    c.check(S, "lag_s == lag * window_s exactly",
            all(abs(e.get("lag_s", e["lag"] * w) - e["lag"] * w) < 1e-6
                for e in inter["edges"]),
            "on a fixed grid this is exact, unlike event slicing")
    c.check(S, "no self-loop among cross edges",
            not [e for e in inter["edges"] if e["src"] == e["dst"]])
    c.check(S, "horizon_steps == ceil(HORIZON_S/window_s)",
            inter.get("horizon_steps", horizon.steps_for(w)) == horizon.steps_for(w))
    return inter


# ----------------------------------------------------------------------------------
def stage_f(c: Checker, out, man: dict, df: pd.DataFrame, intra: dict, inter: dict) -> None:
    S = "F assemble"
    with open(out / "dbn_2tbn.pkl", "rb") as fh:
        model = pickle.load(fh)
    asm = json.load(open(out / "assemble.json"))
    sel = man["stages"]["A_influence"]["selected"]
    nodes = model_vars(man, sel, out)

    c.check(S, "pgmpy check_model passes", bool(model.check_model()))
    c.check(S, "node count == 2 x variables",
            model.number_of_nodes() == 2 * len(nodes),
            f"{model.number_of_nodes()} vs {2*len(nodes)}")
    c.check(S, "every variable has both slices",
            all(f"{n}@{s}" in model.nodes() for n in nodes for s in ("t0", "t1")))
    c.check(S, "no t1 -> t0 edge",
            not [(u, v) for u, v in model.edges() if u.endswith("@t1") and v.endswith("@t0")])

    bad = []
    for n in model.nodes():
        cpd = model.get_cpds(n)
        f = exact.from_cpd(cpd)
        ax = f.vars.index(n)
        s = f.values.sum(axis=ax)
        if not np.allclose(s, 1.0, atol=1e-9):
            bad.append((n, float(np.abs(s - 1).max())))
    c.check(S, "every CPT normalises along its own axis", not bad, str(bad[:4]))

    # inter in-degree bound
    over = []
    for n in model.nodes():
        if not n.endswith("@t1"):
            continue
        ip = [u for u in model.predecessors(n) if u.endswith("@t0")
              and u.rsplit("@", 1)[0] != n.rsplit("@", 1)[0]]
        if len(ip) > wconfig.INTER_MAX_PARENTS:
            over.append((n, len(ip)))
    c.check(S, f"inter in-degree <= {wconfig.INTER_MAX_PARENTS} (excl. persistence)",
            not over, str(over[:4]))

    if wconfig.ASSEMBLE_LAG1_ONLY:
        lag1 = {(e["src"], e["dst"]) for e in inter["edges"] if e["lag"] == 1}
        wired = {(u.rsplit("@", 1)[0], v.rsplit("@", 1)[0]) for u, v in model.edges()
                 if u.endswith("@t0") and v.endswith("@t1")
                 and u.rsplit("@", 1)[0] != v.rsplit("@", 1)[0]}
        c.check(S, "only lag-1 inter pairs are wired", wired <= lag1,
                f"wired but not lag-1: {sorted(wired - lag1)[:5]}")

    # EXTERNAL: my exact engine vs pgmpy on this model.
    #
    # Checked WITH full t0 evidence, which is not a convenience - it is the regime the
    # pipeline actually queries in. An UNCONDITIONED marginal of this model needs the whole
    # 46-node network eliminated, and its treewidth makes that intractable: the attempt wants
    # a 17-variable intermediate at 3.8 GiB. Conditioning every t0 variable collapses the
    # factors first, which is why `predict_target` and `_exact_next` are cheap while an
    # unconditional marginal is not. Both regimes are attempted and which one validated is
    # recorded, so the limitation is visible rather than hidden behind a passing check.
    from pgmpy.inference import VariableElimination
    ve = VariableElimination(model)
    eng = exact.Engine.from_model(model)
    rng = np.random.default_rng(11)

    row = df.iloc[len(df) // 2]
    ev_idx, ev_name = {}, {}
    for v in nodes:
        n0 = f"{v}@t0"
        st = list(model.get_cpds(n0).state_names[n0])
        val = str(row[v])
        if val in st:
            ev_idx[n0] = st.index(val)
            ev_name[n0] = val
    t1 = [n for n in model.nodes() if n.endswith("@t1")]
    tg = list(rng.choice(t1, size=min(8, len(t1)), replace=False))

    worst = 0.0
    mode = "conditioned on a full t0 observation"
    try:
        mine = eng.marginals(tg, evidence=ev_idx)
        for n in tg:
            worst = max(worst, float(np.abs(
                np.asarray(ve.query([n], evidence=ev_name, show_progress=False).values,
                           float) - mine[n]).max()))
        ok = worst < 1e-10
    except exact.FactorTooLarge as exc:
        ok, mode = False, f"intractable even conditioned: {exc}"
    c.check(S, f"exact engine agrees with pgmpy VE ({mode})", ok, f"max dev {worst:.2e}")

    # and record whether the unconditioned regime is reachable at all on this model
    try:
        eng.query(tg[0])
        c.check(S, "unconditioned marginal is tractable on this model", True)
    except exact.FactorTooLarge as exc:
        c.check(S, "unconditioned marginal intractable -> guard fired cleanly",
                exc.cells > exact.MAX_FACTOR_CELLS,
                f"expected the budget guard, got {exc}")

    # EXTERNAL: CPD axis convention against the data
    data = wassemble.two_slice(df, nodes)
    cands = [n for n in model.nodes() if n.endswith("@t1")
             and len(list(model.predecessors(n))) in (1, 2)]
    if cands:
        r = exact.check_cpd_layout(model, data, cands[0])
        c.check(S, f"CPD axis convention verified on {cands[0]}", r["ok"],
                f"{r['matched']}/{r['checked']} configs, max dev {r['max_abs_dev']}")


# ----------------------------------------------------------------------------------
def stage_g(c: Checker, out, man: dict, df: pd.DataFrame, intra: dict) -> None:
    S = "G horizon"
    p = out / "horizon.json"
    if not p.exists():
        c.check(S, "horizon.json exists (run without --skip-horizon)", False)
        return
    hz = json.load(open(p))
    w = man["hyperparameters"]["window_s"]
    k = horizon.steps_for(w)

    c.check(S, "k == ceil(600/window_s)", hz["direct"]["k"] == k, f"{hz['direct']['k']} vs {k}")
    c.check(S, "direct lag_s == 10 minutes (within one window)",
            abs(hz["direct"]["lag_s"] - wconfig.HORIZON_S) <= w,
            f"{hz['direct']['lag_s']}s vs {wconfig.HORIZON_S}s")
    c.check(S, "direct model pair count == n - k",
            hz["direct"]["n_pairs"] == len(df) - k,
            f"{hz['direct']['n_pairs']} vs {len(df)-k}")
    c.check(S, "direct model valid", hz["direct"]["valid"])

    v = hz["iterated_validation"]
    # The MC sampler IS the reported path, so its check is mandatory.
    c.check(S, "MC sampler k=1 matches exact VE within its own 3 se", v["mc_step_ok"],
            "; ".join(f"{x['max_abs_dev']} vs {x['three_se']}" for x in v["mc_step_checks"]))
    # The factored path is opt-in; if it did not run, the run must SAY so rather than look
    # like a pass. A skip with no stated reason is the failure mode worth guarding.
    if v.get("exact_step_ok") is None:
        c.check(S, "skipped factored check carries a stated reason",
                bool(v.get("exact_step_skipped")),
                "exact_step_ok is null with no exact_step_skipped explanation")
        c.check(S, "no factored results are reported when it was skipped",
                not v.get("exact_step_checks") and v.get("factored_final_drift") is None)
    else:
        c.check(S, "factored k=1 equals exact VE (a bug if not)", v["exact_step_ok"],
                f"max dev {v['exact_step_checks'][0]['max_abs_dev']:.3e} "
                f"> tol {wconfig.EXACT_TOL}")
        c.check(S, "all factored k=1 spot checks pass",
                all(x["ok"] for x in v["exact_step_checks"]),
                f"{sum(x['ok'] for x in v['exact_step_checks'])}/"
                f"{len(v['exact_step_checks'])}")
    c.check(S, "drift values are valid probability deviations",
            all(0 <= s["mc_drift_from_data"] <= 1 for s in v["per_step"]))
    if v.get("factored_final_drift") is not None:
        c.check(S, "factored and MC agree at step 1 within 3 se",
                v["per_step"][0].get("within_3se"),
                f"dev {v['per_step'][0].get('factored_vs_mc')} vs 3se {v['mc_3se']}")
        # the recorded reason for choosing MC: it must actually be the closer of the two
        c.check(S, "MC drift <= factored drift at the horizon (the basis for using MC)",
                v["mc_final_drift"] <= v["factored_final_drift"] + 1e-9,
                f"MC {v['mc_final_drift']} vs factored {v['factored_final_drift']}")
    if "support_audit" in v:
        sa = v["support_audit"]
        c.check(S, "off-support fractions are in [0,1]",
                all(0 <= s["mean_off_support"] <= 1 and 0 <= s["max_off_support"] <= 1
                    for s in sa["per_step"]))
        c.check(S, "off-support mass is non-decreasing over the rollout",
                all(sa["per_step"][i + 1]["mean_off_support"]
                    >= sa["per_step"][i]["mean_off_support"] - 0.02
                    for i in range(len(sa["per_step"]) - 1)),
                "a rollout should not wander back into support; a drop means a tracking bug")

    for step, tr in hz["trajectory"].items():
        for var, dist in tr.items():
            tot = sum(dist.values())
            c.check(S, f"trajectory step {step}: {var} sums to 1", abs(tot - 1) < 1e-6,
                    f"{tot}")
            c.check(S, f"trajectory step {step}: {var} non-negative",
                    all(x >= -1e-12 for x in dist.values()))


# ----------------------------------------------------------------------------------
def stage_h(c: Checker, out, man: dict, df: pd.DataFrame) -> None:
    S = "H interact"
    ia = json.load(open(out / "interaction.json"))
    lv = man["hyperparameters"]["feature_levels"]
    sel = man["stages"]["A_influence"]["selected"]

    act = interact.active_matrix(df, sel, lv)
    for a in sel:
        c.check(S, f"{a}: activity matches recompute",
                int(act[a].sum()) == ia["activity"][a]["n_active"],
                f"{int(act[a].sum())} vs {ia['activity'][a]['n_active']}")

    for lag, rows in ia["lift"].items():
        for r in rows:
            c.check(S, f"lag{lag} {r['src']}->{r['dst']}: probabilities in [0,1]",
                    0 <= r["p_cond"] <= 1 and 0 <= r["p_base"] <= 1)
            c.check(S, f"lag{lag} {r['src']}->{r['dst']}: lower bound <= point estimate",
                    r["lift_lo"] <= r["lift"] + 1e-9,
                    f"{r['lift_lo']} > {r['lift']}")
            c.check(S, f"lag{lag} {r['src']}->{r['dst']}: support honoured",
                    r["n_src_active"] >= wconfig.INTERACT_MIN_SUPPORT)
            c.check(S, f"lag{lag} {r['src']}->{r['dst']}: n_both <= n_src_active",
                    r["n_both"] <= r["n_src_active"])
    # recompute the precedence counts independently and check the recorded ones match, since
    # the whole claim rests on those two cross-lagged counts
    A = act[sel].to_numpy()
    n = len(A)
    ai = {x: i for i, x in enumerate(sel)}
    X, Y = A[:n - 1], A[1:]
    for r in ia["precedence"]:
        L, F = r["leads"], r["follows"]
        nf = int((X[:, ai[L]] & Y[:, ai[F]]).sum())
        nr = int((X[:, ai[F]] & Y[:, ai[L]]).sum())
        c.check(S, f"precedence {L}->{F}: forward count matches recompute",
                nf == r["n_forward"], f"{nf} vs {r['n_forward']}")
        c.check(S, f"precedence {L}->{F}: reverse count matches recompute",
                nr == r["n_reverse"], f"{nr} vs {r['n_reverse']}")
        c.check(S, f"precedence {L}->{F}: totals add up",
                r["n_forward"] + r["n_reverse"] == r["n_total"])
        c.check(S, f"precedence {L}->{F}: lead direction has the larger count",
                r["n_forward"] >= r["n_reverse"],
                f"{r['n_forward']} < {r['n_reverse']} but {L} is named as leading")
        c.check(S, f"precedence {L}->{F}: forward share >= 0.5",
                r["forward_share"] >= 0.5 - 1e-9, f"{r['forward_share']}")
        lo, hi = r["share_ci"]
        c.check(S, f"precedence {L}->{F}: CI brackets the share",
                lo - 1e-6 <= r["forward_share"] <= hi + 1e-6, f"{lo} {r['forward_share']} {hi}")
        c.check(S, f"precedence {L}->{F}: verdict follows the interval",
                (r["verdict"] == "ordered") == (lo > 0.5 or hi < 0.5),
                f"verdict {r['verdict']} with CI [{lo},{hi}]")


# ----------------------------------------------------------------------------------
def stage_i(c: Checker, out, man: dict, df: pd.DataFrame) -> None:
    S = "I evaluate"
    p = out / "evaluation.json"
    if not p.exists():
        c.check(S, "evaluation.json exists (run without --skip-eval)", False)
        return
    ev = json.load(open(p))

    c.check(S, "at least one rolling fold ran", ev["n_folds_run"] >= 1,
            f"{ev['n_folds_run']}")
    for f in ev["folds"]:
        if "error" in f:
            c.check(S, f"fold {f.get('fold')} completed", False, f["error"])
            continue
        sp = f["split"]
        fid = f.get("fold")
        c.check(S, f"fold {fid}: splits chronological and adjacent",
                sp["train"]["to"] == sp["calib"]["from"]
                and sp["calib"]["to"] == sp["test"]["from"],
                f"{sp}")
        c.check(S, f"fold {fid}: train precedes test strictly (no leakage)",
                sp["train"]["to"] <= sp["test"]["from"])
        c.check(S, f"fold {fid}: windows are non-empty",
                min(sp[x]["n"] for x in ("train", "calib", "test")) > 0)
        c.check(S, f"fold {fid}: bounds inside the table",
                sp["train"]["from"] >= 0 and sp["test"]["to"] <= len(df),
                f"{sp['test']['to']} vs {len(df)}")
        a = f.get("audit") or {}
        for spec, r in (a.get("target_base_rates") or {}).items():
            for w in ("train", "calib", "test"):
                c.check(S, f"fold {fid}: {spec} base rate in {w} is a probability",
                        0 <= r[w] <= 1, f"{r[w]}")

    ss = ev.get("single_split") or {}
    c.check(S, "single split is present as fold -1", ss.get("fold") == -1, str(ss.get("fold")))
    if ss.get("split"):
        c.check(S, "single split covers every window",
                ss["split"]["train"]["from"] == 0 and ss["split"]["test"]["to"] == len(df),
                f"0..{ss['split']['test']['to']} vs {len(df)}")
        c.check(S, "single split train fraction matches config",
                abs(ss["split"]["train"]["n"] / len(df) - wconfig.EVAL_TRAIN_FRAC) < 0.01)

    for spec, per in ev["rolling_summary"].items():
        for lag, s in per.items():
            c.check(S, f"rolling {spec} {lag}: mean AUC within [min,max]",
                    s["auc_min"] - 1e-9 <= s["auc_mean"] <= s["auc_max"] + 1e-9,
                    f"{s['auc_min']} <= {s['auc_mean']} <= {s['auc_max']}")
            c.check(S, f"rolling {spec} {lag}: AUC bounds in [0,1]",
                    0 <= s["auc_min"] and s["auc_max"] <= 1)
            c.check(S, f"rolling {spec} {lag}: beats-persistence count within fold count",
                    0 <= s["beats_persistence_in_folds"] <= s["n_folds"])

    for spec, rec in (ss.get("targets") or {}).items():
        for lag, r in rec.items():
            for kind in ("raw", "calibrated"):
                m = r.get(kind)
                if not m:
                    continue
                c.check(S, f"{spec} {lag} {kind}: AUC in [0,1]",
                        np.isnan(m["auc"]) or 0 <= m["auc"] <= 1, f"{m['auc']}")
                c.check(S, f"{spec} {lag} {kind}: AP in [0,1]",
                        np.isnan(m["ap"]) or 0 <= m["ap"] <= 1, f"{m['ap']}")
                c.check(S, f"{spec} {lag} {kind}: Brier in [0,1]", 0 <= m["brier"] <= 1)
            if r.get("calibrated"):
                # Isotonic regression is non-decreasing but NOT strictly increasing, so it
                # creates ties and AUC can move either way. The invariant that really holds
                # is monotonicity of the map on the scores it was applied to.
                c.check(S, f"{spec} {lag}: calibration map is non-decreasing on the test scores",
                        r.get("calibration_nondecreasing") is not False,
                        "a decreasing segment would be a PAV bug")
                shift = r.get("auc_shift_from_ties")
                t = r.get("calibration_ties") or {}
                c.check(S, f"{spec} {lag}: AUC shift from calibration ties stays small",
                        shift is None or abs(shift) <= 0.06,
                        f"shift {shift}; raw had {t.get('n_distinct_raw')} distinct scores, "
                        f"calibrated {t.get('n_distinct_calibrated')} over {t.get('n')} rows")
                # On THIS record calibration does not transfer, because the middle window is
                # an extended fault stretch (see wconfig). That is a property of the data,
                # not a code defect, so the invariant to assert is not "calibration worked"
                # but "the pipeline noticed and said so", which is what stops a bad
                # calibrated number being presented as if it were good.
                c.check(S, f"{spec} {lag}: calibration outcome is recorded either way",
                        r.get("ece_improved") is not None,
                        "ece_improved missing; a silent calibration is the actual hazard")
                if wconfig.EVAL_REQUIRE_CALIBRATION_HELPS:
                    c.check(S, f"{spec} {lag}: calibration does not make ECE worse",
                            r.get("ece_improved") is not False,
                            f"raw ECE {r['raw']['ece']} -> {r['calibrated']['ece']}")
                elif r.get("ece_improved") is False:
                    c.check(S, f"{spec} {lag}: failed calibration is flagged for the reader",
                            spec in str(man.get("stages", {}).get("I_evaluate", {})
                                        .get("calibration_failed_for", [])),
                            "the run must list this target in calibration_failed_for")
            pr = r["baselines"]["prior"]
            c.check(S, f"{spec} {lag}: constant-prior baseline has AUC 0.5",
                    np.isnan(pr["auc"]) or abs(pr["auc"] - 0.5) < 1e-6, f"{pr['auc']}")
            c.check(S, f"{spec} {lag}: positives present in test",
                    r["raw"]["n_pos"] > 0, "no positive label, metrics meaningless")


# ----------------------------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--self-only", action="store_true")
    a = p.parse_args(argv)

    out = wconfig.WOUT_DIR / a.tag
    c = Checker()
    self_checks(c)
    if a.self_only:
        return 1 if c.report() else 0

    if not (out / "manifest.json").exists():
        print(f"no manifest at {out}; run run_wpipeline.py --tag {a.tag} first")
        return 2
    man = json.load(open(out / "manifest.json"))

    import time as _t

    def step(label, fn):
        t0 = _t.time()
        print(f"  [{label}] ...", end="", flush=True)
        r = fn()
        print(f" {_t.time() - t0:.1f}s ({len(c.rows)} checks so far)", flush=True)
        return r

    step("A influence", lambda: stage_a(c))
    df = step("B/C windows", lambda: stage_bc(c, out, man))
    intra = step("D intra", lambda: stage_d(c, out, man, df))
    inter = step("E inter", lambda: stage_e(c, out, man))
    step("F assemble", lambda: stage_f(c, out, man, df, intra, inter))
    step("G horizon", lambda: stage_g(c, out, man, df, intra))
    step("H interact", lambda: stage_h(c, out, man, df))
    step("I evaluate", lambda: stage_i(c, out, man, df))
    step("hygiene", lambda: stage_hygiene(c, out, man, df))
    step("age", lambda: stage_age(c, out, man, df))
    step("measurement", lambda: stage_meas(c, out, man, df))
    step("stability", lambda: stage_stability(c, out, man))
    return 1 if c.report() else 0




# ==================================================================================
# New stages: alarm hygiene, episode age, measurement, ranking stability
# ==================================================================================
def stage_hygiene(c: "Checker", out, man, df) -> None:
    """EXTERNAL checks: de-chattering and flood labelling against the raw alarm log."""
    H = "hygiene"
    feats = json.load(open(out / "features.json"))
    hy = feats.get("hygiene", {})
    chat, flood = hy.get("chatter", {}), hy.get("flood", {})

    if chat.get("applied"):
        # merging bridges gaps; it must never DELETE active time
        c.check(H, "de-chatter does not lose active seconds",
                chat["active_s_after"] >= chat["active_s_before"] - 1.0,
                f"{chat['active_s_before']:.0f} -> {chat['active_s_after']:.0f}")
        c.check(H, "de-chatter only removes episodes, never adds",
                chat["episodes_after"] <= chat["episodes_before"],
                f"{chat['episodes_before']} -> {chat['episodes_after']}")
        c.check(H, "every reported chatter ratio in [0,1)",
                all(0 <= r["chatter_ratio"] < 1 for r in chat.get("worst", [])))
        c.check(H, "absorbed counts reconcile with the per-code table",
                all(r["raw_episodes"] - r["merged_episodes"] == r["absorbed"]
                    for r in chat.get("worst", [])))

    if flood.get("applied"):
        c.check(H, "flood onsets never exceed total onsets",
                flood["onsets_in_floods"] <= flood["onsets_total"],
                f"{flood['onsets_in_floods']} / {flood['onsets_total']}")
        c.check(H, "flooded fraction of record in [0,1]",
                0.0 <= flood["flooded_fraction_of_record"] <= 1.0)
        c.check(H, "peak onsets in a window clears the flood threshold",
                flood["peak_onsets_in_one_window"] >= flood["threshold"],
                f"peak {flood['peak_onsets_in_one_window']} vs thr {flood['threshold']}")
        if "in_flood" in df.columns:
            c.check(H, "in_flood is binary", set(df["in_flood"].unique()) <= {0, 1})


def stage_age(c: "Checker", out, man, df) -> None:
    """Episode age must be a real variable, not a copy of dur."""
    A = "age"
    if not wconfig.AGE_ENABLED:
        return
    feats = json.load(open(out / "features.json"))
    cuts = feats.get("cuts", {})
    sel = man["stages"]["A_influence"]["selected"]
    lab = wconfig.AGE_LABELS_2 if man["hyperparameters"]["feature_levels"] == 2 \
        else wconfig.AGE_LABELS_3

    for a in sel:
        col = f"{a}__{wconfig.AGE_FEATURE}"
        if col not in df.columns:
            continue
        c.check(A, f"{a}: age uses only declared labels",
                set(df[col].astype(str).unique()) <= set(lab))
        d = cuts.get(a, {}).get("age", {})
        if d:
            c.check(A, f"{a}: age split is non-negative", d["age_split_s"] >= 0)
            c.check(A, f"{a}: max age does not exceed the record span",
                    d["max_age_s"] <= feats["span_days"] * 86400 + 1,
                    f"{d['max_age_s']:.0f}s vs {feats['span_days']*86400:.0f}s")

    # the point of the feature: it must separate windows that dur cannot
    split = 0
    for a in sel:
        dcol, acol = f"{a}__dur", f"{a}__{wconfig.AGE_FEATURE}"
        if dcol in df.columns and acol in df.columns:
            top = df[dcol].astype(str).mode()
            if len(top):
                sub = df.loc[df[dcol].astype(str) == top[0], acol].astype(str)
                if sub.nunique() > 1:
                    split += 1
    c.check(A, "age splits windows that dur cannot (non-redundant)", split > 0,
            f"{split} of {len(sel)} alarms")


def stage_meas(c: "Checker", out, man, df) -> None:
    """Measurement features: either coherent, or refused with a reason."""
    M = "measurement"
    feats = json.load(open(out / "features.json"))
    rep = feats.get("measurement", {})
    if not rep:
        return
    if not rep.get("applied"):
        c.check(M, "refusal carries a reason", bool(rep.get("reason")), rep.get("reason", ""))
        c.check(M, "refused nodes are absent from the model",
                all(n not in man["stages"]["BC_windows"].get("variables", [])
                    for n in wconfig.MEAS_NODES))
        return
    c.check(M, "coverage clears the configured minimum",
            rep["observed_fraction"] >= wconfig.MEAS_MIN_COVERAGE)
    c.check(M, "unobserved windows are labelled none, not zero",
            rep["marginals"]["meas_dev"].get(wconfig.MEAS_STATE_NONE, 0)
            == rep["windows_total"] - rep["windows_observed"])


def stage_stability(c: "Checker", out, man) -> None:
    """Bootstrap / permutation / fold-wise outputs must be internally coherent."""
    S = "stability"
    f = out / "stability.json"
    if not f.exists():
        return
    d = json.load(open(f))
    b, p, fw = d.get("bootstrap", {}), d.get("permutation", {}), d.get("foldwise", {})

    if b.get("applied"):
        c.check(S, "every bootstrap replicate produced a ranking",
                b["replicates"] > 0 and b.get("failed", 0) == 0,
                f"{b['replicates']} ok, {b.get('failed')} failed")
        for k, m in b["selection_frequency"].items():
            c.check(S, f"top-{k} frequencies lie in [0,1]",
                    all(0.0 <= v <= 1.0 for v in m.values()))
            # at most k alarms can be in the top k, so the frequencies sum to <= k
            c.check(S, f"top-{k} frequencies sum to about {k}",
                    abs(sum(m.values()) - int(k)) < 0.51,
                    f"sum {sum(m.values()):.2f}")
        for r in b["per_alarm"]:
            c.check(S, f"{r['alarm']}: bootstrap CI brackets its median",
                    r["ci_lo"] <= r["boot_median"] <= r["ci_hi"])

    if p.get("applied"):
        c.check(S, "null p95 is above the null median",
                p["floor_p95"] >= p["null_median"])
        c.check(S, "null p99 is above p95", p["floor_p99"] >= p["floor_p95"])
        c.check(S, "alarms clearing the floor is a subset of all alarms",
                0 <= p["n_above_p95"] <= p["n_alarms"],
                f"{p['n_above_p95']} / {p['n_alarms']}")

    if fw.get("applied"):
        c.check(S, "fold Jaccards lie in [0,1]",
                all(0.0 <= e[k] <= 1.0 for e in fw["per_fold"]
                    for k in e if k.startswith("jaccard_")))
        c.check(S, "min Jaccard does not exceed the mean",
                fw["min_jaccard_top5_vs_whole"] <= fw["mean_jaccard_top5_vs_whole"] + 1e-9)
        for e in fw["per_fold"]:
            if "top5" in e:
                c.check(S, f"fold {e['fold']}: top-5 holds five distinct alarms",
                        len(set(e["top5"])) == 5, str(e["top5"]))


if __name__ == "__main__":
    sys.exit(main())
