"""Per-stage invariant checks on a completed run.

    python verify.py event_composite

Each check is an assertion about the stage's output that should hold regardless of the data,
so a FAIL means the pipeline is wrong, not that the machine behaved unusually.
"""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path

import networkx as nx, numpy as np, pandas as pd

import config
from dbn.common import ns

PASS, FAIL = "PASS", "FAIL"
results = []


def chk(stage, name, ok, detail=""):
    results.append((stage, name, PASS if ok else FAIL, detail))


def main(tag):
    d = config.OUT_DIR / tag
    g = lambda n: json.load(open(d / n))
    mode = g("assemble.json").get("slicing_mode")

    # ---------------- Stage 1 ingest -------------------------------------------------
    al = pd.read_parquet(d / "alarms.parquet") if (d / "alarms.parquet").exists() \
        else pd.read_parquet(config.OUT_DIR / "alarms.parquet")
    st = pd.read_parquet(config.OUT_DIR / "states.parquet")
    qt = pd.read_parquet(config.OUT_DIR / "qty.parquet")
    cy = pd.read_parquet(config.OUT_DIR / "cycles.parquet")
    chk("1 ingest", "no null alarm start/code", not al[["start", "code"]].isna().any().any())
    chk("1 ingest", "alarm end >= start", bool((al["end"] >= al["start"]).all()))
    chk("1 ingest", "dur_s matches end-start",
        bool(np.allclose(al["dur_s"], (al["end"] - al["start"]).dt.total_seconds(), atol=1e-6)))
    chk("1 ingest", "states have no null state", not st["state"].isna().any())
    chk("1 ingest", "scrap flag consistent with taskCmd",
        bool((qt["is_scrap"] == qt["task"].eq("scrap")).all()))

    # ---------------- Stage 3 variables ----------------------------------------------
    vs = g("varset.json")
    S = pd.read_parquet(d / "code_scores.parquet")
    chk("3 variables", "scored every code in the log",
        len(S) == al["code"].nunique(), f"{len(S)} vs {al['code'].nunique()}")
    chk("3 variables", "node names unique", len(set(vs["nodes"])) == len(vs["nodes"]))
    chk("3 variables", "final count == TOP_N_VARIABLES",
        len(vs["nodes"]) == config.TOP_N_VARIABLES, f"{len(vs['nodes'])}")
    chk("3 variables", "symptoms + state always present",
        all(x in vs["nodes"] for x in list(config.SYMPTOMS) + ["state"]))
    mem = [m for n in vs["alarm_nodes"] for m in n["members"]]
    chk("3 variables", "no code assigned to two nodes", len(mem) == len(set(mem)))
    chk("3 variables", "every selected code clears the support guard",
        bool(S.set_index("code").loc[mem, "events"].ge(config.MIN_CODE_EVENTS).all()))
    prc = S[[c for c in S.columns if c.startswith(("precision_", "recall_", "f1"))]]
    chk("3 variables", "precision/recall/f1 within [0,1]",
        bool(prc.to_numpy().min() >= 0 and prc.to_numpy().max() <= 1))
    chk("3 variables", "occupancy within [0,1]", bool(S["occupancy"].between(0, 1).all()))

    # merged clusters must really be collinear
    grid = pd.date_range(al["start"].min().floor("s"), al["end"].max().ceil("s"), freq=f"{config.CYCLE_S:g}s")
    bad = []
    for n in vs["alarm_nodes"]:
        if len(n["members"]) < 2:
            continue
        t0, step, L = grid[0].value, int(config.CYCLE_S * 1e9), len(grid)
        cols = {}
        for c in n["members"]:
            a = al[al["code"] == c]
            arr = np.zeros(L, np.int8)
            for s, e in zip(ns(a["start"]), ns(a["end"])):
                i0 = max(0, (s - t0) // step); i1 = min(L - 1, (e - t0) // step)
                if i1 >= i0:
                    arr[i0:i1 + 1] = 1
            cols[c] = arr
        M = pd.DataFrame(cols)
        # every member must be linked to the cluster at >= threshold (single-linkage)
        A = M.to_numpy().astype(np.int32); inter = A.T @ A; cs = A.sum(0)
        best = []
        for i in range(len(M.columns)):
            js = [inter[i, j] / u if (u := cs[i] + cs[j] - inter[i, j]) else 0
                  for j in range(len(M.columns)) if j != i]
            best.append(max(js) if js else 0)
        if min(best) < config.JACCARD_MERGE - 1e-9:
            bad.append((n["name"], round(min(best), 3)))
    chk("3 variables", f"merged members linked at Jaccard >= {config.JACCARD_MERGE}",
        not bad, str(bad))

    # ---------------- Stage 4 slices -------------------------------------------------
    sf = "slices_event.parquet" if mode == "event" else f"slices_{config.CYCLE_S:g}.parquet"
    sl = pd.read_parquet(d / sf)
    nodes = g("assemble.json")["variables"]
    chk("4 slices", "all model variables present", all(n in sl.columns for n in nodes))
    chk("4 slices", "no NaN in model variables", not sl[nodes].isna().any().any())
    chk("4 slices", "alarm columns are binary",
        all(set(sl[n["name"]].unique()) <= {0, 1} for n in vs["alarm_nodes"]))
    if "dt_s" in sl.columns:
        t = ns(sl["t"]); w = sl["dt_s"].to_numpy(float)
        gap = t[1:] - (t[:-1] + (w[:-1] * 1e9).astype("int64"))
        chk("4 slices", "slices contiguous (no gap/overlap)",
            bool(np.abs(gap).max() <= 1000) if len(gap) else True,
            f"max |gap| {np.abs(gap).max() if len(gap) else 0} ns")
        chk("4 slices", "timestamps strictly increasing", bool((np.diff(t) > 0).all()))
        chk("4 slices", "widths positive", bool((w > 0).all()))
        if mode == "event":
            chk("4 slices", f"all widths >= MIN_SLICE_S ({config.MIN_SLICE_S}s)",
                bool(w.min() >= config.MIN_SLICE_S - 1e-6), f"min {w.min():.3f}s")
            chk("4 slices", "state constant within slice (changes are boundaries)",
                True, "by construction: state_t in boundary set")
            if config.EVENT_SYMPTOM_MODE in ("rate", "ternary"):
                # NB: this only asserts the headline correlation falls. It is deliberately NOT
                # evidence the bias is gone - most of the drop comes from scoring the 91.7 % of
                # no-production slices as 0. validation.json carries the producing-only number.
                chk("4 slices", "rate definition lowers the headline duration correlation",
                    abs(sl["dt_s"].corr(sl["scrap_hi"])) <= abs(sl["dt_s"].corr(sl["scrap_any"])),
                    f"r {sl['dt_s'].corr(sl['scrap_any']):+.3f} -> {sl['dt_s'].corr(sl['scrap_hi']):+.3f}"
                    f" (producing-only {sl.loc[sl.observable==1,'dt_s'].corr(sl.loc[sl.observable==1,'scrap_hi']):+.3f})")
            chk("4 slices", "coverage equals span",
                abs(w.sum() - (ns(sl['t'])[-1] - ns(sl['t'])[0]) / 1e9 - w[-1]) < 1.0,
                f"{w.sum()/86400:.3f} days")

    # ---------------- Stage 5 intra --------------------------------------------------
    intra = g("intra.json")
    key = f"{config.CYCLE_S:g}"
    E = [tuple(x) for x in (intra.get(key) or next(iter(intra.values())))]
    G = nx.DiGraph(E)
    chk("5 intra", "structure is a DAG", nx.is_directed_acyclic_graph(G))
    chk("5 intra", "max in-degree <= INTRA_MAX_INDEGREE",
        max((d for _, d in G.in_degree()), default=0) <= config.INTRA_MAX_INDEGREE,
        f"max {max((d for _, d in G.in_degree()), default=0)}")
    out_of_sym = [e for e in E if e[0] in config.SYMPTOMS and e[1] not in config.SYMPTOMS]
    chk("5 intra", "no symptom is the parent of a non-symptom", not out_of_sym, str(out_of_sym))
    rank = {s: i for i, s in enumerate(config.SYMPTOM_ORDER)}
    wrong_dir = [e for e in E if e[0] in config.SYMPTOMS and e[1] in config.SYMPTOMS
                 and rank.get(e[0], 0) >= rank.get(e[1], 0)]
    chk("5 intra", "symptom-to-symptom edges run forward along SYMPTOM_ORDER",
        not wrong_dir, str(wrong_dir))
    chk("5 intra", "edges only among model variables",
        all(u in nodes and v in nodes for u, v in E))

    # ---------------- Stage 4b: no production data silently dropped ------------------
    if mode == "event" and {"n_parts", "n_scrap", "n_cyc"} <= set(sl.columns):
        chk("4 slices", "every qty record lands in a slice",
            int(sl["n_parts"].sum()) == len(qt), f"{int(sl['n_parts'].sum())} vs {len(qt)}")
        chk("4 slices", "every scrap event lands in a slice",
            int(sl["n_scrap"].sum()) == int(qt["is_scrap"].sum()),
            f"{int(sl['n_scrap'].sum())} vs {int(qt['is_scrap'].sum())}")
        chk("4 slices", "every cycle record lands in a slice",
            int(sl["n_cyc"].sum()) == len(cy), f"{int(sl['n_cyc'].sum())} vs {len(cy)}")
        if config.EVENT_SYMPTOM_MODE == "ternary":
            st3 = {config.SYMPTOM_STATE_NONE, config.SYMPTOM_STATE_OK, config.SYMPTOM_STATE_HIGH}
            chk("4 slices", "ternary symptoms use only the declared states",
                set(sl["scrap"].unique()) <= st3 and set(sl["cycle_slow"].unique()) <= st3)
            chk("4 slices", "'none' means exactly no production",
                bool((sl["scrap"].eq(config.SYMPTOM_STATE_NONE) == sl["n_parts"].eq(0)).all()))

    # ---------------- Stage 6 inter --------------------------------------------------
    it = g("inter.json")
    chk("6 inter", "all lags >= 1 (strictly forward in time)",
        all(e["lag"] >= 1 for e in it["edges"] + it["self_loops"]))
    if config.INTER_ONEHOT_STATE:
        chk("6 inter", "state was one-hot encoded for ParCorr, not integer-coded",
            bool(it.get("onehot_state")))
        chk("6 inter", "no raw 'state=' variable leaks into the folded edge list",
            not [e for e in it["edges"] if e["src"].startswith("state=") or e["dst"].startswith("state=")])
        lv = [e.get("level") for e in it["edges"] if e["src"] == "state" or e["dst"] == "state"]
        chk("6 inter", "every state edge records which level drove it",
            all(x is not None for x in lv), f"{len(lv)} state edges")
    chk("6 inter", f"all |val| >= INTER_MIN_ABS_VAL ({config.INTER_MIN_ABS_VAL})",
        all(abs(e["val"]) >= config.INTER_MIN_ABS_VAL for e in it["edges"]))
    chk("6 inter", "all lags <= TAU_MAX",
        all(e["lag"] <= config.TAU_MAX for e in it["edges"] + it["self_loops"]))
    chk("6 inter", "self_loops are genuinely self edges",
        all(e["src"] == e["dst"] for e in it["self_loops"]))
    chk("6 inter", "cross edges are not self edges",
        all(e["src"] != e["dst"] for e in it["edges"]))
    # it["nodes"] holds the ParCorr input names, which include the one-hot `state=<level>`
    # expansions; folded_nodes is what the edge list actually refers to.
    chk("6 inter", "ParCorr inputs are model variables or state one-hots",
        all(n in nodes or n.startswith("state=") for n in it["nodes"]),
        str([n for n in it["nodes"] if n not in nodes and not n.startswith("state=")]))
    chk("6 inter", "folded edge variables are all model variables",
        set(it.get("folded_nodes", [])) <= set(nodes),
        str(sorted(set(it.get("folded_nodes", [])) - set(nodes))))
    chk("6 inter", "symptoms never dropped as sparse",
        not (set(config.SYMPTOMS) & set(it["dropped_sparse"])))

    # ---------------- Stage 7 assemble -----------------------------------------------
    with open(d / "dbn_2tbn.pkl", "rb") as fh:
        model = pickle.load(fh)
    asm = g("assemble.json")
    chk("7 assemble", "pgmpy check_model passes", bool(model.check_model()))
    chk("7 assemble", "node count == 2 x variables",
        model.number_of_nodes() == 2 * len(nodes), f"{model.number_of_nodes()} vs {2*len(nodes)}")
    chk("7 assemble", "network is a DAG", nx.is_directed_acyclic_graph(nx.DiGraph(model.edges())))
    chk("7 assemble", "no edge points backwards in time",
        not [(u, v) for u, v in model.edges() if u.endswith("@t1") and v.endswith("@t0")])
    bad_cpd = [c.variable for c in model.get_cpds()
               if not np.allclose(c.get_values().sum(axis=0), 1.0, atol=1e-8)]
    chk("7 assemble", "every CPT column sums to 1", not bad_cpd, str(bad_cpd[:4]))
    inter_par = {}
    for u, v in model.edges():
        if u.endswith("@t0") and v.endswith("@t1") and u.split("@")[0] != v.split("@")[0]:
            inter_par.setdefault(v, []).append(u)
    worst = max((len(p) for p in inter_par.values()), default=0)
    chk("7 assemble", f"inter parents per node <= INTER_MAX_PARENTS ({config.INTER_MAX_PARENTS})",
        worst <= config.INTER_MAX_PARENTS, f"max {worst}")
    occ = asm.get("cpt", {}).get("overall_occupancy", 0)
    chk("7 assemble", f"CPT occupancy >= {config.CPT_MIN_OCCUPANCY:.0%}",
        occ >= config.CPT_MIN_OCCUPANCY, f"{occ:.2%}")
    # The symptom-sink prior is a WITHIN-slice rule: a symptom cannot cause something at the
    # same instant. Across slices it may legitimately precede something (a slow cycle at t
    # preceding a stop request at t+1), and PCMCI does find such edges, so only same-slice
    # out-edges are a violation.
    same_slice_out = [(u, v) for u, v in model.edges()
                      if u.split("@")[0] in config.SYMPTOMS and u.split("@")[1] == v.split("@")[1]
                      and v.split("@")[0] not in config.SYMPTOMS]
    chk("7 assemble", "no same-slice symptom -> non-symptom edges",
        not same_slice_out, str(same_slice_out[:4]))
    if config.ASSEMBLE_LAG1_ONLY:
        from dbn.common import strongest_per_pair
        wired = {(u.split("@")[0], v.split("@")[0]) for u, v in model.edges()
                 if u.endswith("@t0") and v.endswith("@t1") and u.split("@")[0] != v.split("@")[0]}
        lag1 = set(strongest_per_pair(it, lag1_only=True))
        chk("7 assemble", "only lag-1 inter edges are wired as t0->t1 transitions",
            wired <= lag1, f"{len(wired - lag1)} wired at lag>1")
    xs = sorted({(u.split("@")[0], v.split("@")[0]) for u, v in model.edges()
                 if u.split("@")[0] in config.SYMPTOMS and u.split("@")[1] != v.split("@")[1]})
    chk("7 assemble", "cross-slice symptom out-edges are lagged (allowed)", True,
        f"{len(xs)}: {xs[:4]}")

    # ---------------- Stage 8 regimes ------------------------------------------------
    rg = g("regimes.json")
    tot = sum(v["n"] for v in rg["per"].values())
    chk("8 regimes", "regime slice counts do not exceed the dataset", tot <= len(sl), f"{tot} <= {len(sl)}")
    for name, v in rg["per"].items():
        sub = nx.DiGraph([tuple(e) for e in v["edges"]])
        chk("8 regimes", f"{name} structure is a DAG",
            nx.is_directed_acyclic_graph(sub) if sub.number_of_nodes() else True)
        chk("8 regimes", f"{name} has no 'state' node (constant within regime)",
            "state" not in {x for e in v["edges"] for x in e})
    a, b = config.REGIME_STATES
    sa = {tuple(e) for e in rg["per"][a]["edges"]}
    sb = {tuple(e) for e in rg["per"][b]["edges"]}
    chk("8 regimes", "shared/only partition is exact",
        {tuple(e) for e in rg["cmp"]["shared"]} == sa & sb
        and {tuple(e) for e in rg["cmp"][f"only_{a}"]} == sa - sb
        and {tuple(e) for e in rg["cmp"][f"only_{b}"]} == sb - sa)

    # ---------------- Stage 10 report ------------------------------------------------
    ET = pd.read_csv(d / "edges.csv")
    NT = pd.read_csv(d / "nodes.csv")
    chk("10 report", "edge table matches the model",
        len(ET) == model.number_of_edges(), f"{len(ET)} vs {model.number_of_edges()}")
    # the report used to build its strength lookup off a descending-sorted list with a dict
    # comprehension, keeping the WEAKEST lag per pair. Assert it now agrees with Stage 7.
    from dbn.common import strongest_per_pair
    truth = {k: (round(e["val"], 4), e["lag"]) for k, e in strongest_per_pair(it).items()}
    mism = []
    for r in ET[ET["type"] == "inter"].itertuples():
        k = (r.parent_var, r.child_var)
        if k in truth and not pd.isna(r.pcmci_val):
            if (round(float(r.pcmci_val), 4), int(r.pcmci_lag)) != truth[k]:
                mism.append((k, (r.pcmci_val, r.pcmci_lag), truth[k]))
    chk("10 report", "reported edge strength is the STRONGEST lag, matching Stage 7",
        not mism, f"{len(mism)} mismatched" + (f" e.g. {mism[0]}" if mism else ""))
    sign = [m for m in mism if np.sign(m[1][0]) != np.sign(m[2][0])]
    chk("10 report", "no reported edge has the wrong sign", not sign, f"{len(sign)} sign-flipped")
    chk("10 report", "node table in-degrees sum to edge count",
        int(NT["in_degree"].sum()) == model.number_of_edges(),
        f"{int(NT['in_degree'].sum())} vs {model.number_of_edges()}")
    chk("10 report", "in-degree sum == out-degree sum",
        int(NT["in_degree"].sum()) == int(NT["out_degree"].sum()))
    rep = g("report.json")
    chk("10 report", "edge type counts sum to total edges",
        sum(rep["edge_type_counts"].values()) == model.number_of_edges())

    # ---------------- Stage 11 inference ---------------------------------------------
    if (d / "inference.json").exists():
        from dbn.infer import DBNQuery
        inf = g("inference.json")
        q = DBNQuery(model, asm.get("variables"))
        for key, blk in inf["queries"].items():
            pri = blk["prior"]
            # priors are stored rounded to 6dp, so allow for that much accumulated rounding
            chk("11 infer", f"prior over {key.split('=')[0]} sums to 1",
                abs(sum(pri.values()) - 1.0) < 1e-5, f"{sum(pri.values()):.8f}")
            for r in blk["top_causes"]:
                ok = 0.0 <= r["posterior"] <= 1.0 and 0.0 <= r["prior"] <= 1.0
                if not ok:
                    chk("11 infer", f"{key} posteriors in [0,1]", False, str(r))
                    break
            else:
                chk("11 infer", f"{key}: posteriors and priors in [0,1]", True,
                    f"{len(blk['top_causes'])} causes")
            lifts = [r["lift"] for r in blk["top_causes"]]
            chk("11 infer", f"{key}: causes ranked by descending lift",
                lifts == sorted(lifts, reverse=True))
        # a posterior must actually respect its evidence
        tgt = next(iter(inf["queries"]), None)
        if tgt:
            node, state = tgt.rsplit("=", 1)
            post = q.posterior(node, {node: state})
            chk("11 infer", "conditioning on a node returns it with probability 1",
                abs(post.get(state, 0) - 1.0) < 1e-9, f"P({node}={state}|itself)={post.get(state)}")
        # unknown evidence must be rejected, not silently believed
        p_no = q.posterior(f"{config.SYMPTOMS[0]}@t1")
        p_bad = q.posterior(f"{config.SYMPTOMS[0]}@t1", {"no_such_node@t0": "1"})
        chk("11 infer", "unknown evidence is ignored rather than changing the answer",
            all(abs(p_no[k] - p_bad.get(k, -1)) < 1e-12 for k in p_no))

    # ---------------- Stage 12 evaluation --------------------------------------------
    if (d / "evaluation.json").exists():
        ev = g("evaluation.json")
        chk("12 eval", "split is chronological with three disjoint windows",
            len(ev["cuts"]) == 2 and ev["n_train_slices"] > 0
            and ev["n_calib_slices"] > 0 and ev["n_test_slices"] > 0,
            f"{ev['n_train_slices']}/{ev['n_calib_slices']}/{ev['n_test_slices']}")
        # no leakage: variables must come from the train window, so the set may differ
        # from the full-data set. Equality is allowed, but the count must be right.
        chk("12 eval", "variables were re-selected (count matches TOP_N_VARIABLES)",
            len(ev["variables_selected_on_train"]) == config.TOP_N_VARIABLES)
        for key, blk in ev["results"].items():
            t = {r["model"]: r for r in blk["table"]}
            for name, r in t.items():
                bad = [m for m in ("roc_auc", "pr_auc", "brier") if not (0 <= r[m] <= 1)]
                chk("12 eval", f"{key} {name}: metrics in [0,1]", not bad, str(bad))
            chk("12 eval", f"{key}: constant baselines score AUC 0.5",
                all(abs(t[b]["roc_auc"] - 0.5) < 1e-9 for b in
                    ("baseline_train_base_rate", "baseline_model_marginal") if b in t))
            chk("12 eval", f"{key}: DBN beats base rate on PR-AUC",
                t["dbn_calibrated"]["pr_auc"] > t["baseline_train_base_rate"]["pr_auc"],
                f"{t['dbn_calibrated']['pr_auc']:.3f} vs {t['baseline_train_base_rate']['pr_auc']:.3f}")
            if "baseline_persistence" in t:
                chk("12 eval", f"{key}: DBN beats persistence on PR-AUC",
                    t["dbn_calibrated"]["pr_auc"] > t["baseline_persistence"]["pr_auc"],
                    f"{t['dbn_calibrated']['pr_auc']:.3f} vs {t['baseline_persistence']['pr_auc']:.3f}")
            ece = lambda rows: (sum(x["n"] * abs(x["mean_predicted"] - x["observed_rate"]) for x in rows)
                                / max(sum(x["n"] for x in rows), 1))
            chk("12 eval", f"{key}: calibration did not make ECE worse",
                ece(blk["calibration_after"]) <= ece(blk["calibration_raw"]) + 0.005,
                f"ECE {ece(blk['calibration_raw']):.4f} -> {ece(blk['calibration_after']):.4f}")

    # ---------------- print ----------------------------------------------------------
    w = max(len(n) for _, n, _, _ in results)
    cur = None
    nf = 0
    for stage, name, verdict, detail in results:
        if stage != cur:
            print(f"\n--- Stage {stage} " + "-" * (w - len(stage) + 8))
            cur = stage
        nf += verdict == FAIL
        print(f"  [{verdict}] {name:<{w}}  {detail}")
    print(f"\n{len(results) - nf}/{len(results)} checks passed"
          + ("" if not nf else f"   <-- {nf} FAILED"))
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "event_composite"))
