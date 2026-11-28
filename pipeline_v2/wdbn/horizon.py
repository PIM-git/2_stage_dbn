"""Stage G - the 10-minute horizon.

k = ceil(HORIZON_S / WINDOW_S) windows: 20 at 30 s, 10 at 60 s, 7 at 90 s. The same wall-clock
question therefore costs a different number of Markov steps at each window width, and watching
that trade-off is the point of sweeping the width.

Two routes to the horizon, answering different questions.

DIRECT - carries the reported numbers. Window t is paired with window t+k and a second 2-TBN
is fit on those pairs, so the model is fit on the horizon it is asked about. Nothing is
unrolled and nothing is approximated. Its cross-slice parents come from a lag-k partial
correlation SCREEN that controls for the target's own value at t, so pure persistence does not
win every slot. That screen is deliberately not called causal discovery: at a 600 s lag with
this much autocorrelation, a causal claim would not be supportable, and the screen's job is to
pick which parents a CPT should condition on.

ITERATED - the mechanism, for interactive what-if queries. The lag-1 transition model is
unrolled k times with a Boyen-Koller factored filter: each step propagates exactly through the
CPTs, then the resulting belief is projected back onto a product of per-variable marginals,
because the exact joint (3^30 x 6 x 3 x 3) cannot be carried. Two checks bound the error and
neither is optional:

  k = 1, point-mass start.  The projection is lossless here (a point mass is already factored),
                            so the unroll must equal exact variable elimination on the full
                            2-TBN to EXACT_TOL. A mismatch is a bug, not an approximation.
  k > 1.                    Compared against a Monte Carlo rollout of the same transition
                            model, which makes no factorisation assumption.

Where direct and iterated disagree, direct is the one believed: the iterated path discards the
cross-variable correlation that the projection cannot hold, and 20 steps of that compounds.
"""
from __future__ import annotations
import json
import pickle

import numpy as np
import pandas as pd
from wdbn.pgmpy_compat import DiscreteBayesianNetwork, fit_cpds

import wconfig
from wdbn import exact, wassemble, wstructure
from wdbn.wstructure import alarm_of


def steps_for(window_s: float) -> int:
    return int(np.ceil(wconfig.HORIZON_S / window_s))


# ----------------------------------------------------------------------------------
# the lag-k screen
# ----------------------------------------------------------------------------------
def lagk_parents(df: pd.DataFrame, nodes: list[str], k: int, levels: int,
                 window_s: float) -> dict:
    """Cross-slice parents for the DIRECT horizon model.

    For each target j, the candidate score is the partial correlation between x_i(t) and
    x_j(t+k) controlling for x_j(t). Controlling for the target's own present value is what
    stops persistence from occupying every parent slot: without it the top parent of
    `state=Fault` at t+k is `state=Fault` at t, for every target, and nothing else gets in.

    Persistence is then added back explicitly as j -> j, because it is real and the CPT should
    carry it; it simply does not compete for the other slots.
    """
    d = wstructure.to_numeric(df, nodes, levels)
    cols = list(d.columns)
    A = d.to_numpy("float64")
    n = len(A)
    if n <= k + 10:
        raise ValueError(f"only {n} windows, cannot screen at lag {k}")

    X, Y = A[:n - k], A[k:]
    # drop zero-variance columns; a constant has no correlation and would divide by zero
    sx, sy = X.std(0), Y.std(0)
    live = (sx > 1e-12) & (sy > 1e-12)

    Xc = (X - X.mean(0)) / np.where(sx > 1e-12, sx, 1.0)
    Yc = (Y - Y.mean(0)) / np.where(sy > 1e-12, sy, 1.0)
    m = len(Xc)
    R_xy = (Xc.T @ Yc) / m          # R_xy[i, j] = corr(x_i(t), x_j(t+k))
    R_xx = (Xc.T @ Xc) / m          # corr(x_i(t), x_j(t))
    r_self = np.array([R_xy[j, j] for j in range(len(cols))])   # corr(x_j(t), x_j(t+k))

    out: dict[str, list] = {}
    detail: list[dict] = []
    for j, tgt in enumerate(cols):
        if not live[j]:
            out[tgt] = []
            continue
        r_xz = R_xx[:, j]                      # corr(x_i(t), x_j(t))
        r_yz = np.full(len(cols), r_self[j])   # corr(x_j(t+k), x_j(t))
        den = np.sqrt(np.clip((1 - r_xz ** 2) * (1 - r_yz ** 2), 1e-12, None))
        pc = (R_xy[:, j] - r_xz * r_yz) / den
        pc[~live] = 0.0
        pc[j] = 0.0                            # persistence handled separately

        order = np.argsort(-np.abs(pc))
        keep = [cols[i] for i in order
                if abs(pc[i]) >= wconfig.INTER_MIN_ABS_VAL][:wconfig.INTER_MAX_PARENTS]
        out[tgt] = keep
        for i in order[:wconfig.INTER_MAX_PARENTS]:
            if abs(pc[i]) >= wconfig.INTER_MIN_ABS_VAL:
                detail.append({"src": cols[i], "dst": tgt, "lag": k,
                               "lag_s": round(k * window_s, 1),
                               "pcorr": round(float(pc[i]), 4),
                               "raw_corr": round(float(R_xy[i, j]), 4)})

    detail.sort(key=lambda r: -abs(r["pcorr"]))
    persistence = [cols[j] for j in range(len(cols))
                   if live[j] and abs(r_self[j]) >= wconfig.INTER_MIN_ABS_VAL]
    return {"parents": out, "edges": detail, "persistence": persistence,
            "self_corr": {cols[j]: round(float(r_self[j]), 4) for j in range(len(cols))},
            "k": k, "lag_s": round(k * window_s, 1), "n_pairs": int(m),
            "screen": "partial corr of x_i(t) with x_j(t+k) controlling for x_j(t)"}


def fold_screen_edges(edges: list[dict]) -> list[dict]:
    """Collapse the screen's one-hot `state=<level>` columns back to the `state` variable.

    The screen runs on the numeric encoding, where state is six indicator columns, but the
    model has one six-level `state` node. Without this the assembler is handed a parent named
    `state=Producing` that does not exist as a variable, which is exactly the KeyError it
    raised. The strongest level per (src, dst, lag) is kept and recorded, matching how the
    PCMCI path folds its own output.
    """
    def base(c: str) -> str:
        return "state" if c.startswith(wstructure.STATE_PREFIX) else c

    out, best = [], {}
    for e in edges:
        s, d = base(e["src"]), base(e["dst"])
        if s == d:
            continue
        lvl = None
        if e["src"].startswith(wstructure.STATE_PREFIX):
            lvl = e["src"][len(wstructure.STATE_PREFIX):]
        if e["dst"].startswith(wstructure.STATE_PREFIX):
            lvl = e["dst"][len(wstructure.STATE_PREFIX):]
        rec = {**e, "src": s, "dst": d}
        if lvl is not None:
            rec["level"] = lvl
        k = (s, d, e["lag"])
        if abs(rec["pcorr"]) > abs(best.get(k, {"pcorr": 0.0})["pcorr"]):
            best[k] = rec
    out = list(best.values())
    out.sort(key=lambda r: -abs(r["pcorr"]))
    return out


def _fold_onehot(parents: dict[str, list]) -> dict[str, list]:
    """Map the one-hot state=<level> screen columns back to the single `state` variable."""
    def base(c: str) -> str:
        return "state" if c.startswith(wstructure.STATE_PREFIX) else c

    out: dict[str, list] = {}
    for dst, srcs in parents.items():
        d = base(dst)
        cur = out.setdefault(d, [])
        for s in srcs:
            b = base(s)
            if b != d and b not in cur:
                cur.append(b)
    return {k: v[:wconfig.INTER_MAX_PARENTS] for k, v in out.items()}


# ----------------------------------------------------------------------------------
# direct horizon model
# ----------------------------------------------------------------------------------
def pairs_at_lag(df: pd.DataFrame, nodes: list[str], k: int) -> pd.DataFrame:
    """Window t beside window t+k. The grid is contiguous, so the offset is exactly
    k * WINDOW_S seconds for every row - the property that makes this a horizon model
    rather than a count of state changes."""
    d = df[nodes].astype(str).reset_index(drop=True)
    t0 = d.iloc[:len(d) - k].add_suffix("@t0").reset_index(drop=True)
    t1 = d.iloc[k:].add_suffix("@t1").reset_index(drop=True)
    return pd.concat([t0, t1], axis=1)


def build_direct(df: pd.DataFrame, nodes: list[str], intra: dict, k: int, levels: int,
                 window_s: float, screen: dict | None = None) -> dict:
    scr = lagk_parents(df, nodes, k, levels, window_s) if screen is None else screen
    cross = _fold_onehot(scr["parents"])
    persist = sorted({("state" if p.startswith(wstructure.STATE_PREFIX) else p)
                      for p in scr["persistence"]})

    e: list[tuple] = []
    for u, v in (tuple(x) for x in intra["edges"]):
        e += [(f"{u}@t0", f"{v}@t0"), (f"{u}@t1", f"{v}@t1")]
    wired = []
    for dst, srcs in cross.items():
        for s in srcs:
            e.append((f"{s}@t0", f"{dst}@t1"))
            wired.append((s, dst))
    for v in persist:
        if v in nodes:
            e.append((f"{v}@t0", f"{v}@t1"))

    model = DiscreteBayesianNetwork()
    model.add_nodes_from([f"{n}@t0" for n in nodes] + [f"{n}@t1" for n in nodes])
    model.add_edges_from(e)

    data = pairs_at_lag(df, nodes, k)
    model.add_cpds(*fit_cpds(model, data, equivalent_sample_size=wconfig.BDEU_ESS))
    valid = bool(model.check_model())

    cross_alarm = [(u, v) for u, v in wired
                   if alarm_of(u) and alarm_of(v) and alarm_of(u) != alarm_of(v)]
    summary = {
        "k": k, "lag_s": round(k * window_s, 1), "window_s": window_s,
        "n_nodes": model.number_of_nodes(), "n_edges": model.number_of_edges(),
        "valid": valid, "n_pairs": int(len(data)),
        "n_cross_wired": len(wired), "n_cross_alarm": len(cross_alarm),
        "cross_alarm_edges": [list(x) for x in cross_alarm],
        "persistence": persist,
        "cpt": wassemble.cpt_occupancy(model, data),
        "screen_top": scr["edges"][:25],
    }
    return {"model": model, "data": data, "summary": summary, "screen": scr}


# ----------------------------------------------------------------------------------
# iterated horizon (Boyen-Koller)
# ----------------------------------------------------------------------------------
def auto_clusters(variables: list[str]) -> list[tuple]:
    """Partition the variables into belief clusters for the projection.

    The projection keeps each cluster's JOINT and discards only the correlation BETWEEN
    clusters, so the grouping decides what survives the unroll. Two groups, both chosen because
    the correlation inside them is exactly what a product of marginals destroys:

      context+outcome   state, cycle_slow, scrap together (6 x 3 x 3 = 54 cells). These are
                        tightly coupled: 'none' on both symptoms means the window produced
                        nothing, which is almost determined by the state. Split apart, the
                        independent product puts mass on combinations that never occur, and
                        the rare 'high' level inflates with every step.
      per-alarm         each alarm's own freq and dur (3 x 3 = 9 cells). These are two
                        measurements of one episode structure and carry a forced edge in the
                        model, so separating them is the worst possible split.

    Cross-alarm correlation is still discarded. That is the residual approximation, and the
    Monte Carlo comparison measures what it costs.
    """
    ctx = tuple(v for v in (list(wconfig.CONTEXT_NODES) + list(wconfig.SYMPTOMS))
                if v in variables)
    out: list[tuple] = [ctx] if ctx else []
    by_alarm: dict[str, list[str]] = {}
    for v in variables:
        a = alarm_of(v)
        if a is None:
            continue
        by_alarm.setdefault(a, []).append(v)
    for a in sorted(by_alarm):
        out.append(tuple(by_alarm[a]))
    placed = {v for c in out for v in c}
    out += [(v,) for v in variables if v not in placed]
    return out


class Iterated:
    """Unroll a lag-1 2-TBN with a clustered (Boyen-Koller) belief projection.

    Each step propagates EXACTLY through the transition CPTs; the only approximation is the
    projection of the resulting belief back onto a product of per-cluster joints, which is what
    keeps the state space bounded. `auto_clusters` explains the grouping.
    """

    def __init__(self, model, variables: list[str], clusters: list[tuple] | None = None):
        self.model = model
        self.vars = list(variables)
        self.t0 = [f"{v}@t0" for v in self.vars]
        self.t1 = [f"{v}@t1" for v in self.vars]
        self.states = {v: list(model.get_cpds(f"{v}@t1").state_names[f"{v}@t1"])
                       for v in self.vars}
        self.card = {v: len(s) for v, s in self.states.items()}
        self.clusters = auto_clusters(self.vars) if clusters is None else clusters
        bad = set(self.vars) ^ {v for c in self.clusters for v in c}
        if bad:
            raise ValueError(f"clusters must partition the variables; stray: {sorted(bad)}")
        # t1 CPDs only; the t0 intra CPDs are what the projection replaces
        self._t1_factors = [exact.from_cpd(model.get_cpds(n)) for n in self.t1]
        self._topo = self._t1_topo_order()
        self._oc: dict = {}             # elimination orders, shared across steps

    def _t1_topo_order(self) -> list[str]:
        import networkx as nx
        g = nx.DiGraph()
        g.add_nodes_from(self.t1)
        for u, v in self.model.edges():
            if u in set(self.t1) and v in set(self.t1):
                g.add_edge(u, v)
        return list(nx.topological_sort(g))

    # -- belief helpers ------------------------------------------------------------
    def _shape(self, cl: tuple) -> tuple:
        return tuple(self.card[v] for v in cl)

    def uniform(self) -> dict[tuple, np.ndarray]:
        return {cl: np.full(self._shape(cl), 1.0 / int(np.prod(self._shape(cl))))
                for cl in self.clusters}

    def point_mass(self, row: pd.Series) -> dict[tuple, np.ndarray]:
        b = {}
        for cl in self.clusters:
            p = np.zeros(self._shape(cl))
            p[tuple(self.states[v].index(str(row[v])) for v in cl)] = 1.0
            b[cl] = p
        return b

    def from_data(self, df: pd.DataFrame) -> dict[tuple, np.ndarray]:
        """Empirical cluster JOINTS as the starting belief when nothing is observed.

        Deliberately the joint and not the product of marginals: starting from a product
        would inject exactly the error the projection is trying to limit.
        """
        b = {}
        for cl in self.clusters:
            arr = np.zeros(self._shape(cl))
            idx = [df[v].astype(str).map({s: i for i, s in enumerate(self.states[v])})
                   .to_numpy() for v in cl]
            np.add.at(arr, tuple(idx), 1.0)
            tot = arr.sum()
            b[cl] = arr / tot if tot > 0 else np.full(self._shape(cl),
                                                      1.0 / arr.size)
        return b

    def marginals_of(self, belief: dict[tuple, np.ndarray]) -> dict[str, np.ndarray]:
        """Per-variable marginals read out of the cluster joints, for reporting."""
        out = {}
        for cl, arr in belief.items():
            for i, v in enumerate(cl):
                m = arr.sum(axis=tuple(j for j in range(len(cl)) if j != i))
                out[v] = m / m.sum()
        return out

    # -- one step ------------------------------------------------------------------
    def step(self, belief: dict[tuple, np.ndarray],
             clamp: dict[str, str] | None = None) -> dict[tuple, np.ndarray]:
        """Propagate one window, then project onto the cluster joints.

        `clamp` pins t0 variables to an observed level, which is how a what-if query holds an
        alarm on across the whole trajectory. Clamping inside a cluster conditions that
        cluster's joint rather than replacing it, so the other members keep their correlation
        with the clamped variable.
        """
        facs = []
        for cl in self.clusters:
            p = np.asarray(belief[cl], "float64")
            if clamp and any(v in clamp for v in cl):
                for i, v in enumerate(cl):
                    if v in clamp:
                        mask = np.zeros(self.card[v])
                        mask[self.states[v].index(str(clamp[v]))] = 1.0
                        shape = [1] * len(cl)
                        shape[i] = self.card[v]
                        p = p * mask.reshape(shape)
                s = p.sum()
                p = p / s if s > 0 else np.full_like(p, 1.0 / p.size)
            facs.append(exact.Factor(tuple(f"{v}@t0" for v in cl), p))

        eng = exact.Engine(facs + self._t1_factors, order_cache=self._oc)
        fs = eng._apply({})
        return {cl: eng.query_joint(tuple(f"{v}@t1" for v in cl), factors=fs)
                for cl in self.clusters}

    def unroll(self, belief0: dict[tuple, np.ndarray], k: int,
               clamp: dict[str, str] | None = None) -> list[dict[tuple, np.ndarray]]:
        out, b = [], belief0
        for _ in range(k):
            b = self.step(b, clamp=clamp)
            out.append(b)
        return out

    # -- validation ----------------------------------------------------------------
    def check_step_exact(self, row: pd.Series) -> dict:
        """k=1 from a point mass must equal exact VE on the full 2-TBN.

        The starting belief is a point mass, so the projection throws nothing away whatever the
        clustering is, and the two must agree to floating-point noise. This is the check that
        separates an approximation from a bug: if it fails, the propagation itself is wrong.
        """
        got = self.marginals_of(self.step(self.point_mass(row)))
        want = self._exact_next(row)
        dev = {v: float(np.abs(got[v] - want[v]).max()) for v in self.vars}
        worst = max(dev.values())
        return {"max_abs_dev": worst, "ok": bool(worst <= wconfig.EXACT_TOL),
                "tol": wconfig.EXACT_TOL,
                "worst_var": max(dev, key=dev.get)}

    def _exact_next(self, row: pd.Series) -> dict[str, np.ndarray]:
        """P(v@t1 | every variable at t0 observed), by exact VE on the full 2-TBN."""
        if not hasattr(self, "_full_eng"):
            self._full_eng = exact.Engine.from_model(self.model, )
        ev = {f"{v}@t0": self.states[v].index(str(row[v])) for v in self.vars}
        m = self._full_eng.marginals(self.t1, evidence=ev)
        return {v: m[f"{v}@t1"] for v in self.vars}

    def check_mc_step(self, row: pd.Series, n: int | None = None) -> dict:
        """The Monte Carlo sampler at k=1 from a point mass must match exact VE within its own
        sampling error.

        This is the check that licenses using Monte Carlo as the iterated path at all: it
        tests the CPT flattening, the parent-axis ordering and the inverse-CDF draw against an
        independent exact computation, on the one step where exact is available.
        """
        n = n or wconfig.MC_SAMPLES
        got = self.monte_carlo(self.point_mass(row), 1, n=n)[0]
        want = self._exact_next(row)
        se = 0.5 / np.sqrt(n)
        dev = {v: float(np.abs(got[v] - want[v]).max()) for v in self.vars}
        worst = max(dev.values())
        return {"max_abs_dev": round(worst, 5), "three_se": round(float(3 * se), 5),
                "ok": bool(worst <= 3 * se), "worst_var": max(dev, key=dev.get),
                "n": n}

    def support_audit(self, df: pd.DataFrame, two_slice: pd.DataFrame, k: int,
                      n: int | None = None, seed: int | None = None) -> dict:
        """How much of the rollout's mass sits in CPT cells no training pair ever filled.

        This is the mechanism behind the drift. A parent configuration absent from the fitted
        data has a CPT column that is pure BDeu prior, which on this model is uniform; a
        rollout that wanders into those cells is reading the prior, not the machine. Reported
        per step and per node so the claim is a measurement.
        """
        n = n or wconfig.MC_SAMPLES
        rng = np.random.default_rng(wconfig.MC_SEED if seed is None else seed)
        vi = {v: i for i, v in enumerate(self.vars)}

        # observed parent configurations per t1 node, as tuples of state INDICES
        seen: dict[str, set] = {}
        pars: dict[str, list] = {}
        for node in self.t1:
            cpd = self.model.get_cpds(node)
            par = [p for p in cpd.variables if p != node]
            pars[node] = par
            if not par:
                continue
            codes = []
            for p in par:
                names = list(cpd.state_names[p])
                base = p.rsplit("@", 1)[0]
                col = two_slice[p] if p in two_slice.columns else two_slice[base]
                codes.append(col.astype(str).map({s: i for i, s in enumerate(names)}).to_numpy())
            seen[node] = set(map(tuple, np.stack(codes, 1).tolist()))

        # rollout, tracking off-support hits
        cur = np.zeros((n, len(self.vars)), "int64")
        b0 = self.from_data(df)
        for cl in self.clusters:
            flat = np.asarray(b0[cl], "float64").ravel()
            flat = flat / flat.sum()
            unr = np.unravel_index(rng.choice(flat.size, size=n, p=flat), self._shape(cl))
            for i, v in enumerate(cl):
                cur[:, vi[v]] = unr[i]

        plan = self._mc_plan()
        per_step = []
        for s in range(k):
            nxt = np.zeros_like(cur)
            off: dict[str, float] = {}
            for node, par, cards, cdf in plan:
                base = node.rsplit("@", 1)[0]
                idx = np.zeros(n, "int64")
                cols = []
                for p, cc in zip(par, cards):
                    pb, psl = p.rsplit("@", 1)
                    col = cur[:, vi[pb]] if psl == "t0" else nxt[:, vi[pb]]
                    cols.append(col)
                    idx = idx * cc + col
                u = rng.random(n)
                nxt[:, vi[base]] = (cdf[idx] < u[:, None]).sum(1).clip(0, cdf.shape[1] - 1)
                if par and node in seen:
                    tup = list(map(tuple, np.stack(cols, 1).tolist()))
                    off[node] = round(float(np.mean([t not in seen[node] for t in tup])), 5)
            cur = nxt
            per_step.append({"step": s + 1,
                             "mean_off_support": round(float(np.mean(list(off.values()))), 5)
                             if off else 0.0,
                             "max_off_support": round(float(max(off.values())), 5) if off else 0.0,
                             "worst_node": max(off, key=off.get) if off else None})
        return {"per_step": per_step, "n_particles": n,
                "final_mean_off_support": per_step[-1]["mean_off_support"] if per_step else None}

    def markov_order_audit(self, df: pd.DataFrame, levels: int) -> dict:
        """Is the process first-order Markov at this window width? Tested, not assumed.

        A 2-TBN assumes v(t+2) carries no information about v(t) once v(t+1) is known. The
        test is the partial correlation of v(t) with v(t+2) controlling for v(t+1): under
        first-order Markov it is zero. A large value means a transition model conditioned on
        one previous window structurally cannot reproduce the long-run distribution, however
        well its CPTs are estimated, which is the candidate explanation for the rollout's
        drift away from the record's own marginals.

        Reported per variable with the sample size, so the residual correlation can be read
        against what counts as significant here (|r| ~ 3/sqrt(n) at 3 standard errors).
        """
        d = wstructure.to_numeric(df, self.vars, levels)
        n = len(d)
        rows = []
        for c in d.columns:
            x = d[c].to_numpy("float64")
            a, b, cc = x[:n - 2], x[1:n - 1], x[2:]
            if a.std() < 1e-12 or b.std() < 1e-12 or cc.std() < 1e-12:
                continue
            r_ac = float(np.corrcoef(a, cc)[0, 1])
            r_ab = float(np.corrcoef(a, b)[0, 1])
            r_bc = float(np.corrcoef(b, cc)[0, 1])
            den = np.sqrt(max((1 - r_ab ** 2) * (1 - r_bc ** 2), 1e-12))
            rows.append({"var": c, "corr_lag2": round(r_ac, 4),
                         "partial_lag2_given_lag1": round((r_ac - r_ab * r_bc) / den, 4),
                         "corr_lag1": round(r_ab, 4)})
        rows.sort(key=lambda r: -abs(r["partial_lag2_given_lag1"]))
        m = len(d) - 2
        three_se = 3.0 / np.sqrt(max(m, 1))
        viol = [r for r in rows if abs(r["partial_lag2_given_lag1"]) > three_se]
        return {"n_pairs": m, "three_se": round(float(three_se), 5),
                "n_variables_tested": len(rows),
                "n_violating_first_order": len(viol),
                "max_abs_partial": round(max((abs(r["partial_lag2_given_lag1"])
                                              for r in rows), default=0.0), 4),
                "median_abs_partial": round(float(np.median(
                    [abs(r["partial_lag2_given_lag1"]) for r in rows])) if rows else 0.0, 4),
                "worst": rows[:10],
                "verdict": ("first-order Markov is violated" if len(viol) > len(rows) / 2
                            else "mostly consistent with first-order Markov")}

    def _mc_plan(self):
        if getattr(self, "_plan_cache", None) is not None:
            return self._plan_cache
        plan = []
        for node in self._topo:
            cpd = self.model.get_cpds(node)
            f = exact.from_cpd(cpd)
            par = [p for p in f.vars if p != node]
            arr = np.transpose(f.values, [f.vars.index(x) for x in [*par, node]])
            cards = [len(cpd.state_names[p]) for p in par]
            flat = arr.reshape(-1, arr.shape[-1])
            flat = flat / np.maximum(flat.sum(1, keepdims=True), 1e-300)
            plan.append((node, par, cards, np.cumsum(flat, axis=1)))
        self._plan_cache = plan
        return plan

    def monte_carlo(self, belief0: dict[tuple, np.ndarray], k: int, n: int | None = None,
                    seed: int | None = None,
                    clamp: dict[str, str] | None = None) -> list[dict[str, np.ndarray]]:
        """Particle rollout of the same transition model, making no factorisation assumption.

        Each step samples the t1 variables in topological order from their CPTs given the
        already-sampled parents, so the cross-variable correlation the projection discards is
        retained here. Differences between this and `unroll` ARE the projection error.
        """
        n = n or wconfig.MC_SAMPLES
        rng = np.random.default_rng(wconfig.MC_SEED if seed is None else seed)

        cur = np.zeros((n, len(self.vars)), "int64")
        vi = {v: i for i, v in enumerate(self.vars)}
        # sample each cluster from its JOINT, so the starting particles carry the same
        # within-cluster correlation the factored path starts with. Sampling per variable
        # here would hand the comparison a head start it has not earned.
        for cl in self.clusters:
            p = np.asarray(belief0[cl], "float64")
            if clamp and any(v in clamp for v in cl):
                for i, v in enumerate(cl):
                    if v in clamp:
                        mask = np.zeros(self.card[v])
                        mask[self.states[v].index(str(clamp[v]))] = 1.0
                        shape = [1] * len(cl)
                        shape[i] = self.card[v]
                        p = p * mask.reshape(shape)
            flat = p.ravel()
            s = flat.sum()
            flat = flat / s if s > 0 else np.full_like(flat, 1.0 / flat.size)
            draw = rng.choice(flat.size, size=n, p=flat)
            unr = np.unravel_index(draw, p.shape)
            for i, v in enumerate(cl):
                cur[:, vi[v]] = unr[i]

        plan = self._mc_plan()
        out = []
        for _ in range(k):
            nxt = np.zeros_like(cur)
            for node, par, cards, cdf in plan:
                base = node.rsplit("@", 1)[0]
                idx = np.zeros(n, "int64")
                for p, c in zip(par, cards):
                    pb, pslice = p.rsplit("@", 1)
                    col = cur[:, vi[pb]] if pslice == "t0" else nxt[:, vi[pb]]
                    idx = idx * c + col
                u = rng.random(n)
                nxt[:, vi[base]] = (cdf[idx] < u[:, None]).sum(1).clip(0, cdf.shape[1] - 1)
            cur = nxt
            out.append({v: np.bincount(cur[:, vi[v]], minlength=self.card[v]) / n
                        for v in self.vars})
        return out

    def trajectory(self, df: pd.DataFrame, k: int, clamp: dict[str, str] | None = None,
                   method: str | None = None) -> list[dict[str, np.ndarray]]:
        """Per-variable marginals at each of k steps, by the configured iterated method."""
        method = method or wconfig.HORIZON_METHOD
        b0 = self.from_data(df)
        if method == "mc":
            return self.monte_carlo(b0, k, clamp=clamp)
        return [self.marginals_of(b) for b in self.unroll(b0, k, clamp=clamp)]

    def validate(self, df: pd.DataFrame, k: int, two_slice: pd.DataFrame | None = None,
                 n_rows: int = 5, compare_factored: bool | None = None,
                 levels: int | None = None) -> dict:
        """Every check the iterated path needs, on real rows drawn across the record.

        The sharpest of them is the drift from the record's own marginals. Over a long unroll
        with no evidence the belief should relax towards the distribution the data actually
        has; one that instead inflates a rare level is wrong however well it tracked early on.
        Monte Carlo has no projection error, so ITS drift isolates misspecification of the
        fitted transition model from error in the belief representation.
        """
        if compare_factored is None:
            compare_factored = wconfig.HORIZON_VALIDATE_FACTORED
        rng = np.random.default_rng(wconfig.MC_SEED)
        idx = rng.choice(len(df) - 1, size=min(n_rows, len(df) - 1), replace=False)
        rows = [df.iloc[int(i)] for i in idx]

        # The MC sampler is the path actually in use, so its check against exact VE always
        # runs: it is cheap and it is what licenses the reported trajectory.
        mc_checks = [self.check_mc_step(r) for r in rows[:2]]

        # The factored check validates `step()`, which is only reachable through the factored
        # unroll. Running it regardless was a mistake: `step()` eliminates the whole 2-TBN
        # down to each cluster joint, whose cost follows the moralised treewidth, and at K=15
        # an intermediate factor wanted 11.5 GiB - four sweep runs were SIGKILLed by it while
        # supposedly running with the factored comparison disabled. It is now tied to the
        # same flag, and a factor-budget failure is caught and reported rather than fatal.
        step_checks: list[dict] = []
        step_skipped = None
        if compare_factored:
            try:
                step_checks = [self.check_step_exact(r) for r in rows]
            except exact.FactorTooLarge as exc:
                step_skipped = f"factored path intractable here: {exc}"
            except MemoryError as exc:                          # noqa: BLE001
                step_skipped = f"factored path ran out of memory: {exc}"
        else:
            step_skipped = "compare_factored is off; the factored path is not in use"

        b0 = self.from_data(df)
        mc = self.monte_carlo(b0, k)
        se = 0.5 / np.sqrt(wconfig.MC_SAMPLES)
        emp = {v: np.array([(df[v].astype(str) == s).mean() for s in self.states[v]])
               for v in self.vars}

        fac = None
        if compare_factored and step_skipped is None:
            try:
                fac = [self.marginals_of(b) for b in self.unroll(b0, k)]
            except (exact.FactorTooLarge, MemoryError) as exc:  # noqa: BLE001
                step_skipped = f"factored unroll intractable here: {exc}"

        per_step = []
        for s in range(k):
            rec = {"step": s + 1,
                   "mc_drift_from_data": round(
                       max(float(np.abs(mc[s][v] - emp[v]).max()) for v in self.vars), 5)}
            if fac is not None:
                rec["factored_drift_from_data"] = round(
                    max(float(np.abs(fac[s][v] - emp[v]).max()) for v in self.vars), 5)
                dev = max(float(np.abs(fac[s][v] - mc[s][v]).max()) for v in self.vars)
                rec["factored_vs_mc"] = round(dev, 5)
                rec["within_3se"] = bool(dev <= 3 * se)
            per_step.append(rec)

        out = {
            "method": wconfig.HORIZON_METHOD,
            "clusters": [list(c) for c in self.clusters],
            "exact_step_checks": step_checks,
            # No checks run is NOT a pass. It is recorded as skipped, with the reason, so a
            # run that could not validate the factored path cannot be mistaken for one that
            # validated it successfully.
            "exact_step_ok": (bool(all(c["ok"] for c in step_checks)) if step_checks
                              else None),
            "exact_step_skipped": step_skipped,
            "mc_step_checks": mc_checks,
            "mc_step_ok": bool(all(c["ok"] for c in mc_checks)),
            "mc_samples": wconfig.MC_SAMPLES,
            "mc_3se": round(float(3 * se), 5),
            "per_step": per_step,
            "mc_final_drift": per_step[-1]["mc_drift_from_data"] if per_step else None,
            "factored_final_drift": (per_step[-1].get("factored_drift_from_data")
                                     if per_step else None),
        }
        if wconfig.SUPPORT_AUDIT and two_slice is not None:
            out["support_audit"] = self.support_audit(df, two_slice, k)
        if levels is not None:
            out["markov_order_audit"] = self.markov_order_audit(df, levels)
        return out
