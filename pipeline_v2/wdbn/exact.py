"""Exact discrete inference by variable elimination, in numpy.

pgmpy's VariableElimination is used for spot checks, but it recomputes from scratch per query
and the horizon unroll needs every variable's marginal at every step, which is hundreds of
queries. This module stores a factor as an ndarray whose shape IS its cardinality tuple, so
multiply and sum-out become numpy broadcasting and an axis sum, and the elimination order is
cached per (eliminated-set, target).

Correctness rests on one convention, which `check_cpd_layout` verifies against pgmpy rather
than trusting: a pgmpy CPD's `.values` is already shaped as (card[node], card[parent_0], ...)
in the order given by `cpd.variables`.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np


# Exact elimination is only cheap while the intermediate factors stay small, and that depends
# on the moralised network's treewidth, not on the size of the answer. At K=15 an intermediate
# during elimination down to a 3-variable cluster joint reached shape
# (3,3,3,3,3,6,3,3,3,3,3,3,3,3,3,6,3,3) = 1.5e9 cells = 11.5 GiB, which numpy either refuses
# or the OOM killer resolves less politely (four sweep runs died with SIGKILL before this
# guard existed). A budget turns that into a named, catchable error that a caller can fall
# back from, which is the difference between a degraded result and a lost run.
MAX_FACTOR_CELLS = 40_000_000          # ~320 MB as float64


class FactorTooLarge(MemoryError):
    """An intermediate factor exceeded MAX_FACTOR_CELLS. Carries the shape for diagnosis."""

    def __init__(self, vars: tuple, cards: tuple) -> None:
        n = 1
        for c in cards:
            n *= c
        self.vars, self.cards, self.cells = vars, cards, n
        super().__init__(
            f"factor over {len(vars)} variables would hold {n:,} cells "
            f"({n * 8 / 2**30:.1f} GiB) > budget {MAX_FACTOR_CELLS:,}; "
            f"shape {cards}")


@dataclass
class Factor:
    vars: tuple
    values: np.ndarray          # shape == tuple(cards)

    @property
    def cards(self) -> tuple:
        return tuple(self.values.shape)

    def __repr__(self) -> str:
        return f"Factor({list(self.vars)}, shape={self.values.shape})"


def from_cpd(cpd) -> Factor:
    """pgmpy TabularCPD -> Factor over (node, *parents)."""
    v = tuple(cpd.variables)
    arr = np.asarray(cpd.values, dtype="float64")
    want = tuple(len(cpd.state_names[x]) for x in v)
    if arr.shape != want:
        arr = arr.reshape(want)
    return Factor(v, arr)


def check_cpd_layout(model, data, node: str, tol: float = 0.08) -> dict:
    """Verify the CPD axis convention empirically on one node with parents.

    Takes the node's own CPD, reads off P(node=s | parents=cfg) for the parent configurations
    the data actually contains, and compares with the raw conditional frequency. BDeu smoothing
    makes exact agreement impossible, so configurations are only compared where the data has
    enough rows for the prior to be a small perturbation.
    """
    import pandas as pd
    cpd = model.get_cpds(node)
    par = [v for v in cpd.variables if v != node]
    if not par:
        return {"node": node, "checked": 0, "matched": 0, "skipped": "no parents"}
    f = from_cpd(cpd)
    states = list(cpd.state_names[node])
    pidx = [f.vars.index(p) for p in par]
    nidx = f.vars.index(node)

    checked = matched = 0
    worst = 0.0
    for cfg, grp in data.groupby(par, observed=True):
        if len(grp) < 200:
            continue
        cfg = cfg if isinstance(cfg, tuple) else (cfg,)
        sel: list = [slice(None)] * len(f.vars)
        for p, c, ax in zip(par, cfg, pidx):
            sel[ax] = list(cpd.state_names[p]).index(c)
        col = np.asarray(f.values[tuple(sel)]).ravel()
        emp = grp[node].value_counts(normalize=True)
        emp = np.array([emp.get(s, 0.0) for s in states])
        d = float(np.abs(col - emp).max())
        worst = max(worst, d)
        checked += 1
        matched += int(d <= tol)
    return {"node": node, "n_parents": len(par), "checked": checked, "matched": matched,
            "max_abs_dev": round(worst, 5),
            "ok": bool(checked == 0 or matched / checked >= 0.85)}


# ----------------------------------------------------------------------------------
def _align(f: Factor, vars: tuple) -> np.ndarray:
    """f.values broadcast to the axis order `vars` (f.vars must be a subset)."""
    order = [f.vars.index(v) for v in vars if v in f.vars]
    arr = np.transpose(f.values, order)
    shape = [f.values.shape[f.vars.index(v)] if v in f.vars else 1 for v in vars]
    return arr.reshape(shape)


def multiply(a: Factor, b: Factor) -> Factor:
    vars = a.vars + tuple(v for v in b.vars if v not in a.vars)
    cards = tuple(a.values.shape[a.vars.index(v)] if v in a.vars
                  else b.values.shape[b.vars.index(v)] for v in vars)
    n = 1
    for c in cards:
        n *= c
    if n > MAX_FACTOR_CELLS:
        raise FactorTooLarge(vars, cards)
    return Factor(vars, _align(a, vars) * _align(b, vars))


def sum_out(f: Factor, v) -> Factor:
    i = f.vars.index(v)
    return Factor(f.vars[:i] + f.vars[i + 1:], f.values.sum(axis=i))


def restrict(f: Factor, v, idx: int) -> Factor:
    i = f.vars.index(v)
    return Factor(f.vars[:i] + f.vars[i + 1:], np.take(f.values, idx, axis=i))


def min_degree_order(factors: list[Factor], eliminate: set) -> list:
    """Min-degree heuristic over the moralised factor graph."""
    adj: dict = {v: set() for f in factors for v in f.vars}
    for f in factors:
        for v in f.vars:
            adj[v] |= set(f.vars) - {v}
    rest = {v for v in eliminate if v in adj}
    order = []
    while rest:
        v = min(rest, key=lambda x: (len(adj[x] & (rest | set())), str(x)))
        nb = adj[v] - {v}
        for a in nb:                            # moralise: connect v's neighbours
            adj[a] |= nb - {a}
            adj[a].discard(v)
        adj.pop(v, None)
        rest.discard(v)
        order.append(v)
    return order


class Engine:
    """A factor set you can query repeatedly. Factors are immutable; evidence is applied by
    restriction into a fresh list, so one Engine serves many evidence settings.

    `order_cache` can be shared between Engines that have the SAME variable structure but
    different factor values. The horizon unroll builds a fresh Engine every step with an
    identical graph and new belief numbers, so handing it a shared cache turns the elimination
    ordering into a one-off cost instead of a per-step one.
    """

    def __init__(self, factors: list[Factor], order_cache: dict | None = None):
        self.factors = factors
        self.vars = sorted({v for f in factors for v in f.vars}, key=str)
        self._order_cache: dict = {} if order_cache is None else order_cache

    @classmethod
    def from_model(cls, model) -> "Engine":
        return cls([from_cpd(model.get_cpds(n)) for n in model.nodes()])

    def _apply(self, evidence: dict[str, int]) -> list[Factor]:
        if not evidence:
            return list(self.factors)
        out = []
        for f in self.factors:
            g = f
            for v, i in evidence.items():
                if v in g.vars:
                    g = restrict(g, v, i)
            out.append(g)
        return out

    def query(self, target, factors: list[Factor] | None = None,
              evidence: dict[str, int] | None = None) -> np.ndarray:
        fs = self._apply(evidence or {}) if factors is None else factors
        keep = {target}
        elim = {v for f in fs for v in f.vars} - keep
        key = (target, frozenset(elim))
        order = self._order_cache.get(key)
        if order is None:
            order = min_degree_order(fs, elim)
            self._order_cache[key] = order

        pool = list(fs)
        for v in order:
            touch = [f for f in pool if v in f.vars]
            if not touch:
                continue
            pool = [f for f in pool if v not in f.vars]
            acc = touch[0]
            for f in touch[1:]:
                acc = multiply(acc, f)
            pool.append(sum_out(acc, v))

        acc = None
        for f in pool:
            acc = f if acc is None else multiply(acc, f)
        if acc is None:
            raise RuntimeError(f"no factor mentions {target!r}")
        vals = _align(acc, (target,)).ravel().astype("float64")
        s = vals.sum()
        if not np.isfinite(s) or s <= 0:
            raise FloatingPointError(f"degenerate normalisation for {target!r} (sum={s})")
        return vals / s

    def marginals(self, targets: list, evidence: dict[str, int] | None = None) -> dict:
        """Several marginals under one evidence setting, sharing the restriction pass."""
        fs = self._apply(evidence or {})
        return {t: self.query(t, factors=fs) for t in targets}

    def query_joint(self, targets: tuple, factors: list[Factor] | None = None,
                    evidence: dict[str, int] | None = None) -> np.ndarray:
        """The JOINT over several variables, axes in the order given.

        Needed by the clustered belief projection, which keeps the within-cluster joint rather
        than a product of that cluster's marginals.
        """
        if len(targets) == 1:
            return self.query(targets[0], factors=factors, evidence=evidence)
        fs = self._apply(evidence or {}) if factors is None else factors
        keep = set(targets)
        elim = {v for f in fs for v in f.vars} - keep
        key = (tuple(targets), frozenset(elim))
        order = self._order_cache.get(key)
        if order is None:
            order = min_degree_order(fs, elim)
            self._order_cache[key] = order

        pool = list(fs)
        for v in order:
            touch = [f for f in pool if v in f.vars]
            if not touch:
                continue
            pool = [f for f in pool if v not in f.vars]
            acc = touch[0]
            for f in touch[1:]:
                acc = multiply(acc, f)
            pool.append(sum_out(acc, v))

        acc = None
        for f in pool:
            acc = f if acc is None else multiply(acc, f)
        if acc is None:
            raise RuntimeError(f"no factor mentions any of {targets}")
        arr = _align(acc, tuple(targets))
        arr = np.asarray(arr, "float64")
        # _align leaves size-1 axes for absent vars; none should be absent here
        arr = arr.reshape([acc.values.shape[acc.vars.index(t)] for t in targets])
        s = arr.sum()
        if not np.isfinite(s) or s <= 0:
            raise FloatingPointError(f"degenerate normalisation for {targets} (sum={s})")
        return arr / s
