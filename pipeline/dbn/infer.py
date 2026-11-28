"""Stage 11 - inference. The part that makes this a diagnostic model rather than a
structure-learning exercise.

Three question shapes, all exact (variable elimination; the moralised network's largest
clique is 9 nodes, so exact inference is cheap here and no sampling is needed):

  predict   P(symptom@t1 | what is true now)        - forward, "what is about to happen"
  diagnose  P(cause@t0   | what was just observed)  - BACKWARD, the project's actual goal:
            see an alarm or a symptom, read back which upstream conditions are now more
            likely than their baseline
  explain   the single most probable joint assignment of the candidate causes (MAP)

Diagnosis is ranked by LIFT = posterior / prior, not by posterior alone. A cause that is
active 55 % of the time and rises to 60 % is far less informative than one that is active
0.1 % of the time and rises to 5 %, even though the first has the higher posterior.
"""
from __future__ import annotations
import json
from pathlib import Path
import pickle

import numpy as np, pandas as pd
from pgmpy.inference import VariableElimination

import config
from dbn.common import node_list, log

T0, T1 = "@t0", "@t1"


class DBNQuery:
    """A fitted 2-TBN you can ask questions of."""

    def __init__(self, model, var_names=None):
        self.model = model
        self.ve = VariableElimination(model)
        self.nodes = set(model.nodes())
        self.vars = var_names or sorted({n.rsplit("@", 1)[0] for n in self.nodes})
        self._states = {n: list(model.get_cpds(n).state_names[n]) for n in self.nodes}
        self._prior_cache: dict[str, dict] = {}

    # ---------------------------------------------------------------- helpers
    def states(self, node: str) -> list:
        return self._states[node]

    def _check(self, evidence: dict) -> dict:
        """Drop evidence the network cannot accept, and say why. Silently passing an unknown
        state to pgmpy raises deep in the engine with an unhelpful message."""
        ok = {}
        for k, v in (evidence or {}).items():
            if k not in self.nodes:
                log.debug("evidence %s: no such node, ignored", k)
                continue
            v = str(v)
            if v not in self._states[k]:
                log.debug("evidence %s=%s: unseen state (known: %s), ignored", k, v, self._states[k])
                continue
            ok[k] = v
        return ok

    def prior(self, node: str) -> dict:
        if node not in self._prior_cache:
            q = self.ve.query([node], show_progress=False)
            self._prior_cache[node] = {s: float(p) for s, p in zip(q.state_names[node], q.values)}
        return self._prior_cache[node]

    # ---------------------------------------------------------------- queries
    def posterior(self, node: str, evidence: dict | None = None) -> dict:
        """P(node | evidence) as {state: probability}."""
        ev = self._check(evidence)
        if node not in self.nodes:
            return {}
        if node in ev:
            # conditioning a node on itself: the answer is degenerate, and pgmpy will not
            # accept a query variable that is also evidence. Do NOT silently drop the
            # evidence instead - that returns the prior and looks like a wrong answer.
            return {s: (1.0 if s == ev[node] else 0.0) for s in self._states[node]}
        q = self.ve.query([node], evidence=ev or None, show_progress=False)
        return {s: float(p) for s, p in zip(q.state_names[node], q.values)}

    def predict(self, target: str, evidence: dict | None = None,
                target_state: str | None = None) -> float:
        """P(target = target_state | evidence). Forward / predictive direction."""
        post = self.posterior(target, evidence)
        if not post:
            return float("nan")
        if target_state is None:
            target_state = max(post, key=post.get)
        return post.get(str(target_state), 0.0)

    def diagnose(self, observed: dict, candidates: list[str] | None = None,
                 cause_slice: str = T0, min_lift: float = 1.0) -> pd.DataFrame:
        """Backward query: given what was observed, which causes became more likely?

        observed    e.g. {"scrap@t1": "high"} or {"clamp@t1": "1", "state@t1": "Fault"}
        candidates  base variable names to consider as causes; default = all non-symptom
                    variables, taken at `cause_slice`
        Returns one row per (cause, state) with prior, posterior and lift, ranked by lift.
        """
        ev = self._check(observed)
        if not ev:
            return pd.DataFrame()
        if candidates is None:
            candidates = [v for v in self.vars if v not in config.SYMPTOMS]
        rows = []
        for v in candidates:
            node = f"{v}{cause_slice}"
            if node not in self.nodes or node in ev:
                continue
            pri, post = self.prior(node), self.posterior(node, ev)
            for s in self._states[node]:
                p0, p1 = pri.get(s, 0.0), post.get(s, 0.0)
                if s in ("0", config.SYMPTOM_STATE_NONE):
                    continue                       # "not active" is not a cause
                rows.append({"cause": v, "node": node, "state": s,
                             "prior": round(p0, 6), "posterior": round(p1, 6),
                             "lift": round(p1 / p0, 3) if p0 > 0 else float("inf"),
                             "abs_change": round(p1 - p0, 6)})
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df = df[df["lift"] >= min_lift]
        return df.sort_values(["lift", "posterior"], ascending=False).reset_index(drop=True)

    def explain(self, observed: dict, candidates: list[str] | None = None,
                cause_slice: str = T0) -> dict:
        """MAP assignment of the candidate causes given the observation."""
        ev = self._check(observed)
        if candidates is None:
            candidates = [v for v in self.vars if v not in config.SYMPTOMS]
        qv = [f"{v}{cause_slice}" for v in candidates
              if f"{v}{cause_slice}" in self.nodes and f"{v}{cause_slice}" not in ev]
        if not qv:
            return {}
        return self.ve.map_query(qv, evidence=ev or None, show_progress=False)

    def markov_blanket_evidence(self, row: pd.Series, target: str) -> dict:
        """Evidence dict for one slice pair, restricted to the target's Markov blanket.
        Conditioning on the blanket is sufficient and much cheaper than the whole slice."""
        mb = set(self.model.get_parents(target))
        for c in self.model.get_children(target):
            mb.add(c)
            mb |= set(self.model.get_parents(c))
        mb.discard(target)
        return {k: str(row[k]) for k in mb if k in row.index}


# -------------------------------------------------------------------- loading
def load(tag: str | None = None) -> tuple[DBNQuery, dict]:
    d = config.OUT_DIR / tag if tag else config.OUT_DIR
    with open(d / "dbn_2tbn.pkl", "rb") as fh:
        model = pickle.load(fh)
    asm = json.load(open(d / "assemble.json"))
    return DBNQuery(model, asm.get("variables")), asm


# -------------------------------------------------------------------- stage entry
def _symptom_targets(q: DBNQuery) -> list[tuple[str, str]]:
    """(node, state) pairs worth diagnosing: each symptom's elevated state, plus Fault."""
    out = []
    for s in config.SYMPTOMS:
        n = f"{s}{T1}"
        if n in q.nodes:
            st = q.states(n)
            hi = config.SYMPTOM_STATE_HIGH if config.SYMPTOM_STATE_HIGH in st else st[-1]
            out.append((n, hi))
    if f"state{T1}" in q.nodes and "Fault" in q.states(f"state{T1}"):
        out.append((f"state{T1}", "Fault"))
    return out


def run(slices, var_set, tag: str | None = None):
    """Produce the diagnostic tables: for each symptom, the ranked likely causes."""
    q, asm = load(tag)
    df = slices[config.CYCLE_S]
    nodes = node_list(var_set, df)

    # support counts, so a cause resting on four slices is visible as such
    sup = {}
    for v in nodes:
        if v in df.columns:
            sup[v] = df[v].astype(str).value_counts().to_dict()

    # alarm variables are actionable causes; state and dwell are context, not something a
    # maintenance engineer can go and fix. Both are useful, but they should not be mixed in
    # one ranked list.
    CONTEXT = {"state", "dwell"}

    out = {"variables": nodes, "queries": {}}
    md = ["# Diagnostic queries\n",
          "Observe something, read back which upstream conditions became more likely than "
          "their baseline. Ranked by **lift** = posterior / prior, because a cause that is "
          "active half the time and rises slightly is less informative than a rare one that "
          "jumps. `n_slices` is how often that cause state occurs in the data at all.\n"]
    for node, state in _symptom_targets(q):
        base = node.rsplit("@", 1)[0]
        pri = q.prior(node)
        d = q.diagnose({node: state})
        if not d.empty:
            d["kind"] = np.where(d["cause"].isin(CONTEXT), "context", "alarm")
            d["n_slices"] = [int(sup.get(c, {}).get(s, 0)) for c, s in zip(d["cause"], d["state"])]
            d.to_csv(config.OUT_DIR / f"diagnose_{base}.csv", index=False)
            md.append(f"\n## Observed: `{node}` = **{state}**  (baseline {pri.get(state, float('nan')):.4f})\n")
            for kind, label in (("alarm", "Actionable causes"), ("context", "Machine context")):
                s = d[d["kind"] == kind].head(6)
                if s.empty:
                    continue
                md.append(f"\n**{label}**\n")
                md.append("| cause | state | prior | posterior | lift | n slices |")
                md.append("|---|---|---|---|---|---|")
                for r in s.itertuples():
                    md.append(f"| {r.cause} | {r.state} | {r.prior:.4f} | {r.posterior:.4f} "
                              f"| **{r.lift:.2f}x** | {r.n_slices} |")
        mapq = q.explain({node: state})
        out["queries"][f"{node}={state}"] = {
            "prior": {k: round(v, 6) for k, v in pri.items()},
            "observed_state": state,
            "top_causes": d.head(12).to_dict("records") if not d.empty else [],
            "map_explanation": {k: str(v) for k, v in mapq.items()},
        }
        log.info("diagnose %-16s prior %.4f -> top causes: %s", f"{node}={state}",
                 pri.get(state, float("nan")),
                 ", ".join(f"{r['cause']}={r['state']}(x{r['lift']:.1f})"
                           for r in d.head(4).to_dict("records")) if not d.empty else "(none)")

    # a worked forward query, for the write-up
    fwd = {}
    for s in config.SYMPTOMS:
        n = f"{s}{T1}"
        if n not in q.nodes:
            continue
        st = config.SYMPTOM_STATE_HIGH if config.SYMPTOM_STATE_HIGH in q.states(n) else q.states(n)[-1]
        base = q.prior(n).get(st, float("nan"))
        row = {"base_rate": round(base, 6)}
        for ev_var, ev_val in (("sensor", "1"), ("clamp", "1"), ("safety", "1")):
            k = f"{ev_var}{T0}"
            if k in q.nodes:
                p = q.predict(n, {k: ev_val}, st)
                row[f"given_{ev_var}_active"] = {"p": round(p, 6),
                                                 "lift": round(p / base, 2) if base else None}
        fwd[f"{n}={st}"] = row
    out["predictive"] = fwd

    md.append("\n## Forward (predictive) queries\n")
    md.append("| target | baseline | given sensor active | given clamp active | given safety active |")
    md.append("|---|---|---|---|---|")
    for k, v in fwd.items():
        cells = []
        for ev in ("sensor", "clamp", "safety"):
            e = v.get(f"given_{ev}_active")
            cells.append(f"{e['p']:.4f} (**{e['lift']:.1f}x**)" if e else "-")
        md.append(f"| `{k}` | {v['base_rate']:.4f} | " + " | ".join(cells) + " |")

    open(config.OUT_DIR / "diagnostics.md", "w").write("\n".join(md) + "\n")
    json.dump(out, open(config.OUT_DIR / "inference.json", "w"), indent=1)
    return out
