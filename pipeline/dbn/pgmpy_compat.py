"""Compatibility layer over pgmpy's structure- and parameter-learning API.
"""

from __future__ import annotations

import inspect
from typing import Any, Optional

import pgmpy

PGMPY_VERSION: str = getattr(pgmpy, "__version__", "unknown")

__all__ = [
    "ExpertKnowledge",
    "hill_climb",
    "DiscreteBayesianNetwork",
    "fit_cpds",
    "PGMPY_VERSION",
]


def _first_available(candidates):
    """Return the first (module, attr) pair that resolves, else None."""
    for mod_name, attr in candidates:
        try:
            mod = __import__(mod_name, fromlist=[attr])
        except Exception:
            continue
        obj = getattr(mod, attr, None)
        if obj is not None:
            return obj, f"{mod_name}.{attr}"
    return None, ""


# --------------------------------------------------------------------------
# Class lookups. Non-deprecated locations are listed first.
# --------------------------------------------------------------------------

ExpertKnowledge, _EK_SOURCE = _first_available([
    ("pgmpy.causal_discovery", "ExpertKnowledge"),
    ("pgmpy.estimators", "ExpertKnowledge"),
    ("pgmpy.base", "ExpertKnowledge"),
])

DiscreteBayesianNetwork, _BN_SOURCE = _first_available([
    ("pgmpy.models", "DiscreteBayesianNetwork"),
    ("pgmpy.models", "BayesianNetwork"),
    ("pgmpy.models", "BayesianModel"),
])

_HCS_NEW, _HCS_NEW_SRC = _first_available([
    ("pgmpy.causal_discovery", "HillClimbSearch"),
])
_HCS_OLD, _HCS_OLD_SRC = _first_available([
    ("pgmpy.estimators", "HillClimbSearch"),
])

_PE_NEW, _PE_NEW_SRC = _first_available([
    ("pgmpy.parameter_estimator", "DiscreteBayesianEstimator"),
    ("pgmpy.parameter_estimator.discrete_bayesian", "DiscreteBayesianEstimator"),
])
_PE_OLD, _PE_OLD_SRC = _first_available([
    ("pgmpy.estimators", "BayesianEstimator"),
])

for _obj, _what in ((ExpertKnowledge, "ExpertKnowledge"),
                    (DiscreteBayesianNetwork, "a discrete Bayesian network class")):
    if _obj is None:  # pragma: no cover
        raise ImportError(
            f"Could not locate {_what} in pgmpy {PGMPY_VERSION}. "
            "This pipeline is validated against pgmpy ~=1.1.2."
        )

if _HCS_NEW is None and _HCS_OLD is None:  # pragma: no cover
    raise ImportError(f"No HillClimbSearch in pgmpy {PGMPY_VERSION}.")
if _PE_NEW is None and _PE_OLD is None:  # pragma: no cover
    raise ImportError(f"No Bayesian parameter estimator in pgmpy {PGMPY_VERSION}.")


def _accepted(callable_obj) -> set:
    try:
        return set(inspect.signature(callable_obj).parameters)
    except (TypeError, ValueError):  # pragma: no cover
        return set()


def _keep(mapping: dict, allowed: set) -> dict:
    return {k: v for k, v in mapping.items() if v is not None and k in allowed}


# --------------------------------------------------------------------------
# Structure search
# --------------------------------------------------------------------------

def hill_climb(
    data,
    scoring_method: Any = "bic-d",
    max_indegree: Optional[int] = None,
    expert_knowledge: Any = None,
    tabu_length: int = 100,
    epsilon: float = 1e-4,
    max_iter: int = 1_000_000,
    start_dag: Any = None,
    show_progress: bool = False,
    use_cache: bool = True,
    # tolerated aliases
    score: Any = None,
    max_parents: Optional[int] = None,
    **kwargs: Any,
):
    """Greedy hill-climbing structure search. Always returns a DAG."""
    if score is not None and scoring_method in (None, "bic-d"):
        scoring_method = score
    if max_parents is not None and max_indegree is None:
        max_indegree = max_parents

    common = {
        "scoring_method": scoring_method,
        "max_indegree": max_indegree,
        "expert_knowledge": expert_knowledge,
        "tabu_length": tabu_length,
        "epsilon": epsilon,
        "max_iter": max_iter,
        "start_dag": start_dag,
        "show_progress": show_progress,
    }

    if _HCS_NEW is not None:
        allowed = _accepted(_HCS_NEW.__init__)
        init_kw = _keep(common, allowed)
        if "return_type" in allowed:
            # defaults to "pdag", which parameter estimation cannot consume
            init_kw["return_type"] = "dag"
        init_kw.update(_keep(kwargs, allowed))

        searcher = _HCS_NEW(**init_kw)
        fitted = searcher.fit(data)
        return _as_dag(fitted if fitted is not None else searcher)

    # deprecated path: data at construction, options on estimate()
    init_allowed = _accepted(_HCS_OLD.__init__)
    init_kw = {"use_cache": use_cache} if "use_cache" in init_allowed else {}
    est = _HCS_OLD(data, **init_kw)

    allowed = _accepted(est.estimate)
    call_kw = _keep(common, allowed)
    call_kw.update(_keep(kwargs, allowed))
    return _as_dag(est.estimate(**call_kw))


def _as_dag(result: Any):
    """Pull a DAG out of whatever the search returned."""
    for attr in ("causal_graph_", "dag_", "model_", "structure_"):
        candidate = getattr(result, attr, None)
        if candidate is not None:
            result = candidate
            break

    if hasattr(result, "to_dag") and not _is_dag(result):
        result = result.to_dag()
    return result


def _is_dag(obj: Any) -> bool:
    try:
        from pgmpy.base import DAG
    except Exception:  # pragma: no cover
        return True
    return isinstance(obj, DAG)


# --------------------------------------------------------------------------
# Parameter estimation
# --------------------------------------------------------------------------

def fit_cpds(
    model: Any,
    data,
    prior_type: str = "BDeu",
    equivalent_sample_size: int = 5,
    state_names: Optional[dict] = None,
    pseudo_counts: Any = None,
    n_jobs: int = 1,
    **kwargs: Any,
) -> list:
    """Estimate Bayesian CPDs for `model` from `data`.

    Returns a LIST of TabularCPD and does NOT attach them, so the caller stays
    in control:

        model.add_cpds(*fit_cpds(model, data, equivalent_sample_size=5))

    The Dirichlet prior is not optional here. Several parent configurations of
    the rare targets are observed only a handful of times over a month of
    data, and a maximum-likelihood estimate for those collapses to 0 or 1.
    """
    common = {
        "prior_type": prior_type,
        "equivalent_sample_size": equivalent_sample_size,
        "state_names": state_names,
        "pseudo_counts": pseudo_counts,
        "n_jobs": n_jobs,
    }

    if _PE_NEW is not None:
        allowed = _accepted(_PE_NEW.__init__)
        init_kw = _keep(common, allowed)
        init_kw.update(_keep(kwargs, allowed))

        est = _PE_NEW(**init_kw)
        fitted = est.fit(model, data)
        target = fitted if fitted is not None else est
        cpds = getattr(target, "parameters_", None)
        if cpds is None:  # pragma: no cover
            cpds = getattr(est, "parameters_")
        return list(cpds)

    # deprecated path
    init_allowed = _accepted(_PE_OLD.__init__)
    init_kw = {}
    if state_names is not None and "state_names" in init_allowed:
        init_kw["state_names"] = state_names

    est = _PE_OLD(model, data, **init_kw)
    allowed = _accepted(est.get_parameters)
    call_kw = _keep(
        {k: v for k, v in common.items() if k != "state_names"}, allowed
    )
    call_kw.update(_keep(kwargs, allowed))
    return list(est.get_parameters(**call_kw))