"""Thin wrapper over the pgmpy calls this pipeline makes.

pgmpy 1.1 moved structure search and parameter estimation to a scikit-learn style
API and deprecated the old one. The two shapes are not drop-in:

    old: HillClimbSearch(data).estimate(scoring_method=..., max_indegree=...)
    new: HillClimbSearch(scoring_method=..., max_indegree=...,
                         return_type="dag").fit(data).causal_graph_

    old: BayesianEstimator(model, data, state_names=...).get_parameters(prior_type=...)
    new: DiscreteBayesianEstimator(state_names=..., prior_type=...).fit(model, data).parameters_

Two details matter. `return_type` now defaults to "pdag", so it must be set
explicitly or the search returns a partially directed graph instead of a DAG; and
the results come off trailing-underscore attributes rather than the return value.
Both wrappers below were checked to give bit-identical structures and CPT values
against the deprecated calls.

Keeping the calls here means the rest of the package reads the same as before and
there is one file to change when pgmpy 1.3 removes the old names for good.
"""
from __future__ import annotations

from pgmpy.causal_discovery import ExpertKnowledge, HillClimbSearch
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.parameter_estimator import DiscreteBayesianEstimator

__all__ = ["ExpertKnowledge", "DiscreteBayesianNetwork", "hill_climb", "fit_cpds"]


def hill_climb(data, scoring_method, max_indegree=None, expert_knowledge=None,
               show_progress=False):
    """Greedy structure search. Returns a DAG."""
    search = HillClimbSearch(
        scoring_method=scoring_method,
        max_indegree=max_indegree,
        expert_knowledge=expert_knowledge,
        return_type="dag",
        show_progress=show_progress,
    )
    return search.fit(data).causal_graph_


def fit_cpds(model, data, state_names=None, prior_type="BDeu",
             equivalent_sample_size=5):
    """Bayesian CPT estimation. Returns the list of fitted CPDs."""
    estimator = DiscreteBayesianEstimator(
        state_names=state_names,
        prior_type=prior_type,
        equivalent_sample_size=equivalent_sample_size,
    )
    return estimator.fit(model, data).parameters_
