"""Event-sliced DBN pipeline: ingest, alarm selection, structure, CPTs, evaluation.

pgmpy 1.1 raises a FutureWarning about `pgmpy.estimators.StructureScore` from its
own import chain (pgmpy.inference -> CausalInference -> estimators), so importing
pgmpy at all emits it no matter how this package calls the library. Our own calls
use the current API (see pgmpy_compat). The filter below silences that one message
only, by exact text, so any other deprecation still surfaces. Drop it once pgmpy
stops warning on its own imports.
"""
import warnings

warnings.filterwarnings(
    "ignore",
    message=r".*pgmpy\.estimators\.StructureScore.*is deprecated.*",
    category=FutureWarning,
)
