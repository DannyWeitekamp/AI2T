from .how import BaseHow, SetChaining, ExplanationSet, register_how

# NLPSetChaining is built on numba-CRE planner internals that CCRE doesn't
#  have, so it is unavailable until it is ported.
try:
    from .nlp.nlp_sc_planner import NLPSetChaining
except ImportError:
    NLPSetChaining = None
