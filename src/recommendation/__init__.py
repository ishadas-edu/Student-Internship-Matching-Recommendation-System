"""Recommendation post-processing: eligibility filtering, skill-gap analysis, ranking, and explanations."""

from importlib import import_module

_EXPORTS = {
    "check_eligibility": (".eligibility", "check_eligibility"),
    "compute_eligible_fractions": (".eligibility", "compute_eligible_fractions"),
    "explain_pair": (".explanation", "explain_pair"),
    "recommend_for_candidate": (".ranking", "recommend_for_candidate"),
    "skill_gap_analysis": (".skill_gap", "skill_gap_analysis"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        return getattr(import_module(mod_name, __name__), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
