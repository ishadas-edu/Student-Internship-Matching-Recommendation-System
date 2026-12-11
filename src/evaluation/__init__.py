"""Ranking metrics, baseline retrieval models, calibration, and evaluation suite."""

from importlib import import_module

_EXPORTS = {
    "compute_bm25_scores": (".baselines", "compute_bm25_scores"),
    "compute_popularity_scores": (".baselines", "compute_popularity_scores"),
    "compute_skill_overlap_scores": (".baselines", "compute_skill_overlap_scores"),
    "compute_tfidf_scores": (".baselines", "compute_tfidf_scores"),
    "rrf": (".baselines", "rrf"),
    "tokenize_for_bm25": (".baselines", "tokenize_for_bm25"),
    "evaluate_classification_threshold": (".evaluate", "evaluate_classification_threshold"),
    "evaluate_held_out_jobs": (".evaluate", "evaluate_held_out_jobs"),
    "evaluate_multi_k": (".evaluate", "evaluate_multi_k"),
    "fit_isotonic_calibration": (".evaluate", "fit_isotonic_calibration"),
    "fit_platt_calibration": (".evaluate", "fit_platt_calibration"),
    "run_shuffle_control": (".evaluate", "run_shuffle_control"),
    "calib_report": (".metrics", "calib_report"),
    "evaluate_method": (".metrics", "evaluate_method"),
    "evaluate_method_by_industry": (".metrics", "evaluate_method_by_industry"),
    "evaluate_method_tidy": (".metrics", "evaluate_method_tidy"),
    "precision_recall_ndcg_mrr_at_k": (".metrics", "precision_recall_ndcg_mrr_at_k"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        return getattr(import_module(mod_name, __name__), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
