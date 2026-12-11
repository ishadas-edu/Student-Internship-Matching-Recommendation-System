"""Training dataset builders, loss functions, negative sampling, and training loops."""

from importlib import import_module

_EXPORTS = {
    "build_candidate_split": (".dataset", "build_candidate_split"),
    "build_job_split": (".dataset", "build_job_split"),
    "build_local_unit_tensors": (".dataset", "build_local_unit_tensors"),
    "build_pointwise_pairs": (".dataset", "build_pointwise_pairs"),
    "encode_global_features": (".dataset", "encode_global_features"),
    "full_catalog_softplus_loss": (".losses", "full_catalog_softplus_loss"),
    "group_softmax_loss": (".losses", "group_softmax_loss"),
    "margin_loss": (".losses", "margin_loss"),
    "pointwise_margin_loss": (".losses", "pointwise_margin_loss"),
    "build_listwise_groups": (".negative_sampling", "build_listwise_groups"),
    "sample_hard_and_easy_negatives": (".negative_sampling", "sample_hard_and_easy_negatives"),
    "train_full_catalog": (".train", "train_full_catalog"),
    "train_jobsplit": (".train", "train_jobsplit"),
    "train_jobsplit_frozen": (".train", "train_jobsplit_frozen"),
    "train_lg": (".train", "train_lg"),
    "train_one_seed_group_softmax": (".train", "train_one_seed_group_softmax"),
    "train_pointwise_margin": (".train", "train_pointwise_margin"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        return getattr(import_module(mod_name, __name__), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
