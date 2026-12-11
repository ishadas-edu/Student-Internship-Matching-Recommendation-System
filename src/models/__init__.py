"""Neural network tower architectures and Local–Global scorer models."""

from importlib import import_module

_EXPORTS = {
    "build_listwise_group_dssm": (".dssm", "build_listwise_group_dssm"),
    "build_pointwise_dssm": (".dssm", "build_pointwise_dssm"),
    "build_tower": (".dssm", "build_tower"),
    "load_dssm_towers": (".dssm", "load_dssm_towers"),
    "save_dssm_towers": (".dssm", "save_dssm_towers"),
    "build_job_tower": (".job_tower", "build_job_tower"),
    "LocalGlobalScorer": (".local_global_model", "LocalGlobalScorer"),
    "L2Norm": (".student_tower", "L2Norm"),
    "build_student_384_tower": (".student_tower", "build_student_384_tower"),
    "build_student_tower": (".student_tower", "build_student_tower"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        return getattr(import_module(mod_name, __name__), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
