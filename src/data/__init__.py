"""Data loading, parsing, section splitting, skill extraction, and preprocessing."""

from importlib import import_module

_EXPORTS = {
    "DEGREE_PATTERNS": (".job_parser", "DEGREE_PATTERNS"),
    "build_job_text": (".job_parser", "build_job_text"),
    "detect_degrees": (".job_parser", "detect_degrees"),
    "parse_education_requirement": (".job_parser", "parse_education_requirement"),
    "parse_experience_range": (".job_parser", "parse_experience_range"),
    "parse_min_experience": (".job_parser", "parse_min_experience"),
    "load_and_clean_resumes": (".preprocessing", "load_and_clean_resumes"),
    "load_and_filter_fresher_jobs": (".preprocessing", "load_and_filter_fresher_jobs"),
    "prepare_datasets": (".preprocessing", "prepare_datasets"),
    "SECTION_HEADERS": (".resume_parser", "SECTION_HEADERS"),
    "add_resume_sections": (".resume_parser", "add_resume_sections"),
    "estimate_candidate_experience": (".resume_parser", "estimate_candidate_experience"),
    "find_section_boundaries": (".resume_parser", "find_section_boundaries"),
    "split_resume_sections": (".resume_parser", "split_resume_sections"),
    "SKILL_TAXONOMY": (".skill_extraction", "SKILL_TAXONOMY"),
    "build_onehot": (".skill_extraction", "build_onehot"),
    "clean_text": (".skill_extraction", "clean_text"),
    "compute_skill_overlap_and_labels": (".skill_extraction", "compute_skill_overlap_and_labels"),
    "extract_skills": (".skill_extraction", "extract_skills"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        return getattr(import_module(mod_name, __name__), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
