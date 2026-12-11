"""Skill-gap computation comparing extracted student skills with job skill requirements."""


def skill_gap_analysis(candidate_skills, job_skills):
    """Return matched skills, missing skills, and rounded skill coverage ratio."""
    matched = sorted(candidate_skills & job_skills)
    missing = sorted(job_skills - candidate_skills)
    coverage = len(matched) / len(job_skills) if len(job_skills) > 0 else 0.0
    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "coverage": round(coverage, 2),
    }
