"""Fail-closed eligibility filtering for experience and educational qualifications."""

from src.data.job_parser import detect_degrees, parse_education_requirement, parse_experience_range
from src.utils.config import EXP_TOLERANCE


def check_eligibility(candidate_academics_text, candidate_exp_years, job_row, exp_tolerance=EXP_TOLERANCE):
    """Verify experience and fail-closed UG degree requirements; return `(is_eligible, reasons)`."""
    reasons = []
    min_exp, max_exp = parse_experience_range(job_row.get("experience", ""))
    exp_ok = candidate_exp_years >= (min_exp - exp_tolerance)
    if not exp_ok:
        reasons.append(f"Requires {min_exp}-{max_exp} yrs experience; candidate has ~{candidate_exp_years} yrs")

    any_grad_ok, required_degrees = parse_education_requirement(job_row.get("education", None))
    edu_ok = True
    if not any_grad_ok:
        candidate_degrees = detect_degrees(candidate_academics_text)
        if len(required_degrees) > 0:
            edu_ok = bool(candidate_degrees & required_degrees)
            if not edu_ok:
                reasons.append(
                    f"Requires degree in {sorted(required_degrees)}; "
                    f"candidate's detected degree(s): {sorted(candidate_degrees) or ['none detected']}"
                )
        else:
            edu_ok = False
            reasons.append(
                "Job requires a specific qualification not recognized by the taxonomy: "
                f"'{str(job_row.get('education'))[:60]}'"
            )

    return (exp_ok and edu_ok), reasons


def compute_eligible_fractions(resumes_f, jobs_f, sample_idx):
    """Compute the fraction of jobs in `jobs_f` for which each candidate in `sample_idx` is eligible."""
    elig_fractions = []
    for ci in sample_idx:
        cand = resumes_f.iloc[ci]
        n_elig = 0
        for _, job in jobs_f.iterrows():
            elig, _ = check_eligibility(cand["academics_text"], cand["estimated_experience"], job)
            if elig:
                n_elig += 1
        elig_fractions.append(n_elig / len(jobs_f))
    return elig_fractions
