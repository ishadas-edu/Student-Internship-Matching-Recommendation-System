"""Explainable top-N internship recommendation generation with hard eligibility filtering."""

import numpy as np
import pandas as pd

from src.utils.config import MAX_JOBS_TO_SCAN, TOP_N_DEFAULT
from .eligibility import check_eligibility
from .skill_gap import skill_gap_analysis


def recommend_for_candidate(
    cand_row_idx,
    resumes_f,
    jobs_f,
    score_matrix,
    top_n=TOP_N_DEFAULT,
    require_eligible=True,
    max_jobs_to_scan=MAX_JOBS_TO_SCAN,
):
    """Generate ranked recommendations with eligibility status and skill-gap breakdown."""
    cand = resumes_f.iloc[cand_row_idx]
    cand_skills = cand["extracted_skills"]
    cand_exp = cand["estimated_experience"]
    cand_academics = cand["academics_text"]

    scores = score_matrix[cand_row_idx].copy()
    ranked_order = np.argsort(-scores)

    recommendations = []
    scanned = 0
    for job_idx in ranked_order:
        scanned += 1
        if scanned > max_jobs_to_scan:
            break
        job = jobs_f.iloc[job_idx]
        eligible, reasons = check_eligibility(cand_academics, cand_exp, job)

        if require_eligible and not eligible:
            continue

        gap = skill_gap_analysis(cand_skills, job["extracted_skills"])
        recommendations.append(
            {
                "job_title": job["jobtitle"],
                "company": job.get("company", "N/A"),
                "industry": job.get("industry", "N/A"),
                "similarity_score": round(float(scores[job_idx]), 4),
                "eligible": eligible,
                "eligibility_notes": reasons,
                "matched_skills": gap["matched_skills"],
                "missing_skills": gap["missing_skills"],
                "skill_coverage": gap["coverage"],
            }
        )
        if len(recommendations) >= top_n:
            break

    return pd.DataFrame(recommendations)
