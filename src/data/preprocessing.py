"""End-to-end data loading, cleaning, fresher filtering, and candidate split."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.config import JOB_SAMPLE_SIZE, RANDOM_SEED
from .job_parser import parse_min_experience
from .resume_parser import add_resume_sections, estimate_candidate_experience
from .skill_extraction import compute_skill_overlap_and_labels, extract_skills


def load_and_clean_resumes(resume_path):
    """Load resume CSV, deduplicate by Resume text, and assign candidate IDs."""
    resumes = pd.read_csv(resume_path)
    resumes = resumes.drop_duplicates(subset=["Resume"]).reset_index(drop=True)
    resumes["candidate_id"] = ["C" + str(i) for i in range(len(resumes))]
    return resumes


def load_and_filter_fresher_jobs(jobs_path, job_sample_size=JOB_SAMPLE_SIZE, random_state=RANDOM_SEED):
    """Load job CSV, drop invalid/duplicate entries, and filter to fresher postings (`min_exp == 0`)."""
    jobs = pd.read_csv(jobs_path)
    jobs = jobs.dropna(subset=["jobtitle", "jobdescription"]).reset_index(drop=True)
    jobs = jobs.drop_duplicates(subset=["jobdescription"]).reset_index(drop=True)
    jobs["job_id"] = ["J" + str(i) for i in range(len(jobs))]

    jobs["min_exp"] = jobs["experience"].apply(parse_min_experience)
    jobs_fresher = jobs[jobs["min_exp"] == 0].reset_index(drop=True)
    return jobs_fresher.sample(
        n=min(job_sample_size, len(jobs_fresher)), random_state=random_state
    ).reset_index(drop=True)


def prepare_datasets(
    resume_path,
    jobs_path,
    job_sample_size=JOB_SAMPLE_SIZE,
    test_size=0.2,
    random_state=RANDOM_SEED,
):
    """Run full preprocessing pipeline and return filtered DataFrames, labels, and candidate split."""
    resumes = load_and_clean_resumes(resume_path)
    resumes = add_resume_sections(resumes)
    resumes["extracted_skills"] = resumes["Resume"].apply(extract_skills)
    resumes["n_skills"] = resumes["extracted_skills"].apply(len)

    jobs_sample = load_and_filter_fresher_jobs(jobs_path, job_sample_size, random_state)
    jobs_sample["job_text_for_skills"] = (
        jobs_sample["jobtitle"].fillna("") + " " + jobs_sample["jobdescription"].fillna("")
    )
    jobs_sample["extracted_skills"] = jobs_sample["job_text_for_skills"].apply(extract_skills)
    jobs_sample["n_skills"] = jobs_sample["extracted_skills"].apply(len)

    resumes_f = resumes[resumes["n_skills"] > 0].reset_index(drop=True)
    resumes_f["estimated_experience"] = resumes_f["Resume"].apply(estimate_candidate_experience)
    jobs_f = jobs_sample[jobs_sample["n_skills"] > 0].reset_index(drop=True)

    all_skills, skill_idx, overlap, labels = compute_skill_overlap_and_labels(resumes_f, jobs_f)
    train_idx, test_idx = train_test_split(
        np.arange(len(resumes_f)), test_size=test_size, random_state=random_state
    )

    return {
        "resumes_f": resumes_f,
        "jobs_f": jobs_f,
        "all_skills": all_skills,
        "skill_idx": skill_idx,
        "overlap": overlap,
        "labels": labels,
        "train_idx": train_idx,
        "test_idx": test_idx,
    }
