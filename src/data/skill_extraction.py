"""Rule-based skill taxonomy extraction and weak-label matrix construction."""

import re
import numpy as np
import pandas as pd

_RAW_SKILL_TAXONOMY = [
    "python", "java", "c++", "c#", "javascript", "typescript", "php", "ruby", "go", "golang", "scala", "r programming",
    "sql", "html", "css", "matlab", "perl", "swift", "kotlin", "shell scripting", "bash",
    "machine learning", "deep learning", "data science", "data analysis", "data analytics", "natural language processing",
    "nlp", "computer vision", "tensorflow", "keras", "pytorch", "scikit-learn", "pandas", "numpy", "opencv",
    "artificial intelligence", "big data", "hadoop", "spark", "hive", "tableau", "power bi", "statistics",
    "mysql", "postgresql", "mongodb", "oracle", "nosql", "dbms", "database administration", "etl",
    "react", "angular", "django", "flask", "node.js", "spring", "spring boot", "asp.net", "jquery", "bootstrap",
    "rest api", "graphql", "microservices",
    "aws", "azure", "gcp", "docker", "kubernetes", "jenkins", "ci/cd", "git", "linux", "devops", "ansible", "terraform",
    "manual testing", "automation testing", "selenium", "junit", "testng", "qa testing", "software testing",
    "android", "ios", "react native", "xamarin", "flutter",
    "network administration", "network security", "system administration", "tcp/ip", "cisco",
    "financial modeling", "financial analysis", "accounting", "taxation", "auditing", "risk analysis",
    "budgeting", "forecasting", "investment banking", "equity research", "gst", "sap", "erp", "tally",
    "digital marketing", "seo", "sem", "content writing", "social media marketing", "market research",
    "sales", "business development", "customer relationship management", "crm", "lead generation",
    "email marketing", "google ads", "brand management",
    "recruitment", "talent acquisition", "payroll", "hr operations", "employee engagement",
    "supply chain management", "logistics", "inventory management", "quality control", "production planning",
    "operations management", "project management", "six sigma", "lean manufacturing",
    "graphic design", "ui/ux design", "adobe photoshop", "adobe illustrator", "autocad",
    "teaching", "curriculum design", "training and development", "academic counseling",
    "patient care", "nursing", "medical research", "pharmaceuticals", "clinical research",
    "embedded systems", "mainframe", "middleware", "telecom software", "ecommerce",
    "ms excel", "excel", "ms office", "powerpoint", "tally erp",
    "legal drafting", "contract management", "compliance", "litigation",
]

SKILL_TAXONOMY = sorted(set(_RAW_SKILL_TAXONOMY), key=len, reverse=True)


def clean_text(t):
    """Lowercase and normalize whitespace/punctuation while preserving tech tokens."""
    if pd.isna(t):
        return ""
    t = str(t).lower()
    t = re.sub(r"[\r\n\t]", " ", t)
    t = re.sub(r"[^a-z0-9\+\#\./\- ]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def extract_skills(text, taxonomy=SKILL_TAXONOMY):
    """Extract skills from text using alphanumeric word-boundary regex matching."""
    text_c = clean_text(text)
    found = set()
    for sk in taxonomy:
        pattern = r"(?<![a-z0-9])" + re.escape(sk) + r"(?![a-z0-9])"
        if re.search(pattern, text_c):
            found.add(sk)
    return found


def build_onehot(skill_sets, vocab_index):
    """Convert a sequence of skill sets into a binary indicator matrix."""
    matrix = np.zeros((len(skill_sets), len(vocab_index)), dtype=np.float32)
    for i, sset in enumerate(skill_sets):
        for s in sset:
            if s in vocab_index:
                matrix[i, vocab_index[s]] = 1.0
    return matrix


def compute_skill_overlap_and_labels(resumes_f, jobs_f):
    """Compute skill overlap matrix and weak relevance labels (`1`, `0`, `-1`)."""
    all_skills = sorted(set().union(*resumes_f["extracted_skills"]) | set().union(*jobs_f["extracted_skills"]))
    skill_idx = {s: i for i, s in enumerate(all_skills)}

    cand_mat = build_onehot(resumes_f["extracted_skills"].tolist(), skill_idx)
    job_mat = build_onehot(jobs_f["extracted_skills"].tolist(), skill_idx)
    intersection = cand_mat @ job_mat.T
    job_skill_counts = job_mat.sum(axis=1)
    overlap = intersection / job_skill_counts[np.newaxis, :]

    labels = np.full(overlap.shape, -1, dtype=np.int8)
    labels[overlap >= 0.5] = 1
    labels[overlap == 0.0] = 0
    return all_skills, skill_idx, overlap, labels
