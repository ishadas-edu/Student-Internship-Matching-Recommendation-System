"""Resume section splitting and candidate experience estimation."""

import re
import pandas as pd

SECTION_HEADERS = {
    "skills": [r"skill details", r"technical skills", r"skill\s*set", r"areas of interest"],
    "academics": [r"education details"],
    "projects": [r"company details"],
}


def find_section_boundaries(text):
    """Locate sorted `(char_offset, section_name)` boundaries for known resume headers."""
    matches = []
    for section, patterns in SECTION_HEADERS.items():
        for pat in patterns:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                matches.append((m.start(), section))
    matches.sort(key=lambda x: x[0])
    return matches


def split_resume_sections(text):
    """Split raw resume text into `skills`, `academics`, and `projects` sections."""
    if pd.isna(text):
        return {"skills": "", "academics": "", "projects": ""}
    text = str(text)
    boundaries = find_section_boundaries(text)
    sections = {"skills": [], "academics": [], "projects": []}
    if not boundaries:
        return {"skills": text, "academics": text, "projects": text}

    preamble = text[: boundaries[0][0]].strip()
    for i, (pos, sec) in enumerate(boundaries):
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        sections[sec].append(text[pos:end])

    result = {k: " ".join(v).strip() for k, v in sections.items()}
    if preamble:
        result = {k: (preamble + " " + v).strip() for k, v in result.items()}
    return result


def add_resume_sections(resumes_df):
    """Populate `sections`, `skills_text`, `academics_text`, and `projects_text` columns."""
    df = resumes_df.copy()
    df["sections"] = df["Resume"].apply(split_resume_sections)
    df["skills_text"] = df["sections"].apply(lambda s: s["skills"])
    df["academics_text"] = df["sections"].apply(lambda s: s["academics"])
    df["projects_text"] = df["sections"].apply(lambda s: s["projects"])
    return df


def estimate_candidate_experience(resume_text):
    """Best-effort heuristic: max 'N years/yrs' mention in the resume; defaults to 0 (fresher)."""
    matches = re.findall(r"(\d+)\s*(?:\+)?\s*(?:years|yrs|year)", str(resume_text).lower())
    years = [int(m) for m in matches if int(m) < 40]
    return max(years) if years else 0
