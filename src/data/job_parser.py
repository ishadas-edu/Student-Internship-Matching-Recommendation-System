"""Job posting parsing utilities for experience, degrees, and combined text."""

import re
import pandas as pd

DEGREE_PATTERNS = {
    "btech_be": [r"b\.?\s?tech", r"\bb\.?\s?e\b", r"bachelor of engineering", r"bachelor of technology"],
    "bca": [r"\bbca\b", r"bachelor of computer applications"],
    "bsc": [r"\bb\.?\s?sc\b", r"bachelor of science"],
    "bcom": [r"\bb\.?\s?com\b", r"bachelor of commerce"],
    "bba": [r"\bb\.?\s?b\.?\s?a\b", r"bachelor of business administration"],
    "ba": [r"\bb\.?\s?a\b", r"bachelor of arts"],
    "mca": [r"\bmca\b", r"master of computer applications"],
    "mtech_me": [r"m\.?\s?tech", r"\bm\.?\s?e\b", r"master of engineering", r"master of technology"],
    "mba_pgdm": [r"\bmba\b", r"\bpgdm\b"],
    "msc": [r"\bm\.?\s?sc\b", r"master of science"],
    "phd": [r"\bph\.?\s?d\b", r"doctorate"],
    "diploma": [r"\bdiploma\b"],
    "medical": [r"\bmbbs\b", r"\bbams\b", r"\bbds\b", r"\bbums\b"],
    "pharmacy": [r"\bb\.?\s?pharma?\b", r"\bm\.?\s?pharma?\b"],
    "law": [r"\bllb\b", r"\bllm\b"],
    "architecture": [r"\bb\.?\s?arch\b"],
    "hotel_management": [r"\bbhm\b", r"hotel management"],
}


def parse_min_experience(exp_str):
    """Return the first integer year count from an experience string, or None."""
    if pd.isna(exp_str):
        return None
    nums = re.findall(r"\d+", str(exp_str))
    return int(nums[0]) if nums else None


def parse_experience_range(exp_str):
    """Extract `(min_years, max_years)` from strings like `'2 - 5 yrs'`."""
    if pd.isna(exp_str):
        return (0, 0)
    nums = [int(n) for n in re.findall(r"\d+", str(exp_str))]
    if len(nums) >= 2:
        return (nums[0], nums[1])
    if len(nums) == 1:
        return (nums[0], nums[0])
    return (0, 0)


def detect_degrees(text):
    """Return canonical degree keys detected in text."""
    if pd.isna(text):
        return set()
    text_l = str(text).lower()
    found = set()
    for deg, patterns in DEGREE_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, text_l):
                found.add(deg)
                break
    return found


def parse_education_requirement(edu_str):
    """Extract UG requirement from Naukri's `'UG: X PG:Y Doctorate:Z'` format."""
    if pd.isna(edu_str):
        return True, set()
    edu_str = str(edu_str)
    ug_match = re.search(r"UG:\s*(.*?)(?:PG:|Doctorate:|$)", edu_str)
    ug_text = ug_match.group(1) if ug_match else edu_str
    ug_text_l = ug_text.lower()
    if (
        "any graduate" in ug_text_l
        or "graduation not required" in ug_text_l
        or "other graduate" in ug_text_l
        or ug_text_l.strip() == "other"
    ):
        return True, set()
    return False, detect_degrees(ug_text)


def build_job_text(jobs_df):
    """Combine `jobtitle` and `jobdescription` into a list of job text strings."""
    return (jobs_df["jobtitle"].fillna("") + " " + jobs_df["jobdescription"].fillna("")).tolist()
