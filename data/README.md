# Data Directory (`data/`)

Raw and processed datasets are excluded from Git tracking and are not included in this repository. Empty `raw/` and `processed/` subdirectories were omitted; create them locally as needed.

## Expected Raw Datasets (e.g., `data/raw/`)

- **`UpdatedResumeDataSet.csv`**: Student resume dataset (`962` raw rows → `166` unique resumes → `138` usable candidate profiles with ≥ 1 extracted skill).
- **`naukri_com-job_sample.csv`**: Job posting dataset (`~22,000` raw postings → `21,063` cleaned → `2,481` fresher-eligible postings with `min_exp == 0` → `1,926` usable postings with ≥ 1 extracted skill).

## Processed Artifacts (e.g., `data/processed/`)

Reserved for intermediate preprocessed DataFrames, weak-label matrices, or cached SBERT embeddings generated locally.
