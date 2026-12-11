# Methodology

## 1. Data Preparation & Filtering (`src/data/`)
- **Resumes (`UpdatedResumeDataSet.csv`)**: Deduplicated by `Resume` text (`962 → 166`), split via section-header regexes (`SECTION_HEADERS`) into `skills_text`, `academics_text`, and `projects_text`, and filtered to profiles with at least one extracted skill (`138` usable candidates).
- **Jobs (`naukri_com-job_sample.csv`)**: Invalid/duplicate descriptions removed (`~22,000 → 21,063`), filtered to fresher-eligible postings (`min_exp == 0`, `2,481`), and filtered to postings with at least one extracted skill (`1,926` usable postings).
- **Skill Taxonomy & Weak Labels**: Word-boundary regex matching extracts skills from a `151`-skill vocabulary. Weak labels are assigned from normalized skill overlap (`overlap = |S_cand ∩ S_job| / |S_job|`): `1` if `overlap >= 0.5`, `0` if `overlap == 0.0`, and `-1` (ignored) otherwise.
- **Candidate Split**: `80/20` candidate-level split (`110` train/dev candidates, `28` held-out test candidates), with `90/10` inner train/validation candidate splits per random seed.

## 2. Semantic Feature Extraction (`src/utils/helpers.py`, `src/training/dataset.py`)
- Uses pretrained Sentence-BERT (`all-MiniLM-L6-v2`, `384-D` embeddings).
- **Global Student Vector (`1,152-D`)**: Mean-pooled, L2-normalized embeddings of `skills_text`, `academics_text`, and `projects_text` concatenated (`384 × 3`).
- **Global Job Vector (`384-D`)**: Mean-pooled, L2-normalized embedding of `jobtitle + jobdescription`.
- **Local Phrase Tensors**: Texts are split into `16`-word chunks (`Student`: up to `40` units = `12` skills + `6` academics + `22` projects; `Job`: up to `16` units), each encoded into `384-D` normalized vectors.

## 3. Matching Models (`src/models/`, `src/training/`)
- **Global Two-Arm DSSM**: Independent Student and Job towers (`Dense(128, tanh) → Dropout(0.3) → Dense(128, tanh) → L2Norm`), scored via cosine similarity.
  - *Variant A (Pointwise margin loss)*: Collapses on imbalanced weak labels.
  - *Variant B (Listwise group-softmax)*: Groups of 1 positive + 4 negatives (50% same-industry hard negatives).
  - *Full-catalog pairwise softplus*: Evaluates each positive against all catalog negatives with NDCG@10 early stopping.
- **Local–Global Fusion (`LocalGlobalScorer`)**: Combines global cosine `G(c, j)` with attention-weighted phrase MaxSim coverage `L(c, j)` using learned non-negative softplus weights: `z(c, j) = w_global * G(c, j) + w_local * L(c, j)`.

## 4. Calibration, Eligibility & Explainability (`src/evaluation/`, `src/recommendation/`)
- **Calibration**: Validation-fitted Platt scaling (`LogisticRegression`) maps raw fused scores `z` into calibrated relevance estimates without changing ranking order.
- **Eligibility Filtering**: Fail-closed UG degree parsing (`parse_education_requirement`) and experience check (`check_eligibility`).
- **Skill-Gap & Phrase Explanations**: Reports matched skills, missing skills, skill coverage (`skill_gap_analysis`), and top contributing job-to-student phrase alignments (`explain_pair`).
