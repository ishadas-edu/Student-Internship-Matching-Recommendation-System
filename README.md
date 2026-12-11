# Student–Internship Matching and Recommendation System

An AI-powered system that matches student resumes with suitable internship opportunities using **Sentence-BERT (MiniLM) embeddings, a Two-Arm Deep Structured Semantic Model (DSSM), Local–Global Semantic Matching, and explainable recommendation techniques**.

The system analyzes students' skills, academic backgrounds, and project experience to rank relevant internship opportunities while considering eligibility requirements and skill gaps.

---

## 1. Problem Statement

Traditional internship recommendation systems often rely on keyword matching or basic filtering techniques. These approaches may fail to identify meaningful relationships between a student's profile and an internship description.

For example, a student may possess relevant technical knowledge expressed using different terminology from that used in a job description.

This project addresses the problem by developing a semantic matching system that understands student profiles and internship descriptions, ranks opportunities based on their relevance, and provides explanations for the recommendations.

## 2. Project Objectives

- Automatically extract relevant information from student resumes.
- Represent student profiles and internship descriptions using semantic embeddings.
- Develop a Two-Arm DSSM architecture for student–internship matching.
- Explore local and global semantic matching strategies.
- Improve ranking through hard-negative sampling and listwise training.
- Apply education and experience eligibility constraints.
- Identify matched and missing skills.
- Generate explainable internship recommendations.

## 3. Key Features

| Feature                     | Description                                                                                             |
| :-------------------------- | :------------------------------------------------------------------------------------------------------ |
| Resume Processing           | Extracts text, skills, academic information, and project details.                                       |
| Skill Extraction            | Identifies technical and domain-specific skills using a 151-skill taxonomy.                             |
| Semantic Encoding           | Uses Sentence-BERT with `all-MiniLM-L6-v2` to generate embeddings.                                      |
| Two-Arm DSSM                | Learns student and internship representations in a shared semantic space.                               |
| Local Context Matching      | Captures phrase-level relationships using MaxSim late interaction and global-conditioned attention.     |
| Global–Local Fusion         | Combines global semantic similarity with local contextual relevance.                                    |
| Internship Ranking          | Ranks opportunities according to their matching scores.                                                 |
| Eligibility Verification    | Checks education and experience requirements.                                                           |
| Skill-Gap Analysis          | Identifies matched skills, missing skills, and skill coverage.                                          |
| Explainable Recommendations | Provides insights into why an internship matches a student profile.                                     |

## 4. Machine Learning Methodology

### 4.1 Dataset Preparation

The project uses two datasets:

- `UpdatedResumeDataSet.csv` — Student resume dataset.
- `naukri_com-job_sample.csv` — Internship and job posting dataset.

The preprocessing pipeline includes:

- Removing duplicate resumes and job descriptions.
- Filtering job opportunities based on fresher eligibility.
- Extracting minimum experience requirements.
- Separating resumes into skills, academics, and projects sections.
- Extracting relevant skills using a predefined 151-skill taxonomy.

**Dataset preprocessing statistics:**

| Processing Stage            | Records |
| :-------------------------- | ------: |
| Original resumes            |     962 |
| Deduplicated resumes        |     166 |
| Original job postings       |  21,063 |
| Fresher-eligible job postings |   2,481 |

These statistics describe the preprocessing stage; the final usable dataset may be smaller after subsequent filtering and sampling.

### 4.2 Semantic Representation Using MiniLM

The system uses the Sentence-BERT model:

`all-MiniLM-L6-v2`

It converts textual information into dense semantic embeddings.

Student profiles are represented using three sections:

- Skills
- Academics
- Projects

Each section generates a 384-dimensional embedding.

The three embeddings are concatenated:

**Student representation:**

384 + 384 + 384 = 1,152 dimensions.

**Internship representation:**

The internship title and description are encoded into a 384-dimensional embedding.

### 4.3 Two-Arm DSSM Architecture

The Two-Arm Deep Structured Semantic Model learns separate representations for students and internship opportunities.

| Component        | Student Tower | Internship Tower |
| :--------------- | ------------: | ---------------: |
| Input dimension  |         1,152 |              384 |
| Hidden layer     |           128 |              128 |
| Output embedding |           128 |              128 |
| Activation       |          Tanh |             Tanh |
| Normalization    |            L2 |               L2 |

Both towers map their inputs into a shared 128-dimensional semantic space.

The similarity between a student and an internship is calculated using the dot product of their L2-normalized embeddings, equivalent to cosine similarity.

### 4.4 Training Strategies

Multiple training strategies are investigated to improve student–internship ranking.

**Pointwise Margin Loss**

A margin-based objective is evaluated for distinguishing positive and negative student–internship pairs. The initial experiment exhibited embedding collapse.

**Groupwise Softmax with Hard-Negative Sampling**

The groupwise approach constructs candidate groups containing one positive internship and four negative internships.

Negative sampling combines:
- Hard negatives from the same industry with ambiguous skill overlap.
- Easy negatives with zero skill overlap.

The model learns to rank the positive internship above the sampled negative opportunities.

**Local Context Matching**

The local matching component investigates phrase-level semantic relationships between student profiles and internship descriptions.

It uses MaxSim late interaction with global-conditioned attention to capture contextual matches beyond whole-document similarity.

**Global–Local Score Fusion**

Global semantic similarity and local phrase-level relevance are combined using learned non-negative fusion weights.

The purpose is to capture both overall profile compatibility and specific contextual skill relationships.

### 4.5 Score Calibration

The project investigates score calibration techniques, including:

- Platt scaling.
- Isotonic regression.

These techniques are evaluated for converting raw matching scores into calibrated relevance estimates.

Calibration quality should be interpreted separately from ranking quality.

## 5. Experimental Evaluation

The system is evaluated using ranking metrics:

- **Precision@K:** Measures the proportion of relevant internships among the top K recommendations.
- **Recall@K:** Measures the proportion of relevant internships retrieved among the top K recommendations.
- **NDCG@K:** Evaluates ranking quality while considering the positions of relevant results.
- **MRR:** Measures the reciprocal rank of the first relevant recommendation.

### Experimental Results

The following results are reported for the weak-label evaluation at K = 10.

| Model / Method                           |      Precision@10 |       Recall@10 |           NDCG@10 |               MRR |
| :--------------------------------------- | ----------------: | --------------: | ----------------: | ----------------: |
| Skill-Overlap (label-derived upper bound) |            0.9429 |          0.1903 |            1.0000 |            1.0000 |
| Popularity                               |             0.418 |           0.060 |             0.445 |             0.573 |
| TF-IDF Cosine                            |            0.3464 |          0.0959 |            0.3744 |            0.5741 |
| BM25                                     |            0.2429 |          0.0811 |            0.3142 |            0.5411 |
| DSSM – Pointwise Margin Loss             |            0.0607 |          0.0015 |            0.0504 |            0.0909 |
| DSSM – Groupwise Softmax                 |   0.3893 ± 0.0376 | 0.0567 ± 0.0104 |   0.3939 ± 0.0460 |   0.5287 ± 0.0684 |
| Global Only – Full Catalog               |     0.568 ± 0.053 |   0.096 ± 0.021 |     0.592 ± 0.055 |     0.716 ± 0.026 |
| Local Only – Phrase Matching             |     0.658 ± 0.047 |   0.113 ± 0.018 |     0.673 ± 0.048 |     0.736 ± 0.029 |
| Local + Global Fusion                    | **0.710 ± 0.077** |   0.111 ± 0.023 | **0.730 ± 0.089** | **0.800 ± 0.053** |

**Evaluation details:**
- Ranking evaluation uses 28 held-out test candidates.
- Skill-overlap-generated labels provide weak supervision rather than independently human-verified relevance judgments.
- Reported mean and standard deviation values correspond to the respective multi-seed experiments.
- The number of seeds differs between experiments.

**Important interpretation:** The skill-overlap method is a label-derived reference and should not be treated as an independent benchmark. Its results are not directly comparable to learned models because the evaluation labels themselves are generated from skill overlap.

The results indicate that the investigated Local–Global Fusion approach achieves the strongest reported Precision@10, NDCG@10, and MRR among the listed learned and retrieval-based methods.

## 6. Recommendation and Explainability

After calculating student–internship similarity scores, the system ranks internship opportunities.

The recommendation pipeline also incorporates:

**Eligibility Verification**
- Checks educational qualification requirements.
- Checks minimum experience requirements.
- Excludes opportunities that fail the configured eligibility checks.

**Skill-Gap Analysis**

For each recommended internship, the system identifies:

- Matched skills.
- Missing skills.
- Skill coverage.

Skill coverage is calculated as:

\[
\text{Skill Coverage} =
\frac{\text{Number of Matched Skills}}
{\text{Total Required Skills}}
\]

**Explainable Recommendations**

The system provides information about:
- Why an opportunity is recommended.
- Which skills match the requirements.
- Which skills are missing.
- How well the candidate satisfies eligibility criteria.
- Relevant local phrase alignments, where supported by the implemented explanation module.

## 7. Technology Used

| Category              | Technologies                   |
| :-------------------- | :----------------------------- |
| Programming Language  | Python                         |
| Machine Learning      | TensorFlow, Keras              |
| Semantic Embeddings   | Sentence Transformers, MiniLM  |
| Data Processing       | NumPy, Pandas                  |
| Information Retrieval | TF-IDF, BM25                   |
| Evaluation            | Scikit-learn                   |
| Visualization         | Matplotlib                     |
| Application           | Web Application                |
| Development           | Jupyter Notebook, Python IDE   |

## 8. Repository Structure

```text
Student-Internship-Matching-System/
│
├── app/
│
├── assets/
│   └── screenshots/
│
├── data/
│
├── docs/
│   ├── project_report.pdf
│   └── project_presentation.pptx
│
├── models/
│
├── notebooks/
│   └── 2_Arm_DSSM_Latest(1) (2).ipynb
│
├── results/
│   ├── metrics/
│   ├── figures/
│   └── experiment_logs/
│
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   ├── recommendation/
│   └── utils/
│
├── .gitignore
├── README.md
└── requirements.txt
```

The structure above describes the intended organization. Individual files and subdirectories should be included only when they actually exist in the repository.

## 9. Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Student-Internship-Matching-System
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it.

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For dataset-dependent experiments, place the required datasets in the appropriate directory as described in `data/README.md`, if available.

## 10. Running the Project

### Research Notebook

Open the notebook located in:

```text
notebooks/
```

Run the notebook cells in sequence after configuring the required dataset paths and dependencies.

### Web Application

Refer to the application-specific setup instructions in:

```text
app/
```

The application setup and model integration requirements depend on the actual frontend and backend implementation.

## 11. Screenshots

The following screenshots demonstrate the web application's main functionality.

### Resume Upload

![Resume Upload](assets/screenshots/resume_upload.png)

### Matching Process

![Matching Process](assets/screenshots/matching_progress.png)

### Internship Recommendations

![Internship Recommendations](assets/screenshots/recommendation_results.png)

### Skill-Gap Analysis

![Skill Gap Analysis](assets/screenshots/skill_gap_analysis.png)

## 12. Limitations

- Training labels are generated using rule-based skill overlap and may not represent actual recruiter preferences.
- Resume parsing and skill extraction depend on document formatting and the predefined skill taxonomy.
- Experience and education extraction may be affected by inconsistent resume and job-description formats.
- The available dataset may not represent all industries or internship categories.
- Evaluation on a relatively small number of held-out candidates limits the generalizability of the reported results.
- Similarity scores do not guarantee actual internship selection or hiring outcomes.

## 13. Future Scope

- Evaluate the system using human-annotated student–internship relevance data.
- Expand the datasets across additional industries and internship categories.
- Improve resume parsing using advanced document understanding techniques.
- Investigate more effective hard-negative mining strategies.
- Improve eligibility extraction using structured information extraction.
- Integrate real-time internship data sources.
- Evaluate generalization to unseen students and internship postings.
- Improve recommendation explanations and user feedback integration.

