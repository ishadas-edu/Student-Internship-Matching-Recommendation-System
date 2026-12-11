# Notebooks

The original monolithic experiment notebook has been split into three sequential stages matching the modular `src/` pipeline:

1. **[01_data_preprocessing.ipynb](01_data_preprocessing.ipynb)**  
   - Installs dependencies (when run in Google Colab), loads `UpdatedResumeDataSet.csv` and `naukri_com-job_sample.csv`, filters jobs to fresher-eligible postings (`min_exp == 0`), splits resumes into `skills_text`, `academics_text`, and `projects_text`, extracts skills using the 151-skill taxonomy, builds weak skill-overlap labels, and performs the candidate-level train/test split (`110` train/dev, `28` test).

2. **[02_model_training_and_evaluation.ipynb](02_model_training_and_evaluation.ipynb)**  
   - Computes ranking baselines (`Skill-Overlap`, `TF-IDF Cosine`, `BM25`, `Popularity`), encodes student sections and jobs using `SBERT (all-MiniLM-L6-v2)`, trains and evaluates Two-Arm DSSM variants (pointwise margin loss, listwise group-softmax with hard-negative mining, full-catalog pairwise softplus loss, RRF hybrids), runs multi-K and industry-stratified evaluation, performs pair-level classification checks, runs eligibility filtering and skill-gap analysis demos, saves `.keras` towers, and checks held-out-job generalization and frozen job embeddings.

3. **[03_local_global_fusion_experiments.ipynb](03_local_global_fusion_experiments.ipynb)**  
   - Splits student sections and job postings into 16-word local units, trains the `LocalGlobalScorer` (`local`, `global`, `fused` modes) with MaxSim late interaction and global-conditioned attention, compares against Global-only, fits Platt scaling and isotonic regression calibration on validation candidates, inspects phrase-level explanations (`explain_pair`), and evaluates held-out-job generalization and shuffle controls.
