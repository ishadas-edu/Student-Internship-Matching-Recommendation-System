# Results Directory (`results/`)

Stores observed evaluation metrics, extracted notebook plots, and experiment logs from the notebook runs.

> **Evaluation Caveat**: All metrics reported here were computed on 28 held-out test candidates using weak relevance labels derived from rule-based skill overlap rather than human annotations.

## Contents

- [`metrics/baseline_and_dssm_k10.csv`](metrics/baseline_and_dssm_k10.csv) — Observed K=10 metrics for baselines and Global DSSM variants.
- [`metrics/local_global_fusion_results.csv`](metrics/local_global_fusion_results.csv) — Observed multi-seed comparison of Global-only, Local-only, and Local–Global Fusion (`P@10`, `R@10`, `NDCG@10`, `MRR`, `R@50`).
- [`metrics/calibration_comparison.csv`](metrics/calibration_comparison.csv) — Observed Brier Score, LogLoss, and ECE for uncalibrated sigmoid, Platt scaling, isotonic regression, and constant base-rate predictor.
- [`figures/model_comparison_bar.png`](figures/model_comparison_bar.png) — Bar chart extracted from Stage 2 notebook output.
- [`figures/recall_at_k_trend.png`](figures/recall_at_k_trend.png) — Recall@K (`K = 10, 20, 50`) curve extracted from Stage 2 notebook output.
- [`figures/dssm_confusion_matrix.jpeg`](figures/dssm_confusion_matrix.jpeg) — Binary pair-level confusion matrix (`TN=38,364`, `FP=4,656`, `FN=3,526`, `TP=2,050`).
- [`experiment_logs/notebook_experiment_summary.md`](experiment_logs/notebook_experiment_summary.md) — Consolidated log of dataset counts, hyperparameter sweep outputs, learned fusion weights, and diagnostic checks observed in the notebook.
