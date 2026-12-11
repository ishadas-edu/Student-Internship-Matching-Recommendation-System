# Notebook Experiment Summary (Observed Outputs)

All values below are recorded directly from the saved cell outputs of the original project notebook (`2_Arm_DSSM_Latest(1) (2).ipynb`).

## 1. Dataset Preparation
- Unique resumes after deduplication: `166`
- Fresher-eligible jobs (`min_exp == 0`): `2,481` out of `21,063` cleaned postings
- Usable candidates with ≥ 1 extracted skill: `138`
- Usable jobs with ≥ 1 extracted skill: `1,926`
- Skill vocabulary size: `151`
- Weak relevance pairs: `22,418` positive (`8.43%`), `220,587` negative (`82.99%`), `22,783` ignored (`8.57%`)
- Candidate split: `110` train/dev candidates, `28` test candidates

## 2. Full-Catalog Hyperparameter Sweep (3 seeds: 1, 2, 3)
- `gamma=10.0`: VAL NDCG@10 `0.488` | Test P@10 `0.529`, R@10 `0.095`, NDCG@10 `0.548`, MRR `0.653`, R@50 `0.263`
- `gamma=20.0`: VAL NDCG@10 `0.501` | Test P@10 `0.605`, R@10 `0.107`, NDCG@10 `0.625`, MRR `0.707`, R@50 `0.272`
- `gamma=40.0`: VAL NDCG@10 `0.412` | Test P@10 `0.458`, R@10 `0.077`, NDCG@10 `0.478`, MRR `0.580`, R@50 `0.210`
- `gamma=20.0, ign_neg=False`: VAL NDCG@10 `0.442` | Test P@10 `0.482`, R@10 `0.064`, NDCG@10 `0.486`, MRR `0.588`, R@50 `0.235`
- `gamma=20.0, noise_std=0.01`: VAL NDCG@10 `0.522` | Test P@10 `0.583`, R@10 `0.104`, NDCG@10 `0.597`, MRR `0.678`, R@50 `0.273`
- `gamma=20.0, noise_std=0.02`: VAL NDCG@10 `0.516` | Test P@10 `0.569`, R@10 `0.103`, NDCG@10 `0.596`, MRR `0.712`, R@50 `0.269`
- `gamma=20.0, noise_std=0.01, acad_drop=0.2`: VAL NDCG@10 `0.564` | Test P@10 `0.583`, R@10 `0.109`, NDCG@10 `0.606`, MRR `0.697`, R@50 `0.289`

## 3. Learned Global–Local Fusion Weights (`softplus(raw) = [w_global, w_local]`)
- Seed 1: `[0.792, 1.833]`
- Seed 2: `[0.935, 2.154]`
- Seed 3: `[0.868, 1.995]`

## 4. Calibration & Pair Explanation (Representative Fused Seed = 2)
- Platt parameters fitted on validation candidates: `a = 4.357, b = -4.528`
- Demo pair (`candidate 67`, `job 465`): `G = 0.494` (`0.462`), `L = 0.469` (`1.009`), fused `z = 1.471`, calibrated `P(relevant) = 0.868`

## 5. Held-Out-Jobs Generalization & Shuffle Controls
- Local+global fused trained WITHOUT held-out jobs (3 seeds): P@10 `0.425`, R@10 `0.219`, NDCG@10 `0.513`, MRR `0.658`, R@50 `0.458`
- Global-only trained WITHOUT held-out jobs (5 seeds): P@10 `0.306`, R@10 `0.186`, NDCG@10 `0.384`, MRR `0.567`, R@50 `0.401`
- Shuffle control on fused model (`K=10`): real `P=0.729, NDCG=0.766, R=0.129` vs. shuffled `P=0.364, NDCG=0.372, R=0.038`
