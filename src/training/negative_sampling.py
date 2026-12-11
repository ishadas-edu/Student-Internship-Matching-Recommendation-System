"""Hard-negative mining and listwise training group builders."""

import numpy as np

from src.utils.config import GROUP_SIZE, GROUPS_PER_CAND


def sample_hard_and_easy_negatives(ci, pos_job_idx, n_needed, labels, job_industry, seed_rng, hard_ratio=0.5):
    """Sample same-industry ignored pairs as hard negatives and zero-overlap pairs as easy negatives."""
    pos_industry = job_industry[pos_job_idx]
    same_industry_mask = job_industry == pos_industry
    ignored_mask = labels[ci] == -1
    hard_candidates = np.where(same_industry_mask & ignored_mask)[0]
    easy_candidates = np.where(labels[ci] == 0)[0]

    n_hard = min(len(hard_candidates), int(n_needed * hard_ratio))
    n_easy = n_needed - n_hard
    negs = []
    if n_hard > 0:
        negs.extend(seed_rng.choice(hard_candidates, n_hard, replace=False))
    if n_easy > 0 and len(easy_candidates) > 0:
        n_easy = min(n_easy, len(easy_candidates))
        negs.extend(seed_rng.choice(easy_candidates, n_easy, replace=False))
    return np.array(negs)


def build_listwise_groups(
    candidate_indices,
    labels,
    job_industry,
    seed_rng,
    group_size=GROUP_SIZE,
    groups_per_cand=GROUPS_PER_CAND,
    hard_ratio=0.5,
):
    """Build `(candidate_index, [pos_job, neg_1, ..., neg_{G-1}])` groups for listwise training."""
    c_rows, j_rows = [], []
    for ci in candidate_indices:
        pos_jobs = np.where(labels[ci] == 1)[0]
        if len(pos_jobs) == 0:
            continue
        for _ in range(groups_per_cand):
            pos = seed_rng.choice(pos_jobs)
            negs = sample_hard_and_easy_negatives(
                ci, pos, group_size - 1, labels, job_industry, seed_rng, hard_ratio=hard_ratio
            )
            if len(negs) < group_size - 1:
                fallback = np.where(labels[ci] == 0)[0]
                extra_needed = group_size - 1 - len(negs)
                if len(fallback) >= extra_needed:
                    negs = np.concatenate([negs, seed_rng.choice(fallback, extra_needed, replace=False)])
                else:
                    continue
            c_rows.append(ci)
            j_rows.append(np.concatenate([[pos], negs[: group_size - 1]]))
    return np.array(c_rows), np.array(j_rows)
