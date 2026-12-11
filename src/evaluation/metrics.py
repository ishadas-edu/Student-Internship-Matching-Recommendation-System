"""Ranking, industry-stratified, and probability calibration metrics."""

import numpy as np
import pandas as pd


def precision_recall_ndcg_mrr_at_k(scores, rel_labels, k=10):
    """Compute Precision@K, Recall@K, NDCG@K, and MRR for a single candidate's ranking."""
    order = np.argsort(-scores)
    top_k = order[:k]
    rel_at_k = rel_labels[top_k]
    n_rel_total = rel_labels.sum()

    precision = rel_at_k.sum() / k
    recall = rel_at_k.sum() / n_rel_total if n_rel_total > 0 else np.nan

    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (rel_at_k * discounts).sum()
    ideal_rel = np.sort(rel_labels)[::-1][:k]
    idcg = (ideal_rel * discounts).sum()
    ndcg = dcg / idcg if idcg > 0 else np.nan

    rel_full = rel_labels[order]
    rel_positions = np.where(rel_full == 1)[0]
    mrr = 1.0 / (rel_positions[0] + 1) if len(rel_positions) > 0 else 0.0

    return precision, recall, ndcg, mrr


def evaluate_method(score_matrix, labels, test_idx, k=10):
    """Evaluate mean Precision@K, Recall@K, NDCG@K, and MRR over `test_idx`."""
    P, R, N, M = [], [], [], []
    for ci in test_idx:
        rel = (labels[ci] == 1).astype(np.float32)
        p, r, n, m = precision_recall_ndcg_mrr_at_k(score_matrix[ci], rel, k=k)
        P.append(p)
        R.append(r)
        N.append(n)
        M.append(m)
    return {
        f"Precision@{k}": np.nanmean(P),
        f"Recall@{k}": np.nanmean(R),
        f"NDCG@{k}": np.nanmean(N),
        "MRR": np.nanmean(M),
    }


def evaluate_method_tidy(score_matrix, labels, test_idx, k):
    """Return tidy metric dictionary for multi-K evaluation tables."""
    res = evaluate_method(score_matrix, labels, test_idx, k=k)
    return {
        "Precision": res[f"Precision@{k}"],
        "Recall": res[f"Recall@{k}"],
        "NDCG": res[f"NDCG@{k}"],
        "MRR": res["MRR"],
        "K": k,
    }


def evaluate_method_by_industry(score_matrix, labels, test_idx, jobs_f, k=10):
    """Evaluate ranking metrics stratified by `jobs_f['industry']`."""
    industries = jobs_f["industry"].unique()
    results_by_industry = {}
    for industry in industries:
        industry_mask = (jobs_f["industry"] == industry).values
        if industry_mask.sum() < 5:
            continue
        P, R, N, M = [], [], [], []
        for ci in test_idx:
            rel_full = (labels[ci] == 1).astype(np.float32)
            rel_industry = rel_full * industry_mask
            if rel_industry.sum() == 0:
                continue
            sc = score_matrix[ci] * industry_mask - 1e9 * (1 - industry_mask)
            p, r, n, m = precision_recall_ndcg_mrr_at_k(
                sc, rel_industry, k=min(k, int(industry_mask.sum()))
            )
            P.append(p)
            R.append(r)
            N.append(n)
            M.append(m)
        if len(P) > 0:
            results_by_industry[industry] = {
                f"Precision@{k}": np.nanmean(P),
                f"Recall@{k}": np.nanmean(R),
                f"NDCG@{k}": np.nanmean(N),
                "MRR": np.nanmean(M),
                "n_test_candidates": len(P),
            }
    return pd.DataFrame(results_by_industry).T.round(3)


def calib_report(name, p, y, bins=10):
    """Compute Brier score, LogLoss, and Expected Calibration Error (ECE)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    groups = np.array_split(np.argsort(p), bins)
    ece = sum(len(g) / len(p) * abs(p[g].mean() - y[g].mean()) for g in groups)
    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    print(f"{name:34s} Brier={brier:.4f}  LogLoss={logloss:.4f}  ECE={ece:.4f}")
    return {"brier": brier, "logloss": logloss, "ece": float(ece), "groups": groups}
