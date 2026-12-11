"""Evaluation runners for multi-K comparison, calibration, classification, and controls."""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from .metrics import calib_report, evaluate_method, evaluate_method_tidy


def evaluate_multi_k(score_matrices, labels, test_idx, ks=(10, 20, 50)):
    """Evaluate a dictionary of named score matrices across multiple `K` cut-offs."""
    records = []
    for k in ks:
        for name, sc in score_matrices.items():
            row = evaluate_method_tidy(sc, labels, test_idx, k=k)
            row["Method"] = name
            records.append(row)
    return pd.DataFrame(records)[["Method", "K", "Precision", "Recall", "NDCG", "MRR"]]


def evaluate_classification_threshold(dssm_scores, labels, train_idx, test_idx, representative_seed):
    """Calibrate binary threshold on validation pairs and evaluate precision/recall/F1 on test pairs."""
    _, val_cand_sub = train_test_split(train_idx, test_size=0.1, random_state=representative_seed)

    val_pairs_true, val_pairs_pred_score = [], []
    for ci in val_cand_sub:
        definite_mask = labels[ci] != -1
        val_pairs_true.extend(labels[ci][definite_mask].tolist())
        val_pairs_pred_score.extend(dssm_scores[ci][definite_mask].tolist())
    val_pairs_true = np.array(val_pairs_true)
    val_pairs_pred_score = np.array(val_pairs_pred_score)

    val_positive_rate = val_pairs_true.mean()
    threshold = float(np.percentile(val_pairs_pred_score, 100 * (1 - val_positive_rate)))

    test_pairs_true, test_pairs_pred_score = [], []
    for ci in test_idx:
        definite_mask = labels[ci] != -1
        test_pairs_true.extend(labels[ci][definite_mask].tolist())
        test_pairs_pred_score.extend(dssm_scores[ci][definite_mask].tolist())
    test_pairs_true = np.array(test_pairs_true)
    test_pairs_pred_score = np.array(test_pairs_pred_score)
    test_pairs_pred_label = (test_pairs_pred_score >= threshold).astype(int)

    report = classification_report(
        test_pairs_true, test_pairs_pred_label, target_names=["Not Relevant", "Relevant"]
    )
    cm = confusion_matrix(test_pairs_true, test_pairs_pred_label)
    return {"threshold": threshold, "val_positive_rate": float(val_positive_rate), "report": report, "cm": cm}


def _pair_arrays(z_all, labels, ids):
    zz, yy = [], []
    for ci in ids:
        m = labels[ci] != -1
        zz.append(z_all[ci][m])
        yy.append((labels[ci][m] == 1).astype(int))
    return np.concatenate(zz), np.concatenate(yy)


def fit_platt_calibration(z_all, labels, va_c, test_idx, gamma=20.0):
    """Fit Platt scaling (`sigmoid(a * z + b)`) on validation candidates and evaluate on test pairs."""
    z_val, y_val = _pair_arrays(z_all, labels, va_c)
    z_te, y_te = _pair_arrays(z_all, labels, test_idx)

    platt = LogisticRegression(C=1e6, max_iter=1000).fit(z_val.reshape(-1, 1), y_val)
    pa, pb = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    p_cal = 1 / (1 + np.exp(-(pa * z_te + pb)))
    p_raw = 1 / (1 + np.exp(-gamma * z_te))
    p_prior = np.full_like(p_cal, y_val.mean())

    raw_stats = calib_report("uncalibrated sigmoid(gamma*z)", p_raw, y_te)
    platt_stats = calib_report("Platt-calibrated", p_cal, y_te)
    prior_stats = calib_report("constant base-rate predictor", p_prior, y_te)

    return {
        "a": pa,
        "b": pb,
        "z_val": z_val,
        "y_val": y_val,
        "z_te": z_te,
        "y_te": y_te,
        "p_cal": p_cal,
        "raw": raw_stats,
        "platt": platt_stats,
        "prior": prior_stats,
    }


def fit_isotonic_calibration(z_val, y_val, z_te, y_te):
    """Fit monotonic Isotonic Regression calibration on validation pairs and evaluate on test pairs."""
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(z_val, y_val)
    p_iso = iso.predict(z_te)
    stats = calib_report("isotonic (fitted on validation)", p_iso, y_te)
    return iso, stats


def run_shuffle_control(score_matrix, labels, test_idx, ks=(10, 50)):
    """Compare real rankings against a permutation control assigning each test candidate another's scores."""
    shuf = score_matrix.copy()
    shuf[test_idx] = score_matrix[np.roll(test_idx, 1)]
    out = {}
    for k in ks:
        out[k] = {
            "real": evaluate_method(score_matrix, labels, test_idx, k),
            "shuffled": evaluate_method(shuf, labels, test_idx, k),
        }
    return out


def evaluate_held_out_jobs(sc_full, labels, test_idx, job_te_idx):
    """Evaluate a full score matrix restricted to held-out jobs (`job_te_idx`)."""
    sc, lab = sc_full[:, job_te_idx], labels[:, job_te_idx]
    a, b = evaluate_method(sc, lab, test_idx, 10), evaluate_method(sc, lab, test_idx, 50)
    return [a["Precision@10"], a["Recall@10"], a["NDCG@10"], a["MRR"], b["Recall@50"]]
