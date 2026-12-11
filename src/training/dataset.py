"""Dataset preparation helpers for global SBERT features, local phrase units, and splits."""

import numpy as np
from sklearn.model_selection import train_test_split

from src.utils.config import (
    ENCODE_BATCH_SIZE,
    ENCODE_MAX_WORDS,
    JOB_MAX_UNITS,
    MAX_POS_PER_CAND,
    NEG_RATIO,
    RANDOM_SEED,
    SECTION_UNIT_CAPS,
    UNIT_WORDS,
)
from src.utils.helpers import encode_long, pack_local_units, split_units


def encode_global_features(resumes_f, job_texts, sbert, max_words=ENCODE_MAX_WORDS, batch_size=ENCODE_BATCH_SIZE):
    """Encode student sections (`skills`, `academics`, `projects`) and job texts into global SBERT arrays."""
    skills_emb = encode_long(resumes_f["skills_text"].tolist(), sbert, max_words=max_words, batch_size=batch_size)
    academics_emb = encode_long(resumes_f["academics_text"].tolist(), sbert, max_words=max_words, batch_size=batch_size)
    projects_emb = encode_long(resumes_f["projects_text"].tolist(), sbert, max_words=max_words, batch_size=batch_size)
    job_features = encode_long(job_texts, sbert, max_words=max_words, batch_size=batch_size)
    student_fused_features = np.concatenate([skills_emb, academics_emb, projects_emb], axis=1)
    return student_fused_features, job_features


def build_candidate_split(train_idx, seed, test_size=0.1):
    """Split training candidates into train and validation subsets without overlap."""
    train_cand_sub, val_cand_sub = train_test_split(train_idx, test_size=test_size, random_state=seed)
    assert len(set(train_cand_sub) & set(val_cand_sub)) == 0, "Candidate overlap detected!"
    return train_cand_sub, val_cand_sub


def build_job_split(n_jobs, test_size=0.2, random_state=RANDOM_SEED):
    """Split job indices into training and held-out evaluation pools."""
    return train_test_split(np.arange(n_jobs), test_size=test_size, random_state=random_state)


def build_pointwise_pairs(
    train_idx,
    labels,
    student_fused_features,
    job_features,
    rng,
    neg_ratio=NEG_RATIO,
    max_pos_per_cand=MAX_POS_PER_CAND,
    val_fraction=0.1,
):
    """Construct shuffled pointwise `(cand, job, label)` arrays and split into train/validation."""
    pair_cand, pair_job, pair_label = [], [], []
    for ci in train_idx:
        pos_jobs = np.where(labels[ci] == 1)[0]
        neg_jobs = np.where(labels[ci] == 0)[0]
        if len(pos_jobs) > max_pos_per_cand:
            pos_jobs = rng.choice(pos_jobs, max_pos_per_cand, replace=False)
        n_neg = min(len(neg_jobs), len(pos_jobs) * neg_ratio)
        neg_sample = rng.choice(neg_jobs, n_neg, replace=False) if n_neg > 0 else np.array([], dtype=int)
        for j in pos_jobs:
            pair_cand.append(ci)
            pair_job.append(j)
            pair_label.append(1.0)
        for j in neg_sample:
            pair_cand.append(ci)
            pair_job.append(j)
            pair_label.append(0.0)

    pair_cand = np.array(pair_cand)
    pair_job = np.array(pair_job)
    pair_label = np.array(pair_label, dtype=np.float32)
    perm = rng.permutation(len(pair_label))
    pair_cand, pair_job, pair_label = pair_cand[perm], pair_job[perm], pair_label[perm]

    X_cand = student_fused_features[pair_cand]
    X_job = job_features[pair_job]
    y = pair_label
    n_val = int(val_fraction * len(y))
    return (X_cand[:-n_val], X_job[:-n_val], y[:-n_val]), (X_cand[-n_val:], X_job[-n_val:], y[-n_val:])


def build_local_unit_tensors(
    resumes_f,
    job_texts,
    sbert,
    unit_words=UNIT_WORDS,
    section_caps=None,
    job_max_units=JOB_MAX_UNITS,
    batch_size=64,
):
    """Split resumes and job descriptions into 16-word local units and encode them with SBERT."""
    caps = section_caps or SECTION_UNIT_CAPS
    n_cand, n_jobs = len(resumes_f), len(job_texts)

    S_txt, S_owner, S_sec = [], [], []
    for ci in range(n_cand):
        for sid, col in enumerate(caps):
            for u in split_units(resumes_f[col].iloc[ci], caps[col], unit_words=unit_words):
                S_txt.append(u)
                S_owner.append(ci)
                S_sec.append(sid)

    J_txt, J_owner = [], []
    for j, t in enumerate(job_texts):
        for u in split_units(t, job_max_units, unit_words=unit_words):
            J_txt.append(u)
            J_owner.append(j)

    S_emb = sbert.encode(S_txt, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True).astype(
        np.float32
    )
    J_emb = sbert.encode(J_txt, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True).astype(
        np.float32
    )

    S_units, S_mask, S_secid, S_unit_txt = pack_local_units(S_txt, S_emb, S_owner, n_cand, sum(caps.values()), S_sec)
    J_units, J_mask, _, J_unit_txt = pack_local_units(J_txt, J_emb, J_owner, n_jobs, job_max_units)

    return {
        "S_units": S_units,
        "S_mask": S_mask,
        "S_secid": S_secid,
        "S_unit_txt": S_unit_txt,
        "J_units": J_units,
        "J_mask": J_mask,
        "J_unit_txt": J_unit_txt,
    }
