"""Baseline retrieval scoring methods and Reciprocal Rank Fusion."""

import re
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def compute_skill_overlap_scores(overlap):
    """Return the label-derived skill overlap matrix used as an upper-bound reference."""
    return overlap


def compute_tfidf_scores(resume_texts_full, job_texts, train_idx, max_features=5000):
    """Fit TF-IDF on training resumes + jobs and return candidate-by-job cosine similarities."""
    train_resume_texts_full = [resume_texts_full[i] for i in train_idx]
    tfidf_vec = TfidfVectorizer(max_features=max_features, stop_words="english")
    tfidf_vec.fit(train_resume_texts_full + job_texts)

    cand_tfidf = tfidf_vec.transform(resume_texts_full)
    job_tfidf = tfidf_vec.transform(job_texts)
    return cosine_similarity(cand_tfidf, job_tfidf)


def tokenize_for_bm25(text):
    """Lowercase alphanumeric tokenizer used by the BM25 baseline."""
    return re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split()


def compute_bm25_scores(resume_texts_full, job_texts):
    """Compute BM25Okapi relevance scores for each resume against all job descriptions."""
    job_tokens = [tokenize_for_bm25(t) for t in job_texts]
    bm25 = BM25Okapi(job_tokens)
    bm25_scores = np.zeros((len(resume_texts_full), len(job_texts)), dtype=np.float32)
    for i, rt in enumerate(resume_texts_full):
        bm25_scores[i] = bm25.get_scores(tokenize_for_bm25(rt))
    return bm25_scores


def compute_popularity_scores(labels, train_idx):
    """Compute non-personalized popularity scores from positive counts on training candidates."""
    pop = (labels[train_idx] == 1).sum(axis=0).astype(float)
    return np.tile(pop, (labels.shape[0], 1))


def rank_matrix(sc):
    """Convert score matrix into 1-based descending ranks per candidate."""
    return np.argsort(np.argsort(-sc, axis=1), axis=1) + 1


def rrf(*score_mats, weights=None, k=60):
    """Combine multiple score matrices via weighted Reciprocal Rank Fusion."""
    weights = weights or [1.0] * len(score_mats)
    return sum(w / (k + rank_matrix(m)) for w, m in zip(weights, score_mats))
