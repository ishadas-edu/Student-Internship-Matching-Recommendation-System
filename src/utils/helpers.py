"""Shared utility helpers for seeding, archive extraction, and SBERT text encoding."""

import zipfile
import numpy as np


def set_global_seeds(seed=42):
    """Set NumPy and TensorFlow random seeds and return a seeded RandomState."""
    import tensorflow as tf

    np.random.seed(seed)
    tf.random.set_seed(seed)
    return np.random.RandomState(seed)


def extract_zip(zip_path, extract_to="."):
    """Extract a ZIP dataset archive into the target directory."""
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)


def encode_long(texts, model, max_words=150, batch_size=32):
    """Encode potentially long texts with SBERT by word-chunk mean pooling and L2 normalization."""
    chunks, owner = [], []
    for i, t in enumerate(texts):
        words = str(t).split()
        parts = [" ".join(words[j : j + max_words]) for j in range(0, max(len(words), 1), max_words)] or [""]
        chunks.extend(parts)
        owner.extend([i] * len(parts))

    emb = model.encode(chunks, batch_size=batch_size, show_progress_bar=True)
    owner = np.array(owner)
    out = np.stack([emb[owner == i].mean(0) for i in range(len(texts))]).astype(np.float32)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)


def split_units(text, max_units, unit_words=16):
    """Split text into fixed-word local units capped at `max_units`."""
    words = str(text).split()
    return [" ".join(words[i : i + unit_words]) for i in range(0, len(words), unit_words)][:max_units] or [""]


def pack_local_units(texts, emb, owner, n, max_u, aux=None):
    """Pack variable-length local phrase embeddings into padded tensors and masks."""
    X = np.zeros((n, max_u, emb.shape[1]), np.float32)
    M = np.zeros((n, max_u), np.float32)
    A = np.full((n, max_u), -1, np.int32)
    txt = [[] for _ in range(n)]
    cnt = np.zeros(n, int)

    for k, o in enumerate(owner):
        X[o, cnt[o]] = emb[k]
        M[o, cnt[o]] = 1.0
        txt[o].append(texts[k])
        if aux is not None:
            A[o, cnt[o]] = aux[k]
        cnt[o] += 1

    return X, M, A, txt
