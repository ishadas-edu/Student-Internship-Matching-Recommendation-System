"""Two-Arm DSSM model assembly, serialization, and shared tower factory."""

import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.utils.config import DROPOUT_RATE, EMB_DIM, GAMMA, GROUP_SIZE, HIDDEN_DIM, SBERT_MODEL_NAME
from .student_tower import L2Norm


def build_tower(
    input_dim,
    name,
    hidden_dim=HIDDEN_DIM,
    emb_dim=EMB_DIM,
    dropout_rate=DROPOUT_RATE,
):
    """Build a shared two-layer tanh + dropout + L2-normalized DSSM tower."""
    inp = keras.Input(shape=(input_dim,))
    x = layers.Dense(hidden_dim, activation="tanh")(inp)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(emb_dim, activation="tanh")(x)
    x = L2Norm()(x)
    return keras.Model(inp, x, name=name)


def build_pointwise_dssm(
    student_dim,
    job_dim,
    hidden_dim=HIDDEN_DIM,
    emb_dim=EMB_DIM,
    dropout_rate=DROPOUT_RATE,
):
    """Assemble the pointwise margin-loss Two-Arm DSSM model and return `(model, student_tower, job_tower)`."""
    student_tower = build_tower(student_dim, "student_margin", hidden_dim, emb_dim, dropout_rate)
    job_tower = build_tower(job_dim, "job_margin", hidden_dim, emb_dim, dropout_rate)

    cand_in = keras.Input(shape=(student_dim,))
    job_in = keras.Input(shape=(job_dim,))
    sim = layers.Dot(axes=1)([student_tower(cand_in), job_tower(job_in)])
    model = keras.Model([cand_in, job_in], sim)
    return model, student_tower, job_tower


def build_listwise_group_dssm(
    student_dim,
    job_dim,
    group_size=GROUP_SIZE,
    gamma=GAMMA,
    hidden_dim=HIDDEN_DIM,
    emb_dim=EMB_DIM,
    dropout_rate=DROPOUT_RATE,
    suffix="0",
):
    """Assemble the listwise group-softmax Two-Arm DSSM model and return `(model, student_tower, job_tower)`."""
    student_tower = build_tower(student_dim, f"student_seed{suffix}", hidden_dim, emb_dim, dropout_rate)
    job_tower = build_tower(job_dim, f"job_seed{suffix}", hidden_dim, emb_dim, dropout_rate)

    cand_in = keras.Input(shape=(student_dim,))
    job_group_in = keras.Input(shape=(group_size, job_dim))
    cand_emb = student_tower(cand_in)
    job_emb = layers.TimeDistributed(job_tower)(job_group_in)
    sim = layers.Lambda(
        lambda t: tf.einsum("be,bge->bg", t[0], t[1]) * gamma,
        output_shape=(group_size,),
    )([cand_emb, job_emb])

    model = keras.Model([cand_in, job_group_in], sim)
    return model, student_tower, job_tower


def save_dssm_towers(student_tower, job_tower, output_dir="models", sbert_model_name=SBERT_MODEL_NAME):
    """Save trained student and job towers as `.keras` artifacts along with the SBERT model name."""
    os.makedirs(output_dir, exist_ok=True)
    student_path = os.path.join(output_dir, "student_tower_fused.keras")
    job_path = os.path.join(output_dir, "job_tower.keras")
    sbert_path = os.path.join(output_dir, "sbert_model_name.txt")

    student_tower.save(student_path)
    job_tower.save(job_path)
    with open(sbert_path, "w", encoding="utf-8") as f:
        f.write(sbert_model_name)
    return student_path, job_path, sbert_path


def load_dssm_towers(model_dir="models"):
    """Load saved student and job towers from `model_dir`."""
    student_tower = keras.models.load_model(os.path.join(model_dir, "student_tower_fused.keras"))
    job_tower = keras.models.load_model(os.path.join(model_dir, "job_tower.keras"))
    return student_tower, job_tower
