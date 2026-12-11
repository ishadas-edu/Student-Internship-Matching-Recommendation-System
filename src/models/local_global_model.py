"""Local–Global Fusion model combining DSSM towers with phrase-level MaxSim late interaction."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.utils.config import DROPOUT_RATE
from .dssm import build_tower
from .student_tower import L2Norm


class LocalGlobalScorer(keras.Model):
    """Global branch: two-arm DSSM towers. Local branch: phrase-level MaxSim with global-conditioned attention."""

    def __init__(self, s_dim, j_dim, d=128, attn_h=64, dropout=DROPOUT_RATE):
        super().__init__()
        self.s_global = build_tower(s_dim, "lg_student_global")
        self.j_global = build_tower(j_dim, "lg_job_global")
        self.s_local = keras.Sequential([layers.Dense(d, activation="tanh"), layers.Dropout(dropout), L2Norm()])
        self.j_local = keras.Sequential([layers.Dense(d, activation="tanh"), layers.Dropout(dropout), L2Norm()])
        self.att_u = layers.Dense(attn_h, use_bias=False)
        self.att_g = layers.Dense(attn_h)
        self.att_v = layers.Dense(1, use_bias=False)

    def job_side(self, J_feat, J_units, J_mask, training=False):
        """Compute global job embeddings, local phrase embeddings, and global-conditioned attention weights."""
        jg = self.j_global(J_feat, training=training)
        jl = self.j_local(J_units, training=training)
        e = tf.squeeze(self.att_v(tf.tanh(self.att_u(jl) + self.att_g(jg)[:, None, :])), -1)
        a = tf.nn.softmax(tf.where(J_mask > 0, e, -1e9), axis=-1)
        return jg, jl, a

    def parts(self, S_feat, S_units, S_mask, jobs, training=False):
        """Compute global cosine similarity `G` and attention-weighted local coverage `L`."""
        jg, jl, a = jobs
        sg = self.s_global(S_feat, training=training)
        sl = self.s_local(S_units, training=training)
        G = tf.matmul(sg, jg, transpose_b=True)
        sim = tf.einsum("bud,nvd->bnuv", sl, jl)
        sim = tf.where(S_mask[:, None, :, None] > 0, sim, -1e9)
        m = tf.reduce_max(sim, axis=2)
        L = tf.reduce_sum(a[None, :, :] * m, axis=-1)
        return G, L

    @staticmethod
    def fuse(G, L, raw, mode="fused"):
        """Combine `G` and `L` via learned non-negative softplus weights."""
        wg, wl = tf.nn.softplus(raw[0]), tf.nn.softplus(raw[1])
        return {"fused": wg * G + wl * L, "local": L, "global": G}[mode]
