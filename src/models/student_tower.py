"""Student Tower network and L2-normalization layer."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.utils.config import DROPOUT_RATE, EMB_DIM, HIDDEN_DIM


@tf.keras.utils.register_keras_serializable(package="dssm_layers")
class L2Norm(layers.Layer):
    """L2-normalizes embeddings along the last axis. Registered for clean save/load."""

    def call(self, x):
        return tf.math.l2_normalize(x, axis=-1)


def build_student_tower(
    input_dim=1152,
    hidden_dim=HIDDEN_DIM,
    emb_dim=EMB_DIM,
    dropout_rate=DROPOUT_RATE,
    name="student_tower",
):
    """Build the Student Tower projecting 1,152-D concatenated SBERT features into 128-D."""
    inp = keras.Input(shape=(input_dim,))
    x = layers.Dense(hidden_dim, activation="tanh")(inp)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(emb_dim, activation="tanh")(x)
    x = L2Norm()(x)
    return keras.Model(inp, x, name=name)


def build_student_384_tower(input_dim=1152, job_dim=384, hidden=256, dropout=DROPOUT_RATE, name="student_fz"):
    """Build a 384-D Student Tower for matching against frozen SBERT job embeddings."""
    inp = keras.Input((input_dim,))
    x = layers.Dense(hidden, activation="tanh")(inp)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(job_dim, activation="tanh")(x)
    return keras.Model(inp, L2Norm()(x), name=name)
