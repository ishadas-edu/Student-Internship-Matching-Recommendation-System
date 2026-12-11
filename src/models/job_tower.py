"""Job Tower network for projecting job SBERT embeddings into the shared semantic space."""

from tensorflow import keras
from tensorflow.keras import layers

from src.utils.config import DROPOUT_RATE, EMB_DIM, HIDDEN_DIM
from .student_tower import L2Norm


def build_job_tower(
    input_dim=384,
    hidden_dim=HIDDEN_DIM,
    emb_dim=EMB_DIM,
    dropout_rate=DROPOUT_RATE,
    name="job_tower",
):
    """Build the Job Tower projecting 384-D job SBERT embeddings into 128-D."""
    inp = keras.Input(shape=(input_dim,))
    x = layers.Dense(hidden_dim, activation="tanh")(inp)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(emb_dim, activation="tanh")(x)
    x = L2Norm()(x)
    return keras.Model(inp, x, name=name)
