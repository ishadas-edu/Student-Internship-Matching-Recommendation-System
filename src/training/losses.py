"""Ranking and pairwise loss functions for DSSM training."""

import tensorflow as tf
from tensorflow import keras

from src.utils.config import MARGIN


def pointwise_margin_loss(y_true, y_pred, margin=MARGIN):
    """Compute pointwise margin ranking loss (documented to collapse on imbalanced weak labels)."""
    y_pred = tf.squeeze(y_pred, axis=-1) if len(y_pred.shape) > 1 else y_pred
    pos_loss = y_true * (1.0 - y_pred)
    neg_loss = (1.0 - y_true) * tf.maximum(0.0, y_pred - margin)
    return tf.reduce_mean(pos_loss + neg_loss)


def margin_loss(margin=MARGIN):
    """Return a Keras-compatible loss callable configured with `margin`."""
    def _loss(y_true, y_pred):
        return pointwise_margin_loss(y_true, y_pred, margin=margin)

    return _loss


def group_softmax_loss():
    """Return listwise group-softmax cross-entropy loss expecting positive at index 0."""
    return keras.losses.SparseCategoricalCrossentropy(from_logits=True)


def full_catalog_softplus_loss(logits, pos_mask, neg_mask):
    """Pairwise-against-negatives softplus loss averaged per positive job and across the batch."""
    lse = tf.reduce_logsumexp(tf.where(neg_mask > 0, logits, -1e9), axis=1, keepdims=True)
    per_pos = tf.nn.softplus(lse - logits) * pos_mask
    return tf.reduce_mean(tf.reduce_sum(per_pos, 1) / tf.maximum(tf.reduce_sum(pos_mask, 1), 1.0))
