"""Training loops for Global DSSM variants and the Local–Global Fusion model."""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split

from src.evaluation.metrics import evaluate_method
from src.models.dssm import build_listwise_group_dssm, build_pointwise_dssm, build_tower
from src.models.local_global_model import LocalGlobalScorer
from src.models.student_tower import build_student_384_tower
from src.utils.config import (
    EMB_BLOCK,
    FUSION_LR,
    GAMMA,
    GROUP_SIZE,
    GROUPS_PER_CAND,
    LG_GAMMA,
    LR,
    MARGIN,
)
from .dataset import build_candidate_split, build_pointwise_pairs
from .losses import full_catalog_softplus_loss, group_softmax_loss, margin_loss
from .negative_sampling import build_listwise_groups


def train_pointwise_margin(
    train_idx,
    test_idx,
    labels,
    student_fused_features,
    job_features,
    rng,
    margin=MARGIN,
    lr=LR,
    epochs=20,
    batch_size=256,
):
    """Train the pointwise margin-loss DSSM baseline and return `(scores, metrics, student_tower, job_tower)`."""
    (X_c_tr, X_j_tr, y_tr), (X_c_val, X_j_val, y_val) = build_pointwise_pairs(
        train_idx, labels, student_fused_features, job_features, rng
    )
    model, student_tower, job_tower = build_pointwise_dssm(
        student_fused_features.shape[1], job_features.shape[1]
    )
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss=margin_loss(margin))

    early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    model.fit(
        [X_c_tr, X_j_tr],
        y_tr,
        validation_data=([X_c_val, X_j_val], y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=2,
    )

    cand_emb_full = student_tower.predict(student_fused_features, verbose=0)
    job_emb_full = job_tower.predict(job_features, verbose=0)
    scores = cand_emb_full @ job_emb_full.T
    metrics = evaluate_method(scores, labels, test_idx, k=10)
    return scores, metrics, student_tower, job_tower


def train_one_seed_group_softmax(
    seed,
    train_idx,
    test_idx,
    labels,
    job_industry,
    student_fused_features,
    job_features,
    group_size=GROUP_SIZE,
    groups_per_cand=GROUPS_PER_CAND,
    gamma=GAMMA,
    lr=LR,
    epochs=20,
    batch_size=256,
):
    """Run one train/validation split, group-softmax training, and test evaluation for `seed`."""
    seed_rng = np.random.RandomState(seed)
    tf.random.set_seed(seed)

    train_cand_sub, val_cand_sub = build_candidate_split(train_idx, seed, test_size=0.1)
    cand_tr, job_tr = build_listwise_groups(
        train_cand_sub, labels, job_industry, seed_rng, group_size=group_size, groups_per_cand=groups_per_cand
    )
    cand_val, job_val = build_listwise_groups(
        val_cand_sub, labels, job_industry, seed_rng, group_size=group_size, groups_per_cand=groups_per_cand
    )

    X_cand_g_tr, X_job_g_tr = student_fused_features[cand_tr], job_features[job_tr]
    X_cand_g_val, X_job_g_val = student_fused_features[cand_val], job_features[job_val]
    y_tr = np.zeros(len(cand_tr), dtype=np.int64)
    y_val = np.zeros(len(cand_val), dtype=np.int64)

    model, student_tower_s, job_tower_s = build_listwise_group_dssm(
        student_fused_features.shape[1],
        job_features.shape[1],
        group_size=group_size,
        gamma=gamma,
        suffix=str(seed),
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=group_softmax_loss(),
        metrics=[keras.metrics.SparseCategoricalAccuracy()],
    )

    early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    model.fit(
        [X_cand_g_tr, X_job_g_tr],
        y_tr,
        validation_data=([X_cand_g_val, X_job_g_val], y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=0,
    )

    cand_emb_full = student_tower_s.predict(student_fused_features, verbose=0)
    job_emb_full = job_tower_s.predict(job_features, verbose=0)
    seed_scores = cand_emb_full @ job_emb_full.T
    metrics = evaluate_method(seed_scores, labels, test_idx, k=10)
    return metrics, seed_scores, student_tower_s, job_tower_s


def train_full_catalog(
    seed,
    train_idx,
    labels,
    student_fused_features,
    job_features,
    gamma=20.0,
    ign_neg=True,
    noise_std=0.0,
    acad_drop=0.0,
    max_epochs=60,
    patience=8,
    batch_size=32,
    lr=LR,
):
    """Train Two-Arm DSSM over the full catalog using pairwise softplus loss and NDCG@10 early stopping."""
    tf.random.set_seed(seed)
    rng_s = np.random.RandomState(seed)

    S_tf = tf.constant(student_fused_features)
    J_tf = tf.constant(job_features)
    pos_all = tf.constant((labels == 1).astype(np.float32))
    neg_all = tf.constant((labels != 1).astype(np.float32) if ign_neg else (labels == 0).astype(np.float32))

    tr_c, va_c = train_test_split(train_idx, test_size=0.1, random_state=seed)
    s_tower = build_tower(student_fused_features.shape[1], f"student_fc_{seed}")
    j_tower = build_tower(job_features.shape[1], f"job_fc_{seed}")
    opt = keras.optimizers.Adam(lr)

    @tf.function(reduce_retracing=True)
    def step(ids):
        x = tf.gather(S_tf, ids)
        if noise_std > 0:
            x = x + tf.random.normal(tf.shape(x), stddev=noise_std)
        if acad_drop > 0:
            bsz = tf.shape(x)[0]
            keep = tf.cast(tf.random.uniform([bsz, 1]) > acad_drop, tf.float32)
            mask = tf.concat(
                [tf.ones([bsz, EMB_BLOCK]), tf.tile(keep, [1, EMB_BLOCK]), tf.ones([bsz, EMB_BLOCK])],
                axis=1,
            )
            x = x * mask
        with tf.GradientTape() as tape:
            s = s_tower(x, training=True)
            j = j_tower(J_tf, training=True)
            lg = gamma * tf.matmul(s, j, transpose_b=True)
            loss = full_catalog_softplus_loss(lg, tf.gather(pos_all, ids), tf.gather(neg_all, ids))
        vs = s_tower.trainable_variables + j_tower.trainable_variables
        opt.apply_gradients(zip(tape.gradient(loss, vs), vs))

    def all_scores():
        return tf.matmul(s_tower(S_tf, training=False), j_tower(J_tf, training=False), transpose_b=True).numpy()

    best, best_w, bad = -1.0, None, 0
    for _ in range(max_epochs):
        order = rng_s.permutation(tr_c)
        for b in range(0, len(order), batch_size):
            step(tf.constant(order[b : b + batch_size]))
        val = evaluate_method(all_scores(), labels, va_c, k=10)["NDCG@10"]
        if val > best + 1e-4:
            best, best_w, bad = val, (s_tower.get_weights(), j_tower.get_weights()), 0
        else:
            bad += 1
            if bad >= patience:
                break

    s_tower.set_weights(best_w[0])
    j_tower.set_weights(best_w[1])
    return all_scores(), s_tower, j_tower, best


def train_jobsplit(
    seed,
    train_idx,
    job_tr_idx,
    labels,
    student_fused_features,
    job_features,
    gamma=20.0,
    max_epochs=60,
    patience=8,
    batch_size=32,
    lr=LR,
):
    """Train full-catalog DSSM on `job_tr_idx` only and return scores across all jobs."""
    tf.random.set_seed(seed)
    rng_s = np.random.RandomState(seed)

    S_tf = tf.constant(student_fused_features)
    J_tf = tf.constant(job_features)
    pos_all = tf.constant((labels == 1).astype(np.float32))
    neg_with_ignored = tf.constant((labels != 1).astype(np.float32))

    tr_c, va_c = train_test_split(train_idx, test_size=0.1, random_state=seed)
    J_trn = tf.gather(J_tf, job_tr_idx)
    pos_j = tf.gather(pos_all, job_tr_idx, axis=1)
    neg_j = tf.gather(neg_with_ignored, job_tr_idx, axis=1)
    lab_trn = labels[:, job_tr_idx]

    s_tower = build_tower(student_fused_features.shape[1], f"student_js_{seed}")
    j_tower = build_tower(job_features.shape[1], f"job_js_{seed}")
    opt = keras.optimizers.Adam(lr)

    @tf.function(reduce_retracing=True)
    def step(ids):
        with tf.GradientTape() as tape:
            s = s_tower(tf.gather(S_tf, ids), training=True)
            j = j_tower(J_trn, training=True)
            lg = gamma * tf.matmul(s, j, transpose_b=True)
            loss = full_catalog_softplus_loss(lg, tf.gather(pos_j, ids), tf.gather(neg_j, ids))
        vs = s_tower.trainable_variables + j_tower.trainable_variables
        opt.apply_gradients(zip(tape.gradient(loss, vs), vs))

    def all_scores():
        return tf.matmul(s_tower(S_tf, training=False), j_tower(J_tf, training=False), transpose_b=True).numpy()

    best, best_w, bad = -1.0, None, 0
    for _ in range(max_epochs):
        order = rng_s.permutation(tr_c)
        for b in range(0, len(order), batch_size):
            step(tf.constant(order[b : b + batch_size]))
        val = evaluate_method(all_scores()[:, job_tr_idx], lab_trn, va_c, k=10)["NDCG@10"]
        if val > best + 1e-4:
            best, best_w, bad = val, (s_tower.get_weights(), j_tower.get_weights()), 0
        else:
            bad += 1
            if bad >= patience:
                break

    s_tower.set_weights(best_w[0])
    j_tower.set_weights(best_w[1])
    return all_scores()


def train_jobsplit_frozen(
    seed,
    train_idx,
    job_tr_idx,
    labels,
    student_fused_features,
    job_features,
    gamma=20.0,
    max_epochs=60,
    patience=8,
    batch_size=32,
    lr=LR,
):
    """Train a 384-D Student Tower against frozen L2-normalized SBERT job embeddings."""
    tf.random.set_seed(seed)
    rng_s = np.random.RandomState(seed)

    S_tf = tf.constant(student_fused_features)
    J_tf = tf.constant(job_features)
    pos_all = tf.constant((labels == 1).astype(np.float32))
    neg_with_ignored = tf.constant((labels != 1).astype(np.float32))

    tr_c, va_c = train_test_split(train_idx, test_size=0.1, random_state=seed)
    J_norm = tf.math.l2_normalize(J_tf, axis=1)
    J_trn = tf.gather(J_norm, job_tr_idx)
    pos_j = tf.gather(pos_all, job_tr_idx, axis=1)
    neg_j = tf.gather(neg_with_ignored, job_tr_idx, axis=1)
    lab_trn = labels[:, job_tr_idx]

    s_tower = build_student_384_tower(student_fused_features.shape[1], job_features.shape[1], name=f"student_fz_{seed}")
    opt = keras.optimizers.Adam(lr)

    @tf.function(reduce_retracing=True)
    def step(ids):
        with tf.GradientTape() as tape:
            s = s_tower(tf.gather(S_tf, ids), training=True)
            lg = gamma * tf.matmul(s, J_trn, transpose_b=True)
            loss = full_catalog_softplus_loss(lg, tf.gather(pos_j, ids), tf.gather(neg_j, ids))
        vs = s_tower.trainable_variables
        opt.apply_gradients(zip(tape.gradient(loss, vs), vs))

    def all_scores():
        return tf.matmul(s_tower(S_tf, training=False), J_norm, transpose_b=True).numpy()

    best, best_w, bad = -1.0, None, 0
    for _ in range(max_epochs):
        order = rng_s.permutation(tr_c)
        for b in range(0, len(order), batch_size):
            step(tf.constant(order[b : b + batch_size]))
        val = evaluate_method(all_scores()[:, job_tr_idx], lab_trn, va_c, k=10)["NDCG@10"]
        if val > best + 1e-4:
            best, best_w, bad = val, s_tower.get_weights(), 0
        else:
            bad += 1
            if bad >= patience:
                break

    s_tower.set_weights(best_w)
    return all_scores()


def train_lg(
    seed,
    train_idx,
    labels,
    student_fused_features,
    job_features,
    S_units,
    S_mask,
    J_units,
    J_mask,
    mode="fused",
    gamma=LG_GAMMA,
    max_epochs=40,
    patience=6,
    batch_size=16,
    lr=None,
    fusion_lr=FUSION_LR,
    train_jobs=None,
):
    """Train the Local–Global Fusion model (`mode` in `{'fused', 'local', 'global'}`)."""
    lr = lr or LR
    tf.random.set_seed(seed)
    rng_s = np.random.RandomState(seed)

    n_cand, n_jobs = student_fused_features.shape[0], job_features.shape[0]
    SF_tf, SU_tf, SM_tf = tf.constant(student_fused_features), tf.constant(S_units), tf.constant(S_mask)
    JF_tf, JU_tf, JM_tf = tf.constant(job_features), tf.constant(J_units), tf.constant(J_mask)
    pos_all = tf.constant((labels == 1).astype(np.float32))
    neg_with_ignored = tf.constant((labels != 1).astype(np.float32))

    tr_c, va_c = train_test_split(train_idx, test_size=0.1, random_state=seed)
    cols = np.arange(n_jobs) if train_jobs is None else np.asarray(train_jobs)
    JF_t, JU_t, JM_t = (tf.gather(x, cols) for x in (JF_tf, JU_tf, JM_tf))
    pos_t, neg_t = tf.gather(pos_all, cols, axis=1), tf.gather(neg_with_ignored, cols, axis=1)
    lab_t = labels[:, cols]

    model = LocalGlobalScorer(student_fused_features.shape[1], job_features.shape[1])
    raw = tf.Variable([-0.4323, -0.4323], dtype=tf.float32)
    opt = keras.optimizers.Adam(lr)
    opt_w = keras.optimizers.Adam(fusion_lr)

    jobs0 = model.job_side(JF_tf[:2], JU_tf[:2], JM_tf[:2], training=False)
    _ = model.parts(SF_tf[:2], SU_tf[:2], SM_tf[:2], jobs0, training=False)
    try:
        opt.build(model.trainable_variables)
        opt_w.build([raw])
    except Exception:
        pass

    @tf.function(reduce_retracing=True)
    def step(ids):
        with tf.GradientTape() as tape:
            jobs = model.job_side(JF_t, JU_t, JM_t, training=True)
            G, L = model.parts(
                tf.gather(SF_tf, ids), tf.gather(SU_tf, ids), tf.gather(SM_tf, ids), jobs, training=True
            )
            lg = gamma * model.fuse(G, L, raw, mode)
            loss = full_catalog_softplus_loss(lg, tf.gather(pos_t, ids), tf.gather(neg_t, ids))
        vs = model.trainable_variables
        grads = tape.gradient(loss, vs + [raw])
        opt.apply_gradients([(g, v) for g, v in zip(grads[:-1], vs) if g is not None])
        if grads[-1] is not None:
            opt_w.apply_gradients([(grads[-1], raw)])

    def score_all(ids):
        jobs = model.job_side(JF_tf, JU_tf, JM_tf, training=False)
        Z, Gs, Ls = [], [], []
        for b in range(0, len(ids), 16):
            sel = tf.constant(ids[b : b + 16])
            G, L = model.parts(
                tf.gather(SF_tf, sel), tf.gather(SU_tf, sel), tf.gather(SM_tf, sel), jobs, training=False
            )
            Z.append(model.fuse(G, L, raw, mode).numpy())
            Gs.append(G.numpy())
            Ls.append(L.numpy())
        return np.concatenate(Z), np.concatenate(Gs), np.concatenate(Ls)

    best, best_w, bad = -1.0, None, 0
    for _ in range(max_epochs):
        order = rng_s.permutation(tr_c)
        for b in range(0, len(order), batch_size):
            step(tf.constant(order[b : b + batch_size]))
        zv = np.zeros((n_cand, n_jobs), np.float32)
        zv[va_c] = score_all(va_c)[0]
        val = evaluate_method(zv[:, cols], lab_t, va_c, k=10)["NDCG@10"]
        if val > best + 1e-4:
            best, best_w, bad = val, ([w.numpy() for w in model.weights], raw.numpy()), 0
        else:
            bad += 1
            if bad >= patience:
                break

    for w, val_ in zip(model.weights, best_w[0]):
        w.assign(val_)
    raw.assign(best_w[1])
    z, G, L = score_all(np.arange(n_cand))
    return {"z": z, "G": G, "L": L, "model": model, "raw": raw, "va_c": va_c, "val_ndcg": best}
