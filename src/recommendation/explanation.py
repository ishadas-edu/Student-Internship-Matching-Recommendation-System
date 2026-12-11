"""Phrase-level additive score decomposition for Local–Global Fusion recommendations."""

import numpy as np
import pandas as pd
import tensorflow as tf

from src.utils.config import SEC_NAMES


def explain_pair(
    R,
    cand_idx,
    job_idx,
    JF_tf,
    JU_tf,
    JM_tf,
    SU_tf,
    S_mask,
    S_unit_txt,
    J_unit_txt,
    S_secid,
    top=5,
    platt_ab=None,
):
    """Decompose a Local–Global score into global cosine, local coverage, and top phrase matches."""
    model, raw = R["model"], R["raw"]
    ids = tf.constant([cand_idx])
    _, jl, a = model.job_side(JF_tf, JU_tf, JM_tf, training=False)
    sl = model.s_local(tf.gather(SU_tf, ids), training=False)
    sim = tf.einsum("bud,vd->buv", sl, jl[job_idx])[0].numpy()
    sim = np.where(S_mask[cand_idx][:, None] > 0, sim, -1e9)
    best_u, best_s, att = sim.argmax(0), sim.max(0), a[job_idx].numpy()
    wg, wl = [float(x) for x in tf.nn.softplus(raw).numpy()]
    G, L = float(R["G"][cand_idx, job_idx]), float(R["L"][cand_idx, job_idx])
    z = wg * G + wl * L

    msg = (
        f"global cosine G={G:.3f} (weight {wg:.2f} -> {wg*G:.3f}) | "
        f"local coverage L={L:.3f} (weight {wl:.2f} -> {wl*L:.3f}) | score z={z:.3f}"
    )
    if platt_ab:
        p_cal = 1 / (1 + np.exp(-(platt_ab[0] * z + platt_ab[1])))
        msg += f" | calibrated P(relevant)={p_cal:.3f}"
    print(msg)

    rows = [
        {
            "job phrase": J_unit_txt[job_idx][v][:70],
            "attention": round(float(att[v]), 3),
            "best student phrase": S_unit_txt[cand_idx][best_u[v]][:70],
            "section": SEC_NAMES[S_secid[cand_idx][best_u[v]]],
            "similarity": round(float(best_s[v]), 3),
            "contribution to L": round(float(att[v] * best_s[v]), 4),
        }
        for v in range(len(J_unit_txt[job_idx]))
    ]
    return pd.DataFrame(rows).sort_values("contribution to L", ascending=False).head(top)
