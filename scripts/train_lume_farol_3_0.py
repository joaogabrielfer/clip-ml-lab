#!/usr/bin/env python3
"""Train & export Lume Farol 3.0 Champion (5-Branch Multi-Teacher Cloud-Distilled Local 4B).

Architecture (all components validated strictly via 5-Fold Source-Episode GroupKFold +
source-disjoint blind temporal hold-out with id_overlap=0, source_overlap=0):
  - Multi-Teacher Cloud Committee (Qwen4-35B-A3B + Qwen3-Embedding-8B, alpha=0.15)
    soft-distilled inside every fold into a single local 4-bit Qwen3-4B backbone.
  - 5-Branch Ensemble (weights: 32.8% Probe + 24.6% Pure PCA-16 + 24.6% Core-8 Bateia
    + 8.0% 4-Beat Narrative Arc & Payoff PCA-6 + 10.0% 5-Dim Zero-Shot Viral Rubric):
      1. Main Probe: Stylometry-11 + Full PCA-16 + Opening-5s Hook Tension & PCA-6
         + 4-Beat Narrative Trajectory (Hook->Mid, Mid->Payoff, Hook->Payoff, Full->Payoff)
         + Payoff PCA-4 + >=10x high-contrast transfer.
      2. Pure Semantic PCA-16 Specialist (own-channel distilled).
      3. Core-8 Bateia Anchor (stylometry + duration).
      4. 4-Beat Narrative Arc + Payoff PCA-6 Specialist (distilled).
      5. 5-Dimension Zero-Shot Viral Rubric Specialist (scroll_stop_hook, br_relatability,
         self_contained, comment_bait, emotional_stakes; distilled).
  - Dedicated Tail-Weighted 5-Branch Viral Breakout Head P(>=3k views) with prior-shift
    calibration + Platt Top-10% P(>=750 views) calibrator.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from eval_cloud_teacher import _zscore, fit_soft_pairwise_logreg_l2
from prism_bench import (
    DATA_DIR,
    MODELS_DIR,
    _build_ext_pairs,
    _fit_and_score_pairs,
    _load_external_transcribed,
    _load_jsonl,
    _load_own_mature,
    _source_key,
    assert_zero_leakage,
    evaluate_model_scores,
    sigmoid,
)
from train_lume_farol_2_2 import (
    BLEND_WEIGHTS as BASE_TRI_WEIGHTS,
    EMB_CACHE,
    HOOK_EMB_CACHE,
    _hook_tensions,
)
from train_lume_farol_2_3 import (
    DEFAULT_TEACHER_SLUGS as DEFAULT_TEACHERS,
    _load_npz,
    _roc_auc,
    fit_platt_calibrator,
)
from train_ranker_v1 import CORE_HOOK_8, FoldFeaturizer, build_view_pairs, make_group_kfolds
from train_ranker_v2 import V2_COMMENT_SPARK_11, build_composite_pairs

BEATS_CACHE = DATA_DIR / "qwen3_4b_beats_embeddings.npz"
RUBRIC_CACHE = DATA_DIR / "qwen3_4b_rubric_features.json"
OUT_ARTIFACT = MODELS_DIR / "lume_farol_3_0.json"

DEFAULT_ALPHA = 0.15
RUBRIC_KEYS_5 = [
    "scroll_stop_hook",
    "br_relatability",
    "self_contained",
    "comment_bait",
    "emotional_stakes",
]
BRANCH_WEIGHTS_3_0 = {
    "probe": 0.328,       # 0.82 * 0.40
    "pure_pca16": 0.246,  # 0.82 * 0.30
    "bateia": 0.246,      # 0.82 * 0.30
    "arc_payoff": 0.080,
    "rubric": 0.100,
}


def fast_pca_top_k(mat: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k PCA via Gram eigendecomposition when n < d (5-10x faster than full SVD)."""
    mu = mat.mean(axis=0)
    xc = mat - mu
    n, d = xc.shape
    k_eff = min(k, n, d)
    if n < d:
        gram = xc @ xc.T
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1][:k_eff]
        svals = np.sqrt(np.maximum(evals[order], 1e-12))
        u = evecs[:, order]
        vt = (u.T @ xc) / svals[:, None]
        for i in range(k_eff):
            idx = int(np.argmax(np.abs(vt[i])))
            if vt[i, idx] < 0:
                vt[i] = -vt[i]
        return mu, vt
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return mu, vt[:k_eff]


def load_beats_cache(path: Path = BEATS_CACHE) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    z = np.load(path, allow_pickle=False)
    cids = [str(c) for c in z["clip_ids"]]
    mid_m = {c: v.astype(np.float32) for c, v in zip(cids, z["mid_embeddings"])}
    pay_m = {c: v.astype(np.float32) for c, v in zip(cids, z["payoff_embeddings"])}
    return mid_m, pay_m


def load_rubric_cache(path: Path = RUBRIC_CACHE) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text(encoding="utf-8"))


def arc_features(
    recs: list[dict[str, Any]],
    full_m: dict[str, np.ndarray],
    hook_m: dict[str, np.ndarray],
    mid_m: dict[str, np.ndarray],
    pay_m: dict[str, np.ndarray],
    defaults: np.ndarray | None = None,
) -> np.ndarray:
    rows = []
    for r in recs:
        cid = str(r["clip_id"])
        ef, eh, em, ep = full_m.get(cid), hook_m.get(cid), mid_m.get(cid), pay_m.get(cid)
        if ef is not None and eh is not None and em is not None and ep is not None:
            rows.append([
                1.0 - float(np.dot(eh.astype(np.float64), em.astype(np.float64))),
                1.0 - float(np.dot(em.astype(np.float64), ep.astype(np.float64))),
                1.0 - float(np.dot(eh.astype(np.float64), ep.astype(np.float64))),
                1.0 - float(np.dot(ef.astype(np.float64), ep.astype(np.float64))),
            ])
        elif defaults is not None:
            rows.append(list(defaults))
        else:
            rows.append([0.20, 0.20, 0.25, 0.18])
    return np.array(rows, dtype=np.float64)


def rubric_logits_matrix(
    recs: list[dict[str, Any]],
    rubric_m: dict[str, dict[str, float]],
    keys: list[str] = RUBRIC_KEYS_5,
    defaults: np.ndarray | None = None,
) -> np.ndarray:
    rows = []
    for r in recs:
        d = rubric_m.get(str(r["clip_id"]))
        if d:
            vals = []
            for k in keys:
                p = float(np.clip(d.get(k, 0.5), 1e-4, 1.0 - 1e-4))
                vals.append(float(math.log(p / (1.0 - p))))
            rows.append(vals)
        elif defaults is not None:
            rows.append(list(defaults))
        else:
            rows.append([0.0] * len(keys))
    return np.array(rows, dtype=np.float64)


def _fast_fit_cloud_teacher(
    tr: list[dict[str, Any]],
    ext_tr: list[dict[str, Any]],
    emb_m: dict[str, np.ndarray],
    hook_m: dict[str, np.ndarray],
    ext_10x: list[tuple[int, int, float]],
) -> np.ndarray:
    pool = tr + ext_tr
    e_pool = np.stack([emb_m[str(r["clip_id"])] for r in pool], axis=0).astype(np.float64)
    emb_mu, pca_c = fast_pca_top_k(e_pool, 16)

    def _base(recs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        s = np.array(
            [
                [
                    np.nan if (r.get("stylometry") or {}).get(fn) is None else float((r.get("stylometry") or {})[fn])
                    for fn in V2_COMMENT_SPARK_11
                ]
                for r in recs
            ],
            dtype=np.float64,
        )
        e = np.stack([emb_m[str(r["clip_id"])] for r in recs], axis=0).astype(np.float64)
        return s, (e - emb_mu) @ pca_c.T

    sp, pp = _base(pool)
    meds = np.nanmedian(sp, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)
    sp = np.where(np.isfinite(sp), sp, meds)
    xp = np.hstack([sp, pp])
    f_mu = xp.mean(axis=0)
    f_sd = np.where(xp.std(axis=0) < 1e-8, 1.0, xp.std(axis=0))

    def _xf(recs: list[dict[str, Any]]) -> np.ndarray:
        s, p = _base(recs)
        s = np.where(np.isfinite(s), s, meds)
        return (np.hstack([s, p]) - f_mu) / f_sd

    t_tr = _hook_tensions(tr, emb_m, hook_m)
    t_mu = float(np.mean(t_tr))
    t_sd = max(float(np.std(t_tr)), 1e-6)
    h_tr = np.stack([hook_m[str(r["clip_id"])] for r in tr], axis=0).astype(np.float64)
    h_mu, h_comp = fast_pca_top_k(h_tr, 6)
    hp_tr = (h_tr - h_mu) @ h_comp.T
    hp_mu = hp_tr.mean(axis=0)
    hp_sd = np.where(hp_tr.std(axis=0) < 1e-8, 1.0, hp_tr.std(axis=0))

    x_tr_p = np.hstack([_xf(tr), (t_tr - t_mu) / t_sd, (hp_tr - hp_mu) / hp_sd])
    x_ex_p = np.hstack([_xf(ext_tr), np.zeros((len(ext_tr), 7), dtype=np.float64)])
    own_p = [(hi, lo, m) for hi, lo, m, _ in build_composite_pairs(tr, comment_weight=0.20)]
    off = len(tr)
    w_p = _fit_and_score_pairs(
        np.vstack([x_tr_p, x_ex_p]),
        own_p + [(hi + off, lo + off, m * 0.25) for hi, lo, m in ext_10x],
        l2_reg=45.0,
    )
    zp, _, _ = _zscore(x_tr_p @ w_p)

    e_tr = np.stack([emb_m[str(r["clip_id"])] for r in tr], axis=0).astype(np.float64)
    q_mu, q_c = fast_pca_top_k(e_tr, 16)
    xq = (e_tr - q_mu) @ q_c.T
    xq = (xq - xq.mean(axis=0)) / np.where(xq.std(axis=0) < 1e-8, 1.0, xq.std(axis=0))
    w_q = _fit_and_score_pairs(xq, own_p, l2_reg=40.0)
    zq, _, _ = _zscore(xq @ w_q)

    fe_c = FoldFeaturizer(CORE_HOOK_8, include_duration=True, use_tfidf=False).fit(tr)
    xc = fe_c.transform(tr)
    w_c = _fit_and_score_pairs(xc, [(hi, lo, m) for hi, lo, m, _ in build_view_pairs(tr, min_margin=1.10)], l2_reg=15.0)
    zc, _, _ = _zscore(xc @ w_c)

    return BASE_TRI_WEIGHTS["probe"] * zp + BASE_TRI_WEIGHTS["pure_pca16"] * zq + BASE_TRI_WEIGHTS["bateia"] * zc


def committee_teacher_scores_fast(
    tr: list[dict[str, Any]],
    teachers: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
    teacher_ext: dict[str, tuple[list[dict[str, Any]], list[tuple[int, int, float]]]],
) -> np.ndarray:
    zs = []
    for slug, (em, hm) in teachers.items():
        et, ep = teacher_ext[slug]
        zs.append(_zscore(_fast_fit_cloud_teacher(tr, et, em, hm, ep))[0])
    return np.mean(zs, axis=0)


def fit_tail_breakout_head(
    x: np.ndarray,
    y: np.ndarray,
    pos_weight: float = 3.0,
    l2: float = 15.0,
    steps: int = 120,
) -> tuple[np.ndarray, float]:
    """L2 logistic classifier with positive-class tail weighting + prior-shift intercept calibration."""
    n, d = x.shape
    xb = np.hstack([x, np.ones((n, 1), dtype=np.float64)])
    sw = np.where(y > 0.5, pos_weight, 1.0)
    w = np.zeros(d + 1, dtype=np.float64)
    reg = np.ones(d + 1, dtype=np.float64) * l2
    reg[-1] = 1e-4
    for _ in range(steps):
        p = sigmoid(xb @ w)
        g = xb.T @ (sw * (p - y)) + reg * w
        h = xb.T @ (xb * (sw * p * (1.0 - p))[:, None]) + np.diag(reg)
        step = np.linalg.solve(h, g)
        w -= step
        if float(np.linalg.norm(step)) < 1e-7:
            break
    # Correct prior shift introduced by pos_weight so output probabilities stay well-calibrated
    weights = w[:d]
    intercept = float(w[d] - math.log(max(pos_weight, 1e-6)))
    return weights, intercept


def fit_farol_3_0_state(
    tr: list[dict[str, Any]],
    ext_tr: list[dict[str, Any]],
    emb_m: dict[str, np.ndarray],
    hook_m: dict[str, np.ndarray],
    mid_m: dict[str, np.ndarray],
    pay_m: dict[str, np.ndarray],
    rubric_m: dict[str, dict[str, float]],
    comm_tr: np.ndarray,
    ext_10x: list[tuple[int, int, float]],
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Fit all 5 branches strictly on `tr` (+ external 10x pairs for Branch 1)."""
    raw_own = build_composite_pairs(tr, comment_weight=0.20)
    t_std = max(float(np.std(comm_tr)), 1e-6)

    # --- Branch 1: Main Probe (Sty-11 + Full PCA-16 + Hook Tension & PCA-6 + 4-Beat Arc + Payoff PCA-4) ---
    pool = tr + ext_tr
    e_pool = np.stack([emb_m[str(r["clip_id"])] for r in pool], axis=0).astype(np.float64)
    emb_mu, pca_c = fast_pca_top_k(e_pool, 16)

    def _b1_base(recs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        s = np.array(
            [
                [
                    np.nan if (r.get("stylometry") or {}).get(fn) is None else float((r.get("stylometry") or {})[fn])
                    for fn in V2_COMMENT_SPARK_11
                ]
                for r in recs
            ],
            dtype=np.float64,
        )
        e = np.stack([emb_m[str(r["clip_id"])] for r in recs], axis=0).astype(np.float64)
        return s, (e - emb_mu) @ pca_c.T

    sp, pp = _b1_base(pool)
    feat_meds = np.nanmedian(sp, axis=0)
    feat_meds = np.where(np.isfinite(feat_meds), feat_meds, 0.0)
    sp = np.where(np.isfinite(sp), sp, feat_meds)
    xp_pool = np.hstack([sp, pp])
    feat_mu = xp_pool.mean(axis=0)
    feat_sd = np.where(xp_pool.std(axis=0) < 1e-8, 1.0, xp_pool.std(axis=0))

    def _b1_xf(recs: list[dict[str, Any]]) -> np.ndarray:
        s, p = _b1_base(recs)
        s = np.where(np.isfinite(s), s, feat_meds)
        return (np.hstack([s, p]) - feat_mu) / feat_sd

    t_tr = _hook_tensions(tr, emb_m, hook_m)
    t_mu = float(np.mean(t_tr))
    t_sd = max(float(np.std(t_tr)), 1e-6)
    h_tr = np.stack([hook_m[str(r["clip_id"])] for r in tr], axis=0).astype(np.float64)
    h_mu, h_comp = fast_pca_top_k(h_tr, 6)
    hp_tr = (h_tr - h_mu) @ h_comp.T
    hp_mu = hp_tr.mean(axis=0)
    hp_sd = np.where(hp_tr.std(axis=0) < 1e-8, 1.0, hp_tr.std(axis=0))

    arc_tr = arc_features(tr, emb_m, hook_m, mid_m, pay_m)
    arc_mu = arc_tr.mean(axis=0)
    arc_sd = np.where(arc_tr.std(axis=0) < 1e-8, 1.0, arc_tr.std(axis=0))

    pay_tr = np.stack([pay_m[str(r["clip_id"])] for r in tr], axis=0).astype(np.float64)
    pay_mu, pay_comp_6 = fast_pca_top_k(pay_tr, 6)
    pay_comp_4 = pay_comp_6[:4]
    pp4_tr = (pay_tr - pay_mu) @ pay_comp_4.T
    pp4_mu = pp4_tr.mean(axis=0)
    pp4_sd = np.where(pp4_tr.std(axis=0) < 1e-8, 1.0, pp4_tr.std(axis=0))

    x_tr_p = np.hstack([
        _b1_xf(tr),
        (t_tr - t_mu) / t_sd,
        (hp_tr - hp_mu) / hp_sd,
        (arc_tr - arc_mu) / arc_sd,
        (pp4_tr - pp4_mu) / pp4_sd,
    ])
    x_ex_p = np.hstack([_b1_xf(ext_tr), np.zeros((len(ext_tr), 7 + 4 + 4), dtype=np.float64)])
    x_all_p = np.vstack([x_tr_p, x_ex_p])
    off = len(tr)

    diffs, ys, ws = [], [], []
    for hi, lo, m, _ in raw_own:
        pt = float(sigmoid(np.array([(comm_tr[hi] - comm_tr[lo]) / t_std]))[0])
        ys_v = (1.0 - alpha) + alpha * pt
        diffs.append(x_all_p[hi] - x_all_p[lo]); ys.append(ys_v); ws.append(float(m))
        diffs.append(x_all_p[lo] - x_all_p[hi]); ys.append(1.0 - ys_v); ws.append(float(m))
    for hi, lo, m in ext_10x:
        diffs.append(x_all_p[hi + off] - x_all_p[lo + off]); ys.append(1.0); ws.append(float(m) * 0.25)
        diffs.append(x_all_p[lo + off] - x_all_p[hi + off]); ys.append(0.0); ws.append(float(m) * 0.25)
    w_p = fit_soft_pairwise_logreg_l2(np.array(diffs), np.array(ys), np.array(ws), l2_reg=45.0)
    _, p_mean, p_std = _zscore(x_tr_p @ w_p)

    # --- Branch 2: Pure Semantic PCA-16 Specialist ---
    e_tr = np.stack([emb_m[str(r["clip_id"])] for r in tr], axis=0).astype(np.float64)
    q_mu, q_comp = fast_pca_top_k(e_tr, 16)
    xq_raw = (e_tr - q_mu) @ q_comp.T
    q_fmu = xq_raw.mean(axis=0)
    q_fsd = np.where(xq_raw.std(axis=0) < 1e-8, 1.0, xq_raw.std(axis=0))
    xq_tr = (xq_raw - q_fmu) / q_fsd
    qd, qy, qw = [], [], []
    for hi, lo, m, _ in raw_own:
        pt = float(sigmoid(np.array([(comm_tr[hi] - comm_tr[lo]) / t_std]))[0])
        ys_v = (1.0 - alpha) + alpha * pt
        qd.append(xq_tr[hi] - xq_tr[lo]); qy.append(ys_v); qw.append(float(m))
        qd.append(xq_tr[lo] - xq_tr[hi]); qy.append(1.0 - ys_v); qw.append(float(m))
    w_q = fit_soft_pairwise_logreg_l2(np.array(qd), np.array(qy), np.array(qw), l2_reg=40.0)
    _, q_mean, q_std = _zscore(xq_tr @ w_q)

    # --- Branch 3: Core-8 Bateia ---
    fe_c = FoldFeaturizer(CORE_HOOK_8, include_duration=True, use_tfidf=False).fit(tr)
    xc_tr = fe_c.transform(tr)
    w_c = _fit_and_score_pairs(xc_tr, [(hi, lo, m) for hi, lo, m, _ in build_view_pairs(tr, min_margin=1.10)], l2_reg=15.0)
    _, c_mean, c_std = _zscore(xc_tr @ w_c)

    # --- Branch 4: 4-Beat Narrative Arc + Payoff PCA-6 Specialist ---
    pp6_tr = (pay_tr - pay_mu) @ pay_comp_6.T
    pp6_mu = pp6_tr.mean(axis=0)
    pp6_sd = np.where(pp6_tr.std(axis=0) < 1e-8, 1.0, pp6_tr.std(axis=0))
    xa_tr = np.hstack([(arc_tr - arc_mu) / arc_sd, (pp6_tr - pp6_mu) / pp6_sd])
    ad, ay, aw = [], [], []
    for hi, lo, m, _ in raw_own:
        pt = float(sigmoid(np.array([(comm_tr[hi] - comm_tr[lo]) / t_std]))[0])
        ys_v = (1.0 - alpha) + alpha * pt
        ad.append(xa_tr[hi] - xa_tr[lo]); ay.append(ys_v); aw.append(float(m))
        ad.append(xa_tr[lo] - xa_tr[hi]); ay.append(1.0 - ys_v); aw.append(float(m))
    w_a = fit_soft_pairwise_logreg_l2(np.array(ad), np.array(ay), np.array(aw), l2_reg=35.0)
    _, a_mean, a_std = _zscore(xa_tr @ w_a)

    # --- Branch 5: 5-Dimension Zero-Shot Viral Rubric Specialist ---
    rub_tr = rubric_logits_matrix(tr, rubric_m, RUBRIC_KEYS_5)
    rub_mu = rub_tr.mean(axis=0)
    rub_sd = np.where(rub_tr.std(axis=0) < 1e-8, 1.0, rub_tr.std(axis=0))
    xr_tr = (rub_tr - rub_mu) / rub_sd
    rd, ry, rw = [], [], []
    for hi, lo, m, _ in raw_own:
        pt = float(sigmoid(np.array([(comm_tr[hi] - comm_tr[lo]) / t_std]))[0])
        ys_v = (1.0 - alpha) + alpha * pt
        rd.append(xr_tr[hi] - xr_tr[lo]); ry.append(ys_v); rw.append(float(m))
        rd.append(xr_tr[lo] - xr_tr[hi]); ry.append(1.0 - ys_v); rw.append(float(m))
    w_r = fit_soft_pairwise_logreg_l2(np.array(rd), np.array(ry), np.array(rw), l2_reg=35.0)
    _, r_mean, r_std = _zscore(xr_tr @ w_r)

    return {
        "emb_mu": emb_mu, "pca_c": pca_c, "feat_meds": feat_meds, "feat_mu": feat_mu, "feat_sd": feat_sd,
        "t_mu": t_mu, "t_sd": t_sd, "h_mu": h_mu, "h_comp": h_comp, "hp_mu": hp_mu, "hp_sd": hp_sd,
        "arc_mu": arc_mu, "arc_sd": arc_sd,
        "pay_mu": pay_mu, "pay_comp_6": pay_comp_6, "pp4_mu": pp4_mu, "pp4_sd": pp4_sd, "pp6_mu": pp6_mu, "pp6_sd": pp6_sd,
        "w_p": w_p, "p_mean": p_mean, "p_std": p_std,
        "q_mu": q_mu, "q_comp": q_comp, "q_fmu": q_fmu, "q_fsd": q_fsd, "w_q": w_q, "q_mean": q_mean, "q_std": q_std,
        "fe_c": fe_c, "w_c": w_c, "c_mean": c_mean, "c_std": c_std,
        "w_a": w_a, "a_mean": a_mean, "a_std": a_std,
        "rub_mu": rub_mu, "rub_sd": rub_sd, "w_r": w_r, "r_mean": r_mean, "r_std": r_std,
    }


def predict_farol_3_0_branches(
    st: dict[str, Any],
    recs: list[dict[str, Any]],
    emb_m: dict[str, np.ndarray],
    hook_m: dict[str, np.ndarray],
    mid_m: dict[str, np.ndarray] | None = None,
    pay_m: dict[str, np.ndarray] | None = None,
    rubric_m: dict[str, dict[str, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns `(fused_score, branch_matrix_Nx5)` with graceful fallback for unseen external clips."""
    mid_m = mid_m or {}
    pay_m = pay_m or {}
    rubric_m = rubric_m or {}
    n = len(recs)

    # Branch 1
    s = np.array(
        [
            [
                st["feat_meds"][i] if (r.get("stylometry") or {}).get(fn) is None else float((r.get("stylometry") or {})[fn])
                for i, fn in enumerate(V2_COMMENT_SPARK_11)
            ]
            for r in recs
        ],
        dtype=np.float64,
    )
    e = np.stack([emb_m[str(r["clip_id"])] for r in recs], axis=0).astype(np.float64)
    xb = (np.hstack([s, (e - st["emb_mu"]) @ st["pca_c"].T]) - st["feat_mu"]) / st["feat_sd"]

    has_hook = all(str(r["clip_id"]) in hook_m for r in recs)
    if has_hook:
        t_z = (_hook_tensions(recs, emb_m, hook_m, st["t_mu"]) - st["t_mu"]) / st["t_sd"]
        h = np.stack([hook_m[str(r["clip_id"])] for r in recs], axis=0).astype(np.float64)
        hp_z = (((h - st["h_mu"]) @ st["h_comp"].T) - st["hp_mu"]) / st["hp_sd"]
    else:
        t_z = np.zeros((n, 1), dtype=np.float64)
        hp_z = np.zeros((n, st["h_comp"].shape[0]), dtype=np.float64)

    has_beats = all(str(r["clip_id"]) in mid_m and str(r["clip_id"]) in pay_m for r in recs) and has_hook
    if has_beats:
        arc_z = (arc_features(recs, emb_m, hook_m, mid_m, pay_m, st["arc_mu"]) - st["arc_mu"]) / st["arc_sd"]
        p_mat = np.stack([pay_m[str(r["clip_id"])] for r in recs], axis=0).astype(np.float64)
        pp4_z = (((p_mat - st["pay_mu"]) @ st["pay_comp_6"][:4].T) - st["pp4_mu"]) / st["pp4_sd"]
        pp6_z = (((p_mat - st["pay_mu"]) @ st["pay_comp_6"].T) - st["pp6_mu"]) / st["pp6_sd"]
    else:
        arc_z = np.zeros((n, 4), dtype=np.float64)
        pp4_z = np.zeros((n, 4), dtype=np.float64)
        pp6_z = np.zeros((n, 6), dtype=np.float64)

    x_p = np.hstack([xb, t_z, hp_z, arc_z, pp4_z])
    zp, _, _ = _zscore(x_p @ st["w_p"], st["p_mean"], st["p_std"])

    # Branch 2
    xq = (((e - st["q_mu"]) @ st["q_comp"].T) - st["q_fmu"]) / st["q_fsd"]
    zq, _, _ = _zscore(xq @ st["w_q"], st["q_mean"], st["q_std"])

    # Branch 3
    zc, _, _ = _zscore(st["fe_c"].transform(recs) @ st["w_c"], st["c_mean"], st["c_std"])

    # Branch 4
    if has_beats:
        xa = np.hstack([arc_z, pp6_z])
        za, _, _ = _zscore(xa @ st["w_a"], st["a_mean"], st["a_std"])
    else:
        za = np.zeros(n, dtype=np.float64)

    # Branch 5
    has_rubric = all(str(r["clip_id"]) in rubric_m for r in recs)
    if has_rubric:
        xr = (rubric_logits_matrix(recs, rubric_m, RUBRIC_KEYS_5, st["rub_mu"]) - st["rub_mu"]) / st["rub_sd"]
        zr, _, _ = _zscore(xr @ st["w_r"], st["r_mean"], st["r_std"])
    else:
        zr = np.zeros(n, dtype=np.float64)

    fused = (
        BRANCH_WEIGHTS_3_0["probe"] * zp
        + BRANCH_WEIGHTS_3_0["pure_pca16"] * zq
        + BRANCH_WEIGHTS_3_0["bateia"] * zc
        + BRANCH_WEIGHTS_3_0["arc_payoff"] * za
        + BRANCH_WEIGHTS_3_0["rubric"] * zr
    )
    branches = np.column_stack([zp, zq, zc, za, zr])
    return fused, branches


def train_and_export(
    teacher_slugs: list[str] = DEFAULT_TEACHERS,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 42,
    out_path: Path = OUT_ARTIFACT,
) -> dict[str, Any]:
    emb_4b = _load_npz(EMB_CACHE)
    hook_4b = _load_npz(HOOK_EMB_CACHE)
    mid_4b, pay_4b = load_beats_cache(BEATS_CACHE)
    rubric_m = load_rubric_cache(RUBRIC_CACHE)

    teachers: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for slug in teacher_slugs:
        teachers[slug] = (
            _load_npz(DATA_DIR / f"cloud_{slug}_embeddings.npz"),
            _load_npz(DATA_DIR / f"cloud_{slug}_hook_embeddings.npz"),
        )

    own = [
        r for r in _load_own_mature()
        if str(r["clip_id"]) in emb_4b
        and str(r["clip_id"]) in hook_4b
        and str(r["clip_id"]) in mid_4b
        and str(r["clip_id"]) in pay_4b
        and str(r["clip_id"]) in rubric_m
        and all(str(r["clip_id"]) in e and str(r["clip_id"]) in h for e, h in teachers.values())
    ]
    ext_all = _load_external_transcribed()
    val_ch = {r["channel"] for r in _load_jsonl(DATA_DIR / "phase3_val_external_pairs.jsonl")}
    ext_tr = [r for r in ext_all if r["_channel"] not in val_ch and str(r["clip_id"]) in emb_4b]
    ext_10x = _build_ext_pairs(ext_tr, min_ratio=10.0, max_per_ch=25, seed=seed)

    teacher_ext: dict[str, tuple[list[dict[str, Any]], list[tuple[int, int, float]]]] = {}
    for slug, (em, _) in teachers.items():
        et = [r for r in ext_all if r["_channel"] not in val_ch and str(r["clip_id"]) in em]
        teacher_ext[slug] = (et, _build_ext_pairs(et, min_ratio=10.0, max_per_ch=25, seed=seed))

    # 1. Strict 5-Fold Source-Episode GroupKFold OOF CV
    folds = make_group_kfolds(own, k=5)
    oof = np.zeros(len(own), dtype=np.float64)
    oof_branches = np.zeros((len(own), 5), dtype=np.float64)
    for vi in folds:
        vs = set(vi)
        tr = [own[i] for i in range(len(own)) if i not in vs]
        va = [own[i] for i in vi]
        comm_tr = committee_teacher_scores_fast(tr, teachers, teacher_ext)
        st = fit_farol_3_0_state(tr, ext_tr, emb_4b, hook_4b, mid_4b, pay_4b, rubric_m, comm_tr, ext_10x, alpha=alpha)
        s_va, br_va = predict_farol_3_0_branches(st, va, emb_4b, hook_4b, mid_4b, pay_4b, rubric_m)
        oof[vi] = s_va
        oof_branches[vi] = br_va
    cv_m = evaluate_model_scores(own, oof, seed=seed)

    # 2. Untouched Blind Source-Disjoint Temporal Hold-out
    own_s = sorted(own, key=lambda r: str(r.get("published_at") or ""))
    sp = int(len(own_s) * 0.75)
    own_test = own_s[sp:]
    ts = {_source_key(r) for r in own_test}
    own_train = [r for r in own_s[:sp] if _source_key(r) not in ts]
    leak = assert_zero_leakage(
        {str(r["clip_id"]) for r in own_train},
        {str(r["clip_id"]) for r in own_test},
        {_source_key(r) for r in own_train},
        ts,
    )
    comm_b = committee_teacher_scores_fast(own_train, teachers, teacher_ext)
    st_b = fit_farol_3_0_state(own_train, ext_tr, emb_4b, hook_4b, mid_4b, pay_4b, rubric_m, comm_b, ext_10x, alpha=alpha)
    s_bt, _ = predict_farol_3_0_branches(st_b, own_test, emb_4b, hook_4b, mid_4b, pay_4b, rubric_m)
    bt_m = evaluate_model_scores(own_test, s_bt, seed=seed)

    # 3. Dedicated Tail-Weighted 5-Branch Viral Breakout Head P(>=3k) + Platt P(>=750)
    views = np.array([float((r.get("latest_metrics") or {}).get("views") or 0.0) for r in own], dtype=np.float64)
    y3k = (views >= 3000.0).astype(np.float64)
    y750 = (views >= 750.0).astype(np.float64)

    # Strict nested OOF evaluation for the 5-branch tail-weighted breakout head
    p3k_nested_oof = np.zeros(len(own), dtype=np.float64)
    for vi in folds:
        vs = set(vi)
        tr_idx = [i for i in range(len(own)) if i not in vs]
        bw_f, bi_f = fit_tail_breakout_head(oof_branches[tr_idx], y3k[tr_idx], pos_weight=3.0, l2=15.0)
        p3k_nested_oof[vi] = sigmoid(oof_branches[vi] @ bw_f + bi_f)

    # Final production breakout heads fit on full OOF branch vectors / scores
    b3k_weights, b3k_intercept = fit_tail_breakout_head(oof_branches, y3k, pos_weight=3.0, l2=15.0)
    p3k_platt = fit_platt_calibrator(oof, y3k)
    p750_platt = fit_platt_calibrator(oof, y750)
    p3k_slope, p3k_intercept = float(p3k_platt["slope"]), float(p3k_platt["intercept"])
    p750_slope, p750_intercept = float(p750_platt["slope"]), float(p750_platt["intercept"])

    # 4. Production Artifact fit on 100% of mature corpus
    comm_full = committee_teacher_scores_fast(own, teachers, teacher_ext)
    st_full = fit_farol_3_0_state(own, ext_tr, emb_4b, hook_4b, mid_4b, pay_4b, rubric_m, comm_full, ext_10x, alpha=alpha)

    oof_sorted = sorted(float(x) for x in oof)
    t_a = float(np.quantile(oof, 0.70))
    t_b = float(np.quantile(oof, 0.40))
    tier_stats: dict[str, Any] = {}
    for tier, mask in (("A", oof >= t_a), ("B", (oof >= t_b) & (oof < t_a)), ("C", oof < t_b)):
        idxs = np.where(mask)[0]
        vs = [int((own[i].get("latest_metrics") or {}).get("views") or 0) for i in idxs]
        cs = [int((own[i].get("latest_metrics") or {}).get("comments") or 0) for i in idxs]
        tier_stats[tier] = {
            "n_clips": len(vs),
            "median_views": int(np.median(vs)) if vs else 0,
            "mean_views": int(round(sum(vs) / len(vs))) if vs else 0,
            "mean_comments": round(sum(cs) / len(cs), 1) if cs else 0.0,
            "hit_rate_ge_3k": round(sum(1 for v in vs if v >= 3000) / max(len(vs), 1), 4),
        }

    artifact = {
        "model_version": "lume-farol-3.0",
        "display_name": "Lume Farol 3.0",
        "base_embedding_model": "Qwen/Qwen3-4B-Instruct-2507",
        "distillation": {
            "teacher_committee": list(teacher_slugs),
            "alpha": alpha,
            "method": "in_fold_multi_teacher_soft_bradley_terry",
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_own_mature": len(own),
        "n_ext_train": len(ext_tr),
        "stylometry_features": list(V2_COMMENT_SPARK_11),
        "feat_medians": [float(x) for x in st_full["feat_meds"]],
        "emb_mean": [round(float(x), 6) for x in st_full["emb_mu"]],
        "pca_components": [[round(float(v), 6) for v in row] for row in st_full["pca_c"]],
        "feat_means": [float(x) for x in st_full["feat_mu"]],
        "feat_stds": [float(x) for x in st_full["feat_sd"]],
        "hook_branch": {
            "tension_mean": float(st_full["t_mu"]),
            "tension_std": float(st_full["t_sd"]),
            "hook_emb_mean": [round(float(x), 6) for x in st_full["h_mu"]],
            "hook_pca_components": [[round(float(v), 6) for v in row] for row in st_full["h_comp"]],
            "hook_pca_means": [float(x) for x in st_full["hp_mu"]],
            "hook_pca_stds": [float(x) for x in st_full["hp_sd"]],
        },
        "probe_beats_extension": {
            "arc_means": [float(x) for x in st_full["arc_mu"]],
            "arc_stds": [float(x) for x in st_full["arc_sd"]],
            "payoff_emb_mean": [round(float(x), 6) for x in st_full["pay_mu"]],
            "payoff_pca4_components": [[round(float(v), 6) for v in row] for row in st_full["pay_comp_6"][:4]],
            "payoff_pca4_means": [float(x) for x in st_full["pp4_mu"]],
            "payoff_pca4_stds": [float(x) for x in st_full["pp4_sd"]],
        },
        "weights": [round(float(x), 6) for x in st_full["w_p"]],
        "probe_norm": {"mean": float(st_full["p_mean"]), "std": float(st_full["p_std"])},
        "pure_pca16_branch": {
            "emb_mean": [round(float(x), 6) for x in st_full["q_mu"]],
            "pca_components": [[round(float(v), 6) for v in row] for row in st_full["q_comp"]],
            "means": [float(x) for x in st_full["q_fmu"]],
            "stds": [float(x) for x in st_full["q_fsd"]],
            "weights": [round(float(x), 6) for x in st_full["w_q"]],
        },
        "pure_pca16_norm": {"mean": float(st_full["q_mean"]), "std": float(st_full["q_std"])},
        "bateia_branch": {
            "feature_names": list(st_full["fe_c"].feature_names),
            "medians": [float(x) for x in st_full["fe_c"].medians],
            "means": [float(x) for x in st_full["fe_c"].means],
            "stds": [float(x) for x in st_full["fe_c"].stds],
            "weights": [round(float(x), 6) for x in st_full["w_c"]],
        },
        "bateia_norm": {"mean": float(st_full["c_mean"]), "std": float(st_full["c_std"])},
        "arc_payoff_branch": {
            "arc_means": [float(x) for x in st_full["arc_mu"]],
            "arc_stds": [float(x) for x in st_full["arc_sd"]],
            "payoff_emb_mean": [round(float(x), 6) for x in st_full["pay_mu"]],
            "payoff_pca6_components": [[round(float(v), 6) for v in row] for row in st_full["pay_comp_6"]],
            "payoff_pca6_means": [float(x) for x in st_full["pp6_mu"]],
            "payoff_pca6_stds": [float(x) for x in st_full["pp6_sd"]],
            "weights": [round(float(x), 6) for x in st_full["w_a"]],
        },
        "arc_payoff_norm": {"mean": float(st_full["a_mean"]), "std": float(st_full["a_std"])},
        "rubric_branch": {
            "keys": list(RUBRIC_KEYS_5),
            "means": [float(x) for x in st_full["rub_mu"]],
            "stds": [float(x) for x in st_full["rub_sd"]],
            "weights": [round(float(x), 6) for x in st_full["w_r"]],
        },
        "rubric_norm": {"mean": float(st_full["r_mean"]), "std": float(st_full["r_std"])},
        "blend_weights": dict(BRANCH_WEIGHTS_3_0),
        "calibration": {
            "oof_sorted_scores": [round(x, 6) for x in oof_sorted],
            "tier_a_min_raw": round(t_a, 6),
            "tier_b_min_raw": round(t_b, 6),
            "tier_a_min_pct": 70.0,
            "tier_b_min_pct": 40.0,
            "tier_oof_stats": tier_stats,
        },
        "breakout_calibration": {
            "ge_3k": {
                "threshold_views": 3000,
                "base_rate": round(float(np.mean(y3k)), 4),
                "slope": round(p3k_slope, 6),
                "intercept": round(p3k_intercept, 6),
                "oof_roc_auc": _roc_auc(y3k, oof),
                "tail_5branch_head": {
                    "branch_order": ["probe", "pure_pca16", "bateia", "arc_payoff", "rubric"],
                    "weights": [round(float(x), 6) for x in b3k_weights],
                    "intercept": round(b3k_intercept, 6),
                    "pos_weight": 3.0,
                    "l2": 15.0,
                    "nested_oof_roc_auc": _roc_auc(y3k, p3k_nested_oof),
                    "nested_oof_brier": round(float(np.mean((p3k_nested_oof - y3k) ** 2)), 4),
                },
            },
            "ge_750": {
                "threshold_views": 750,
                "base_rate": round(float(np.mean(y750)), 4),
                "slope": round(p750_slope, 6),
                "intercept": round(p750_intercept, 6),
                "oof_roc_auc": _roc_auc(y750, oof),
            },
        },
        "eval_summary": {
            "leak_check": leak,
            "cv_5fold": {
                "pairwise_acc": cv_m["overall"]["pairwise_acc"],
                "ge_60s_acc": cv_m["ge_60s"]["pairwise_acc"],
                "evqa_composite": cv_m["evqa_all"]["evqa_composite"],
                "spearman_comments": cv_m["spearman_comments"],
                "ece": cv_m["overall"]["ece"],
                "brier": cv_m["overall"]["brier"],
                "tier_ab_vs_c_view_lift": cv_m["tier_ab_vs_c_view_lift"],
            },
            "blind_temporal": {
                "n_test": len(own_test),
                "pairwise_acc": bt_m["overall"]["pairwise_acc"],
                "ge_60s_acc": bt_m["ge_60s"]["pairwise_acc"],
            },
            "breakout_3k_oof_roc_auc": _roc_auc(y3k, oof),
            "breakout_3k_tail_head_nested_auc": _roc_auc(y3k, p3k_nested_oof),
            "top10_750_oof_roc_auc": _roc_auc(y750, oof),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return artifact["eval_summary"]


def main() -> int:
    p = argparse.ArgumentParser(description="Train & export Lume Farol 3.0 Champion artifact.")
    p.add_argument("--teachers", nargs="+", default=list(DEFAULT_TEACHERS))
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=OUT_ARTIFACT)
    args = p.parse_args()

    summary = train_and_export(teacher_slugs=args.teachers, alpha=args.alpha, seed=args.seed, out_path=args.out)
    print(json.dumps({"artifact": str(args.out), **summary}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
