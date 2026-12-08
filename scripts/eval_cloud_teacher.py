#!/usr/bin/env python3
"""Lume Cloud Bake-Off & Teacher-Student Distillation Evaluator (Zero Leakage).

Benchmarks any cloud teacher embeddings downloaded by `scripts/modal_teacher.py`
(`data/cloud_<slug>_embeddings.npz` + `data/cloud_<slug>_hook_embeddings.npz`)
head-to-head against our local Champion **Lume Farol 2.2** on the exact same
source-episode-grouped 5-Fold CV and untouched blind temporal hold-out:

  1. Local Baseline: `Lume Farol 2.2` (Qwen3-4B dual-embedding tri-branch, 100% local)
  2. Cloud Teacher Standalone: Same tri-branch architecture using the Cloud Teacher embeddings
  3. Distilled Local Student (Zero Cloud Inference Cost!):
     Fits the Cloud Teacher STRICTLY INSIDE each training fold to generate calibrated soft
     teacher pairwise probabilities `p_teacher`, blends them with real labels
     `y_soft = (1 - alpha) * y_real + alpha * p_teacher` (soft-target distillation),
     and trains our fast LOCAL `Qwen3-4B` student probe!

Verifies whether the 8B/35B cloud teacher actually beats local `Lume Farol 2.2` — and whether
distilling it into our local 4B student boosts local accuracy at $0 production cost.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from prism_bench import (
    DATA_DIR,
    InsideFoldProbeFeaturizer,
    _build_ext_pairs,
    _load_external_transcribed,
    _load_jsonl,
    _load_own_mature,
    _source_key,
    assert_zero_leakage,
    evaluate_model_scores,
    sigmoid,
)
from train_lume_farol_2_2 import (
    BLEND_WEIGHTS,
    EMB_CACHE as LOCAL_EMB_CACHE,
    HOOK_EMB_CACHE as LOCAL_HOOK_CACHE,
    _fit_tri_branch,
    _hook_tensions,
    _predict_tri_branch,
)
from train_ranker_v1 import CORE_HOOK_8, FoldFeaturizer, build_view_pairs, make_group_kfolds
from train_ranker_v2 import build_composite_pairs


def fit_soft_pairwise_logreg_l2(
    diffs: np.ndarray,
    soft_y: np.ndarray,
    sample_weights: np.ndarray,
    l2_reg: float = 45.0,
    max_iter: int = 35,
) -> np.ndarray:
    """Damped Newton-Raphson L2 logistic regression accepting soft distillation targets y in [0, 1]."""
    n, d = diffs.shape
    w = np.zeros(d, dtype=np.float64)
    sw = sample_weights / max(float(sample_weights.mean()), 1e-8)
    for _ in range(max_iter):
        z = np.clip(diffs @ w, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = diffs.T @ (sw * (p - soft_y)) + l2_reg * w
        hess_w = sw * np.maximum(p * (1.0 - p), 1e-6)
        H = (diffs * hess_w[:, None]).T @ diffs + np.eye(d) * (l2_reg + 1e-6)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        w -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return w


def _fit_distilled_local_student(
    tr: list[dict[str, Any]],
    ext_tr: list[dict[str, Any]],
    local_emb: dict[str, np.ndarray],
    local_hook: dict[str, np.ndarray],
    teacher_scores_tr: np.ndarray,
    ext_10x: list[tuple[int, int, float]],
    alpha: float = 0.25,
    temp: float = 1.0,
) -> dict[str, Any]:
    """Trains local Qwen3-4B student using soft-distilled targets from the in-fold Cloud Teacher."""
    raw_own = build_composite_pairs(tr, comment_weight=0.20)
    t_std = max(float(np.std(teacher_scores_tr)), 1e-6)

    # Branch 1: Full PCA-16 + Sty-11 + Hook Tension + Hook PCA-6 (with distilled soft labels on own pairs)
    fe_p = InsideFoldProbeFeaturizer(pca_k=16, use_sty=True, use_emb=True).fit(tr + ext_tr, local_emb)
    X_tr_base = fe_p.transform(tr, local_emb)
    X_ex_base = fe_p.transform(ext_tr, local_emb)

    t_tr = _hook_tensions(tr, local_emb, local_hook)
    t_mu, t_sd = float(t_tr.mean()), max(float(t_tr.std()), 1e-6)
    t_tr_z = (t_tr - t_mu) / t_sd
    t_ex_z = np.zeros((len(ext_tr), 1), dtype=np.float64)

    H_tr = np.stack([local_hook[str(r["clip_id"])] for r in tr], axis=0).astype(np.float64)
    h_mu = H_tr.mean(axis=0)
    _, _, vt = np.linalg.svd(H_tr - h_mu, full_matrices=False)
    h_comp = vt[:6]
    hp_tr = (H_tr - h_mu) @ h_comp.T
    hp_mu = hp_tr.mean(axis=0)
    hp_sd = np.where(hp_tr.std(axis=0) < 1e-8, 1.0, hp_tr.std(axis=0))
    hp_tr_z = (hp_tr - hp_mu) / hp_sd
    hp_ex_z = np.zeros((len(ext_tr), 6), dtype=np.float64)

    X_tr_p = np.hstack([X_tr_base, t_tr_z, hp_tr_z])
    X_ex_p = np.hstack([X_ex_base, t_ex_z, hp_ex_z])
    X_all_p = np.vstack([X_tr_p, X_ex_p])
    off = len(tr)

    diffs, ys, ws = [], [], []
    for hi, lo, m, _ in raw_own:
        p_t = float(sigmoid(np.array([(teacher_scores_tr[hi] - teacher_scores_tr[lo]) / (t_std * temp)]))[0])
        y_soft = (1.0 - alpha) * 1.0 + alpha * p_t
        diffs.append(X_all_p[hi] - X_all_p[lo])
        ys.append(y_soft)
        ws.append(float(m))
        # Symmetrized negative pair so zero-intercept logistic regression stays unbiased
        diffs.append(X_all_p[lo] - X_all_p[hi])
        ys.append(1.0 - y_soft)
        ws.append(float(m))
    for hi, lo, m in ext_10x:
        diffs.append(X_all_p[hi + off] - X_all_p[lo + off])
        ys.append(1.0)
        ws.append(float(m) * 0.25)
        diffs.append(X_all_p[lo + off] - X_all_p[hi + off])
        ys.append(0.0)
        ws.append(float(m) * 0.25)

    w_p = fit_soft_pairwise_logreg_l2(np.array(diffs), np.array(ys), np.array(ws), l2_reg=45.0)
    sp_tr = X_tr_p @ w_p

    # Branch 2: Pure Semantic PCA-16 with distilled soft targets
    fe_q = InsideFoldProbeFeaturizer(pca_k=16, use_sty=False, use_emb=True).fit(tr, local_emb)
    X_tr_q = fe_q.transform(tr, local_emb)
    qd, qy, qw = [], [], []
    for hi, lo, m, _ in raw_own:
        p_t = float(sigmoid(np.array([(teacher_scores_tr[hi] - teacher_scores_tr[lo]) / (t_std * temp)]))[0])
        y_soft = (1.0 - alpha) * 1.0 + alpha * p_t
        qd.append(X_tr_q[hi] - X_tr_q[lo]); qy.append(y_soft); qw.append(float(m))
        qd.append(X_tr_q[lo] - X_tr_q[hi]); qy.append(1.0 - y_soft); qw.append(float(m))
    w_q = fit_soft_pairwise_logreg_l2(np.array(qd), np.array(qy), np.array(qw), l2_reg=40.0)
    sq_tr = X_tr_q @ w_q

    # Branch 3: Core-8 Bateia
    fe_c = FoldFeaturizer(CORE_HOOK_8, include_duration=True, use_tfidf=False).fit(tr)
    X_tr_c = fe_c.transform(tr)
    cd, cy, cw = [], [], []
    for hi, lo, m, _ in build_view_pairs(tr, min_margin=1.10):
        cd.append(X_tr_c[hi] - X_tr_c[lo]); cy.append(1.0); cw.append(float(m))
        cd.append(X_tr_c[lo] - X_tr_c[hi]); cy.append(0.0); cw.append(float(m))
    w_c = fit_soft_pairwise_logreg_l2(np.array(cd), np.array(cy), np.array(cw), l2_reg=15.0)
    sc_tr = X_tr_c @ w_c

    return {
        "fe_p": fe_p, "w_p": w_p, "t_mu": t_mu, "t_sd": t_sd,
        "h_mu": h_mu, "h_comp": h_comp, "hp_mu": hp_mu, "hp_sd": hp_sd,
        "p_norm": (float(sp_tr.mean()), max(float(sp_tr.std()), 1e-6)),
        "fe_q": fe_q, "w_q": w_q,
        "q_norm": (float(sq_tr.mean()), max(float(sq_tr.std()), 1e-6)),
        "fe_c": fe_c, "w_c": w_c,
        "c_norm": (float(sc_tr.mean()), max(float(sc_tr.std()), 1e-6)),
    }


def evaluate_cloud_slug(slug: str, alpha: float = 0.25, seed: int = 42) -> dict[str, Any]:
    cloud_full_p = DATA_DIR / f"cloud_{slug}_embeddings.npz"
    cloud_hook_p = DATA_DIR / f"cloud_{slug}_hook_embeddings.npz"
    if not cloud_full_p.exists() or not cloud_hook_p.exists():
        raise FileNotFoundError(
            f"Cloud embeddings not found for slug `{slug}`.\n"
            f"Expected:\n  {cloud_full_p}\n  {cloud_hook_p}\n"
            f"Run `./lume cloud --model Qwen/Qwen3-Embedding-8B --gpu L40S` first."
        )

    def _load_npz(path: Path) -> dict[str, np.ndarray]:
        npz = np.load(path, allow_pickle=False)
        return {str(c): v.astype(np.float32) for c, v in zip(npz["clip_ids"], npz["embeddings"])}

    loc_emb = _load_npz(LOCAL_EMB_CACHE)
    loc_hook = _load_npz(LOCAL_HOOK_CACHE)
    cld_emb = _load_npz(cloud_full_p)
    cld_hook = _load_npz(cloud_hook_p)

    own = [
        r for r in _load_own_mature()
        if str(r["clip_id"]) in loc_emb and str(r["clip_id"]) in loc_hook
        and str(r["clip_id"]) in cld_emb and str(r["clip_id"]) in cld_hook
    ]
    ext_all = _load_external_transcribed()
    val_ch = {r["channel"] for r in _load_jsonl(DATA_DIR / "phase3_val_external_pairs.jsonl")}
    ext_tr_loc = [r for r in ext_all if r["_channel"] not in val_ch and str(r["clip_id"]) in loc_emb]
    ext_tr_cld = [r for r in ext_all if r["_channel"] not in val_ch and str(r["clip_id"]) in cld_emb]
    ext_10x_loc = _build_ext_pairs(ext_tr_loc, min_ratio=10.0, max_per_ch=25, seed=seed)
    ext_10x_cld = _build_ext_pairs(ext_tr_cld, min_ratio=10.0, max_per_ch=25, seed=seed)

    folds = make_group_kfolds(own, k=5)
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

    oof_loc = np.zeros(len(own), dtype=np.float64)
    oof_cld = np.zeros(len(own), dtype=np.float64)
    oof_dst = np.zeros(len(own), dtype=np.float64)

    for val_idx in folds:
        vset = set(val_idx)
        tr = [own[i] for i in range(len(own)) if i not in vset]
        va = [own[i] for i in val_idx]

        st_l = _fit_tri_branch(tr, ext_tr_loc, loc_emb, loc_hook, ext_10x_loc)
        oof_loc[val_idx] = _predict_tri_branch(st_l, va, loc_emb, loc_hook)

        st_c = _fit_tri_branch(tr, ext_tr_cld, cld_emb, cld_hook, ext_10x_cld)
        oof_cld[val_idx] = _predict_tri_branch(st_c, va, cld_emb, cld_hook)
        teacher_tr_scores = _predict_tri_branch(st_c, tr, cld_emb, cld_hook)

        st_d = _fit_distilled_local_student(tr, ext_tr_loc, loc_emb, loc_hook, teacher_tr_scores, ext_10x_loc, alpha=alpha)
        oof_dst[val_idx] = _predict_tri_branch(st_d, va, loc_emb, loc_hook)

    st_lb = _fit_tri_branch(own_train, ext_tr_loc, loc_emb, loc_hook, ext_10x_loc)
    st_cb = _fit_tri_branch(own_train, ext_tr_cld, cld_emb, cld_hook, ext_10x_cld)
    t_tr_b = _predict_tri_branch(st_cb, own_train, cld_emb, cld_hook)
    st_db = _fit_distilled_local_student(own_train, ext_tr_loc, loc_emb, loc_hook, t_tr_b, ext_10x_loc, alpha=alpha)

    def _pack(cv_s: np.ndarray, bt_s: np.ndarray) -> dict[str, Any]:
        cv = evaluate_model_scores(own, cv_s, seed=seed)
        bt = evaluate_model_scores(own_test, bt_s, seed=seed)
        return {
            "cv_acc": cv["overall"]["pairwise_acc"],
            "cv_ge60": cv["ge_60s"]["pairwise_acc"],
            "evqa": cv["evqa_all"]["evqa_composite"],
            "ece": cv["overall"]["ece"],
            "lift": cv["tier_ab_vs_c_view_lift"],
            "blind_acc": bt["overall"]["pairwise_acc"],
            "blind_ge60": bt["ge_60s"]["pairwise_acc"],
        }

    res_loc = _pack(oof_loc, _predict_tri_branch(st_lb, own_test, loc_emb, loc_hook))
    res_cld = _pack(oof_cld, _predict_tri_branch(st_cb, own_test, cld_emb, cld_hook))
    res_dst = _pack(oof_dst, _predict_tri_branch(st_db, own_test, loc_emb, loc_hook))

    distilled_wins = (
        res_dst["cv_acc"] > res_loc["cv_acc"]
        and res_dst["blind_acc"] >= res_loc["blind_acc"]
        and res_dst["blind_ge60"] >= res_loc["blind_ge60"]
    )
    verdict = "PROMOTE_DISTILLED_LOCAL_STUDENT" if distilled_wins else (
        "CLOUD_TEACHER_STRONGER_TUNE_ALPHA" if res_cld["cv_acc"] > res_loc["cv_acc"] else "KEEP_LOCAL_LUME_FAROL_2_2"
    )
    return {
        "cloud_slug": slug,
        "n_own_matched": len(own),
        "leak_check": leak,
        "distill_alpha": alpha,
        "local_lume_farol_2_2": res_loc,
        "cloud_teacher_standalone": res_cld,
        "distilled_local_student": res_dst,
        "verdict": verdict,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Zero-leakage bake-off & distillation check for Modal cloud teacher embeddings.")
    p.add_argument("--slug", required=True, help="Slug matching data/cloud_<slug>_embeddings.npz (e.g. qwen3-embedding-8b)")
    p.add_argument("--alpha", type=float, default=0.25, help="Teacher soft-target distillation weight (0..1)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out = evaluate_cloud_slug(slug=args.slug, alpha=args.alpha, seed=args.seed)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
