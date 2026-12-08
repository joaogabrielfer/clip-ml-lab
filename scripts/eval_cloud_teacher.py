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


def _prepare_local_fold_cache(
    tr: list[dict[str, Any]],
    ext_tr: list[dict[str, Any]],
    local_emb: dict[str, np.ndarray],
    local_hook: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Precomputes strictly inside-fold local SVD/PCA matrices once per fold across alpha sweeps."""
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

    fe_q = InsideFoldProbeFeaturizer(pca_k=16, use_sty=False, use_emb=True).fit(tr, local_emb)
    X_tr_q = fe_q.transform(tr, local_emb)

    fe_c = FoldFeaturizer(CORE_HOOK_8, include_duration=True, use_tfidf=False).fit(tr)
    X_tr_c = fe_c.transform(tr)
    cd, cy, cw = [], [], []
    for hi, lo, m, _ in build_view_pairs(tr, min_margin=1.10):
        cd.append(X_tr_c[hi] - X_tr_c[lo]); cy.append(1.0); cw.append(float(m))
        cd.append(X_tr_c[lo] - X_tr_c[hi]); cy.append(0.0); cw.append(float(m))
    w_c = fit_soft_pairwise_logreg_l2(np.array(cd), np.array(cy), np.array(cw), l2_reg=15.0)
    sc_tr = X_tr_c @ w_c

    return {
        "raw_own": build_composite_pairs(tr, comment_weight=0.20),
        "fe_p": fe_p, "X_tr_p": X_tr_p, "X_all_p": X_all_p, "off": len(tr),
        "t_mu": t_mu, "t_sd": t_sd, "h_mu": h_mu, "h_comp": h_comp, "hp_mu": hp_mu, "hp_sd": hp_sd,
        "fe_q": fe_q, "X_tr_q": X_tr_q,
        "fe_c": fe_c, "w_c": w_c, "c_norm": (float(sc_tr.mean()), max(float(sc_tr.std()), 1e-6)),
    }


def _fit_distilled_local_student(
    tr: list[dict[str, Any]],
    ext_tr: list[dict[str, Any]],
    local_emb: dict[str, np.ndarray],
    local_hook: dict[str, np.ndarray],
    teacher_scores_tr: np.ndarray,
    ext_10x: list[tuple[int, int, float]],
    alpha: float = 0.25,
    temp: float = 1.0,
    fold_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Trains local Qwen3-4B student using soft-distilled targets from the in-fold Cloud Teacher."""
    fc = fold_cache if fold_cache is not None else _prepare_local_fold_cache(tr, ext_tr, local_emb, local_hook)
    raw_own = fc["raw_own"]
    t_std = max(float(np.std(teacher_scores_tr)), 1e-6)
    X_tr_p, X_all_p, off = fc["X_tr_p"], fc["X_all_p"], fc["off"]

    diffs, ys, ws = [], [], []
    for hi, lo, m, _ in raw_own:
        p_t = float(sigmoid(np.array([(teacher_scores_tr[hi] - teacher_scores_tr[lo]) / (t_std * temp)]))[0])
        y_soft = (1.0 - alpha) * 1.0 + alpha * p_t
        diffs.append(X_all_p[hi] - X_all_p[lo])
        ys.append(y_soft)
        ws.append(float(m))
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

    X_tr_q = fc["X_tr_q"]
    qd, qy, qw = [], [], []
    for hi, lo, m, _ in raw_own:
        p_t = float(sigmoid(np.array([(teacher_scores_tr[hi] - teacher_scores_tr[lo]) / (t_std * temp)]))[0])
        y_soft = (1.0 - alpha) * 1.0 + alpha * p_t
        qd.append(X_tr_q[hi] - X_tr_q[lo]); qy.append(y_soft); qw.append(float(m))
        qd.append(X_tr_q[lo] - X_tr_q[hi]); qy.append(1.0 - y_soft); qw.append(float(m))
    w_q = fit_soft_pairwise_logreg_l2(np.array(qd), np.array(qy), np.array(qw), l2_reg=40.0)
    sq_tr = X_tr_q @ w_q

    return {
        "fe_p": fc["fe_p"], "w_p": w_p, "t_mu": fc["t_mu"], "t_sd": fc["t_sd"],
        "h_mu": fc["h_mu"], "h_comp": fc["h_comp"], "hp_mu": fc["hp_mu"], "hp_sd": fc["hp_sd"],
        "p_norm": (float(sp_tr.mean()), max(float(sp_tr.std()), 1e-6)),
        "fe_q": fc["fe_q"], "w_q": w_q,
        "q_norm": (float(sq_tr.mean()), max(float(sq_tr.std()), 1e-6)),
        "fe_c": fc["fe_c"], "w_c": fc["w_c"],
        "c_norm": fc["c_norm"],
    }


def _zscore(arr: np.ndarray, mu: float | None = None, sd: float | None = None) -> tuple[np.ndarray, float, float]:
    m = float(np.mean(arr)) if mu is None else mu
    s = max(float(np.std(arr)), 1e-6) if sd is None else max(sd, 1e-6)
    return (arr - m) / s, m, s


def evaluate_cloud_committee(
    slugs: list[str],
    alphas: list[float] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Zero-leakage bake-off & multi-teacher committee distillation into local Qwen3-4B."""
    if not slugs:
        raise ValueError("Provide at least one cloud teacher slug.")
    alphas = alphas or [0.25]

    def _load_npz(path: Path) -> dict[str, np.ndarray]:
        npz = np.load(path, allow_pickle=False)
        return {str(c): v.astype(np.float32) for c, v in zip(npz["clip_ids"], npz["embeddings"])}

    teachers: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for slug in slugs:
        cloud_full_p = DATA_DIR / f"cloud_{slug}_embeddings.npz"
        cloud_hook_p = DATA_DIR / f"cloud_{slug}_hook_embeddings.npz"
        if not cloud_full_p.exists() or not cloud_hook_p.exists():
            raise FileNotFoundError(
                f"Cloud embeddings not found for slug `{slug}`.\n"
                f"Expected:\n  {cloud_full_p}\n  {cloud_hook_p}\n"
                f"Run `./lume cloud --model Qwen/Qwen3-Embedding-8B --gpu L40S` first."
            )
        teachers[slug] = (_load_npz(cloud_full_p), _load_npz(cloud_hook_p))

    loc_emb = _load_npz(LOCAL_EMB_CACHE)
    loc_hook = _load_npz(LOCAL_HOOK_CACHE)

    own = [
        r for r in _load_own_mature()
        if str(r["clip_id"]) in loc_emb and str(r["clip_id"]) in loc_hook
        and all(str(r["clip_id"]) in emb and str(r["clip_id"]) in hook for emb, hook in teachers.values())
    ]
    ext_all = _load_external_transcribed()
    val_ch = {r["channel"] for r in _load_jsonl(DATA_DIR / "phase3_val_external_pairs.jsonl")}
    ext_tr_loc = [r for r in ext_all if r["_channel"] not in val_ch and str(r["clip_id"]) in loc_emb]
    ext_10x_loc = _build_ext_pairs(ext_tr_loc, min_ratio=10.0, max_per_ch=25, seed=seed)

    teacher_ext: dict[str, tuple[list[dict[str, Any]], list[tuple[int, int, float]]]] = {}
    for slug, (emb, _) in teachers.items():
        et = [r for r in ext_all if r["_channel"] not in val_ch and str(r["clip_id"]) in emb]
        teacher_ext[slug] = (et, _build_ext_pairs(et, min_ratio=10.0, max_per_ch=25, seed=seed))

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
    oof_teachers = {slug: np.zeros(len(own), dtype=np.float64) for slug in slugs}
    oof_committee = np.zeros(len(own), dtype=np.float64)
    oof_distilled = {a: np.zeros(len(own), dtype=np.float64) for a in alphas}

    for val_idx in folds:
        vset = set(val_idx)
        tr = [own[i] for i in range(len(own)) if i not in vset]
        va = [own[i] for i in val_idx]

        st_l = _fit_tri_branch(tr, ext_tr_loc, loc_emb, loc_hook, ext_10x_loc)
        oof_loc[val_idx] = _predict_tri_branch(st_l, va, loc_emb, loc_hook)

        tr_z_list, va_z_list = [], []
        for slug in slugs:
            emb, hook = teachers[slug]
            et, e10 = teacher_ext[slug]
            st_c = _fit_tri_branch(tr, et, emb, hook, e10)
            va_s = _predict_tri_branch(st_c, va, emb, hook)
            tr_s = _predict_tri_branch(st_c, tr, emb, hook)
            oof_teachers[slug][val_idx] = va_s
            tr_z, mu, sd = _zscore(tr_s)
            va_z, _, _ = _zscore(va_s, mu, sd)
            tr_z_list.append(tr_z)
            va_z_list.append(va_z)

        comm_tr = np.mean(tr_z_list, axis=0)
        oof_committee[val_idx] = np.mean(va_z_list, axis=0)

        fc_loc = _prepare_local_fold_cache(tr, ext_tr_loc, loc_emb, loc_hook)
        for a in alphas:
            st_d = _fit_distilled_local_student(
                tr, ext_tr_loc, loc_emb, loc_hook, comm_tr, ext_10x_loc, alpha=a, fold_cache=fc_loc,
            )
            oof_distilled[a][val_idx] = _predict_tri_branch(st_d, va, loc_emb, loc_hook)

    # Untouched blind temporal hold-out (0 clip overlap, 0 source episode overlap)
    st_lb = _fit_tri_branch(own_train, ext_tr_loc, loc_emb, loc_hook, ext_10x_loc)
    bt_loc = _predict_tri_branch(st_lb, own_test, loc_emb, loc_hook)

    bt_teachers: dict[str, np.ndarray] = {}
    tr_z_b_list, bt_z_b_list = [], []
    for slug in slugs:
        emb, hook = teachers[slug]
        et, e10 = teacher_ext[slug]
        st_cb = _fit_tri_branch(own_train, et, emb, hook, e10)
        tr_s = _predict_tri_branch(st_cb, own_train, emb, hook)
        bt_s = _predict_tri_branch(st_cb, own_test, emb, hook)
        bt_teachers[slug] = bt_s
        tr_z, mu, sd = _zscore(tr_s)
        bt_z, _, _ = _zscore(bt_s, mu, sd)
        tr_z_b_list.append(tr_z)
        bt_z_b_list.append(bt_z)

    comm_tr_b = np.mean(tr_z_b_list, axis=0)
    bt_committee = np.mean(bt_z_b_list, axis=0)

    bt_distilled: dict[float, np.ndarray] = {}
    fc_loc_b = _prepare_local_fold_cache(own_train, ext_tr_loc, loc_emb, loc_hook)
    for a in alphas:
        st_db = _fit_distilled_local_student(
            own_train, ext_tr_loc, loc_emb, loc_hook, comm_tr_b, ext_10x_loc, alpha=a, fold_cache=fc_loc_b,
        )
        bt_distilled[a] = _predict_tri_branch(st_db, own_test, loc_emb, loc_hook)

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

    res_loc = _pack(oof_loc, bt_loc)
    res_teachers = {slug: _pack(oof_teachers[slug], bt_teachers[slug]) for slug in slugs}
    res_comm = _pack(oof_committee, bt_committee)
    res_dist_by_alpha = {str(a): _pack(oof_distilled[a], bt_distilled[a]) for a in alphas}

    # Pick best alpha strictly on CV (overall + >=60s - ECE penalty; never peeking at blind hold-out)
    best_alpha = max(
        alphas,
        key=lambda a: (
            0.5 * res_dist_by_alpha[str(a)]["cv_acc"]
            + 0.5 * res_dist_by_alpha[str(a)]["cv_ge60"]
            - 0.5 * res_dist_by_alpha[str(a)]["ece"]
        ),
    )
    res_dst = res_dist_by_alpha[str(best_alpha)]

    distilled_wins = (
        res_dst["cv_acc"] > res_loc["cv_acc"]
        and res_dst["blind_acc"] >= res_loc["blind_acc"]
        and res_dst["blind_ge60"] >= res_loc["blind_ge60"]
    )
    verdict = "PROMOTE_DISTILLED_LOCAL_STUDENT" if distilled_wins else (
        "CLOUD_TEACHER_STRONGER_TUNE_ALPHA" if res_comm["cv_acc"] > res_loc["cv_acc"] else "KEEP_LOCAL_LUME_FAROL_2_2"
    )
    return {
        "cloud_slugs": slugs,
        "cloud_slug": ",".join(slugs),
        "n_own_matched": len(own),
        "leak_check": leak,
        "best_alpha": best_alpha,
        "local_lume_farol_2_2": res_loc,
        "individual_teachers": res_teachers,
        "cloud_committee_standalone": res_comm,
        "distilled_local_student": res_dst,
        "distilled_by_alpha": res_dist_by_alpha,
        "verdict": verdict,
    }


def evaluate_cloud_slug(slug: str, alpha: float = 0.25, seed: int = 42) -> dict[str, Any]:
    return evaluate_cloud_committee(slugs=[slug], alphas=[alpha], seed=seed)


def main() -> int:
    p = argparse.ArgumentParser(description="Zero-leakage bake-off & multi-teacher distillation for Modal cloud embeddings.")
    p.add_argument("--slug", help="Single teacher slug matching data/cloud_<slug>_embeddings.npz")
    p.add_argument("--slugs", help="Comma-separated teacher slugs for multi-teacher committee distillation")
    p.add_argument("--alpha", type=float, default=0.25, help="Teacher soft-target distillation weight (0..1)")
    p.add_argument("--sweep-alpha", action="store_true", help="Sweep alpha in [0.15, 0.25, 0.40, 0.60] (selected strictly on CV)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    slug_list = [s.strip() for s in (args.slugs or args.slug or "").split(",") if s.strip()]
    if not slug_list:
        p.error("Provide --slug <slug> or --slugs <slug1,slug2>")
    alphas = [0.15, 0.25, 0.40, 0.60] if args.sweep_alpha else [args.alpha]
    out = evaluate_cloud_committee(slugs=slug_list, alphas=alphas, seed=args.seed)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
