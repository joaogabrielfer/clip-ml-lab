#!/usr/bin/env python3
"""Train & export Lume Farol 2.3 Champion (Multi-Teacher Cloud-Distilled Local 4B + Viral Breakout Head).

Architecture (strictly inside-fold SVD/PCA/z-scaling & inside-fold teacher fitting, zero data leakage):
  - Multi-Teacher Cloud Committee (`Qwen/Qwen4-35B-A3B` + `Qwen/Qwen3-Embedding-8B`, frozen Modal embeddings):
    Each teacher probe is fit strictly inside the training fold, z-scored on the training fold, and
    averaged into a calibrated committee probability `p_committee`.
  - Local Student (`Qwen/Qwen3-4B-Instruct-2507`, 100% local ~200ms/clip, $0 cloud runtime cost):
    Same dual-embedding (Full + Opening-5s Hook) tri-branch architecture as Lume Farol 2.2, trained
    with soft-target distillation `y_soft = (1 - alpha) * y_real + alpha * p_committee` (alpha = 0.15).
  - Out-of-Fold Calibrated Viral Breakout Head:
    Fits regularized Platt logistic curves strictly on OOF CV scores to estimate:
      * `p_breakout_3k`: P(views >= 3,000) — channel escape-velocity cliff
      * `p_top10_750`:   P(views >= 750)   — top-decile clip threshold
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from eval_cloud_teacher import (
    _fit_distilled_local_student,
    _prepare_local_fold_cache,
    _zscore,
)
from prism_bench import (
    DATA_DIR,
    MODELS_DIR,
    _build_ext_pairs,
    _load_external_transcribed,
    _load_jsonl,
    _load_own_mature,
    _source_key,
    assert_zero_leakage,
    evaluate_model_scores,
)
from train_lume_farol_2_2 import (
    BLEND_WEIGHTS,
    DEFAULT_BASE_MODEL,
    EMB_CACHE,
    HOOK_EMB_CACHE,
    _fit_tri_branch,
    _predict_tri_branch,
)
from train_ranker_v1 import make_group_kfolds
from train_ranker_v2 import V2_COMMENT_SPARK_11

DEFAULT_TEACHER_SLUGS = ["qwen4-35b-a3b", "qwen3-embedding-8b"]
DEFAULT_ALPHA = 0.15
OUT_ARTIFACT = MODELS_DIR / "lume_farol_2_3.json"


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    npz = np.load(path, allow_pickle=False)
    return {str(c): v.astype(np.float32) for c, v in zip(npz["clip_ids"], npz["embeddings"])}


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true >= 0.5]
    neg = scores[y_true < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return round(wins / float(len(pos) * len(neg)), 4)


def fit_platt_calibrator(scores: np.ndarray, y_bin: np.ndarray, l2_reg: float = 1.5) -> dict[str, Any]:
    """Fits regularized 1D Platt logistic calibration P(y=1|s) = sigmoid(a*s + b) with OOF AUC."""
    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_bin, dtype=np.float64)
    X = np.column_stack([x, np.ones_like(x)])
    w = np.array([0.0, float(np.log(max(y.mean(), 1e-4) / max(1.0 - y.mean(), 1e-4)))], dtype=np.float64)
    reg = np.array([l2_reg, 0.05], dtype=np.float64)
    for _ in range(40):
        z = np.clip(X @ w, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = X.T @ (p - y) + reg * w
        hw = np.maximum(p * (1.0 - p), 1e-6)
        H = (X * hw[:, None]).T @ X + np.diag(reg + 1e-6)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        w -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    # Keep monotonic non-negative slope
    if w[0] < 0.0:
        w[0] = 0.0
    return {
        "slope": round(float(w[0]), 6),
        "intercept": round(float(w[1]), 6),
        "base_rate": round(float(y.mean()), 4),
        "n_positives": int(np.sum(y >= 0.5)),
        "oof_roc_auc": _roc_auc(y, x),
    }


def _committee_teacher_scores(
    tr: list[dict[str, Any]],
    teachers: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
    teacher_ext: dict[str, tuple[list[dict[str, Any]], list[tuple[int, int, float]]]],
) -> np.ndarray:
    z_list = []
    for slug, (emb, hook) in teachers.items():
        et, e10 = teacher_ext[slug]
        st_c = _fit_tri_branch(tr, et, emb, hook, e10)
        tr_s = _predict_tri_branch(st_c, tr, emb, hook)
        tr_z, _, _ = _zscore(tr_s)
        z_list.append(tr_z)
    return np.mean(z_list, axis=0)


def train_and_export(
    teacher_slugs: list[str] | None = None,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 42,
    out_path: Path = OUT_ARTIFACT,
) -> dict[str, Any]:
    slugs = teacher_slugs or list(DEFAULT_TEACHER_SLUGS)
    own_mature = _load_own_mature()
    ext_all = _load_external_transcribed()
    if not EMB_CACHE.exists() or not HOOK_EMB_CACHE.exists():
        raise FileNotFoundError(f"Missing local caches: {EMB_CACHE} or {HOOK_EMB_CACHE}")

    emb_map = _load_npz(EMB_CACHE)
    hook_map = _load_npz(HOOK_EMB_CACHE)

    teachers: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for slug in slugs:
        fp = DATA_DIR / f"cloud_{slug}_embeddings.npz"
        hp = DATA_DIR / f"cloud_{slug}_hook_embeddings.npz"
        if not fp.exists() or not hp.exists():
            raise FileNotFoundError(f"Missing cloud teacher caches for `{slug}`: {fp}, {hp}")
        teachers[slug] = (_load_npz(fp), _load_npz(hp))

    own_emb = [
        r for r in own_mature
        if str(r["clip_id"]) in emb_map and str(r["clip_id"]) in hook_map
        and all(str(r["clip_id"]) in e and str(r["clip_id"]) in h for e, h in teachers.values())
    ]
    val_ch = {r["channel"] for r in _load_jsonl(DATA_DIR / "phase3_val_external_pairs.jsonl")}
    ext_tr = [r for r in ext_all if r["_channel"] not in val_ch and str(r["clip_id"]) in emb_map]
    ext_10x = _build_ext_pairs(ext_tr, min_ratio=10.0, max_per_ch=25, seed=seed)

    teacher_ext: dict[str, tuple[list[dict[str, Any]], list[tuple[int, int, float]]]] = {}
    for slug, (e, _) in teachers.items():
        et = [r for r in ext_all if r["_channel"] not in val_ch and str(r["clip_id"]) in e]
        teacher_ext[slug] = (et, _build_ext_pairs(et, min_ratio=10.0, max_per_ch=25, seed=seed))

    # 1. 5-Fold Source-Grouped OOF CV (teachers + SVD strictly inside each fold)
    folds = make_group_kfolds(own_emb, k=5)
    oof = np.zeros(len(own_emb), dtype=np.float64)
    for val_idx in folds:
        vset = set(val_idx)
        tr = [own_emb[i] for i in range(len(own_emb)) if i not in vset]
        va = [own_emb[i] for i in val_idx]
        comm_tr = _committee_teacher_scores(tr, teachers, teacher_ext)
        fc = _prepare_local_fold_cache(tr, ext_tr, emb_map, hook_map)
        st = _fit_distilled_local_student(tr, ext_tr, emb_map, hook_map, comm_tr, ext_10x, alpha=alpha, fold_cache=fc)
        oof[val_idx] = _predict_tri_branch(st, va, emb_map, hook_map)
    cv_metrics = evaluate_model_scores(own_emb, oof, seed=seed)

    # 2. Untouched Blind Source-Disjoint Temporal Hold-out
    own_s = sorted(own_emb, key=lambda r: str(r.get("published_at") or ""))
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
    comm_tr_b = _committee_teacher_scores(own_train, teachers, teacher_ext)
    fc_b = _prepare_local_fold_cache(own_train, ext_tr, emb_map, hook_map)
    st_b = _fit_distilled_local_student(own_train, ext_tr, emb_map, hook_map, comm_tr_b, ext_10x, alpha=alpha, fold_cache=fc_b)
    blind_metrics = evaluate_model_scores(own_test, _predict_tri_branch(st_b, own_test, emb_map, hook_map), seed=seed)

    # 3. Calibrated Viral Breakout Head (fit strictly on OOF CV scores)
    views = np.array([float((r.get("latest_metrics") or {}).get("views") or 0.0) for r in own_emb], dtype=np.float64)
    breakout_cal = {
        "ge_3k": fit_platt_calibrator(oof, (views >= 3000.0).astype(np.float64)),
        "ge_750": fit_platt_calibrator(oof, (views >= 750.0).astype(np.float64)),
    }

    # 4. Production artifact fit on 100% of mature embedded corpus
    comm_full = _committee_teacher_scores(own_emb, teachers, teacher_ext)
    fc_full = _prepare_local_fold_cache(own_emb, ext_tr, emb_map, hook_map)
    prod = _fit_distilled_local_student(own_emb, ext_tr, emb_map, hook_map, comm_full, ext_10x, alpha=alpha, fold_cache=fc_full)
    fe_p, fe_q, fe_c = prod["fe_p"], prod["fe_q"], prod["fe_c"]

    oof_sorted = sorted(float(x) for x in oof)
    artifact = {
        "model_version": "lume-farol-2.3",
        "display_name": "Lume Farol 2.3",
        "architecture": "tri_branch_dual_emb_multi_teacher_distilled_student_plus_breakout_head",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_embedding_model": DEFAULT_BASE_MODEL,
        "distillation": {
            "teacher_slugs": slugs,
            "alpha": alpha,
            "method": "in_fold_zscore_committee_soft_pairwise_kl",
        },
        "n_own_mature": len(own_emb),
        "n_ext_transfer_clips": len(ext_tr),
        "n_ext_10x_pairs": len(ext_10x),
        "blend_weights": BLEND_WEIGHTS,
        "probe_norm": {"mean": round(prod["p_norm"][0], 6), "std": round(prod["p_norm"][1], 6)},
        "pure_pca16_norm": {"mean": round(prod["q_norm"][0], 6), "std": round(prod["q_norm"][1], 6)},
        "bateia_norm": {"mean": round(prod["c_norm"][0], 6), "std": round(prod["c_norm"][1], 6)},
        # Branch 1: Full PCA-16 + Sty-11 + Hook Tension + Hook PCA-6 (distilled)
        "stylometry_features": list(V2_COMMENT_SPARK_11),
        "pca_k": 16,
        "feat_medians": [round(float(x), 6) for x in fe_p.medians],
        "emb_mean": [round(float(x), 6) for x in fe_p.emb_mean],
        "pca_components": [[round(float(v), 6) for v in row] for row in fe_p.pca_comp],
        "feat_means": [round(float(x), 6) for x in fe_p.means],
        "feat_stds": [round(float(x), 6) for x in fe_p.stds],
        "hook_branch": {
            "tension_mean": round(prod["t_mu"], 6),
            "tension_std": round(prod["t_sd"], 6),
            "hook_pca_k": 6,
            "hook_emb_mean": [round(float(x), 6) for x in prod["h_mu"]],
            "hook_pca_components": [[round(float(v), 6) for v in row] for row in prod["h_comp"]],
            "hook_pca_means": [round(float(x), 6) for x in prod["hp_mu"]],
            "hook_pca_stds": [round(float(x), 6) for x in prod["hp_sd"]],
        },
        "weights": [round(float(x), 6) for x in prod["w_p"]],
        # Branch 2: Pure Semantic Own-Channel PCA-16 (distilled)
        "pure_pca16_branch": {
            "emb_mean": [round(float(x), 6) for x in fe_q.emb_mean],
            "pca_components": [[round(float(v), 6) for v in row] for row in fe_q.pca_comp],
            "means": [round(float(x), 6) for x in fe_q.means],
            "stds": [round(float(x), 6) for x in fe_q.stds],
            "weights": [round(float(x), 6) for x in prod["w_q"]],
        },
        # Branch 3: Core-8 Bateia
        "bateia_branch": {
            "feature_names": list(fe_c.feature_names),
            "medians": [round(float(x), 6) for x in fe_c.medians],
            "means": [round(float(x), 6) for x in fe_c.means],
            "stds": [round(float(x), 6) for x in fe_c.stds],
            "weights": [round(float(x), 6) for x in prod["w_c"]],
        },
        "calibration": {
            "oof_sorted_scores": [round(x, 6) for x in oof_sorted],
            "tier_a_min_raw": round(float(np.quantile(oof, 0.70)), 6),
            "tier_b_min_raw": round(float(np.quantile(oof, 0.40)), 6),
        },
        "breakout_calibration": breakout_cal,
        "eval_summary": {
            "leak_check": leak,
            "cv_5fold": {
                "pairwise_acc": cv_metrics["overall"]["pairwise_acc"],
                "ci95": cv_metrics["overall"]["ci95"],
                "ge_60s_acc": cv_metrics["ge_60s"]["pairwise_acc"],
                "evqa_composite": cv_metrics["evqa_all"]["evqa_composite"],
                "spearman_comments": cv_metrics["spearman_comments"],
                "ece": cv_metrics["overall"]["ece"],
                "brier": cv_metrics["overall"]["brier"],
                "tier_ab_vs_c_view_lift": cv_metrics["tier_ab_vs_c_view_lift"],
            },
            "blind_temporal": {
                "n_pairs": blind_metrics["overall"]["n_pairs"],
                "pairwise_acc": blind_metrics["overall"]["pairwise_acc"],
                "ge_60s_acc": blind_metrics["ge_60s"]["pairwise_acc"],
            },
            "breakout_head_oof": breakout_cal,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return artifact


def main() -> int:
    p = argparse.ArgumentParser(description="Train & export Lume Farol 2.3 Champion artifact.")
    p.add_argument("--slugs", default=",".join(DEFAULT_TEACHER_SLUGS), help="Comma-separated cloud teacher slugs")
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=OUT_ARTIFACT)
    args = p.parse_args()
    slugs = [s.strip() for s in args.slugs.split(",") if s.strip()]
    art = train_and_export(teacher_slugs=slugs, alpha=args.alpha, seed=args.seed, out_path=args.out)
    print(json.dumps({"artifact": str(args.out), "model_version": art["model_version"], "eval_summary": art["eval_summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
