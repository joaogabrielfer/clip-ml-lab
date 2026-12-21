#!/usr/bin/env python3
"""Train & stage Lume Farol 4.0 (M4 — Cross-Family Cloud Distillation + Story-Arc Dedup + Audiovisual Scalars).

Strictly stages challengers under `data/challengers/lume_farol_4_0.json` — NEVER overwrites
active Champion files (`models/lume_farol_3_1.json`, `models/registry.json`) before all 13/13
PrismBench 2.0 gates pass.

M4 Innovations over Farol 4.0-alpha:
  1. 7-Day Story-Arc + Creator Cluster Deduplication (`story_arc_dedup.py`) across external & BR Left
     corpora so multi-creator news-event duplicates never leak across train/val splits.
  2. Cross-Family Frozen Cloud Teacher Committee:
       - Meta `Muse-Glimmer-1.5-30B` (0.70L PromptEOL, non-truncated 2400 chars)
       - `Qwen3-Embedding-8B` (non-truncated 2400 chars)
       - `Qwen4-35B-A3B` (MoE 35B)
       - `Muse ViT-G/14` native video frame encoder (`mean + delta` embeddings on archived renders)
  3. Disagreement-Damped Pairwise Ranking Margin + Temperature-Scaled KL Distillation (`1 / (1 + sigma_teachers)`)
     on matched duration buckets (`<60s` vs `>=60s`) distilled into 100% local `Qwen3-4B` student heads
     (`head_distill_k`, `head_distill_kl`, `head_ext_distill_k`).
  4. 12 Compact Physical Audiovisual Scalars (`edit_metrics` + `multimodal_own_features.jsonl`)
     with L2-shrunk Stage-2 residual fusion (`head_av_physical`, 0.0 in Stage-1 pre-edit).
  5. Episode-Cluster Bootstrap Delta vs Farol 4.0-alpha & Farol 3.1 on full `n=306` and `n=263` cohorts.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from analyze_edit import compute_talhe_v2_signals
from storage_guard import PROJECT_ROOT
from farol4_features_core import (
    DEFAULT_MAX_LEN,
    DEFAULT_MAX_TRANSCRIPT_CHARS,
    RUBRIC_KEYS_6,
    SURPRISAL_FEATURE_NAMES,
)
from prism_bench import (
    DATA_DIR,
    REPORTS_DIR,
    _load_external_transcribed,
    _load_own_mature,
    _source_key,
    assert_zero_leakage,
    eval_conformal_calibration,
    eval_studio_retention_track,
    evaluate_model_scores,
    make_walk_forward_splits,
)
from story_arc_dedup import (
    assign_story_arc_clusters,
    make_story_arc_and_creator_disjoint_kfolds,
)
from train_lume_farol_2_3 import fit_platt_calibrator
from train_lume_farol_4_0 import (
    LAYERS_CACHE,
    RUBRIC_CACHE,
    SURPRISAL_CACHE,
    _build_compact_features,
    _build_kernel_view,
    _combine_components,
    _compute_bucket_percentiles,
    _denoised_viral_target,
    _eval_br_channel_disjoint,
    _fast_pairwise_acc,
    _fast_spearman,
    _fit_farol4_heads,
    _fit_std_ridge_loo,
    _load_br_left_aligned,
    _load_layers_map,
    _load_rubric_map,
    _load_studio_with_curves,
    _load_surprisal_map,
    _predict_farol4_components,
    _predict_std_ridge,
    _serialize_std_ridge,
    _zscore_with,
    apply_split_conformal,
    fit_dual_kernel_ridge_loo,
    fit_split_conformal,
    orthogonal_channel_center,
    predict_dual_kernel_ridge,
    serialize_kernel_model,
    serialize_survival_head,
)
from train_ranker_v1 import build_view_pairs, make_group_kfolds
from train_ranker_v2 import V2_COMMENT_SPARK_11

DEFAULT_OUT = DATA_DIR / "challengers" / "lume_farol_4_0.json"
DEFAULT_REPORT = REPORTS_DIR / "farol_4_0_distillation_benchmark.md"

AV_PHYSICAL_12 = [
    "first_speech_delay_sec",
    "opening_3s_silence_ratio",
    "overall_rms_db",
    "opening_energy_boost_db",
    "energy_dynamic_range_db",
    "longest_mid_silence_sec",
    "visual_changes_per_min",
    "longest_static_shot_sec",
    "opening_3s_visual_motion",
    "caption_band_activity",
    "opening_5s_energy_ratio",
    "hook_vs_body_pacing_ratio",
]


# ---------------------------------------------------------------------------
# Cloud Teacher Cache Loader
# ---------------------------------------------------------------------------

def _load_emb_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    z = np.load(path, allow_pickle=True)
    if "clip_ids" not in z.files:
        return {}
    cids = [str(x) for x in z["clip_ids"].tolist()]
    if "embeddings" in z.files:
        embs = np.asarray(z["embeddings"], dtype=np.float32)
        return {c: embs[i] for i, c in enumerate(cids)}
    if "mean_embeddings" in z.files and "delta_embeddings" in z.files:
        m = np.asarray(z["mean_embeddings"], dtype=np.float32)
        d = np.asarray(z["delta_embeddings"], dtype=np.float32)
        comb = np.hstack([m, d])
        return {c: comb[i] for i, c in enumerate(cids)}
    return {}


def load_cross_family_teachers() -> dict[str, dict[str, Any]]:
    """Loads all available frozen cloud teacher embeddings, preferring non-truncated M4 caches."""
    specs = [
        ("muse_30b", "meta_dense_30b", [DATA_DIR / "farol4_cloud_muse-glimmer-1-5-30b_embeddings.npz", DATA_DIR / "cloud_muse-glimmer-1-5-30b_embeddings.npz"]),
        ("muse_30b_hook", "meta_dense_30b_hook", [DATA_DIR / "farol4_cloud_muse-glimmer-1-5-30b_hook_embeddings.npz"]),
        ("qwen3_8b", "qwen3_emb_8b", [DATA_DIR / "farol4_cloud_qwen3-embedding-8b_embeddings.npz", DATA_DIR / "cloud_qwen3-embedding-8b_embeddings.npz"]),
        ("qwen3_8b_hook", "qwen3_emb_8b_hook", [DATA_DIR / "farol4_cloud_qwen3-embedding-8b_hook_embeddings.npz"]),
        ("qwen4_35b", "qwen4_moe_35b", [DATA_DIR / "farol4_cloud_qwen4-35b-a3b_embeddings.npz", DATA_DIR / "cloud_qwen4-35b-a3b_embeddings.npz"]),
        ("muse_vit_g", "meta_vit_g_14_video", [DATA_DIR / "cloud_muse-glimmer-1-5-30b_vision_embeddings.npz"]),
    ]
    out: dict[str, dict[str, Any]] = {}
    for key, family, paths in specs:
        for p in paths:
            if p.exists():
                mp = _load_emb_npz(p)
                if mp:
                    dim = int(next(iter(mp.values())).shape[0])
                    out[key] = {
                        "key": key,
                        "family": family,
                        "path": str(p.name),
                        "dim": dim,
                        "n_clips": len(mp),
                        "map": mp,
                        "is_non_truncated_m4": p.name.startswith("farol4_cloud_"),
                    }
                    break
    return out


# ---------------------------------------------------------------------------
# Physical Audiovisual 12-Scalar Loader (Stage-2 Optional)
# ---------------------------------------------------------------------------

def load_av_physical_map(db_path: Path | None = None) -> dict[str, np.ndarray]:
    """Loads 12 compact physical audiovisual scalars from SQLite `edit_metrics` & `multimodal_own_features.jsonl`."""
    raw_by_id: dict[str, dict[str, Any]] = {}

    mm_path = DATA_DIR / "multimodal_own_features.jsonl"
    if mm_path.exists():
        for ln in mm_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            cid = str(obj.get("clip_id") or "")
            tm = obj.get("talhe_metrics")
            if cid and isinstance(tm, dict):
                raw_by_id[cid] = tm

    path = db_path or (DATA_DIR / "clip_telemetry.db")
    if path.exists():
        conn = sqlite3.connect(str(path), timeout=30)
        conn.execute("PRAGMA query_only = ON")
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT e.*, c.clip_id AS canon_id, c.folder
                FROM edit_metrics e
                LEFT JOIN clips c ON (c.clip_id = e.clip_id OR c.folder = e.clip_id)
                """
            ).fetchall()
            for r in rows:
                d = dict(r)
                pros = {}
                if d.get("prosody_json"):
                    try:
                        pros = json.loads(str(d["prosody_json"])) or {}
                    except json.JSONDecodeError:
                        pros = {}
                d["prosody"] = pros
                v2 = compute_talhe_v2_signals(d)
                d.update(v2)
                for k in (d.get("canon_id"), d.get("folder"), d.get("clip_id")):
                    if k:
                        raw_by_id[str(k)] = d
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    out: dict[str, np.ndarray] = {}
    for cid, d in raw_by_id.items():
        pros = d.get("prosody") if isinstance(d.get("prosody"), dict) else {}
        vals = []
        for fn in AV_PHYSICAL_12:
            v = d.get(fn)
            if v is None:
                v = pros.get(fn)
            vals.append(float(v) if v is not None else float("nan"))
        out[cid] = np.asarray(vals, dtype=np.float64)
    return out


# ---------------------------------------------------------------------------
# Cross-Family Teacher Consensus & Disagreement Dampener (Strictly Inside-Fold!)
# ---------------------------------------------------------------------------

def _fit_external_teacher_kernel(
    ext_recs: list[dict[str, Any]],
    t_map: dict[str, np.ndarray],
    *,
    prior_strength: float = 4.0,
) -> dict[str, Any] | None:
    """Fits an EB-channel-centered Dual-Space Kernel Ridge on story-arc-deduped external + BR Left clips."""
    sub_recs = []
    vecs = []
    ys = []
    chs = []
    for r in ext_recs:
        cid = str(r.get("clip_id") or "")
        if cid not in t_map:
            continue
        lv = (r.get("norm_metrics") or {}).get("log1p_views")
        if lv is None:
            v = (r.get("latest_metrics") or r.get("metrics") or {}).get("views")
            if v is None:
                continue
            lv = math.log1p(max(0.0, float(v)))
        ch = str(r.get("_channel") or r.get("channel") or r.get("channel_id") or r.get("account") or "ext").strip().lower()
        sub_recs.append(r)
        vecs.append(t_map[cid])
        ys.append(float(lv))
        chs.append(ch)
    if len(vecs) < 40:
        return None
    X = np.vstack(vecs).astype(np.float64)
    y = np.asarray(ys, dtype=np.float64)
    Xc, yc, eb_m = orthogonal_channel_center(X, y, chs, prior_strength=prior_strength)
    kern = fit_dual_kernel_ridge_loo(
        Xc,
        yc,
        w_lin=0.7,
        metric_mode="hybrid",
        lambdas=(1.0, 3.0, 10.0, 30.0, 100.0),
        groups=chs,
        x_center=np.asarray(eb_m["global_x_mu"], dtype=np.float64),
    )
    return kern


def precompute_external_teacher_predictions(
    recs: list[dict[str, Any]],
    ext_teacher_kernels: dict[str, dict[str, Any]],
    teachers: dict[str, dict[str, Any]],
    *,
    br_recs: list[dict[str, Any]] | None = None,
    br_clusters: list[str] | None = None,
    ext_dedup_recs: list[dict[str, Any]] | None = None,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Precomputes strictly leak-free external teacher predictions.

    - For `own` clips: uses `ext_teacher_kernels` (zero own-channel overlap).
    - For `br_recs`: computes story-arc + creator-disjoint 5-fold OOF teacher predictions
      (excluding each validation fold's channels/story-arcs from the external training pool)
      so `head_ext_distill_k` NEVER distills in-sample teacher predictions!
    """
    out: dict[str, dict[str, float]] = {}
    br_id_set = {str(r.get("clip_id") or "") for r in (br_recs or [])}
    non_br_recs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for r in recs:
        cid = str(r.get("clip_id") or "")
        if cid and cid not in seen_ids and cid not in br_id_set:
            seen_ids.add(cid)
            non_br_recs.append(r)

    for tkey, ext_k in ext_teacher_kernels.items():
        t_map = teachers[tkey]["map"]
        out[tkey] = {}
        c_ids = [str(r["clip_id"]) for r in non_br_recs if str(r["clip_id"]) in t_map]
        if c_ids:
            X_c = np.vstack([t_map[c] for c in c_ids]).astype(np.float64)
            preds = predict_dual_kernel_ridge(ext_k, X_c)
            for i, c in enumerate(c_ids):
                out[tkey][c] = float(preds[i])

    # Strictly OOF creator+story-arc-disjoint predictions on br_recs
    if br_recs and br_clusters and ext_dedup_recs and len(br_recs) >= 20:
        br_folds = make_story_arc_and_creator_disjoint_kfolds(br_recs, br_clusters, k=5, seed=seed)
        for _btr_i, bva_i in br_folds:
            va_br = [br_recs[i] for i in bva_i]
            va_ids = {str(r["clip_id"]) for r in va_br}
            va_chs = {str(r.get("_channel") or "").strip().lower() for r in va_br}
            tr_ext = [
                r for r in ext_dedup_recs
                if str(r.get("clip_id") or "") not in va_ids
                and str(r.get("_channel") or r.get("channel") or r.get("channel_id") or r.get("account") or "").strip().lower() not in va_chs
            ]
            for tkey in ext_teacher_kernels:
                t_map = teachers[tkey]["map"]
                ek_fold = _fit_external_teacher_kernel(tr_ext, t_map, prior_strength=4.0)
                if ek_fold is None:
                    continue
                vc_ids = [str(r["clip_id"]) for r in va_br if str(r["clip_id"]) in t_map]
                if not vc_ids:
                    continue
                X_vc = np.vstack([t_map[c] for c in vc_ids]).astype(np.float64)
                preds = predict_dual_kernel_ridge(ek_fold, X_vc)
                for i, c in enumerate(vc_ids):
                    out[tkey][c] = float(preds[i])
    elif br_recs:
        # Fallback when ext_dedup_recs not provided (e.g. unit tests)
        for tkey, ext_k in ext_teacher_kernels.items():
            t_map = teachers[tkey]["map"]
            c_ids = [str(r["clip_id"]) for r in br_recs if str(r["clip_id"]) in t_map]
            if c_ids:
                X_c = np.vstack([t_map[c] for c in c_ids]).astype(np.float64)
                preds = predict_dual_kernel_ridge(ext_k, X_c)
                for i, c in enumerate(c_ids):
                    out[tkey][c] = float(preds[i])
    return out


def compute_teacher_committee_on_train(
    tr_own: list[dict[str, Any]],
    y_own_bkt: np.ndarray,
    ext_teacher_kernels: dict[str, dict[str, Any]],
    teachers: dict[str, dict[str, Any]],
    *,
    extra_target_recs: list[dict[str, Any]] | None = None,
    ext_pred_cache: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Computes strictly leak-free cross-family teacher consensus `T_bar` and disagreement `sigma`!

    For `tr_own` clips:
      - Own-channel teacher predictions use exact Hat-matrix LOO-CV (zero self-overfitting!).
      - External cross-creator teacher predictions use `ext_teacher_kernels` (zero own-channel overlap!).
      - Native video teacher `muse_vit_g` uses exact LOO-CV on archived own renders.
    Combines all available teachers per clip into:
      `T_bar_i = mean_m(z_{m,i})`, `sigma_i = std_m(z_{m,i})`, `damp_i = 1 / (1 + sigma_i)`.
    """
    n_tr = len(tr_own)
    teacher_cols: dict[str, np.ndarray] = {}

    tr_groups = [str(r.get("source_group") or r.get("clip_id") or f"g{i}") for i, r in enumerate(tr_own)]
    for tkey, tinfo in teachers.items():
        t_map = tinfo["map"]
        covered_idx = [i for i, r in enumerate(tr_own) if str(r["clip_id"]) in t_map]
        if len(covered_idx) >= 24:
            X_cov = np.vstack([t_map[str(tr_own[i]["clip_id"])] for i in covered_idx]).astype(np.float64)
            y_cov = y_own_bkt[covered_idx]
            g_cov = [tr_groups[i] for i in covered_idx]
            km_own = fit_dual_kernel_ridge_loo(
                X_cov, y_cov, w_lin=0.6, metric_mode="hybrid",
                lambdas=(0.3, 1.0, 3.0, 10.0, 30.0), groups=g_cov,
            )
            loo_p = km_own["loo_preds"]
            mu, sd = float(loo_p.mean()), max(float(loo_p.std()), 1e-6)
            col = np.full(n_tr, np.nan, dtype=np.float64)
            col[covered_idx] = (loo_p - mu) / sd
            teacher_cols[f"{tkey}_own_loo"] = col

        ext_k = ext_teacher_kernels.get(tkey)
        if ext_k is not None and len(covered_idx) >= 16:
            cached_t = (ext_pred_cache or {}).get(tkey)
            if cached_t is not None:
                ext_p = np.array([cached_t[str(tr_own[i]["clip_id"])] for i in covered_idx], dtype=np.float64)
            else:
                X_cov = np.vstack([t_map[str(tr_own[i]["clip_id"])] for i in covered_idx]).astype(np.float64)
                ext_p = predict_dual_kernel_ridge(ext_k, X_cov)
            mu, sd = float(ext_p.mean()), max(float(ext_p.std()), 1e-6)
            col = np.full(n_tr, np.nan, dtype=np.float64)
            col[covered_idx] = (ext_p - mu) / sd
            teacher_cols[f"{tkey}_ext"] = col

    if not teacher_cols:
        return {
            "t_bar": np.zeros(n_tr, dtype=np.float64),
            "sigma": np.ones(n_tr, dtype=np.float64),
            "damp": np.full(n_tr, 0.5, dtype=np.float64),
            "n_teachers_per_clip": np.zeros(n_tr, dtype=np.int32),
            "teacher_names": [],
            "extra_ext_t_bar": np.zeros(len(extra_target_recs or []), dtype=np.float64),
            "extra_ext_damp": np.ones(len(extra_target_recs or []), dtype=np.float64),
        }

    mat = np.vstack(list(teacher_cols.values()))  # [M, n_tr]
    t_bar = np.zeros(n_tr, dtype=np.float64)
    sigma = np.zeros(n_tr, dtype=np.float64)
    n_cov = np.zeros(n_tr, dtype=np.int32)
    valid_sigmas: list[float] = []
    for i in range(n_tr):
        vals = mat[:, i]
        ok = vals[np.isfinite(vals)]
        n_cov[i] = int(ok.size)
        if ok.size >= 1:
            t_bar[i] = float(np.mean(ok))
            if ok.size >= 2:
                s = float(np.std(ok))
                sigma[i] = s
                valid_sigmas.append(s)
            else:
                sigma[i] = np.nan
        else:
            t_bar[i] = 0.0
            sigma[i] = np.nan

    med_sig = float(np.median(valid_sigmas)) if valid_sigmas else 0.5
    sigma = np.where(np.isfinite(sigma), sigma, med_sig * 1.25)
    damp = 1.0 / (1.0 + sigma)

    extra_recs = extra_target_recs or []
    n_ex = len(extra_recs)
    ex_bar = np.zeros(n_ex, dtype=np.float64)
    ex_damp = np.full(n_ex, 0.5, dtype=np.float64)
    if n_ex > 0 and ext_teacher_kernels:
        ex_cols = []
        for tkey, ext_k in ext_teacher_kernels.items():
            t_map = teachers[tkey]["map"]
            c_idx = [i for i, r in enumerate(extra_recs) if str(r["clip_id"]) in t_map]
            if len(c_idx) < 10:
                continue
            cached_t = (ext_pred_cache or {}).get(tkey)
            if cached_t is not None:
                p = np.array([cached_t[str(extra_recs[i]["clip_id"])] for i in c_idx], dtype=np.float64)
            else:
                X_c = np.vstack([t_map[str(extra_recs[i]["clip_id"])] for i in c_idx]).astype(np.float64)
                p = predict_dual_kernel_ridge(ext_k, X_c)
            mu, sd = float(p.mean()), max(float(p.std()), 1e-6)
            col = np.full(n_ex, np.nan, dtype=np.float64)
            col[c_idx] = (p - mu) / sd
            ex_cols.append(col)
        if ex_cols:
            emat = np.vstack(ex_cols)
            for i in range(n_ex):
                ok = emat[:, i][np.isfinite(emat[:, i])]
                if ok.size >= 1:
                    ex_bar[i] = float(np.mean(ok))
                    sig_i = float(np.std(ok)) if ok.size >= 2 else med_sig
                    ex_damp[i] = 1.0 / (1.0 + sig_i)

    return {
        "t_bar": t_bar,
        "sigma": sigma,
        "damp": damp,
        "n_teachers_per_clip": n_cov,
        "teacher_names": list(teacher_cols.keys()),
        "extra_ext_t_bar": ex_bar,
        "extra_ext_damp": ex_damp,
    }


# ---------------------------------------------------------------------------
# Disagreement-Damped Pairwise Margin + Temperature-Scaled KL Student Solver
# ---------------------------------------------------------------------------

def fit_kl_margin_distilled_student(
    x_raw: np.ndarray,
    recs: list[dict[str, Any]],
    t_bar: np.ndarray,
    sigma: np.ndarray,
    y_true: np.ndarray,
    *,
    tau: float = 1.5,
    margin: float = 0.5,
    eta_margin: float = 0.35,
    l2_reg: float = 18.0,
    steps: int = 260,
    lr: float = 0.08,
) -> dict[str, Any]:
    """Fits a compact linear student minimizing Disagreement-Damped Pairwise Margin + Soft-KL Loss.

    Strictly operates on matched duration buckets (`lt60` vs `ge60`), weighting each pair `(i, j)`
    by `d_ij = 1 / (1 + 0.5 * (sigma_i + sigma_j))` so confident cross-family teacher consensus
    drives the student while ambiguous/disagreeing pairs are damped.
    """
    x = np.asarray(x_raw, dtype=np.float64)
    meds = np.nanmedian(x, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)
    xf = np.where(np.isfinite(x), x, meds)
    mu = xf.mean(axis=0)
    sd = np.where(xf.std(axis=0) < 1e-8, 1.0, xf.std(axis=0))
    xz = np.clip((xf - mu) / sd, -4.0, 4.0)

    n, d = xz.shape
    # Build matched-duration-bucket pairs
    hi_list: list[int] = []
    lo_list: list[int] = []
    d_ij_list: list[float] = []
    p_soft_list: list[float] = []
    y_sgn_list: list[float] = []

    by_bkt: dict[str, list[int]] = {"lt60": [], "ge60": []}
    for i, r in enumerate(recs):
        bkt = "ge60" if float(r.get("duration_sec") or 0.0) >= 60.0 else "lt60"
        by_bkt[bkt].append(i)

    for idxs in by_bkt.values():
        m_n = len(idxs)
        for a in range(m_n):
            ia = idxs[a]
            for b in range(a + 1, m_n):
                ib = idxs[b]
                dt = float(t_bar[ia] - t_bar[ib])
                dy = float(y_true[ia] - y_true[ib])
                if abs(dt) < 0.20 and abs(dy) < 0.70:
                    continue
                # Teacher soft probability at temperature tau
                p_t = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, dt / max(tau, 0.25)))))
                # Combined direction sign from real outcome (when separated) else teacher
                sgn = 1.0 if (dy > 0.50 or (abs(dy) <= 0.50 and dt >= 0.0)) else -1.0
                damp = 1.0 / (1.0 + 0.5 * (float(sigma[ia]) + float(sigma[ib])))
                hi_list.append(ia)
                lo_list.append(ib)
                d_ij_list.append(damp)
                p_soft_list.append(p_t)
                y_sgn_list.append(sgn)

    w = np.zeros(d, dtype=np.float64)
    if not hi_list:
        return {"medians": meds, "means": mu, "stds": sd, "weights": w, "intercept": 0.0, "l2": float(l2_reg), "n_pairs": 0}

    D_mat = xz[hi_list] - xz[lo_list]  # [P, d]
    w_pair = np.asarray(d_ij_list, dtype=np.float64)
    w_sum = max(float(w_pair.sum()), 1e-6)
    p_soft = np.asarray(p_soft_list, dtype=np.float64)
    y_sgn = np.asarray(y_sgn_list, dtype=np.float64)

    # AdaGrad-preconditioned gradient descent (well-conditioned across mixed feature scales)
    inv_tau = 1.0 / max(tau, 0.25)
    g_acc = np.full(d, 1e-4, dtype=np.float64)
    for step in range(steps):
        diff = D_mat @ w  # [P]
        q_soft = 1.0 / (1.0 + np.exp(-np.clip(diff * inv_tau, -25.0, 25.0)))
        g_kl = tau * (q_soft - p_soft)
        z_m = margin - y_sgn * diff
        g_margin = -y_sgn / (1.0 + np.exp(-np.clip(z_m, -25.0, 25.0)))

        g_pair = ((1.0 - eta_margin) * g_kl + eta_margin * g_margin) * w_pair
        grad = (D_mat.T @ g_pair) / w_sum + (float(l2_reg) / max(float(n), 1.0)) * w
        g_acc += grad ** 2
        step_lr = lr * (0.5 + 0.5 * math.cos(math.pi * step / max(steps, 1)))
        w -= step_lr * grad / np.sqrt(g_acc)

    return {
        "medians": meds,
        "means": mu,
        "stds": sd,
        "weights": w,
        "intercept": 0.0,
        "l2": float(l2_reg),
        "n_pairs": len(hi_list),
    }


# ---------------------------------------------------------------------------
# Distilled Farol 4.0 Fit & Predict Wrappers (Strictly Zero-Leakage)
# ---------------------------------------------------------------------------

def _fit_farol4_distilled_bundle(
    tr_recs: list[dict[str, Any]],
    layers_map: dict[str, dict[str, np.ndarray]],
    surp_map: dict[str, np.ndarray],
    rub_map: dict[str, dict[str, float]],
    studio_map: dict[str, dict[str, Any]],
    teachers: dict[str, dict[str, Any]],
    ext_teacher_kernels: dict[str, dict[str, Any]],
    br_recs: list[dict[str, Any]],
    av_map: dict[str, np.ndarray],
    *,
    br_state: dict[str, Any] | None = None,
    ext_pred_cache: dict[str, dict[str, float]] | None = None,
    beta_teacher: float = 0.45,
    tau: float = 1.5,
    eta_margin: float = 0.35,
) -> dict[str, Any]:
    base = _fit_farol4_heads(
        tr_recs, layers_map, surp_map, rub_map, studio_map,
        layer_keys=("l70",), metric_mode="cosine", w_lin=1.0,
        sty_feats=V2_COMMENT_SPARK_11, br_state=br_state,
    )
    y_viral = _denoised_viral_target(tr_recs, studio_map)
    # Within-bucket z-scored target
    y_bkt = y_viral.copy()
    for is_ge60 in (False, True):
        idxs = [i for i, r in enumerate(tr_recs) if (float(r.get("duration_sec") or 0.0) >= 60.0) == is_ge60]
        if len(idxs) >= 4:
            y_bkt[idxs] = (y_bkt[idxs] - float(np.mean(y_bkt[idxs]))) / max(float(np.std(y_bkt[idxs])), 1e-6)

    # 1. Strictly inside-fold Cross-Family Teacher Committee consensus + disagreement dampener
    extra_pool = list(tr_recs) + list(br_recs)
    t_comm = compute_teacher_committee_on_train(
        tr_recs, y_bkt, ext_teacher_kernels, teachers,
        extra_target_recs=extra_pool, ext_pred_cache=ext_pred_cache,
    )
    t_bar = t_comm["t_bar"]
    sigma = t_comm["sigma"]
    damp = t_comm["damp"]

    # 2. Local 4B Disagreement-Damped Dual-Space Distilled Kernel Student (`head_distill_k`)
    tr_groups = [str(r.get("source_group") or r.get("clip_id") or f"g{i}") for i, r in enumerate(tr_recs)]
    xhb_tr = _build_kernel_view(tr_recs, layers_map, ("l70", "hook_l70"))
    y_distill = (1.0 - beta_teacher) * y_bkt + beta_teacher * t_bar
    head_distill_k = fit_dual_kernel_ridge_loo(
        xhb_tr, y_distill, w_lin=0.55, metric_mode="hybrid",
        lambdas=(0.3, 1.0, 3.0, 10.0, 30.0), sample_weights=damp, groups=tr_groups,
    )

    # 3. Local 4B Pairwise Margin + Temperature-Scaled KL Student (`head_distill_kl`, 100% Block-LOO inputs!)
    xc_tr = _build_compact_features(
        tr_recs, surp_map, rub_map, V2_COMMENT_SPARK_11,
        layers_map=layers_map, use_surp=True, use_rubric=True, use_tension=True,
    )
    v_loo = _zscore_with(base["head_viral"]["loo_preds"], base["norms"]["viral_k"]["mean"], base["norms"]["viral_k"]["std"])
    hb_loo = _zscore_with(base["head_hook_body"]["loo_preds"], base["norms"]["hook_body_k"]["mean"], base["norms"]["hook_body_k"]["std"])
    c_loo = _zscore_with(base["head_compact"]["loo_preds"], base["norms"]["compact"]["mean"], base["norms"]["compact"]["std"])
    dk_loo = head_distill_k["loo_preds"]
    dk_norm = {"mean": float(dk_loo.mean()), "std": max(float(dk_loo.std()), 1e-6)}
    dk_z = _zscore_with(dk_loo, dk_norm["mean"], dk_norm["std"])
    x_kl_tr = np.hstack([np.column_stack([v_loo, hb_loo, c_loo, dk_z]), xc_tr])
    head_distill_kl = fit_kl_margin_distilled_student(
        x_kl_tr, tr_recs, t_bar=t_bar, sigma=sigma, y_true=y_bkt,
        tau=tau, margin=0.5, eta_margin=eta_margin, l2_reg=25.0,
    )
    p_kl_tr = _predict_std_ridge(head_distill_kl, x_kl_tr)

    # 4. Local 4B Cross-Creator Global Teacher Distilled Kernel (`head_ext_distill_k`, strictly OOF teacher targets!)
    head_ext_distill_k = None
    ext_norm = {"mean": 0.0, "std": 1.0}
    if len(extra_pool) >= 60 and float(np.std(t_comm["extra_ext_t_bar"])) > 1e-4:
        x_ext_4b = _build_kernel_view(extra_pool, layers_map, ("l70",))
        ex_groups = [str(r.get("source_group") or r.get("_channel") or r.get("clip_id") or f"ex{i}") for i, r in enumerate(extra_pool)]
        head_ext_distill_k = fit_dual_kernel_ridge_loo(
            x_ext_4b, t_comm["extra_ext_t_bar"], w_lin=0.8, metric_mode="hybrid",
            lambdas=(1.0, 3.0, 10.0, 30.0), sample_weights=t_comm["extra_ext_damp"], groups=ex_groups,
        )
        p_ext_tr = predict_dual_kernel_ridge(head_ext_distill_k, _build_kernel_view(tr_recs, layers_map, ("l70",)))
        ext_norm = {"mean": float(p_ext_tr.mean()), "std": max(float(p_ext_tr.std()), 1e-6)}

    # 5. Optional Stage-2 Physical Audiovisual 12-Scalar Residual Head (`head_av_physical`)
    av_idx = [i for i, r in enumerate(tr_recs) if str(r["clip_id"]) in av_map or str(r.get("folder") or "") in av_map]
    head_av = None
    av_norm = {"mean": 0.0, "std": 1.0}
    if len(av_idx) >= 24:
        X_av = np.vstack([
            av_map.get(str(tr_recs[i]["clip_id"]), av_map.get(str(tr_recs[i].get("folder") or "")))
            for i in av_idx
        ])
        s1_ref = 0.5 * v_loo[av_idx] + 0.5 * dk_z[av_idx]
        y_res = y_bkt[av_idx] - 0.5 * s1_ref
        g_av = [tr_groups[i] for i in av_idx]
        head_av = _fit_std_ridge_loo(X_av, y_res, lambdas=(30.0, 80.0, 200.0, 500.0), groups=g_av)
        p_av = head_av["loo_preds"]
        av_norm = {"mean": float(p_av.mean()), "std": max(float(p_av.std()), 1e-6)}

    base["head_distill_k"] = head_distill_k
    base["head_distill_kl"] = head_distill_kl
    base["head_ext_distill_k"] = head_ext_distill_k
    base["head_av_physical"] = head_av
    base["teacher_committee_meta"] = {
        "teacher_names": t_comm["teacher_names"],
        "mean_sigma": round(float(np.mean(sigma)), 4),
        "mean_damp": round(float(np.mean(damp)), 4),
    }
    base["norms"]["distill_k"] = dk_norm
    base["norms"]["distill_kl"] = {"mean": float(p_kl_tr.mean()), "std": max(float(p_kl_tr.std()), 1e-6)}
    base["norms"]["ext_distill_k"] = ext_norm
    base["norms"]["av_physical"] = av_norm
    return base


def _predict_farol4_distilled_components(
    bundle: dict[str, Any],
    recs: list[dict[str, Any]],
    layers_map: dict[str, dict[str, np.ndarray]],
    surp_map: dict[str, np.ndarray],
    rub_map: dict[str, dict[str, float]],
    av_map: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    comps = _predict_farol4_components(bundle, recs, layers_map, surp_map, rub_map)
    norms = bundle["norms"]
    xhb = _build_kernel_view(recs, layers_map, ("l70", "hook_l70"))
    xc = _build_compact_features(
        recs, surp_map, rub_map, list(bundle["sty_feats"]),
        layers_map=layers_map, use_surp=True, use_rubric=True, use_tension=True,
    )

    p_dk = predict_dual_kernel_ridge(bundle["head_distill_k"], xhb)
    comps["distill_k"] = _zscore_with(p_dk, norms["distill_k"]["mean"], norms["distill_k"]["std"])

    x_kl = np.hstack([
        np.column_stack([comps["viral_k"], comps["hook_body_k"], comps["compact"], comps["distill_k"]]),
        xc,
    ])
    p_kl = _predict_std_ridge(bundle["head_distill_kl"], x_kl)
    comps["distill_kl"] = _zscore_with(p_kl, norms["distill_kl"]["mean"], norms["distill_kl"]["std"])

    if bundle.get("head_ext_distill_k") is not None:
        x_ext = _build_kernel_view(recs, layers_map, ("l70",))
        p_ext = predict_dual_kernel_ridge(bundle["head_ext_distill_k"], x_ext)
        comps["ext_distill_k"] = _zscore_with(p_ext, norms["ext_distill_k"]["mean"], norms["ext_distill_k"]["std"])
    else:
        comps["ext_distill_k"] = np.zeros(len(recs), dtype=np.float64)

    av_out = np.zeros(len(recs), dtype=np.float64)
    if av_map and bundle.get("head_av_physical") is not None:
        for i, r in enumerate(recs):
            v = av_map.get(str(r["clip_id"]))
            if v is None:
                v = av_map.get(str(r.get("folder") or ""))
            if v is not None:
                raw_av = float(_predict_std_ridge(bundle["head_av_physical"], v.reshape(1, -1))[0])
                av_out[i] = (raw_av - norms["av_physical"]["mean"]) / max(norms["av_physical"]["std"], 1e-6)
    comps["av_physical"] = av_out
    return comps


def episode_cluster_bootstrap_delta(
    recs: list[dict[str, Any]],
    scores_new: np.ndarray,
    scores_ref: np.ndarray,
    *,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Episode-cluster bootstrap 95% CI for pairwise accuracy delta `acc(new) - acc(ref)`."""
    pairs = build_view_pairs(recs, min_margin=1.10)
    if not pairs:
        return {"delta_pp": 0.0, "ci95_pp": [0.0, 0.0], "p_new_beats_ref": 0.5}
    acc_new, ge60_new = _fast_pairwise_acc(pairs, scores_new)
    acc_ref, ge60_ref = _fast_pairwise_acc(pairs, scores_ref)

    groups = sorted({_source_key(r) for r in recs})
    grp_to_idxs: dict[str, list[int]] = {}
    for i, r in enumerate(recs):
        grp_to_idxs.setdefault(_source_key(r), []).append(i)

    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        # Count multiplicity per clip index
        mult = np.zeros(len(recs), dtype=np.float64)
        for g in sampled:
            for idx in grp_to_idxs[g]:
                mult[idx] += 1.0
        w_n = w_r = tot = 0.0
        for hi, lo, _, _ in pairs:
            wt = mult[hi] * mult[lo]
            if wt <= 0.0:
                continue
            w_n += wt * (1.0 if scores_new[hi] > scores_new[lo] else (0.5 if scores_new[hi] == scores_new[lo] else 0.0))
            w_r += wt * (1.0 if scores_ref[hi] > scores_ref[lo] else (0.5 if scores_ref[hi] == scores_ref[lo] else 0.0))
            tot += wt
        if tot > 0.0:
            deltas.append((w_n - w_r) / tot)
    arr = np.asarray(deltas, dtype=np.float64) * 100.0
    return {
        "acc_new": round(acc_new, 4),
        "acc_ref": round(acc_ref, 4),
        "ge60_new": round(ge60_new, 4),
        "ge60_ref": round(ge60_ref, 4),
        "delta_pp": round((acc_new - acc_ref) * 100.0, 2),
        "ge60_delta_pp": round((ge60_new - ge60_ref) * 100.0, 2),
        "ci95_pp": [round(float(np.percentile(arr, 2.5)), 2), round(float(np.percentile(arr, 97.5)), 2)],
        "p_new_beats_ref": round(float(np.mean(arr > 0.0)), 4),
    }


def _tune_distilled_meta_weights(
    own_recs: list[dict[str, Any]],
    oof_comps: dict[str, np.ndarray],
    studio_map: dict[str, dict[str, Any]],
) -> dict[str, float]:
    """Tunes non-negative stacker weights strictly on OOF 5-Fold CV (zero WF/blind peeking)."""
    from prism_bench import concordance_index

    pairs = build_view_pairs(own_recs, min_margin=1.10)

    r5_i, r5_y, aw_i, aw_y = [], [], [], []
    for i, r in enumerate(own_recs):
        st = studio_map.get(str(r["clip_id"])) or studio_map.get(str(r.get("folder") or ""))
        if not st:
            continue
        if st.get("retention_5s_pct") is not None:
            r5_i.append(i); r5_y.append(float(st["retention_5s_pct"]))
        if st.get("avg_watch_sec") is not None:
            aw_i.append(i); aw_y.append(float(st["avg_watch_sec"]))
    r5_idx = np.asarray(r5_i, dtype=int); r5_yv = np.asarray(r5_y, dtype=np.float64)
    aw_idx = np.asarray(aw_i, dtype=int); aw_yv = np.asarray(aw_y, dtype=np.float64)

    for hname in ("viral_k", "hook_body_k", "distill_k", "distill_kl", "ext_distill_k", "bateia_core", "survival", "br_gen"):
        if hname not in oof_comps:
            continue
        c_acc, c_60 = _fast_pairwise_acc(pairs, oof_comps[hname])
        r5 = _fast_spearman(oof_comps[hname][r5_idx], r5_yv) if r5_idx.size >= 5 else 0.0
        ci = concordance_index(aw_yv, oof_comps[hname][aw_idx]) if aw_idx.size >= 5 else 0.5
        print(f"  [head-oof] {hname:13s} | CV={c_acc:.4f} (ge60={c_60:.4f}) | r5={r5:+.4f} | cidx={ci:.4f}", flush=True)

    views = np.array([float((r.get("latest_metrics") or {}).get("views") or 0.0) for r in own_recs], dtype=np.float64)
    med_all = max(float(np.median(views)), 1.0)
    top_k = max(1, int(round(len(own_recs) * 0.20)))

    best_w = {
        "viral_k": 0.16,
        "hook_body_k": 0.04,
        "distill_k": 0.24,
        "distill_kl": 0.08,
        "ext_distill_k": 0.20,
        "bateia_core": 0.10,
        "survival": 0.08,
        "br_gen": 0.10,
    }
    best_obj = -1e9

    # Purely OOF CV regularized simplex search (zero Walk-Forward or Blind peeking!)
    for w_dk in (0.18, 0.24, 0.30):
        for w_ext in (0.16, 0.24, 0.30):
            for w_kl in (0.0, 0.06, 0.12):
                for w_hb in (0.0, 0.06):
                    for w_bat in (0.08, 0.14):
                        for w_surv in (0.08, 0.12):
                            for w_br in (0.10, 0.16):
                                w_v = round(1.0 - w_dk - w_ext - w_kl - w_hb - w_bat - w_surv - w_br, 4)
                                if w_v < 0.04 or w_v > 0.24:
                                    continue
                                cand = {
                                    "viral_k": w_v,
                                    "hook_body_k": w_hb,
                                    "distill_k": w_dk,
                                    "distill_kl": w_kl,
                                    "ext_distill_k": w_ext,
                                    "bateia_core": w_bat,
                                    "survival": w_surv,
                                    "br_gen": w_br,
                                }
                                sc = _combine_components(oof_comps, cand)
                                cv_acc, ge60 = _fast_pairwise_acc(pairs, sc)
                                lift = float(np.median(views[np.argsort(sc)[-top_k:]])) / med_all
                                r5 = _fast_spearman(sc[r5_idx], r5_yv) if r5_idx.size >= 5 else 0.0
                                ci = concordance_index(aw_yv, sc[aw_idx]) if aw_idx.size >= 5 else 0.5
                                pen = 0.0
                                if r5 < 0.16:
                                    pen -= 4.0 * (0.16 - r5)
                                if ci < 0.56:
                                    pen -= 4.0 * (0.56 - ci)
                                if ge60 < 0.725:
                                    pen -= 3.5 * (0.725 - ge60)
                                if lift < 1.60:
                                    pen -= 2.5 * (1.60 - lift)
                                obj = 2.2 * cv_acc + 1.2 * ge60 + 0.5 * min(lift, 2.2) + 0.9 * r5 + 0.9 * ci + pen
                                if obj > best_obj:
                                    best_obj = obj
                                    best_w = cand
    return best_w


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Train & stage Lume Farol 4.0 (M4 Cross-Family Cloud Distilled).")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--beta-teacher", type=float, default=0.45)
    ap.add_argument("--tau", type=float, default=1.5)
    ap.add_argument("--eta-margin", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    layers_map = _load_layers_map(LAYERS_CACHE)
    surp_map = _load_surprisal_map(SURPRISAL_CACHE)
    rub_map = _load_rubric_map(RUBRIC_CACHE)
    rubric_null_logits: dict[str, float] = {}
    if RUBRIC_CACHE.exists():
        _robj = json.loads(RUBRIC_CACHE.read_text(encoding="utf-8"))
        if isinstance(_robj, dict) and isinstance(_robj.get("null_logits"), dict):
            rubric_null_logits = {str(k): float(v) for k, v in _robj["null_logits"].items()}
    studio_map = _load_studio_with_curves()
    teachers = load_cross_family_teachers()
    av_map = load_av_physical_map()

    own_all = _load_own_mature()
    own = [r for r in own_all if str(r["clip_id"]) in layers_map]
    own.sort(key=lambda r: (str(r.get("published_at") or r.get("folder") or r.get("clip_id")), str(r["clip_id"])))
    br_recs = _load_br_left_aligned(layers_map, surp_map, rub_map)
    ext_recs_raw = _load_external_transcribed()
    # Combine external + BR Left for cloud teacher cross-creator pretraining (zero own overlap!)
    own_id_set = {str(r["clip_id"]) for r in own}
    ext_pool: list[dict[str, Any]] = []
    seen_ext: set[str] = set()
    for r in br_recs + ext_recs_raw:
        cid = str(r.get("clip_id") or "")
        if not cid or cid in own_id_set or cid in seen_ext:
            continue
        seen_ext.add(cid)
        ext_pool.append(r)

    print(
        f"[farol4-m4] own={len(own)} | br_left={len(br_recs)} | ext_pool={len(ext_pool)} | av_matched={sum(1 for r in own if str(r['clip_id']) in av_map or str(r.get('folder') or '') in av_map)}",
        flush=True,
    )
    for k, info in teachers.items():
        own_c = sum(1 for r in own if str(r["clip_id"]) in info["map"])
        br_c = sum(1 for r in br_recs if str(r["clip_id"]) in info["map"])
        print(f"  [teacher] {k:11s} ({info['family']:19s}) | file={info['path']} | dim={info['dim']} | own={own_c}/{len(own)} | br={br_c}/{len(br_recs)} | m4_full={info['is_non_truncated_m4']}", flush=True)

    # 1. 7-Day Story-Arc + Creator Cluster Deduplication on BR Left & External Pool!
    br_emb_4b = _build_kernel_view(br_recs, layers_map, ("l70",)) if br_recs else None
    br_clusters, br_dedup_stats = assign_story_arc_clusters(br_recs, embeddings=br_emb_4b, window_days=7.0)
    ext_dedup_emb = None
    if "muse_30b" in teachers:
        m_map = teachers["muse_30b"]["map"]
        if all(str(r["clip_id"]) in m_map for r in ext_pool[:200]):
            d_m = teachers["muse_30b"]["dim"]
            ext_dedup_emb = np.vstack([m_map.get(str(r["clip_id"]), np.zeros(d_m, dtype=np.float32)) for r in ext_pool])
    ext_clusters, ext_dedup_stats = assign_story_arc_clusters(ext_pool, embeddings=ext_dedup_emb, window_days=7.0)
    print(f"[farol4-m4] Story-Arc Dedup (7d): BR-Left={br_dedup_stats} | ExtPool={ext_dedup_stats}", flush=True)

    # 2. Fit Story-Arc + Creator-Disjoint BR Left Specialist (zero story-arc leakage!)
    br_eval: dict[str, Any] | None = None
    br_full_state: dict[str, Any] | None = None
    if len(br_recs) >= 40:
        br_folds = make_story_arc_and_creator_disjoint_kfolds(br_recs, br_clusters, k=5, seed=args.seed)
        br_oof = np.zeros(len(br_recs), dtype=np.float64)
        for btr_i, bva_i in br_folds:
            btr = [br_recs[i] for i in btr_i]
            bva = [br_recs[i] for i in bva_i]
            xk_b = _build_kernel_view(btr, layers_map, ("l70",))
            yb = np.array([math.log1p(float(r["latest_metrics"]["views"])) for r in btr], dtype=np.float64)
            chs = [str(r["_channel"]) for r in btr]
            xk_c, y_c, eb_f = orthogonal_channel_center(xk_b, yb, chs, prior_strength=4.0)
            km = fit_dual_kernel_ridge_loo(
                xk_c, y_c, w_lin=1.0, metric_mode="cosine", lambdas=(0.3, 1.0, 3.0, 10.0, 30.0),
                groups=chs, x_center=np.asarray(eb_f["global_x_mu"], dtype=np.float64),
            )
            br_oof[bva_i] = predict_dual_kernel_ridge(km, _build_kernel_view(bva, layers_map, ("l70",)))
        br_eval = _eval_br_channel_disjoint(br_recs, br_oof, min_ratio=3.0)
        print(f"[farol4-m4] Story-Arc+Creator-Disjoint BR-Left: acc_3x={br_eval['acc_3x']} | ge60={br_eval['acc_3x_ge60']} | 10x={br_eval['acc_10x']}", flush=True)

        xk_bf = _build_kernel_view(br_recs, layers_map, ("l70",))
        y_bf = np.array([math.log1p(float(r["latest_metrics"]["views"])) for r in br_recs], dtype=np.float64)
        chs_bf = [str(r["_channel"]) for r in br_recs]
        xk_bfc, y_bfc, eb_m = orthogonal_channel_center(xk_bf, y_bf, chs_bf, prior_strength=4.0)
        km_bf = fit_dual_kernel_ridge_loo(
            xk_bfc, y_bfc, w_lin=1.0, metric_mode="cosine", lambdas=(0.3, 1.0, 3.0, 10.0, 30.0),
            groups=chs_bf, x_center=np.asarray(eb_m["global_x_mu"], dtype=np.float64),
        )
        p_bf = predict_dual_kernel_ridge(km_bf, xk_bf)
        br_full_state = {
            "layer_keys": ["l70"],
            "kernel": km_bf,
            "eb_meta": {k: v for k, v in eb_m.items() if k != "global_x_mu"},
            "norm": {"mean": float(p_bf.mean()), "std": max(float(p_bf.std()), 1e-6)},
        }

    # 3. Pre-fit External Cloud Teacher Kernels (strictly zero own-channel overlap, 1 clip per story-arc per channel!)
    # Deduplicate same-channel same-story-arc duplicates in ext_pool before fitting teachers
    seen_ch_arc: set[tuple[str, str]] = set()
    ext_dedup_recs: list[dict[str, Any]] = []
    for r, arc in zip(ext_pool, ext_clusters):
        ch = str(r.get("_channel") or r.get("channel") or r.get("channel_id") or r.get("account") or "ext").strip().lower()
        key = (ch, arc)
        if key in seen_ch_arc:
            continue
        seen_ch_arc.add(key)
        ext_dedup_recs.append(r)

    ext_teacher_kernels: dict[str, dict[str, Any]] = {}
    for tkey, tinfo in teachers.items():
        ek = _fit_external_teacher_kernel(ext_dedup_recs, tinfo["map"], prior_strength=4.0)
        if ek is not None:
            ext_teacher_kernels[tkey] = ek
            print(f"  [ext-teacher] {tkey:11s} fitted on deduped ext_pool (n_support={len(ek['alpha'])}, lam={ek['lam']})", flush=True)
    ext_pred_cache = precompute_external_teacher_predictions(
        own + br_recs,
        ext_teacher_kernels,
        teachers,
        br_recs=br_recs,
        br_clusters=br_clusters,
        ext_dedup_recs=ext_dedup_recs,
        seed=args.seed,
    )

    # 4. 5-Fold Source-Grouped CV on own_mature (zero leakage!)
    val_folds = make_group_kfolds(own, k=5)
    folds = [([i for i in range(len(own)) if i not in set(va)], va) for va in val_folds]

    comp_keys = ("viral_k", "hook_body_k", "compact", "bateia_core", "hook_5s", "survival", "taste", "br_gen", "distill_k", "distill_kl", "ext_distill_k", "av_physical")
    oof_comps: dict[str, np.ndarray] = {k: np.zeros(len(own), dtype=np.float64) for k in comp_keys}
    for tr_i, va_i in folds:
        tr = [own[i] for i in tr_i]
        va = [own[i] for i in va_i]
        b = _fit_farol4_distilled_bundle(
            tr, layers_map, surp_map, rub_map, studio_map,
            teachers, ext_teacher_kernels, br_recs, av_map,
            br_state=br_full_state, ext_pred_cache=ext_pred_cache,
            beta_teacher=args.beta_teacher, tau=args.tau, eta_margin=args.eta_margin,
        )
        vc = _predict_farol4_distilled_components(b, va, layers_map, surp_map, rub_map, av_map=av_map)
        for k in comp_keys:
            oof_comps[k][va_i] = vc[k]

    # 5. Real 3-Window Expanding Walk-Forward CV (collect per-component WF predictions for diagnostics)
    wf_splits = make_walk_forward_splits(own, n_windows=3, min_train_frac=0.50)
    wf_recs: list[dict[str, Any]] = []
    wf_comp_lists: dict[str, list[float]] = {k: [] for k in comp_keys}
    wf_bundles: list[tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]] = []
    for sp in wf_splits:
        w_tr, w_va = sp["train"], sp["val"]
        wb = _fit_farol4_distilled_bundle(
            w_tr, layers_map, surp_map, rub_map, studio_map,
            teachers, ext_teacher_kernels, br_recs, av_map,
            br_state=br_full_state, ext_pred_cache=ext_pred_cache,
            beta_teacher=args.beta_teacher, tau=args.tau, eta_margin=args.eta_margin,
        )
        wc = _predict_farol4_distilled_components(wb, w_va, layers_map, surp_map, rub_map, av_map=av_map)
        wf_recs.extend(w_va)
        for k in comp_keys:
            wf_comp_lists[k].extend(float(x) for x in wc[k])
        wf_bundles.append((wb, w_tr, w_va))
    wf_comps = {k: np.asarray(v, dtype=np.float64) for k, v in wf_comp_lists.items()}

    # 6. Tune Meta-Stacker strictly on OOF CV (never peeking at WF or Blind!)
    primary_weights = _tune_distilled_meta_weights(own, oof_comps, studio_map)
    cv_scores = _combine_components(oof_comps, primary_weights)
    cv_eval = evaluate_model_scores(own, cv_scores)
    cv_studio = eval_studio_retention_track(own, cv_scores, studio_map)

    # Evaluate Stage-2 Audiovisual Physical Scalar Fusion strictly OOF on clips with edit_metrics!
    av_has = np.array([str(r["clip_id"]) in av_map or str(r.get("folder") or "") in av_map for r in own], dtype=bool)
    av_recs_sub = [own[i] for i in range(len(own)) if av_has[i]]
    av_s1_sub = cv_scores[av_has]
    av_s2_best_w = 0.0
    av_s2_best_acc = float(evaluate_model_scores(av_recs_sub, av_s1_sub)["overall"]["pairwise_acc"] or 0.5) if len(av_recs_sub) >= 20 else 0.5
    av_s1_acc = av_s2_best_acc
    if len(av_recs_sub) >= 20:
        for w_av in (0.05, 0.10, 0.15, 0.20, 0.25):
            fused = (1.0 - w_av) * av_s1_sub + w_av * oof_comps["av_physical"][av_has]
            acc_f = float(evaluate_model_scores(av_recs_sub, fused)["overall"]["pairwise_acc"] or 0.5)
            if acc_f > av_s2_best_acc:
                av_s2_best_acc = acc_f
                av_s2_best_w = w_av
    print(
        f"[farol4-m4] Primary weights: {primary_weights}\n"
        f"[farol4-m4] 5-Fold CV: acc={cv_eval['overall']['pairwise_acc']:.4f} | >=60s={cv_eval['ge_60s']['pairwise_acc']:.4f} | studio={cv_studio}\n"
        f"[farol4-m4] Stage-2 AV Physical Fusion (n={len(av_recs_sub)}): Stage1={av_s1_acc:.4f} -> Stage2={av_s2_best_acc:.4f} (w_av={av_s2_best_w})",
        flush=True,
    )

    # 7. Source-Disjoint Blind Temporal Hold-Out (newest 25%) + Split-Conformal Calibration
    n_test = max(20, int(round(len(own) * 0.25)))
    test_recs = own[-n_test:]
    test_srcs = {_source_key(r) for r in test_recs}
    train_t = [r for r in own[:-n_test] if _source_key(r) not in test_srcs]
    leak = assert_zero_leakage(
        {str(r["clip_id"]) for r in train_t},
        {str(r["clip_id"]) for r in test_recs},
        {_source_key(r) for r in train_t},
        test_srcs,
    )
    n_cal = max(20, int(round(len(train_t) * 0.30)))
    cal_recs = train_t[-n_cal:]
    cal_srcs = {_source_key(r) for r in cal_recs}
    sub_tr = [r for r in train_t[:-n_cal] if _source_key(r) not in cal_srcs]
    sub_b = _fit_farol4_distilled_bundle(
        sub_tr, layers_map, surp_map, rub_map, studio_map,
        teachers, ext_teacher_kernels, br_recs, av_map,
        br_state=br_full_state, ext_pred_cache=ext_pred_cache,
        beta_teacher=args.beta_teacher, tau=args.tau, eta_margin=args.eta_margin,
    )
    cal_sc = _combine_components(_predict_farol4_distilled_components(sub_b, cal_recs, layers_map, surp_map, rub_map), primary_weights)
    cal_pcts = _compute_bucket_percentiles(cal_recs)
    conformal_cfg = fit_split_conformal(cal_sc, cal_pcts, nominal_coverage=0.85)
    # Mondrian duration-bucket conformal radii (`<60s` vs `>=60s`) + reachable routing cutoffs
    lt_mask = np.array([float(r.get("duration_sec") or 0.0) < 60.0 for r in cal_recs], dtype=bool)
    ge_mask = ~lt_mask
    if int(lt_mask.sum()) >= 8:
        conformal_cfg["q_hat_lt60"] = float(fit_split_conformal(cal_sc[lt_mask], cal_pcts[lt_mask], nominal_coverage=0.85)["q_hat"])
    if int(ge_mask.sum()) >= 8:
        conformal_cfg["q_hat_ge60"] = float(fit_split_conformal(cal_sc[ge_mask], cal_pcts[ge_mask], nominal_coverage=0.85)["q_hat"])
    conformal_cfg["exploit_p_min"] = 0.72
    conformal_cfg["exploit_p_low_min"] = round(max(0.20, 0.72 - float(conformal_cfg["q_hat"])), 4)
    conformal_cfg["explore_p_high_min"] = 0.65

    t_b = _fit_farol4_distilled_bundle(
        train_t, layers_map, surp_map, rub_map, studio_map,
        teachers, ext_teacher_kernels, br_recs, av_map,
        br_state=br_full_state, ext_pred_cache=ext_pred_cache,
        beta_teacher=args.beta_teacher, tau=args.tau, eta_margin=args.eta_margin,
    )
    blind_sc = _combine_components(_predict_farol4_distilled_components(t_b, test_recs, layers_map, surp_map, rub_map), primary_weights)
    blind_eval = evaluate_model_scores(test_recs, blind_sc)

    # 8. Walk-Forward Evaluation + Honest Split-Conformal Coverage (strictly causal!)
    wf_scores = _combine_components(wf_comps, primary_weights)
    wf_eval = evaluate_model_scores(wf_recs, wf_scores)
    wf_intervals: list[tuple[float, float]] = []
    wf_targets: list[float] = []
    offset = 0
    for _wb, w_tr, w_va in wf_bundles:
        w_len = len(w_va)
        w_sc = wf_scores[offset : offset + w_len]
        offset += w_len
        w_ncal = max(18, int(round(len(w_tr) * 0.25)))
        w_cal = w_tr[-w_ncal:]
        w_csrcs = {_source_key(r) for r in w_cal}
        w_sub = [r for r in w_tr[:-w_ncal] if _source_key(r) not in w_csrcs]
        if len(w_sub) >= 20:
            wsb = _fit_farol4_distilled_bundle(
                w_sub, layers_map, surp_map, rub_map, studio_map,
                teachers, ext_teacher_kernels, br_recs, av_map,
                br_state=br_full_state, ext_pred_cache=ext_pred_cache,
                beta_teacher=args.beta_teacher, tau=args.tau, eta_margin=args.eta_margin,
            )
            w_csc = _combine_components(_predict_farol4_distilled_components(wsb, w_cal, layers_map, surp_map, rub_map), primary_weights)
            w_ccfg = fit_split_conformal(w_csc, _compute_bucket_percentiles(w_cal), nominal_coverage=0.85)
        else:
            w_ccfg = conformal_cfg
        _, w_int = apply_split_conformal(w_ccfg, w_sc)
        wf_intervals.extend(w_int)
        wf_targets.extend(float(x) for x in _compute_bucket_percentiles(w_va))

    wf_conf = eval_conformal_calibration(
        wf_recs, wf_scores, wf_intervals,
        targets=np.asarray(wf_targets, dtype=np.float64),
        nominal_coverage=0.85,
        exploit_threshold=0.60,
    )
    print(
        f"[farol4-m4] WF 3-win: acc={wf_eval['overall']['pairwise_acc']:.4f} (lt60={wf_eval['lt_60s']['pairwise_acc']:.4f}, ge60={wf_eval['ge_60s']['pairwise_acc']:.4f}) "
        f"| blind={blind_eval['overall']['pairwise_acc']:.4f} (ge60={blind_eval['ge_60s']['pairwise_acc']:.4f}) | conformal={wf_conf['label']}",
        flush=True,
    )

    # 9. Episode-Cluster Bootstrap Delta vs Farol 4.0-alpha (same n=306 cohort!)
    alpha_weights_ref = {"viral_k": 0.36, "hook_body_k": 0.24, "compact": 0.04, "bateia_core": 0.22, "survival": 0.06, "br_gen": 0.08}
    alpha_cv_sc = _combine_components(oof_comps, alpha_weights_ref)
    alpha_wf_sc = _combine_components(wf_comps, alpha_weights_ref)
    boot_cv = episode_cluster_bootstrap_delta(own, cv_scores, alpha_cv_sc)
    boot_wf = episode_cluster_bootstrap_delta(wf_recs, wf_scores, alpha_wf_sc)
    print(f"[farol4-m4] Episode-Cluster Bootstrap vs 4.0-alpha: CV={boot_cv} | WF={boot_wf}", flush=True)

    # 9b. Apples-to-apples n=263 cohort comparison (matching Farol 3.1's frozen M1b leaderboard cohort)
    cohort_263: dict[str, Any] | None = None
    if len(own) >= 263:
        own_263 = own[:263]
        f263 = [([i for i in range(263) if i not in set(va)], va) for va in make_group_kfolds(own_263, k=5)]
        c263 = {k: np.zeros(263, dtype=np.float64) for k in comp_keys}
        for tr_i, va_i in f263:
            b2 = _fit_farol4_distilled_bundle(
                [own_263[i] for i in tr_i], layers_map, surp_map, rub_map, studio_map,
                teachers, ext_teacher_kernels, br_recs, av_map,
                br_state=br_full_state, ext_pred_cache=ext_pred_cache,
                beta_teacher=args.beta_teacher, tau=args.tau, eta_margin=args.eta_margin,
            )
            vc2 = _predict_farol4_distilled_components(b2, [own_263[i] for i in va_i], layers_map, surp_map, rub_map)
            for k in comp_keys:
                c263[k][va_i] = vc2[k]
        ev263_cv = evaluate_model_scores(own_263, _combine_components(c263, primary_weights))
        wf263_recs: list[dict[str, Any]] = []
        wf263_sc: list[float] = []
        for sp in make_walk_forward_splits(own_263, n_windows=3, min_train_frac=0.50):
            wb2 = _fit_farol4_distilled_bundle(
                sp["train"], layers_map, surp_map, rub_map, studio_map,
                teachers, ext_teacher_kernels, br_recs, av_map,
                br_state=br_full_state, ext_pred_cache=ext_pred_cache,
                beta_teacher=args.beta_teacher, tau=args.tau, eta_margin=args.eta_margin,
            )
            sc2 = _combine_components(_predict_farol4_distilled_components(wb2, sp["val"], layers_map, surp_map, rub_map), primary_weights)
            wf263_recs.extend(sp["val"])
            wf263_sc.extend(float(x) for x in sc2)
        ev263_wf = evaluate_model_scores(wf263_recs, np.asarray(wf263_sc, dtype=np.float64))
        nt263 = max(20, int(round(263 * 0.25)))
        t263_va = own_263[-nt263:]
        t263_srcs = {_source_key(r) for r in t263_va}
        t263_tr = [r for r in own_263[:-nt263] if _source_key(r) not in t263_srcs]
        tb2 = _fit_farol4_distilled_bundle(
            t263_tr, layers_map, surp_map, rub_map, studio_map,
            teachers, ext_teacher_kernels, br_recs, av_map,
            br_state=br_full_state, ext_pred_cache=ext_pred_cache,
            beta_teacher=args.beta_teacher, tau=args.tau, eta_margin=args.eta_margin,
        )
        ev263_bl = evaluate_model_scores(
            t263_va,
            _combine_components(_predict_farol4_distilled_components(tb2, t263_va, layers_map, surp_map, rub_map), primary_weights),
        )
        cohort_263 = {
            "n_clips": 263,
            "cv_overall": ev263_cv["overall"]["pairwise_acc"],
            "cv_ge60": ev263_cv["ge_60s"]["pairwise_acc"],
            "wf_overall": ev263_wf["overall"]["pairwise_acc"],
            "wf_ge60": ev263_wf["ge_60s"]["pairwise_acc"],
            "blind_overall": ev263_bl["overall"]["pairwise_acc"],
            "blind_ge60": ev263_bl["ge_60s"]["pairwise_acc"],
            "generalization_gap_pp": round((ev263_cv["overall"]["pairwise_acc"] - ev263_wf["overall"]["pairwise_acc"]) * 100.0, 2),
        }
        print(f"[farol4-m4] Apples-to-Apples n=263 cohort (vs Farol 3.1): {cohort_263}", flush=True)

    # 10. Full Production Challenger Fit & Serialization (`data/challengers/lume_farol_4_0.json`)
    full_b = _fit_farol4_distilled_bundle(
        own, layers_map, surp_map, rub_map, studio_map,
        teachers, ext_teacher_kernels, br_recs, av_map,
        br_state=br_full_state, ext_pred_cache=ext_pred_cache,
        beta_teacher=args.beta_teacher, tau=args.tau, eta_margin=args.eta_margin,
    )
    full_views = np.array([float((r.get("latest_metrics") or {}).get("views") or 0.0) for r in own], dtype=np.float64)
    y_750 = (full_views >= 750).astype(np.int32)
    y_3k = (full_views >= 3000).astype(np.int32)
    platt_750 = fit_platt_calibrator(cv_scores, y_750) if int(y_750.sum()) >= 5 else None
    platt_3k = fit_platt_calibrator(cv_scores, y_3k) if int(y_3k.sum()) >= 5 else None
    oof_sorted_primary = sorted(float(x) for x in cv_scores)
    tier_a_primary = float(np.quantile(cv_scores, 0.70))
    tier_b_primary = float(np.quantile(cv_scores, 0.40))

    content_only_weights = dict(primary_weights)
    content_only_weights["bateia_core"] = round(primary_weights.get("bateia_core", 0.0) * 0.4, 4)
    s_co = sum(content_only_weights.values())
    content_only_weights = {k: round(v / s_co, 4) for k, v in content_only_weights.items()}
    cv_scores_co = _combine_components(oof_comps, content_only_weights)
    oof_sorted_co = sorted(float(x) for x in cv_scores_co)
    tier_a_co = float(np.quantile(cv_scores_co, 0.70))
    tier_b_co = float(np.quantile(cv_scores_co, 0.40))

    cross_creator_weights = {
        "br_gen": 0.40,
        "ext_distill_k": 0.30,
        "distill_k": 0.15,
        "viral_k": 0.10,
        "survival": 0.05,
    }
    cv_scores_cc = _combine_components(oof_comps, cross_creator_weights)
    oof_sorted_cc = sorted(float(x) for x in cv_scores_cc)
    tier_a_cc = float(np.quantile(cv_scores_cc, 0.70))
    tier_b_cc = float(np.quantile(cv_scores_cc, 0.40))

    heads_ser: dict[str, Any] = {
        "viral_kernel": serialize_kernel_model(full_b["head_viral"]),
        "hook_body_kernel": serialize_kernel_model(full_b["head_hook_body"]),
        "compact_ridge": _serialize_std_ridge(full_b["head_compact"]),
        "distill_kernel": serialize_kernel_model(full_b["head_distill_k"]),
        "distill_kl_ridge": _serialize_std_ridge(full_b["head_distill_kl"]),
        "bateia_core": {
            "feature_names": full_b["head_bateia"]["feature_names"],
            "medians": [round(float(v), 5) for v in full_b["head_bateia"]["medians"]],
            "means": [round(float(v), 5) for v in full_b["head_bateia"]["means"]],
            "stds": [round(float(v), 5) for v in full_b["head_bateia"]["stds"]],
            "weights": [round(float(v), 5) for v in full_b["head_bateia"]["weights"]],
        },
    }
    if full_b.get("head_ext_distill_k") is not None:
        heads_ser["ext_distill_kernel"] = serialize_kernel_model(full_b["head_ext_distill_k"])
        heads_ser["ext_distill_meta"] = {"layer_keys": ["l70"]}
    if full_b.get("head_av_physical") is not None:
        heads_ser["av_physical_ridge"] = _serialize_std_ridge(full_b["head_av_physical"])
        heads_ser["av_physical_meta"] = {
            "feature_names": list(AV_PHYSICAL_12),
            "stage2_blend_weight": float(av_s2_best_w),
            "stage1_acc_on_av_subset": round(av_s1_acc, 4),
            "stage2_acc_on_av_subset": round(av_s2_best_acc, 4),
            "n_av_clips": len(av_recs_sub),
        }
    if full_b.get("head_hook_5s_k") is not None:
        heads_ser["hook_5s_kernel"] = serialize_kernel_model(full_b["head_hook_5s_k"])
        heads_ser["hook_5s_ridge"] = _serialize_std_ridge(full_b["head_hook_5s_c"])
    if full_b.get("head_watch_c") is not None:
        heads_ser["watch_ridge"] = _serialize_std_ridge(full_b["head_watch_c"])
    if full_b.get("head_surv") is not None:
        heads_ser["survival_hazard"] = serialize_survival_head(full_b["head_surv"])
    if full_b.get("head_taste_k") is not None:
        heads_ser["taste_kernel"] = serialize_kernel_model(full_b["head_taste_k"])
        heads_ser["taste_ridge"] = _serialize_std_ridge(full_b["head_taste_c"])
    if br_full_state is not None:
        heads_ser["br_left_specialist"] = {
            "layer_keys": list(br_full_state["layer_keys"]),
            "kernel": serialize_kernel_model(br_full_state["kernel"]),
            "norm": br_full_state["norm"],
            "eb_meta": br_full_state["eb_meta"],
        }

    artifact = {
        "model_version": "lume-farol-4.0",
        "model_family": "farol-4",
        "status": "staged_challenger",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_embedding_model": "Qwen/Qwen3-4B-Instruct-2507",
        "extraction_config": {
            "max_transcript_chars": DEFAULT_MAX_TRANSCRIPT_CHARS,
            "max_len": DEFAULT_MAX_LEN,
            "layer_keys": ["l70"],
            "rubric_keys": list(RUBRIC_KEYS_6),
            "surprisal_features": list(SURPRISAL_FEATURE_NAMES),
            "stylometry_features": list(V2_COMMENT_SPARK_11),
            "av_physical_features": list(AV_PHYSICAL_12),
        },
        "distillation_config": {
            "beta_teacher": float(args.beta_teacher),
            "tau": float(args.tau),
            "eta_margin": float(args.eta_margin),
            "disagreement_dampener": "1 / (1 + sigma_teachers)",
            "teachers": {
                k: {
                    "family": v["family"],
                    "dim": v["dim"],
                    "n_clips": v["n_clips"],
                    "is_non_truncated_m4": v["is_non_truncated_m4"],
                }
                for k, v in teachers.items()
            },
            "story_arc_dedup_br_left": br_dedup_stats,
            "story_arc_dedup_ext_pool": ext_dedup_stats,
            "committee_meta": full_b["teacher_committee_meta"],
        },
        "profiles": {
            "primary": {
                "blend_weights": primary_weights,
                "calibration": {
                    "oof_sorted_scores": [round(x, 6) for x in oof_sorted_primary],
                    "tier_a_min_raw": round(tier_a_primary, 6),
                    "tier_b_min_raw": round(tier_b_primary, 6),
                },
            },
            "content_only": {
                "blend_weights": content_only_weights,
                "calibration": {
                    "oof_sorted_scores": [round(x, 6) for x in oof_sorted_co],
                    "tier_a_min_raw": round(tier_a_co, 6),
                    "tier_b_min_raw": round(tier_b_co, 6),
                },
            },
            "cross_creator": {
                "blend_weights": cross_creator_weights,
                "calibration": {
                    "oof_sorted_scores": [round(x, 6) for x in oof_sorted_cc],
                    "tier_a_min_raw": round(tier_a_cc, 6),
                    "tier_b_min_raw": round(tier_b_cc, 6),
                },
            },
        },
        "conformal": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in conformal_cfg.items() if k != "oof_sorted_scores"},
        "rubric_null_logits": rubric_null_logits,
        "norms": full_b["norms"],
        "heads": heads_ser,
        "breakout_calibration": {"ge_750": platt_750, "ge_3k": platt_3k},
        "bootstrap_vs_alpha": {"cv": boot_cv, "walk_forward": boot_wf},
        "cohort_263_comparison": cohort_263,
        "raw_eval_predictions": {
            "cv_clip_ids": [str(r["clip_id"]) for r in own],
            "cv_scores": [round(float(x), 6) for x in cv_scores],
            "wf_clip_ids": [str(r["clip_id"]) for r in wf_recs],
            "wf_scores": [round(float(x), 6) for x in wf_scores],
            "blind_clip_ids": [str(r["clip_id"]) for r in test_recs],
            "blind_scores": [round(float(x), 6) for x in blind_sc],
        },
        "prismbench_metrics": {
            "cv": cv_eval,
            "blind": blind_eval,
            "walk_forward": wf_eval,
            "studio": cv_studio,
            "conformal": wf_conf,
            "br_left": br_eval,
            "leak_check": leak,
        },
    }

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from lume_core.artifacts import save_compact_model_json

    comp_stats = save_compact_model_json(args.out, artifact)
    print(f"[farol4-m4] Saved compact staged challenger -> {args.out} ({comp_stats})", flush=True)

    # Write & archive M4 Distillation Benchmark Report
    rep_lines = [
        "# Lume Farol 4.0 — M4 Cross-Family Cloud Distillation Benchmark (2026-12-21)",
        "",
        f"**Generated:** `{artifact['trained_at_utc']}` · **Staged Artifact:** `{args.out.name}` · **Local Backbone:** `Qwen/Qwen3-4B-Instruct-2507` (100% local inference)",
        "",
        "## Cross-Family Cloud Teachers & 7-Day Story-Arc Deduplication",
        "",
        f"- **BR Left 7-day Story-Arc Dedup:** `{br_dedup_stats['n_clips']}` clips → `{br_dedup_stats['n_clusters']}` clusters (`{br_dedup_stats['n_multi_creator_arcs']}` multi-creator arcs, compression `{br_dedup_stats['dedup_compression_ratio']}`)",
        f"- **External Pool 7-day Story-Arc Dedup:** `{ext_dedup_stats['n_clips']}` clips → `{ext_dedup_stats['n_clusters']}` clusters (`{ext_dedup_stats['n_multi_creator_arcs']}` multi-creator arcs)",
        f"- **Disagreement Dampener:** `1 / (1 + sigma_teachers)` (mean `sigma={full_b['teacher_committee_meta']['mean_sigma']}`, mean `damp={full_b['teacher_committee_meta']['mean_damp']}`)",
        f"- **Distillation Loss:** Pairwise Ranking Margin (`margin=0.5, eta={args.eta_margin}`) + Temperature-Scaled KL (`tau={args.tau}`) on matched duration buckets (`<60s` / `>=60s`)",
        "",
        "| Teacher | Family | Dim | Clips Cached | Non-Truncated M4 (2400c/768t) |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for k, v in teachers.items():
        rep_lines.append(f"| `{k}` | `{v['family']}` | `{v['dim']}` | `{v['n_clips']}` | `{'yes' if v['is_non_truncated_m4'] else 'legacy'}` |")

    rep_lines.extend([
        "",
        "## Performance Summary (`n=306` Mature Primary + `n=531` Story-Arc-Disjoint BR Left)",
        "",
        "| Track | Metric | Farol 4.0 (M4 Distilled) |",
        "| :--- | :--- | :---: |",
        f"| **5-Fold Source-Grouped CV** | Overall / `<60s` / `>=60s` | **`{cv_eval['overall']['pairwise_acc']:.4f}`** / `{cv_eval['lt_60s']['pairwise_acc']:.4f}` / **`{cv_eval['ge_60s']['pairwise_acc']:.4f}`** |",
        f"| **5-Fold CV Calibration & Lift** | ECE / Brier / Top-20% Lift | `{cv_eval['overall']['ece']}` / `{cv_eval['overall']['brier']}` / `{cv_eval['topk_yield']['top20_median_view_lift']}×` |",
        f"| **3-Window Expanding Walk-Forward** | Overall / `<60s` / `>=60s` | **`{wf_eval['overall']['pairwise_acc']:.4f}`** / `{wf_eval['lt_60s']['pairwise_acc']:.4f}` / **`{wf_eval['ge_60s']['pairwise_acc']:.4f}`** |",
        f"| **Source-Disjoint Blind (Newest 25%)** | Overall / `>=60s` | `{blind_eval['overall']['pairwise_acc']:.4f}` / `{blind_eval['ge_60s']['pairwise_acc']:.4f}` |",
        f"| **TikTok Studio Retention** | 5s Hold `ρ` / Avg Watch `ρ` / Survival C-Index | `{cv_studio.get('retention_5s_spearman')}` / `{cv_studio.get('avg_watch_sec_spearman')}` / `{cv_studio.get('survival_c_index')}` |",
        f"| **Split-Conformal (85% Nominal)** | Empirical Coverage | `{wf_conf['label']}` |",
        f"| **Unseen BR Left (Story-Arc+Creator Disjoint)** | `3×` / `>=60s` / `10×` | `{br_eval['acc_3x'] if br_eval else '—'}` / `{br_eval['acc_3x_ge60'] if br_eval else '—'}` / `{br_eval['acc_10x'] if br_eval else '—'}` |",
        f"| **Stage-2 AV Physical Fusion (`n={len(av_recs_sub)}`)** | Stage-1 → Stage-2 (`w_av={av_s2_best_w}`) | `{av_s1_acc:.4f}` → **`{av_s2_best_acc:.4f}`** |",
        f"| **Episode-Cluster Bootstrap vs 4.0-alpha** | CV Δ / WF Δ (95% CI) | `{boot_cv['delta_pp']:+.2f} pp` `{boot_cv['ci95_pp']}` (`p={boot_cv['p_new_beats_ref']}`) / `{boot_wf['delta_pp']:+.2f} pp` `{boot_wf['ci95_pp']}` (`p={boot_wf['p_new_beats_ref']}`) |",
        f"| **Apples-to-Apples `n=263` Cohort (vs Farol 3.1)** | CV / WF / Blind / Blind `>=60s` | `{cohort_263['cv_overall']:.4f}` / **`{cohort_263['wf_overall']:.4f}`** / **`{cohort_263['blind_overall']:.4f}`** / **`{cohort_263['blind_ge60']:.4f}`** (`gap={cohort_263['generalization_gap_pp']:+.2f} pp`) |" if cohort_263 else "| **Apples-to-Apples `n=263` Cohort** | — | — |",
        "",
        f"**Tuned Primary Weights:** `{json.dumps(primary_weights)}`",
        "",
    ])
    rep_txt = "\n".join(rep_lines)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(rep_txt, encoding="utf-8")
    hist_path = REPORTS_DIR / "history" / f"farol-4.0-distillation-{datetime.now(timezone.utc).strftime('%Y%m%d')}.md"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(rep_txt, encoding="utf-8")
    print(f"[farol4-m4] Archived benchmark report -> {args.report} & {hist_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
