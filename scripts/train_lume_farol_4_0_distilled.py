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
  5. Revision 4.0.2: causal external cutoffs, stacker weights and conformal radii nested inside each training window,
     isotropic embedding kernels, out-of-fold norms, proportional-hazards retention, locally weighted conformal routing.
"""

from __future__ import annotations

import argparse
import itertools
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
    CONFORMAL_SPREAD_HEADS,
    SURPRISAL_FEATURE_NAMES,
)
from prism_bench import (
    DATA_DIR,
    REPORTS_DIR,
    _load_external_transcribed,
    _load_own_mature,
    eval_conformal_calibration,
    eval_studio_retention_track,
    evaluate_model_scores,
    make_matched_protocol,
)
from story_arc_dedup import (
    assign_story_arc_clusters,
    make_story_arc_and_creator_disjoint_kfolds,
    parse_publish_epoch_days,
)
from train_lume_farol_2_3 import fit_platt_calibrator
from train_lume_farol_4_0 import (
    ISO_K_DROPS,
    LAYERS_CACHE,
    RUBRIC_CACHE,
    SURPRISAL_CACHE,
    _bucket_zscore,
    _build_compact_features,
    _build_kernel_view,
    _combine_components,
    _compute_bucket_percentiles,
    _denoised_viral_target,
    _episode_group,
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
    _norm_of,
    _predict_farol4_components,
    _predict_std_ridge,
    _serialize_std_ridge,
    _zscore_with,
    apply_locally_weighted_conformal,
    fit_dual_kernel_ridge_loo,
    fit_locally_weighted_conformal,
    inner_group_folds,
    orthogonal_channel_center,
    predict_dual_kernel_ridge,
    serialize_kernel_model,
    serialize_survival_head,
    serialize_tension_transform,
)
from train_ranker_v1 import build_view_pairs
from train_ranker_v2 import V2_COMMENT_SPARK_11

REVISION = "4.0.2"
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
    isotropic: bool = True,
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

    tr_groups = [_episode_group(r) for r in tr_own]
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
                k_drops=ISO_K_DROPS if isotropic else None,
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
    isotropic: bool = True,
) -> dict[str, Any]:
    k_drops = ISO_K_DROPS if isotropic else None
    base = _fit_farol4_heads(
        tr_recs, layers_map, surp_map, rub_map, studio_map,
        layer_keys=("l70",), metric_mode="cosine", w_lin=1.0,
        sty_feats=V2_COMMENT_SPARK_11, br_state=br_state, isotropic=isotropic,
    )
    y_viral = _denoised_viral_target(tr_recs, studio_map)
    y_bkt = _bucket_zscore(tr_recs, y_viral)

    # 1. Strictly inside-fold Cross-Family Teacher Committee consensus + disagreement dampener
    extra_pool = list(tr_recs) + list(br_recs)
    t_comm = compute_teacher_committee_on_train(
        tr_recs, y_bkt, ext_teacher_kernels, teachers,
        extra_target_recs=extra_pool, ext_pred_cache=ext_pred_cache, isotropic=isotropic,
    )
    t_bar = t_comm["t_bar"]
    sigma = t_comm["sigma"]
    damp = t_comm["damp"]

    # 2. Local 4B Disagreement-Damped Dual-Space Distilled Kernel Student (`head_distill_k`)
    tr_groups = [_episode_group(r) for r in tr_recs]
    xhb_tr = _build_kernel_view(tr_recs, layers_map, ("l70", "hook_l70"))
    y_distill = (1.0 - beta_teacher) * y_bkt + beta_teacher * t_bar
    head_distill_k = fit_dual_kernel_ridge_loo(
        xhb_tr, y_distill, w_lin=0.55, metric_mode="hybrid",
        lambdas=(0.3, 1.0, 3.0, 10.0, 30.0), sample_weights=damp, groups=tr_groups, k_drops=k_drops,
    )

    # 3. Local 4B Pairwise Margin + Temperature-Scaled KL Student (`head_distill_kl`, 100% Block-LOO inputs!)
    xc_tr = _build_compact_features(
        tr_recs, surp_map, rub_map, V2_COMMENT_SPARK_11,
        layers_map=layers_map, use_surp=True, use_rubric=True, use_tension=True, tension_tf=base["tension_tf"],
    )
    v_loo = _zscore_with(base["head_viral"]["loo_preds"], base["norms"]["viral_k"]["mean"], base["norms"]["viral_k"]["std"])
    hb_loo = _zscore_with(base["head_hook_body"]["loo_preds"], base["norms"]["hook_body_k"]["mean"], base["norms"]["hook_body_k"]["std"])
    c_loo = _zscore_with(base["head_compact"]["loo_preds"], base["norms"]["compact"]["mean"], base["norms"]["compact"]["std"])
    dk_loo = head_distill_k["loo_preds"]
    dk_norm = {"mean": float(dk_loo.mean()), "std": max(float(dk_loo.std()), 1e-6)}
    dk_z = _zscore_with(dk_loo, dk_norm["mean"], dk_norm["std"])
    x_kl_tr = np.hstack([np.column_stack([v_loo, hb_loo, c_loo, dk_z]), xc_tr])

    def _fit_kl(idx: list[int]) -> dict[str, Any]:
        return fit_kl_margin_distilled_student(
            x_kl_tr[idx], [tr_recs[i] for i in idx], t_bar=t_bar[idx], sigma=sigma[idx], y_true=y_bkt[idx],
            tau=tau, margin=0.5, eta_margin=eta_margin, l2_reg=25.0,
        )

    head_distill_kl = _fit_kl(list(range(len(tr_recs))))
    p_kl_tr = np.zeros(len(tr_recs), dtype=np.float64)  # episode-grouped out-of-fold, for the norm only
    for f_va in inner_group_folds(tr_groups):
        held = set(f_va)
        p_kl_tr[f_va] = _predict_std_ridge(_fit_kl([i for i in range(len(tr_recs)) if i not in held]), x_kl_tr[f_va])

    # 4. Local 4B Cross-Creator Global Teacher Distilled Kernel (`head_ext_distill_k`, strictly OOF teacher targets!)
    head_ext_distill_k = None
    ext_norm = {"mean": 0.0, "std": 1.0}
    if len(extra_pool) >= 60 and float(np.std(t_comm["extra_ext_t_bar"])) > 1e-4:
        x_ext_4b = _build_kernel_view(extra_pool, layers_map, ("l70",))
        ex_groups = [_episode_group(r) for r in extra_pool]
        head_ext_distill_k = fit_dual_kernel_ridge_loo(
            x_ext_4b, t_comm["extra_ext_t_bar"], w_lin=0.8, metric_mode="hybrid",
            lambdas=(1.0, 3.0, 10.0, 30.0), sample_weights=t_comm["extra_ext_damp"], groups=ex_groups, k_drops=k_drops,
        )
        ext_norm = _norm_of(head_ext_distill_k["loo_preds"][: len(tr_recs)])  # own clips come first in the pool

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
    base["norms"]["distill_kl"] = _norm_of(p_kl_tr)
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
        layers_map=layers_map, use_surp=True, use_rubric=True, use_tension=True, tension_tf=bundle.get("tension_tf"),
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
    comps["head_spread"] = np.std(np.vstack([comps[k] for k in CONFORMAL_SPREAD_HEADS]), axis=0)
    return comps


META_HEADS = ("viral_k", "hook_body_k", "distill_k", "distill_kl", "ext_distill_k", "bateia_core", "survival", "br_gen")


def _meta_weight_grid() -> np.ndarray:
    rows = []
    for w_dk, w_ext, w_kl, w_hb, w_bat, w_surv, w_br in itertools.product(
        (0.18, 0.24, 0.30), (0.16, 0.24, 0.30), (0.0, 0.06, 0.12), (0.0, 0.06), (0.08, 0.14), (0.08, 0.12), (0.10, 0.16),
    ):
        w_v = round(1.0 - w_dk - w_ext - w_kl - w_hb - w_bat - w_surv - w_br, 4)
        if 0.04 <= w_v <= 0.24:
            rows.append((w_v, w_hb, w_dk, w_kl, w_ext, w_bat, w_surv, w_br))
    return np.asarray(rows, dtype=np.float64)


def _pair_win_rate(hi: np.ndarray, lo: np.ndarray, sc: np.ndarray) -> np.ndarray:
    """Share of `(hi, lo)` pairs ordered correctly, per column of `sc [n, m]` (0.5 for ties)."""
    if hi.size == 0:
        return np.full(sc.shape[1], 0.5)
    d = sc[hi] - sc[lo]
    return (d > 0).mean(axis=0) + 0.5 * (d == 0).mean(axis=0)


def _tune_distilled_meta_weights(
    recs: list[dict[str, Any]],
    oof_comps: dict[str, np.ndarray],
    studio_map: dict[str, dict[str, Any]],
    *,
    top_frac: float = 0.05,
    verbose: bool = False,
) -> dict[str, float]:
    """Constrained stacker weights from out-of-fold components of `recs` only.

    Averages the best `top_frac` of the grid instead of taking its single maximum: early walk-forward windows have ~60
    clips, where the argmax of 200+ correlated candidates is mostly noise.
    """
    pairs = build_view_pairs(recs, min_margin=1.10)
    hi = np.array([p[0] for p in pairs], dtype=int)
    lo = np.array([p[1] for p in pairs], dtype=int)
    is60 = np.array(["60" in p[3] and not p[3].startswith("lt") for p in pairs], dtype=bool)

    def _studio(key: str) -> tuple[np.ndarray, np.ndarray]:
        idx, val = [], []
        for i, r in enumerate(recs):
            st = studio_map.get(str(r["clip_id"])) or studio_map.get(str(r.get("folder") or "")) or {}
            if st.get(key) is not None:
                idx.append(i)
                val.append(float(st[key]))
        return np.asarray(idx, dtype=int), np.asarray(val, dtype=np.float64)

    r5_idx, r5_y = _studio("retention_5s_pct")
    aw_idx, aw_y = _studio("avg_watch_sec")
    aw_a, aw_b = np.where(aw_y[:, None] > aw_y[None, :] + 1e-6)
    aw_hi, aw_lo = aw_idx[aw_a], aw_idx[aw_b]

    comps = np.column_stack([oof_comps[h] for h in META_HEADS])
    if verbose:
        for j, h in enumerate(META_HEADS):
            col = comps[:, [j]]
            print(
                f"  [head-oof] {h:13s} | CV={_pair_win_rate(hi, lo, col)[0]:.4f} (ge60={_pair_win_rate(hi[is60], lo[is60], col)[0]:.4f})"
                f" | r5={_fast_spearman(col[r5_idx, 0], r5_y):+.4f} | cidx={_pair_win_rate(aw_hi, aw_lo, col)[0]:.4f}",
                flush=True,
            )

    grid = _meta_weight_grid()
    sc = comps @ grid.T
    acc = _pair_win_rate(hi, lo, sc)
    ge60 = _pair_win_rate(hi[is60], lo[is60], sc)
    ci = _pair_win_rate(aw_hi, aw_lo, sc)
    r5 = np.array([_fast_spearman(sc[r5_idx, j], r5_y) for j in range(sc.shape[1])])
    views = np.array([float((r.get("latest_metrics") or {}).get("views") or 0.0) for r in recs], dtype=np.float64)
    top_k = max(1, int(round(len(recs) * 0.20)))
    lift = np.median(views[np.argsort(sc, axis=0)[-top_k:]], axis=0) / max(float(np.median(views)), 1.0)
    obj = (
        2.2 * acc + 1.2 * ge60 + 0.5 * np.minimum(lift, 2.2) + 0.9 * r5 + 0.9 * ci
        - 4.0 * np.maximum(0.16 - r5, 0.0)
        - 4.0 * np.maximum(0.56 - ci, 0.0)
        - 3.5 * np.maximum(0.725 - ge60, 0.0)
        - 2.5 * np.maximum(1.60 - lift, 0.0)
    )
    n_top = max(1, int(round(len(grid) * top_frac)))
    w = grid[np.argsort(-obj, kind="stable")[:n_top]].mean(axis=0)
    return {h: round(float(v), 5) for h, v in zip(META_HEADS, w / w.sum())}


# ---------------------------------------------------------------------------
# Causal External Context (BR-Left specialist + external teacher kernels per training cutoff)
# ---------------------------------------------------------------------------

def _channel_key(r: dict[str, Any], default: str = "ext") -> str:
    return str(r.get("_channel") or r.get("channel") or r.get("channel_id") or r.get("account") or default).strip().lower()


def filter_external_to_cutoff(recs: list[dict[str, Any]], cutoff_day: float | None) -> list[dict[str, Any]]:
    """Keeps clips published on or before the newest training clip. Undated clips cannot prove it, so they are dropped."""
    if cutoff_day is None:
        return list(recs)
    out = []
    for r in recs:
        day = parse_publish_epoch_days({"published_at": r.get("published_at")})
        if day is not None and day <= cutoff_day:
            out.append(r)
    return out


def _fit_br_kernel(recs: list[dict[str, Any]], layers_map: dict[str, dict[str, np.ndarray]]) -> tuple[dict[str, Any], dict[str, Any]]:
    y = np.array([math.log1p(float(r["latest_metrics"]["views"])) for r in recs], dtype=np.float64)
    chs = [str(r["_channel"]) for r in recs]
    xc, yc, eb = orthogonal_channel_center(_build_kernel_view(recs, layers_map, ("l70",)), y, chs, prior_strength=4.0)
    km = fit_dual_kernel_ridge_loo(
        xc, yc, w_lin=1.0, metric_mode="cosine", lambdas=(0.3, 1.0, 3.0, 10.0, 30.0),
        groups=chs, x_center=np.asarray(eb.pop("global_x_mu"), dtype=np.float64),
    )
    return km, eb


def build_external_context(
    cutoff_day: float | None,
    *,
    own: list[dict[str, Any]],
    br_recs: list[dict[str, Any]],
    ext_pool: list[dict[str, Any]],
    arc_of: dict[str, str],
    layers_map: dict[str, dict[str, np.ndarray]],
    teachers: dict[str, dict[str, Any]],
    seed: int = 42,
) -> dict[str, Any]:
    """Everything fitted on other creators' clips, using only clips published up to `cutoff_day` (`None`: all)."""
    br = filter_external_to_cutoff(br_recs, cutoff_day)
    ext = filter_external_to_cutoff(ext_pool, cutoff_day)
    br_arcs = [arc_of[str(r["clip_id"])] for r in br]

    br_state = None
    br_oof = np.zeros(len(br), dtype=np.float64)
    if len(br) >= 40:
        for tr_i, va_i in make_story_arc_and_creator_disjoint_kfolds(br, br_arcs, k=5, seed=seed):
            if va_i:
                km_f, _ = _fit_br_kernel([br[i] for i in tr_i], layers_map)
                br_oof[va_i] = predict_dual_kernel_ridge(km_f, _build_kernel_view([br[i] for i in va_i], layers_map, ("l70",)))
        km, eb = _fit_br_kernel(br, layers_map)
        # Unseen-creator OOF predictions go through the same global centering as an own clip does at inference.
        br_state = {"layer_keys": ["l70"], "kernel": km, "eb_meta": eb, "norm": _norm_of(br_oof)}

    # One clip per (channel, story arc), chosen after the cutoff so a later repost cannot displace an earlier clip
    seen: set[tuple[str, str]] = set()
    ext_dedup = []
    for r in ext:
        key = (_channel_key(r), arc_of[str(r["clip_id"])])
        if key not in seen:
            seen.add(key)
            ext_dedup.append(r)
    kernels = {}
    for tkey, tinfo in teachers.items():
        ek = _fit_external_teacher_kernel(ext_dedup, tinfo["map"], prior_strength=4.0)
        if ek is not None:
            kernels[tkey] = ek
    pred_cache = precompute_external_teacher_predictions(
        own + br, kernels, teachers, br_recs=br, br_clusters=br_arcs, ext_dedup_recs=ext_dedup, seed=seed,
    )
    print(
        f"[farol4-m4] external context cutoff={'all' if cutoff_day is None else round(cutoff_day, 2)}: br_left={len(br)} ext={len(ext)}"
        f" (deduped {len(ext_dedup)}) teachers={ {k: len(v['alpha']) for k, v in kernels.items()} }",
        flush=True,
    )
    return {"br_recs": br, "br_oof": br_oof, "br_state": br_state, "kernels": kernels, "pred_cache": pred_cache, "n_ext": len(ext)}


def conformal_routing_report(
    recs: list[dict[str, Any]],
    scores: np.ndarray,
    intervals: list[tuple[float, float]],
    targets: np.ndarray,
    routes: list[str],
) -> dict[str, Any]:
    """Coverage, realized percentile and within-route pair accuracy per route and duration bucket."""
    ge = np.array([float(r.get("duration_sec") or 0.0) >= 60.0 for r in recs], dtype=bool)
    arr = np.asarray(intervals, dtype=np.float64)
    hit = (targets >= arr[:, 0]) & (targets <= arr[:, 1])
    out: dict[str, Any] = {}
    for bucket, bmask in (("all", np.ones(len(recs), dtype=bool)), ("lt60", ~ge), ("ge60", ge)):
        rows = {}
        for route in ("exploit", "explore", "reject"):
            idx = np.where(bmask & np.array([x == route for x in routes], dtype=bool))[0]
            if idx.size == 0:
                rows[route] = {"n": 0}
                continue
            pairs = build_view_pairs([recs[i] for i in idx], min_margin=1.10)
            rows[route] = {
                "n": int(idx.size),
                "coverage": round(float(hit[idx].mean()), 4),
                "mean_width": round(float((arr[idx, 1] - arr[idx, 0]).mean()), 4),
                "mean_actual_percentile": round(float(targets[idx].mean()), 4),
                "pairwise_acc": round(_fast_pairwise_acc(pairs, scores[idx])[0], 4) if len(pairs) >= 10 else None,
                "n_pairs": len(pairs),
            }
        out[bucket] = rows
    return out


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Train & stage Lume Farol 4.0 (Cross-Family Cloud Distilled).")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--beta-teacher", type=float, default=0.45)
    ap.add_argument("--tau", type=float, default=1.5)
    ap.add_argument("--eta-margin", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-isotropic", action="store_true", help="Ablation: raw embeddings, no mean/top-PC removal.")
    ap.add_argument("--no-ext-cutoff", action="store_true", help="Ablation: let WF/Blind external fits see future clips.")
    ap.add_argument("--exclude-external", type=Path, default=None, help="Ablation: file with external clip_ids to drop, one per line.")
    ap.add_argument("--eval-only", action="store_true", help="Ablation: write raw predictions and metrics to --out, skip the production fit and report.")
    args = ap.parse_args()
    isotropic = not args.no_isotropic
    if args.eval_only and args.out == DEFAULT_OUT:
        ap.error("--eval-only needs its own --out, or it would replace the staged challenger")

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

    protocol = make_matched_protocol([r for r in _load_own_mature() if str(r["clip_id"]) in layers_map])
    own = protocol["records"]
    own_id_set = {str(r["clip_id"]) for r in own}
    dropped = set(args.exclude_external.read_text(encoding="utf-8").split()) if args.exclude_external else set()
    br_all = [r for r in _load_br_left_aligned(layers_map, surp_map, rub_map) if str(r["clip_id"]) not in own_id_set | dropped]
    ext_pool: list[dict[str, Any]] = []
    seen_ext: set[str] = set()
    for r in br_all + _load_external_transcribed():
        cid = str(r.get("clip_id") or "")
        if cid and cid not in own_id_set and cid not in seen_ext and cid not in dropped:
            seen_ext.add(cid)
            ext_pool.append(r)

    # 1. 7-day story arcs over own + external together: an external clip about the same event as an own clip is dropped from
    #    every fit, which covers all CV folds, WF windows and the blind split at once.
    joint = own + ext_pool
    joint_emb = None
    m_map = (teachers.get("muse_30b") or {}).get("map") or {}
    if all(str(r["clip_id"]) in m_map for r in joint):
        joint_emb = np.vstack([m_map[str(r["clip_id"])] for r in joint])
    arcs, _ = assign_story_arc_clusters(joint, embeddings=joint_emb, window_days=7.0)
    arc_of = {str(r["clip_id"]): a for r, a in zip(joint, arcs)}
    own_arcs = {arc_of[c] for c in own_id_set}
    shared_arc_ids = {str(r["clip_id"]) for r in ext_pool if arc_of[str(r["clip_id"])] in own_arcs}
    ext_pool = [r for r in ext_pool if str(r["clip_id"]) not in shared_arc_ids]
    br_recs = [r for r in br_all if str(r["clip_id"]) not in shared_arc_ids]

    def _arc_stats(recs: list[dict[str, Any]]) -> dict[str, Any]:
        members: dict[str, set[str]] = {}
        for r in recs:
            members.setdefault(arc_of[str(r["clip_id"])], set()).add(_channel_key(r))
        return {
            "n_clips": len(recs),
            "n_clusters": len(members),
            "n_multi_creator_arcs": sum(len(m) > 1 for m in members.values()),
            "dedup_compression_ratio": round(len(members) / max(1, len(recs)), 4),
        }

    br_dedup_stats, ext_dedup_stats = _arc_stats(br_recs), _arc_stats(ext_pool)
    print(
        f"[farol4-m4] own={len(own)} | br_left={len(br_recs)} | ext_pool={len(ext_pool)} | dropped for sharing a story arc with own clips={len(shared_arc_ids)}"
        f" | BR-Left arcs={br_dedup_stats} | Ext arcs={ext_dedup_stats}",
        flush=True,
    )
    for k, info in teachers.items():
        own_c = sum(1 for r in own if str(r["clip_id"]) in info["map"])
        print(f"  [teacher] {k:14s} ({info['family']}) | file={info['path']} | dim={info['dim']} | own={own_c}/{len(own)}", flush=True)

    # 2. External context per causal cutoff (only a few distinct cutoffs, so cache by day)
    ctx_cache: dict[tuple[str, ...], dict[str, Any]] = {}

    def _ctx(train: list[dict[str, Any]] | None) -> dict[str, Any]:
        cutoff = None
        if train is not None and not args.no_ext_cutoff:
            cutoff = max(d for d in (parse_publish_epoch_days({"published_at": r.get("published_at")}) for r in train) if d is not None)
        key = tuple(str(r["clip_id"]) for r in filter_external_to_cutoff(ext_pool, cutoff))
        if key not in ctx_cache:
            ctx_cache[key] = build_external_context(
                cutoff, own=own, br_recs=br_recs, ext_pool=ext_pool, arc_of=arc_of,
                layers_map=layers_map, teachers=teachers, seed=args.seed,
            )
        return ctx_cache[key]

    def _fit(tr: list[dict[str, Any]], ctx: dict[str, Any]) -> dict[str, Any]:
        return _fit_farol4_distilled_bundle(
            tr, layers_map, surp_map, rub_map, studio_map,
            teachers, ctx["kernels"], ctx["br_recs"], av_map,
            br_state=ctx["br_state"], ext_pred_cache=ctx["pred_cache"],
            beta_teacher=args.beta_teacher, tau=args.tau, eta_margin=args.eta_margin, isotropic=isotropic,
        )

    def _predict(bundle: dict[str, Any], recs: list[dict[str, Any]], av: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
        return _predict_farol4_distilled_components(bundle, recs, layers_map, surp_map, rub_map, av_map=av)

    def _oof(recs: list[dict[str, Any]], folds: list[tuple[list[int], list[int]]], ctx: dict[str, Any], av: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for tr_i, va_i in folds:
            comps = _predict(_fit([recs[i] for i in tr_i], ctx), [recs[i] for i in va_i], av)
            for k, v in comps.items():
                out.setdefault(k, np.zeros(len(recs), dtype=np.float64))[va_i] = v
        return out

    def _ge60(recs: list[dict[str, Any]]) -> np.ndarray:
        return np.array([float(r.get("duration_sec") or 0.0) >= 60.0 for r in recs], dtype=bool)

    def _calibrate(recs: list[dict[str, Any]], oof: dict[str, np.ndarray], weights: dict[str, float]) -> dict[str, Any]:
        return fit_locally_weighted_conformal(
            _combine_components(oof, weights), _compute_bucket_percentiles(recs), oof, _ge60(recs), [_episode_group(r) for r in recs],
        )

    def _nested_window(tr: list[dict[str, Any]], va: list[dict[str, Any]]) -> dict[str, Any]:
        """Scores `va` with heads, stacker weights and conformal radii that all come from `tr` alone."""
        ctx = _ctx(tr)
        inner = [([i for i in range(len(tr)) if i not in set(f)], f) for f in inner_group_folds([_episode_group(r) for r in tr])]
        oof = _oof(tr, inner, ctx)
        weights = _tune_distilled_meta_weights(tr, oof, studio_map)
        conf = _calibrate(tr, oof, weights)
        comps = _predict(_fit(tr, ctx), va)
        scores = _combine_components(comps, weights)
        _, intervals, routes = apply_locally_weighted_conformal(conf, scores, comps, _ge60(va))
        return {"scores": scores, "comps": comps, "weights": weights, "intervals": intervals, "routes": routes, "targets": _compute_bucket_percentiles(va)}

    # 3. 5-Fold episode-grouped CV. Each fold is scored with stacker weights tuned on the other four folds.
    ctx_full = _ctx(None)
    folds = protocol["cv_folds"]
    oof_comps = _oof(own, folds, ctx_full, av_map)
    cv_scores = np.zeros(len(own), dtype=np.float64)
    fold_weights = []
    for tr_i, va_i in folds:
        w_f = _tune_distilled_meta_weights([own[i] for i in tr_i], {k: v[tr_i] for k, v in oof_comps.items()}, studio_map)
        fold_weights.append(w_f)
        cv_scores[va_i] = _combine_components({k: v[va_i] for k, v in oof_comps.items()}, w_f)
    primary_weights = _tune_distilled_meta_weights(own, oof_comps, studio_map, verbose=True)
    cv_eval = evaluate_model_scores(own, cv_scores)
    cv_studio = eval_studio_retention_track(own, cv_scores, studio_map)
    print(
        f"[farol4-m4] 5-Fold CV (nested weights): acc={cv_eval['overall']['pairwise_acc']:.4f} | >=60s={cv_eval['ge_60s']['pairwise_acc']:.4f} | studio={cv_studio}\n"
        f"[farol4-m4] Production weights: {primary_weights}",
        flush=True,
    )

    # 4. 3-window walk-forward and blind temporal hold-out, fully nested and causal
    wf_recs: list[dict[str, Any]] = []
    wf_parts = []
    for sp in protocol["wf_splits"]:
        wf_parts.append(_nested_window(sp["train"], sp["val"]))
        wf_recs.extend(sp["val"])
    wf_scores = np.concatenate([p["scores"] for p in wf_parts])
    wf_targets = np.concatenate([p["targets"] for p in wf_parts])
    wf_intervals = [iv for p in wf_parts for iv in p["intervals"]]
    wf_eval = evaluate_model_scores(wf_recs, wf_scores)
    wf_conf = eval_conformal_calibration(wf_recs, wf_scores, wf_intervals, targets=wf_targets, nominal_coverage=0.85)
    wf_conf["routing"] = conformal_routing_report(wf_recs, wf_scores, wf_intervals, wf_targets, [x for p in wf_parts for x in p["routes"]])
    test_recs = protocol["blind"]["val"]
    blind = _nested_window(protocol["blind"]["train"], test_recs)
    blind_sc = blind["scores"]
    blind_eval = evaluate_model_scores(test_recs, blind_sc)
    br_eval = _eval_br_channel_disjoint(ctx_full["br_recs"], ctx_full["br_oof"], min_ratio=3.0) if ctx_full["br_state"] else None
    print(
        f"[farol4-m4] WF 3-win: acc={wf_eval['overall']['pairwise_acc']:.4f} (ge60={wf_eval['ge_60s']['pairwise_acc']:.4f})"
        f" | blind={blind_eval['overall']['pairwise_acc']:.4f} (ge60={blind_eval['ge_60s']['pairwise_acc']:.4f})"
        f" | conformal={wf_conf['label']} | BR-Left={br_eval}\n[farol4-m4] routing={json.dumps(wf_conf['routing'])}",
        flush=True,
    )

    raw_eval_predictions = {
        "cv_clip_ids": [str(r["clip_id"]) for r in own],
        "cv_scores": [round(float(x), 6) for x in cv_scores],
        "wf_clip_ids": [str(r["clip_id"]) for r in wf_recs],
        "wf_scores": [round(float(x), 6) for x in wf_scores],
        "blind_clip_ids": [str(r["clip_id"]) for r in test_recs],
        "blind_scores": [round(float(x), 6) for x in blind_sc],
    }
    metrics = {
        "cv": cv_eval,
        "blind": blind_eval,
        "walk_forward": wf_eval,
        "studio": cv_studio,
        "conformal": wf_conf,
        "br_left": br_eval,
        "leak_check": protocol["blind"]["leak_check"],
    }
    if args.eval_only:
        args.out.write_text(json.dumps({"model_version": args.out.stem, "raw_eval_predictions": raw_eval_predictions, "prismbench_metrics": metrics}), encoding="utf-8")
        print(f"[farol4-m4] eval-only predictions -> {args.out}", flush=True)
        return 0

    # 5. Stage-2 audiovisual fusion weight: chosen on the other folds, so the reported lift is not the best of a grid
    av_has = np.array([str(r["clip_id"]) in av_map or str(r.get("folder") or "") in av_map for r in own], dtype=bool)
    av_grid = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)

    def _av_weight(idx: np.ndarray) -> float:
        sub_pairs = build_view_pairs([own[i] for i in idx], min_margin=1.10)
        return max(av_grid, key=lambda w: _fast_pairwise_acc(sub_pairs, (1.0 - w) * cv_scores[idx] + w * oof_comps["av_physical"][idx])[0])

    av_idx = np.where(av_has)[0]
    av_s1_acc = av_s2_acc = 0.5
    av_w = 0.0
    if av_idx.size >= 20:
        fused = cv_scores.copy()
        for _tr_i, va_i in folds:
            va_av = np.intersect1d(va_i, av_idx)
            w = _av_weight(np.setdiff1d(av_idx, va_av))
            fused[va_av] = (1.0 - w) * cv_scores[va_av] + w * oof_comps["av_physical"][va_av]
        av_pairs = build_view_pairs([own[i] for i in av_idx], min_margin=1.10)
        av_s1_acc = _fast_pairwise_acc(av_pairs, cv_scores[av_idx])[0]
        av_s2_acc = _fast_pairwise_acc(av_pairs, fused[av_idx])[0]
        av_w = _av_weight(av_idx) if av_s2_acc > av_s1_acc else 0.0
    print(f"[farol4-m4] Stage-2 AV fusion (n={av_idx.size}, nested): {av_s1_acc:.4f} -> {av_s2_acc:.4f} (w_av={av_w})", flush=True)

    # 6. Production fit on all own clips. Calibration uses out-of-fold scores under the production weights.
    full_b = _fit(own, ctx_full)
    conformal_cfg = _calibrate(own, oof_comps, primary_weights)
    prod_oof = _combine_components(oof_comps, primary_weights)
    full_views = np.array([float((r.get("latest_metrics") or {}).get("views") or 0.0) for r in own], dtype=np.float64)
    platt = {}
    for name, cut in (("ge_750", 750), ("ge_3k", 3000)):
        y_cut = (full_views >= cut).astype(np.int32)
        platt[name] = fit_platt_calibrator(prod_oof, y_cut) if int(y_cut.sum()) >= 5 else None

    content_only_weights = dict(primary_weights)
    content_only_weights["bateia_core"] = primary_weights["bateia_core"] * 0.4
    s_co = sum(content_only_weights.values())
    profile_weights = {
        "primary": primary_weights,
        "content_only": {k: round(v / s_co, 5) for k, v in content_only_weights.items()},
        "cross_creator": {"br_gen": 0.40, "ext_distill_k": 0.30, "distill_k": 0.15, "viral_k": 0.10, "survival": 0.05},
    }
    profiles = {}
    for name, w in profile_weights.items():
        sc = _combine_components(oof_comps, w)
        profiles[name] = {
            "blend_weights": w,
            "calibration": {
                "oof_sorted_scores": sorted(round(float(x), 6) for x in sc),
                "tier_a_min_raw": round(float(np.quantile(sc, 0.70)), 6),
                "tier_b_min_raw": round(float(np.quantile(sc, 0.40)), 6),
            },
        }

    hb = full_b["head_bateia"]
    heads_ser: dict[str, Any] = {
        "viral_kernel": serialize_kernel_model(full_b["head_viral"]),
        "hook_body_kernel": serialize_kernel_model(full_b["head_hook_body"]),
        "compact_ridge": _serialize_std_ridge(full_b["head_compact"]),
        "distill_kernel": serialize_kernel_model(full_b["head_distill_k"]),
        "distill_kl_ridge": _serialize_std_ridge(full_b["head_distill_kl"]),
        "bateia_core": {
            "feature_names": hb["feature_names"],
            **{k: [round(float(v), 8) for v in hb[k]] for k in ("medians", "means", "stds", "weights")},
        },
    }
    if full_b.get("head_ext_distill_k") is not None:
        heads_ser["ext_distill_kernel"] = serialize_kernel_model(full_b["head_ext_distill_k"])
        heads_ser["ext_distill_meta"] = {"layer_keys": ["l70"]}
    if full_b.get("head_av_physical") is not None:
        heads_ser["av_physical_ridge"] = _serialize_std_ridge(full_b["head_av_physical"])
        heads_ser["av_physical_meta"] = {
            "feature_names": list(AV_PHYSICAL_12),
            "stage2_blend_weight": float(av_w),
            "stage1_acc_on_av_subset": round(av_s1_acc, 4),
            "stage2_acc_on_av_subset": round(av_s2_acc, 4),
            "n_av_clips": int(av_idx.size),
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
    br_state = ctx_full["br_state"]
    if br_state is not None:
        heads_ser["br_left_specialist"] = {**br_state, "kernel": serialize_kernel_model(br_state["kernel"])}

    artifact = {
        "model_version": "lume-farol-4.0",
        "revision": REVISION,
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
        "tension_transform": serialize_tension_transform(full_b["tension_tf"]),
        "distillation_config": {
            "beta_teacher": float(args.beta_teacher),
            "tau": float(args.tau),
            "eta_margin": float(args.eta_margin),
            "disagreement_dampener": "1 / (1 + sigma_teachers)",
            "teachers": {k: {f: v[f] for f in ("family", "dim", "n_clips", "is_non_truncated_m4")} for k, v in teachers.items()},
            "story_arc_dedup_br_left": br_dedup_stats,
            "story_arc_dedup_ext_pool": ext_dedup_stats,
            "ext_dropped_shared_story_arc": len(shared_arc_ids),
            "committee_meta": full_b["teacher_committee_meta"],
        },
        "evaluation_protocol": {
            "meta_weights": "nested: tuned inside each WF/Blind training window, leave-fold-out for CV",
            "external_cutoff": "none (ablation)" if args.no_ext_cutoff else "published_at <= newest training clip, per WF window and Blind",
            "isotropic_transform": isotropic,
            "cv_fold_weights": fold_weights,
            "wf_window_weights": [p["weights"] for p in wf_parts],
            "blind_weights": blind["weights"],
        },
        "profiles": profiles,
        "conformal": {k: v for k, v in conformal_cfg.items() if k != "oof_sorted_scores"},
        "rubric_null_logits": rubric_null_logits,
        "norms": full_b["norms"],
        "heads": heads_ser,
        "breakout_calibration": platt,
        "raw_eval_predictions": raw_eval_predictions,
        "prismbench_metrics": metrics,
    }

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from lume_core.artifacts import save_compact_model_json

    comp_stats = save_compact_model_json(args.out, artifact)
    print(f"[farol4-m4] Saved compact staged challenger -> {args.out} ({comp_stats})", flush=True)

    def _p(ev: dict[str, Any], key: str = "overall") -> str:
        v = ev[key]["pairwise_acc"]
        return f"{v:.4f}" if v is not None else "—"

    now = datetime.now(timezone.utc)
    rep_lines = [
        f"# Lume Farol {REVISION} — Staged Challenger Benchmark ({now.strftime('%Y-%m-%d')})",
        "",
        f"**Generated:** `{artifact['trained_at_utc']}` · **Staged artifact:** `{args.out.name}` · **Backbone:** `Qwen/Qwen3-4B-Instruct-2507` (local inference)",
        "",
        "Every walk-forward window and the blind split tunes its stacker weights and conformal radii inside its own training clips, and fits "
        "external creators' clips only up to its newest training clip. Head-to-head numbers against the champion come from "
        "`prism_bench.py --challenger`.",
        "",
        "| Track | Metric | Value |",
        "| :--- | :--- | :---: |",
        f"| 5-fold episode-grouped CV (`n={len(own)}`) | Overall / `<60s` / `>=60s` | `{_p(cv_eval)}` / `{_p(cv_eval, 'lt_60s')}` / `{_p(cv_eval, 'ge_60s')}` |",
        f"| CV calibration & lift | ECE / Brier / top-20% lift | `{cv_eval['overall']['ece']}` / `{cv_eval['overall']['brier']}` / `{cv_eval['topk_yield']['top20_median_view_lift']}×` |",
        f"| 3-window walk-forward (`n={len(wf_recs)}`) | Overall / `<60s` / `>=60s` | `{_p(wf_eval)}` / `{_p(wf_eval, 'lt_60s')}` / `{_p(wf_eval, 'ge_60s')}` |",
        f"| Blind newest 25% (`n={len(test_recs)}`) | Overall / `>=60s` | `{_p(blind_eval)}` / `{_p(blind_eval, 'ge_60s')}` |",
        f"| TikTok Studio | 5s hold `ρ` / avg watch `ρ` / C-index | `{cv_studio.get('retention_5s_spearman')}` / `{cv_studio.get('avg_watch_sec_spearman')}` / `{cv_studio.get('survival_c_index')}` |",
        f"| Locally weighted conformal (85% nominal) | Walk-forward coverage | `{wf_conf['label']}` |",
        f"| Unseen BR Left (story-arc + creator disjoint) | `3×` / `>=60s` / `10×` | `{(br_eval or {}).get('acc_3x')}` / `{(br_eval or {}).get('acc_3x_ge60')}` / `{(br_eval or {}).get('acc_10x')}` |",
        f"| Stage-2 AV fusion (`n={av_idx.size}`, nested) | Stage 1 → Stage 2 (`w_av={av_w}`) | `{av_s1_acc:.4f}` → `{av_s2_acc:.4f}` |",
        "",
        "## Walk-forward routing",
        "",
        "| Bucket | Route | n | Coverage | Mean width | Mean actual percentile | Pair accuracy (pairs) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for bucket, rows in wf_conf["routing"].items():
        for route, v in rows.items():
            if v["n"]:
                rep_lines.append(f"| `{bucket}` | `{route}` | {v['n']} | {v['coverage']} | {v['mean_width']} | {v['mean_actual_percentile']} | {v['pairwise_acc']} ({v['n_pairs']}) |")
    rep_lines += ["", f"**Production weights:** `{json.dumps(primary_weights)}`", ""]
    rep_txt = "\n".join(rep_lines)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(rep_txt, encoding="utf-8")
    print(f"[farol4-m4] Benchmark report -> {args.report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
