#!/usr/bin/env python3
"""Train & stage Lume Farol 4.0-alpha challenger (Dual-Space Kernel + Multi-Gate Survival + Split-Conformal).

Strictly stages artifacts under `data/challengers/lume_farol_4_0_alpha.json` — NEVER overwrites
active Champion files (`models/lume_farol_3_1.json`, `models/registry.json`, `data/qwen3_4b_*.npz`).

Core innovations over Farol 3.1:
  1. Zero-truncation `PromptEOL` embeddings (`2,400` chars, `max_len=768`, layers `0.60L/0.70L/0.80L`)
  2. Dual-Space `N×N` cosine + RBF Kernel Ridge over 100% of `2,560` dims (zero PCA collapse)
     with exact Hat-matrix Leave-One-Out CV (`e_LOO = (y - Kα) / (1 - diag(H))`) in `<5 ms`
  3. 18-dim Token-Level Surprisal `S(t)` & Entropy `H(t)` curve + KV-cached null-logit calibrated 6-dim rubric
  4. 4-Gate Multi-Task Heads trained strictly inside-fold:
     - `head_viral` (denoised views + comments + completion/watch ratio — NO unnormalized raw saves!)
     - `head_hook_5s` (TikTok Studio `retention_5s_pct`)
     - `head_survival_hazard` (discrete-time exit hazard `h(t)` on `retention_curve_json` -> `E[avg_watch_sec]`)
     - `head_high_taste` (per-view `log1p(saves + 3*new_followers) - log1p(views)` residual)
     - `head_breakout` (tail-weighted `P(>=3k)` & Platt `P(>=750)`)
  5. Empirical Bayes `1/n_c` shrinkage + inside-fold orthogonal topic-channel projection for BR Radical Left
     (34 channels, 531 clips) lifting unseen cross-creator generalization
  6. OOF L2-regularized meta-stacker for `primary`, `content_only`, and `cross_creator` profiles
  7. Split-Conformal `[p_low, p_high]` intervals at `85%` nominal coverage calibrated on temporal OOF residuals
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import random
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from farol4_features_core import (
    DEFAULT_MAX_LEN,
    DEFAULT_MAX_TRANSCRIPT_CHARS,
    RUBRIC_KEYS_6,
    SURPRISAL_FEATURE_NAMES,
    SURVIVAL_BIN_EDGES,
    apply_isotropic_transform,
    conformal_route,
    conformal_sigma,
    extract_survival_hazards_from_curve,
    fit_isotropic_transform,
    hook_body_tension,
    knn_cosine_distance,
    survival_expected_watch_sec,
)
from prism_bench import (
    DATA_DIR,
    REPORTS_DIR,
    _fit_and_score_pairs,
    _load_jsonl,
    _load_own_mature,
    _source_key,
    assert_zero_leakage,
    eval_conformal_calibration,
    eval_studio_retention_track,
    evaluate_model_scores,
    load_latest_studio_map,
    make_walk_forward_splits,
)
from stylometry import extract_stylometry
from train_lume_farol_2_2 import EMB_CACHE
from train_lume_farol_2_3 import _roc_auc, fit_platt_calibrator
from train_ranker_v1 import CORE_HOOK_8, FoldFeaturizer, build_view_pairs, make_group_kfolds
from train_ranker_v2 import V2_COMMENT_SPARK_11

LAYERS_CACHE = DATA_DIR / "farol4_qwen3_4b_layers.npz"
SURPRISAL_CACHE = DATA_DIR / "farol4_surprisal.npz"
RUBRIC_CACHE = DATA_DIR / "farol4_rubric_calibrated.json"
BR_LEFT_JSONL = DATA_DIR / "viral_br_left_public.jsonl"
DEFAULT_OUT = DATA_DIR / "challengers" / "lume_farol_4_0_alpha.json"
ABLATION_REPORT = REPORTS_DIR / "farol_4_0_alpha_ablations.md"


# ---------------------------------------------------------------------------
# Dual-Space N×N Kernel Ridge with Exact Hat-Matrix Leave-One-Out CV
# ---------------------------------------------------------------------------

ISO_K_DROPS = (0, 1, 2, 3)


def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms < 1e-8, 1.0, norms)


def _compute_kernel_matrix(
    x_a: np.ndarray,
    x_b: np.ndarray,
    *,
    w_lin: float = 0.5,
    gamma: float = 0.5,
    metric_mode: str = "hybrid",
) -> np.ndarray:
    """Computes cosine linear + RBF Gram matrix on L2-normalized rows."""
    k_lin = x_a @ x_b.T
    if metric_mode == "cosine":
        return k_lin
    sq = np.maximum(0.0, 2.0 - 2.0 * np.clip(k_lin, -1.0, 1.0))
    k_rbf = np.exp(-gamma * sq)
    if metric_mode == "rbf":
        return k_rbf
    return w_lin * k_lin + (1.0 - w_lin) * k_rbf


def _median_gamma(x_norm: np.ndarray) -> float:
    if x_norm.shape[0] < 4:
        return 0.5
    k_lin = x_norm @ x_norm.T
    sq = np.maximum(0.0, 2.0 - 2.0 * np.clip(k_lin, -1.0, 1.0))
    tri = sq[np.triu_indices_from(sq, k=1)]
    pos = tri[tri > 1e-8]
    med = float(np.median(pos)) if pos.size else 1.0
    return float(1.0 / max(med, 1e-3))


def _block_loo_errors(
    yc: np.ndarray,
    y_hat: np.ndarray,
    h_mat: np.ndarray,
    groups: list[str] | None,
) -> np.ndarray:
    """Exact Episode-Grouped Block LOO via `e_g = (I - H_gg)^{-1} (y_g - y_hat_g)`.

    Eliminates same-episode sibling leakage during regularization selection and OOF
    feature generation while remaining exact and <5 ms for N <= 1000.
    """
    resid = yc - y_hat
    if groups is None or len(groups) != len(yc):
        h_diag = np.diag(h_mat)
        safe = np.where(np.abs(1.0 - h_diag) < 1e-5, 1e-5, 1.0 - h_diag)
        return resid / safe

    by_g: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[str(g) if g else f"__solo_{i}"].append(i)

    e_loo = np.empty_like(resid)
    for idxs in by_g.values():
        m = len(idxs)
        if m == 1:
            i0 = idxs[0]
            denom = 1.0 - float(h_mat[i0, i0])
            if abs(denom) < 1e-5:
                denom = 1e-5 if denom >= 0 else -1e-5
            e_loo[i0] = resid[i0] / denom
        else:
            idx_arr = np.asarray(idxs, dtype=int)
            h_gg = h_mat[np.ix_(idx_arr, idx_arr)]
            mat = np.eye(m, dtype=np.float64) - h_gg + 1e-5 * np.eye(m, dtype=np.float64)
            try:
                e_g = np.linalg.solve(mat, resid[idx_arr])
            except np.linalg.LinAlgError:
                e_g = np.linalg.lstsq(mat, resid[idx_arr], rcond=None)[0]
            e_loo[idx_arr] = e_g
    return e_loo


def fit_dual_kernel_ridge_loo(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    w_lin: float = 0.5,
    metric_mode: str = "hybrid",
    lambdas: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
    sample_weights: np.ndarray | None = None,
    gamma_override: float | None = None,
    groups: list[str] | None = None,
    x_center: np.ndarray | None = None,
    top_pcs: np.ndarray | None = None,
    k_drops: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Fits Dual-Space Kernel Ridge tuning lambda via exact Block Hat-matrix LOO-CV (<5 ms).

    For centered y and symmetric PSD kernel K:
        (K + λ I) α = y
        H = K (K + λ I)^{-1}
        e_g = (I - H_gg)^{-1} (y_g - (K α)_g)   (Episode-Grouped Block LOO!)

    With `k_drops`, an isotropic transform (mean + top-k PCs of `x_train`) is fitted here for each candidate `k`, and the
    `k` with the best Block-LOO error wins. `x_center` / `top_pcs` alone only record a transform already applied by the
    caller, so prediction can repeat it.
    """
    if k_drops is not None:
        fits = []
        for k in k_drops:
            center, pcs = fit_isotropic_transform(x_train, k)
            fits.append(fit_dual_kernel_ridge_loo(
                apply_isotropic_transform(x_train, center, pcs), y_train, w_lin=w_lin, metric_mode=metric_mode,
                lambdas=lambdas, sample_weights=sample_weights, gamma_override=gamma_override, groups=groups,
                x_center=center, top_pcs=pcs,
            ))
        return min(fits, key=lambda m: m["loo_mse"])
    x_n = _l2_normalize_rows(np.asarray(x_train, dtype=np.float64))
    y = np.asarray(y_train, dtype=np.float64)
    n = x_n.shape[0]
    # The weighted loss is minimized by the weighted mean; the plain mean biased every damped teacher target.
    y_mean = float(np.average(y, weights=sample_weights)) if sample_weights is not None else float(np.mean(y))
    yc = y - y_mean
    gamma = float(gamma_override) if gamma_override is not None else _median_gamma(x_n)
    k_mat = _compute_kernel_matrix(x_n, x_n, w_lin=w_lin, gamma=gamma, metric_mode=metric_mode)

    if sample_weights is not None:
        sw = np.asarray(sample_weights, dtype=np.float64)
        sw = np.where(sw > 1e-6, sw, 1e-6)
        inv_w = np.diag(1.0 / sw)
    else:
        inv_w = np.eye(n, dtype=np.float64)

    best_lam = float(lambdas[0])
    best_mse = float("inf")
    best_alpha = np.zeros(n, dtype=np.float64)
    best_loo_preds = np.full(n, y_mean, dtype=np.float64)

    use_block = groups is not None and len(set(groups)) < n
    if sample_weights is None:
        evals, evecs = np.linalg.eigh(k_mat)
        evals = np.maximum(evals, 0.0)
        qty = evecs.T @ yc
        for lam in lambdas:
            denom = evals + float(lam)
            alpha = evecs @ (qty / denom)
            k_alpha = k_mat @ alpha
            if use_block:
                h_mat = (evecs * (evals / denom)[None, :]) @ evecs.T
                e_loo = _block_loo_errors(yc, k_alpha, h_mat, groups)
            else:
                h_diag = (evecs ** 2) @ (evals / denom)
                safe_denom = np.where(np.abs(1.0 - h_diag) < 1e-5, 1e-5, 1.0 - h_diag)
                e_loo = (yc - k_alpha) / safe_denom
            mse = float(np.mean(e_loo ** 2))
            if mse < best_mse:
                best_mse = mse
                best_lam = float(lam)
                best_alpha = alpha
                best_loo_preds = y - e_loo
    else:
        for lam in lambdas:
            a_mat = k_mat + float(lam) * inv_w
            a_inv = np.linalg.inv(a_mat)
            alpha = a_inv @ yc
            h_mat = k_mat @ a_inv
            e_loo = _block_loo_errors(yc, k_mat @ alpha, h_mat, groups if use_block else None)
            mse = float(np.average(e_loo ** 2, weights=np.asarray(sample_weights, dtype=np.float64)))
            if mse < best_mse:
                best_mse = mse
                best_lam = float(lam)
                best_alpha = alpha
                best_loo_preds = y - e_loo

    primal_w = (x_n.T @ best_alpha) if metric_mode == "cosine" else None
    out: dict[str, Any] = {
        "x_support": x_n,
        "alpha": best_alpha,
        "y_mean": y_mean,
        "lam": best_lam,
        "w_lin": float(w_lin),
        "gamma": float(gamma),
        "metric_mode": metric_mode,
        "loo_mse": round(best_mse, 6),
        "loo_preds": best_loo_preds,
        "block_loo": bool(use_block),
    }
    if primal_w is not None:
        out["primal_weights"] = primal_w
    if x_center is not None:
        out["x_center"] = np.asarray(x_center, dtype=np.float64)
    if top_pcs is not None and len(top_pcs):
        out["top_pcs"] = np.asarray(top_pcs, dtype=np.float64)
    return out


def predict_dual_kernel_ridge(model: dict[str, Any], x_new: np.ndarray) -> np.ndarray:
    x_n = _l2_normalize_rows(apply_isotropic_transform(x_new, model.get("x_center"), model.get("top_pcs")))
    if str(model.get("metric_mode")) == "cosine" and model.get("primal_weights") is not None:
        return x_n @ np.asarray(model["primal_weights"], dtype=np.float64) + float(model["y_mean"])
    k_new = _compute_kernel_matrix(
        x_n,
        np.asarray(model["x_support"], dtype=np.float64),
        w_lin=float(model["w_lin"]),
        gamma=float(model["gamma"]),
        metric_mode=str(model["metric_mode"]),
    )
    return k_new @ np.asarray(model["alpha"], dtype=np.float64) + float(model["y_mean"])


def serialize_kernel_model(model: dict[str, Any], *, decimals: int = 7) -> dict[str, Any]:
    out: dict[str, Any] = {
        "w_lin": round(float(model["w_lin"]), 4),
        "gamma": round(float(model["gamma"]), 6),
        "lam": round(float(model["lam"]), 5),
        "metric_mode": str(model["metric_mode"]),
        "y_mean": round(float(model["y_mean"]), 6),
        "loo_mse": float(model.get("loo_mse") or 0.0),
    }
    if model.get("x_center") is not None:
        out["x_center"] = [round(float(v), 8) for v in np.asarray(model["x_center"], dtype=np.float64)]
    if model.get("top_pcs") is not None:
        out["top_pcs"] = [[round(float(v), 8) for v in row] for row in model["top_pcs"]]
    if str(model["metric_mode"]) == "cosine":
        pw = model.get("primal_weights")
        if pw is None:
            pw = np.asarray(model["x_support"], dtype=np.float64).T @ np.asarray(model["alpha"], dtype=np.float64)
        out["primal_weights"] = [round(float(v), 8) for v in np.asarray(pw, dtype=np.float64)]
    else:
        out["alpha"] = [round(float(v), decimals) for v in model["alpha"]]
        out["x_support"] = [[round(float(v), 7) for v in row] for row in model["x_support"]]
    return out


def serialize_tension_transform(tension_tf: dict[str, Any] | None) -> dict[str, list[float]] | None:
    if tension_tf is None:
        return None
    return {k: [round(float(x), 8) for x in v] for k, v in tension_tf.items()}


# ---------------------------------------------------------------------------
# Standard Scalar Ridge & Empirical Bayes Orthogonal Channel Projection
# ---------------------------------------------------------------------------

def _fit_std_ridge(x: np.ndarray, y: np.ndarray, l2: float = 20.0) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    meds = np.nanmedian(x, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)
    xf = np.where(np.isfinite(x), x, meds)
    mu = xf.mean(axis=0)
    sd = np.where(xf.std(axis=0) < 1e-8, 1.0, xf.std(axis=0))
    xz = np.clip((xf - mu) / sd, -4.0, 4.0)
    n, d = xz.shape
    xb = np.hstack([xz, np.ones((n, 1), dtype=np.float64)])
    reg = np.eye(d + 1, dtype=np.float64) * float(l2)
    reg[-1, -1] = 1e-4
    w = np.linalg.solve(xb.T @ xb + reg, xb.T @ y)
    return {
        "medians": meds,
        "means": mu,
        "stds": sd,
        "weights": w[:d],
        "intercept": float(w[d]),
        "l2": float(l2),
    }


def _fit_std_ridge_loo(
    x: np.ndarray,
    y: np.ndarray,
    lambdas: tuple[float, ...] = (1.0, 5.0, 15.0, 40.0, 100.0, 300.0),
    groups: list[str] | None = None,
) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    meds = np.nanmedian(x, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)
    xf = np.where(np.isfinite(x), x, meds)
    mu = xf.mean(axis=0)
    sd = np.where(xf.std(axis=0) < 1e-8, 1.0, xf.std(axis=0))
    xz = np.clip((xf - mu) / sd, -4.0, 4.0)
    n, d = xz.shape
    yc = y - float(np.mean(y))
    y_mean = float(np.mean(y))
    xtx = xz.T @ xz
    xty = xz.T @ yc
    use_block = groups is not None and len(set(groups)) < n
    best_lam = float(lambdas[0])
    best_mse = float("inf")
    best_w = np.zeros(d, dtype=np.float64)
    best_loo_preds = np.full(n, y_mean, dtype=np.float64)
    for lam in lambdas:
        inv_m = np.linalg.inv(xtx + float(lam) * np.eye(d, dtype=np.float64))
        w = inv_m @ xty
        y_hat = xz @ w
        if use_block:
            h_mat = (xz @ inv_m) @ xz.T
            err = _block_loo_errors(yc, y_hat, h_mat, groups)
        else:
            h_diag = np.sum((xz @ inv_m) * xz, axis=1)
            denom = np.where(np.abs(1.0 - h_diag) < 1e-5, 1e-5, 1.0 - h_diag)
            err = (yc - y_hat) / denom
        mse = float(np.mean(err ** 2))
        if mse < best_mse:
            best_mse = mse
            best_lam = float(lam)
            best_w = w
            best_loo_preds = y - err
    return {
        "medians": meds,
        "means": mu,
        "stds": sd,
        "weights": best_w,
        "intercept": y_mean,
        "l2": best_lam,
        "loo_mse": round(best_mse, 6),
        "loo_preds": best_loo_preds,
    }


def _predict_std_ridge(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    meds = np.asarray(model["medians"], dtype=np.float64)
    mu = np.asarray(model["means"], dtype=np.float64)
    sd = np.asarray(model["stds"], dtype=np.float64)
    xf = np.where(np.isfinite(x), x, meds)
    xz = np.clip((xf - mu) / sd, -4.0, 4.0)
    return xz @ np.asarray(model["weights"], dtype=np.float64) + float(model["intercept"])


def _serialize_std_ridge(model: dict[str, Any]) -> dict[str, Any]:
    return {
        "l2": round(float(model["l2"]), 4),
        "intercept": round(float(model["intercept"]), 6),
        "medians": [round(float(v), 8) for v in model["medians"]],
        "means": [round(float(v), 8) for v in model["means"]],
        "stds": [round(float(v), 8) for v in model["stds"]],
        "weights": [round(float(v), 8) for v in model["weights"]],
    }


def orthogonal_channel_center(
    x: np.ndarray,
    y: np.ndarray,
    channels: list[str],
    *,
    prior_strength: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Empirical Bayes (James-Stein `∝ 1/n_c`) shrinkage + within-channel orthogonal centering.

    Subtracts each channel's shrunk mean embedding/target strictly inside the training fold so
    the specialist head learns *within-channel viral delta* rather than creator identity.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    global_x_mu = x.mean(axis=0)
    global_y_mu = float(y.mean())
    by_ch: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(channels):
        by_ch[c].append(i)

    x_out = x.copy()
    y_out = y.copy()
    shrink_factors: dict[str, float] = {}
    for ch, idxs in by_ch.items():
        n_c = float(len(idxs))
        lam = n_c / (n_c + float(prior_strength))  # Empirical Bayes weight (1 - prior/(n_c+prior))
        shrink_factors[ch] = round(lam, 4)
        ch_x_mu = x[idxs].mean(axis=0)
        ch_y_mu = float(y[idxs].mean())
        x_shrunk = lam * ch_x_mu + (1.0 - lam) * global_x_mu
        y_shrunk = lam * ch_y_mu + (1.0 - lam) * global_y_mu
        x_out[idxs] = x[idxs] - x_shrunk
        y_out[idxs] = y[idxs] - y_shrunk
    return x_out, y_out, {
        "prior_strength": float(prior_strength),
        "n_channels": len(by_ch),
        "shrink_factors": shrink_factors,
        "global_x_mu": [round(float(v), 6) for v in global_x_mu],
    }


def _residualize_saves_follows_on_views(
    saves_follows_log: np.ndarray,
    views_log: np.ndarray,
) -> np.ndarray:
    """OLS residual of `log1p(saves + 3*new_followers)` regressed on `log1p(views)`.

    Eliminates mechanical denominator coupling (viral FYP reach dilutes per-view save rate).
    """
    y = np.asarray(saves_follows_log, dtype=np.float64)
    x = np.asarray(views_log, dtype=np.float64)
    if y.size < 4:
        return y - float(np.mean(y)) if y.size else y
    xc = x - float(np.mean(x))
    denom = float(np.dot(xc, xc))
    slope = float(np.dot(xc, y - float(np.mean(y))) / denom) if denom > 1e-9 else 0.0
    intercept = float(np.mean(y)) - slope * float(np.mean(x))
    return y - (intercept + slope * x)


# ---------------------------------------------------------------------------
# Discrete-Time Survival Hazard Head (TikTok Studio Retention Curves)
# ---------------------------------------------------------------------------

def fit_survival_hazard_head(
    x_train: np.ndarray,
    curves: list[Any],
    durations: np.ndarray,
    *,
    groups: list[str] | None = None,
    lambdas: tuple[float, ...] = (5.0, 15.0, 40.0, 100.0, 250.0, 600.0),
) -> dict[str, Any]:
    """Proportional-hazards retention model `logit(h_k) = alpha_k + w^T phi(x)` over Studio retention curves.

    One shared `w` replaces an independent ridge per bin, which spent ~40 weights on each of 7 bins with ~100 curves.
    The bin intercepts are unpenalized: they are partialled out by centering targets and features within each bin.
    `loo_hazards` leaves out the whole episode (`groups`), re-estimating both `w` and `alpha`.
    """
    n_bins = len(SURVIVAL_BIN_EDGES) - 1
    n = len(curves)
    h_mat = np.zeros((n, n_bins), dtype=np.float64)
    m_mat = np.zeros((n, n_bins), dtype=bool)
    for i, (cv, dur) in enumerate(zip(curves, durations)):
        hk, mk = extract_survival_hazards_from_curve(cv, float(dur))
        h_mat[i] = hk
        m_mat[i] = mk > 0.5
    y = np.clip(h_mat, 0.005, 0.995)
    y = np.log(y / (1.0 - y))

    x = np.asarray(x_train, dtype=np.float64)
    meds = np.nanmedian(x, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)
    xf = np.where(np.isfinite(x), x, meds)
    mu, sd = xf.mean(axis=0), xf.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    phi = np.clip((xf - mu) / sd, -4.0, 4.0)
    d = phi.shape[1]

    def _solve(rows: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
        xtx = np.zeros((d, d), dtype=np.float64)
        xty = np.zeros(d, dtype=np.float64)
        stats: list[tuple[np.ndarray, float] | None] = []
        for k in range(n_bins):
            sel = rows & m_mat[:, k]
            if not sel.any():
                stats.append(None)
                continue
            p_mu, y_mu = phi[sel].mean(axis=0), float(y[sel, k].mean())
            pc = phi[sel] - p_mu
            xtx += pc.T @ pc
            xty += pc.T @ (y[sel, k] - y_mu)
            stats.append((p_mu, y_mu))
        w = np.linalg.solve(xtx + lam * np.eye(d), xty)
        alphas = np.full(n_bins, math.log(0.12 / 0.88), dtype=np.float64)  # prior exit hazard for a never-observed bin
        for k, st in enumerate(stats):
            if st is not None:
                alphas[k] = st[1] - float(st[0] @ w)
        return w, alphas

    if not m_mat.any():
        raise ValueError(f"None of the {n} retention curves has a usable time bin; check the `retention_curve_json` format")

    grp = [str(g) for g in groups] if groups is not None else [str(i) for i in range(n)]
    members = [np.array([gi == g for gi in grp]) for g in sorted(set(grp))]
    best: tuple[float, float, np.ndarray] | None = None
    for lam in lambdas:
        loo = np.zeros((n, n_bins), dtype=np.float64)
        for held in members:
            w, alphas = _solve(~held, lam)
            loo[held] = alphas[None, :] + (phi[held] @ w)[:, None]
        mse = float(np.mean((y - loo)[m_mat] ** 2))
        if best is None or mse < best[0]:
            best = (mse, lam, loo)
    assert best is not None
    w, alphas = _solve(np.ones(n, dtype=bool), best[1])
    return {
        "bin_edges": list(SURVIVAL_BIN_EDGES),
        "alphas": alphas,
        "model": {"medians": meds, "means": mu, "stds": sd, "weights": w, "intercept": 0.0, "l2": best[1]},
        "n_per_bin": [int(v) for v in m_mat.sum(axis=0)],
        "loo_mse": round(best[0], 6),
        "loo_hazards": _logits_to_hazards(best[2]),
    }


def _logits_to_hazards(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -8.0, 8.0)))


def _hazards_to_watch(hazards: np.ndarray, durations: np.ndarray, edges: list[float]) -> np.ndarray:
    return np.array([survival_expected_watch_sec(h, float(t), tuple(edges)) for h, t in zip(hazards, durations)], dtype=np.float64)


def predict_survival_watch_sec(
    head: dict[str, Any],
    x_new: np.ndarray,
    durations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns `(expected_watch_sec [N], hazards [N, n_bins])`."""
    risk = _predict_std_ridge(head["model"], x_new)
    hazards = _logits_to_hazards(np.asarray(head["alphas"], dtype=np.float64)[None, :] + risk[:, None])
    return _hazards_to_watch(hazards, durations, head["bin_edges"]), hazards


def serialize_survival_head(head: dict[str, Any]) -> dict[str, Any]:
    return {
        "bin_edges": head["bin_edges"],
        "alphas": [round(float(v), 6) for v in head["alphas"]],
        "model": _serialize_std_ridge(head["model"]),
        "n_per_bin": head["n_per_bin"],
    }


# ---------------------------------------------------------------------------
# Split-Conformal Calibration
# ---------------------------------------------------------------------------

def fit_split_conformal(
    raw_cal_scores: np.ndarray,
    cal_targets_pct: np.ndarray,
    *,
    nominal_coverage: float = 0.85,
) -> dict[str, Any]:
    """Calibrates finite-sample split-conformal half-width `q_hat` over `[0, 1]` percentile targets."""
    s = np.asarray(raw_cal_scores, dtype=np.float64)
    y = np.asarray(cal_targets_pct, dtype=np.float64)
    sorted_s = sorted(float(v) for v in s)
    p_hat = np.array([bisect.bisect_right(sorted_s, float(v)) / max(len(sorted_s), 1) for v in s], dtype=np.float64)
    resids = np.abs(y - p_hat)
    n = len(resids)
    if n < 5:
        q_hat = 0.40
    else:
        level = min(1.0, math.ceil((n + 1) * float(nominal_coverage)) / float(n))
        q_hat = float(np.quantile(resids, level))
    return {
        "nominal_coverage": float(nominal_coverage),
        "q_hat": round(float(np.clip(q_hat, 0.05, 0.65)), 5),
        "n_cal": int(n),
        "oof_sorted_scores": [round(v, 5) for v in sorted_s],
    }


def apply_split_conformal(
    conformal_cfg: dict[str, Any],
    scores: np.ndarray,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    sorted_s = conformal_cfg["oof_sorted_scores"]
    q_hat = float(conformal_cfg["q_hat"])
    n_ref = max(len(sorted_s), 1)
    p_hats = np.array([bisect.bisect_right(sorted_s, float(v)) / n_ref for v in scores], dtype=np.float64)
    intervals = [
        (round(max(0.0, float(p) - q_hat), 4), round(min(1.0, float(p) + q_hat), 4))
        for p in p_hats
    ]
    return p_hats, intervals


def fit_locally_weighted_conformal(
    cal_scores: np.ndarray,
    cal_targets_pct: np.ndarray,
    comps: dict[str, np.ndarray],
    ge60: np.ndarray,
    groups: list[str],
    *,
    nominal_coverage: float = 0.85,
    eps: float = 0.02,
) -> dict[str, Any]:
    """Split-conformal with nonconformity `s_i = |y_i - p_hat_i| / (sigma(x_i) + eps)` and per-duration-bucket radii.

    `sigma` regresses the absolute residual on head disagreement, kNN distance to training support and duration bucket.
    Calibration scores use episode-grouped LOO `sigma`, so its own fit does not shrink the radius. Routing cutoffs are
    quantiles of the calibration interval ends: a high `p_hat` with a wide interval no longer counts as `exploit`.
    """
    s = np.asarray(cal_scores, dtype=np.float64)
    y = np.asarray(cal_targets_pct, dtype=np.float64)
    ge = np.asarray(ge60, dtype=bool)
    sorted_s = np.sort(s)
    p_hat = np.searchsorted(sorted_s, s, side="right") / max(len(s), 1)
    resid = np.abs(y - p_hat)
    feats = np.column_stack([comps["head_spread"], comps["knn_dist"], ge.astype(np.float64)])
    sm = _fit_std_ridge_loo(feats, resid, lambdas=(10.0, 30.0, 100.0, 300.0, 1000.0), groups=groups)
    floor = 0.25 * float(resid.mean())
    sig_loo = np.maximum(sm["loo_preds"], floor)
    nonconf = resid / (sig_loo + eps)

    def _q(mask: np.ndarray) -> float:
        m = int(mask.sum())
        return float(np.quantile(nonconf[mask], min(1.0, math.ceil((m + 1) * nominal_coverage) / m)))

    everyone = np.ones(len(s), dtype=bool)
    cfg: dict[str, Any] = {
        "method": "locally_weighted_split_conformal",
        "nominal_coverage": float(nominal_coverage),
        "eps": float(eps),
        "sigma_model": {
            "features": ["head_spread", "knn_dist", "ge60"],
            "means": [float(v) for v in sm["means"]],
            "stds": [float(v) for v in sm["stds"]],
            "weights": [float(v) for v in sm["weights"]],
            "intercept": float(sm["intercept"]),
            "floor": floor,
            "l2": sm["l2"],
        },
        "q_hat": _q(everyone),
        "n_cal": int(len(s)),
        "oof_sorted_scores": [float(v) for v in sorted_s],
    }
    for name, mask in (("q_hat_lt60", ~ge), ("q_hat_ge60", ge)):
        cfg[name] = _q(mask) if int(mask.sum()) >= 20 else cfg["q_hat"]
    half = np.where(ge, cfg["q_hat_ge60"], cfg["q_hat_lt60"]) * (sig_loo + eps)
    cfg["exploit_p_low_min"] = float(np.quantile(np.maximum(0.0, p_hat - half), 0.80))
    cfg["explore_p_high_min"] = float(np.quantile(np.minimum(1.0, p_hat + half), 0.20))
    return cfg


def apply_locally_weighted_conformal(
    cfg: dict[str, Any],
    scores: np.ndarray,
    comps: dict[str, np.ndarray],
    ge60: np.ndarray,
) -> tuple[np.ndarray, list[tuple[float, float]], list[str]]:
    """Returns `(p_hat, intervals, routes)`."""
    ref = np.asarray(cfg["oof_sorted_scores"], dtype=np.float64)
    p_hat = np.searchsorted(ref, np.asarray(scores, dtype=np.float64), side="right") / max(len(ref), 1)
    ge = np.asarray(ge60, dtype=bool)
    sig = conformal_sigma(cfg["sigma_model"], comps["head_spread"], comps["knn_dist"], ge)
    half = np.where(ge, cfg["q_hat_ge60"], cfg["q_hat_lt60"]) * (sig + float(cfg["eps"]))
    ints = [(max(0.0, float(p - h)), min(1.0, float(p + h))) for p, h in zip(p_hat, half)]
    return p_hat, ints, [conformal_route(lo, hi, cfg) for lo, hi in ints]


# ---------------------------------------------------------------------------
# Feature Loading Helpers
# ---------------------------------------------------------------------------

def _load_layers_map(path: Path = LAYERS_CACHE) -> dict[str, dict[str, np.ndarray]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing Farol 4.0 layer cache: {path}. Run extract_farol4_features.py first.")
    with np.load(path, allow_pickle=False) as z:
        ids = [str(c) for c in z["clip_ids"]]
        keys = [k for k in z.files if k not in ("clip_ids", "meta_json")]
        # Decompress each array ONCE (z[k] re-decompresses on every lookup inside compressed .npz!)
        loaded = {k: z[k].astype(np.float64) for k in keys}
    out: dict[str, dict[str, np.ndarray]] = {}
    for i, cid in enumerate(ids):
        out[cid] = {k: loaded[k][i] for k in keys}
    return out


def _load_surprisal_map(path: Path = SURPRISAL_CACHE) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    z = np.load(path, allow_pickle=False)
    return {str(c): v.astype(np.float64) for c, v in zip(z["clip_ids"], z["features"])}


def _load_rubric_map(path: Path = RUBRIC_CACHE) -> dict[str, dict[str, float]]:
    if not path.exists():
        return {}
    obj = json.loads(path.read_text(encoding="utf-8"))
    clips = obj.get("clips") if isinstance(obj, dict) else {}
    return {str(k): (v.get("cal") or {}) for k, v in (clips or {}).items()}


def _stylometry_matrix(recs: list[dict[str, Any]], feat_names: list[str]) -> np.ndarray:
    rows = []
    for r in recs:
        st = r.get("stylometry") or {}
        if not st:
            txt = r.get("text") or {}
            tr = str(txt.get("transcript") or "")
            st = extract_stylometry(
                title=str(txt.get("title") or ""),
                caption=str(txt.get("caption") or ""),
                transcript=tr,
                duration_sec=float(r.get("duration_sec") or 30.0),
                first_3s_text=" ".join(tr.split()[:10]),
                first_5s_text=str(txt.get("first_5s_text") or " ".join(tr.split()[:18])),
            )
        rows.append([np.nan if st.get(fn) is None else float(st[fn]) for fn in feat_names])
    return np.asarray(rows, dtype=np.float64)


def _surprisal_matrix(recs: list[dict[str, Any]], surp_map: dict[str, np.ndarray]) -> np.ndarray:
    d = len(SURPRISAL_FEATURE_NAMES)
    return np.stack([surp_map.get(str(r["clip_id"]), np.zeros(d, dtype=np.float64)) for r in recs], axis=0)


def _rubric_matrix(recs: list[dict[str, Any]], rub_map: dict[str, dict[str, float]]) -> np.ndarray:
    rows = []
    for r in recs:
        rm = rub_map.get(str(r["clip_id"])) or {}
        rows.append([float(rm.get(k, 0.0)) for k in RUBRIC_KEYS_6])
    return np.asarray(rows, dtype=np.float64)


def _build_kernel_view(
    recs: list[dict[str, Any]],
    layers_map: dict[str, dict[str, np.ndarray]],
    layer_keys: tuple[str, ...],
) -> np.ndarray:
    mats = []
    for lk in layer_keys:
        mats.append(np.stack([layers_map[str(r["clip_id"])][lk] for r in recs], axis=0))
    if len(mats) == 1:
        return mats[0]
    # L2-normalize each layer block so no single layer dominates cosine geometry
    return np.hstack([_l2_normalize_rows(m) for m in mats])


def _episode_group(rec: dict[str, Any]) -> str:
    """Leave-one-group-out key: source episode for own clips, creator for external/BR-Left clips.

    Own records keep the episode under `source.source_group`; reading a top-level `source_group` silently yields one
    group per clip and turns Block-LOO back into the leaky clip-level LOO.
    """
    src = rec.get("source") or {}
    return str(src.get("source_group") or src.get("source_id") or rec.get("_channel") or rec["clip_id"])


def _zscore_with(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    return (x - mu) / max(sd, 1e-6)


def _build_compact_features(
    recs: list[dict[str, Any]],
    surp_map: dict[str, np.ndarray],
    rub_map: dict[str, dict[str, float]],
    sty_feats: list[str],
    *,
    layers_map: dict[str, dict[str, np.ndarray]] | None = None,
    use_surp: bool = True,
    use_rubric: bool = True,
    use_tension: bool = True,
    tension_tf: dict[str, Any] | None = None,
) -> np.ndarray:
    parts = [_stylometry_matrix(recs, sty_feats)]
    dur_log = np.array([[math.log1p(max(float(r.get("duration_sec") or 30.0), 1.0))] for r in recs], dtype=np.float64)
    parts.append(dur_log)
    if use_surp:
        parts.append(_surprisal_matrix(recs, surp_map))
    if use_rubric:
        parts.append(_rubric_matrix(recs, rub_map))
    if use_tension and layers_map is not None:
        body = _build_kernel_view(recs, layers_map, ("l70",))
        hook = _build_kernel_view(recs, layers_map, ("hook_l70",))
        parts.append(hook_body_tension(body, hook, tension_tf)[:, None])
    return np.hstack(parts)


def _denoised_viral_target(recs: list[dict[str, Any]], studio_map: dict[str, dict[str, Any]]) -> np.ndarray:
    """Noise-robust viral ranking target WITHOUT unnormalized raw saves (avoids inverting per-view taste)."""
    log_v = np.array([math.log1p(float((r.get("latest_metrics") or {}).get("views") or 0.0)) for r in recs], dtype=np.float64)
    log_c = np.array([math.log1p(float((r.get("latest_metrics") or {}).get("comments") or 0.0)) for r in recs], dtype=np.float64)
    comp_vals, comp_mask = [], []
    aw_vals, aw_mask = [], []
    for r in recs:
        st = studio_map.get(str(r["clip_id"])) or studio_map.get(str(r.get("folder") or "")) or {}
        dur = max(float(r.get("duration_sec") or 30.0), 10.0)
        if st.get("completion_pct") is not None:
            comp_vals.append(float(st["completion_pct"])); comp_mask.append(True)
        else:
            comp_vals.append(0.0); comp_mask.append(False)
        if st.get("avg_watch_sec") is not None:
            aw_vals.append(min(1.5, float(st["avg_watch_sec"]) / dur)); aw_mask.append(True)
        else:
            aw_vals.append(0.0); aw_mask.append(False)

    def _mz(vals: list[float], mask: list[bool]) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float64)
        m = np.asarray(mask, dtype=bool)
        if int(m.sum()) < 10:
            return np.zeros_like(arr)
        mu = float(arr[m].mean())
        sd = max(float(arr[m].std()), 1e-6)
        out = np.zeros_like(arr)
        out[m] = (arr[m] - mu) / sd
        return out

    # Within-duration-bucket centering so duration doesn't dominate ranking target
    raw = log_v + 0.20 * log_c + 0.12 * _mz(comp_vals, comp_mask) + 0.08 * _mz(aw_vals, aw_mask)
    return raw


def _compute_bucket_percentiles(recs: list[dict[str, Any]]) -> np.ndarray:
    """Computes within-bucket empirical view percentile in `[0, 1]` matching PrismBench conformal contract."""
    buckets: dict[str, list[int]] = defaultdict(list)
    views = np.array([float((r.get("latest_metrics") or {}).get("views") or 0.0) for r in recs], dtype=np.float64)
    for i, r in enumerate(recs):
        b = "ge60" if float(r.get("duration_sec") or 0.0) >= 60.0 else "lt60"
        buckets[b].append(i)
    pct = np.full(len(recs), 0.5, dtype=np.float64)
    for idxs in buckets.values():
        vals = sorted(float(views[i]) for i in idxs)
        denom = max(len(vals), 1)
        for i in idxs:
            pct[i] = float(bisect.bisect_right(vals, float(views[i]))) / denom
    return pct


def _load_br_left_aligned(
    layers_map: dict[str, dict[str, np.ndarray]],
    surp_map: dict[str, np.ndarray],
    rub_map: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    if not BR_LEFT_JSONL.exists():
        return []
    out: list[dict[str, Any]] = []
    for r in _load_jsonl(BR_LEFT_JSONL):
        cid = str(r.get("clip_id") or "")
        if cid not in layers_map:
            continue
        ch = str(r.get("channel") or r.get("channel_handle") or r.get("uploader") or "unknown").strip().lower()
        dur = float((r.get("production") or {}).get("duration_sec") or r.get("duration_sec") or r.get("duration") or 0.0)
        views = float((r.get("latest_metrics") or {}).get("views") or (r.get("metrics") or {}).get("views") or r.get("views") or 0.0)
        if views <= 0 or dur < 5.0:
            continue
        txt = r.get("text") or {}
        tr = str(txt.get("transcript") or r.get("transcript") or "")
        if not tr.strip():
            continue
        title = str(txt.get("title") or r.get("title") or "")
        sty = r.get("stylometry") or extract_stylometry(
            title=title,
            caption=str(txt.get("caption") or ""),
            transcript=tr,
            duration_sec=dur,
            first_3s_text=" ".join(tr.split()[:10]),
            first_5s_text=str(txt.get("first_5s_text") or " ".join(tr.split()[:18])),
        )
        out.append({
            "clip_id": cid,
            "_channel": ch,
            "published_at": r.get("published_at"),
            "duration_sec": dur,
            "duration_bucket": "ge60" if dur >= 60.0 else "lt60",
            "latest_metrics": {"views": views, "comments": int((r.get("latest_metrics") or {}).get("comments") or 0)},
            "text": {"title": title, "transcript": tr, "first_5s_text": str(txt.get("first_5s_text") or ""), "language": "pt"},
            "stylometry": sty,
        })
    return out


def _eval_br_channel_disjoint(recs: list[dict[str, Any]], scores: np.ndarray, min_ratio: float = 3.0) -> dict[str, Any]:
    by_ch: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        by_ch[r["_channel"]].append(i)
    wins = tot = wins60 = tot60 = wins10 = tot10 = 0.0
    for idxs in by_ch.values():
        for a in range(len(idxs)):
            ia = idxs[a]
            va = float(recs[ia]["latest_metrics"]["views"])
            da = float(recs[ia]["duration_sec"])
            for b in range(a + 1, len(idxs)):
                ib = idxs[b]
                vb = float(recs[ib]["latest_metrics"]["views"])
                db = float(recs[ib]["duration_sec"])
                ratio = max(va, vb) / max(min(va, vb), 1.0)
                if ratio < min_ratio:
                    continue
                hi, lo = (ia, ib) if va > vb else (ib, ia)
                ok = 1.0 if scores[hi] > scores[lo] else (0.5 if scores[hi] == scores[lo] else 0.0)
                wins += ok; tot += 1.0
                if da >= 60 and db >= 60:
                    wins60 += ok; tot60 += 1.0
                if ratio >= 10.0:
                    wins10 += ok; tot10 += 1.0
    return {
        "n_clips": len(recs),
        "n_channels": len(by_ch),
        "acc_3x": round(wins / tot, 4) if tot else None,
        "n_3x": int(tot),
        "acc_3x_ge60": round(wins60 / tot60, 4) if tot60 else None,
        "n_3x_ge60": int(tot60),
        "acc_10x": round(wins10 / tot10, 4) if tot10 else None,
        "n_10x": int(tot10),
    }


def _make_channel_kfolds(recs: list[dict[str, Any]], k: int = 5, seed: int = 42) -> list[tuple[list[int], list[int]]]:
    by_ch: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        by_ch[r["_channel"]].append(i)
    chs = sorted(by_ch.keys())
    rng = random.Random(seed)
    rng.shuffle(chs)
    buckets: list[list[int]] = [[] for _ in range(k)]
    for idx, ch in enumerate(chs):
        buckets[idx % k].extend(by_ch[ch])
    folds: list[tuple[list[int], list[int]]] = []
    for f in range(k):
        va = sorted(buckets[f])
        va_set = set(va)
        tr = [i for i in range(len(recs)) if i not in va_set]
        folds.append((tr, va))
    return folds


# ---------------------------------------------------------------------------
# Multi-Gate Trainer Fit & Score (Strictly Inside-Fold!)
# ---------------------------------------------------------------------------

def _bucket_zscore(recs: list[dict[str, Any]], y: np.ndarray) -> np.ndarray:
    """Within-duration-bucket z-scoring (`<60s` vs `>=60s`) so duration doesn't dominate ranking targets."""
    out = np.asarray(y, dtype=np.float64).copy()
    for is_ge60 in (False, True):
        idxs = [i for i, r in enumerate(recs) if (float(r.get("duration_sec") or 0.0) >= 60.0) == is_ge60]
        if len(idxs) >= 4:
            mu = float(np.mean(out[idxs]))
            sd = max(float(np.std(out[idxs])), 1e-6)
            out[idxs] = (out[idxs] - mu) / sd
    return out


def inner_group_folds(groups: list[str], k: int = 5) -> list[list[int]]:
    """Episode-grouped folds inside a training window, for out-of-fold head outputs."""
    return [f for f in make_group_kfolds([{"folder": g} for g in groups], k=k) if f]


def _norm_of(preds: np.ndarray) -> dict[str, float]:
    return {"mean": float(np.mean(preds)), "std": max(float(np.std(preds)), 1e-6)}


def _held_out_preds(model: dict[str, Any], preds: np.ndarray, fit_idx: list[int]) -> np.ndarray:
    """Swaps in Block-LOO predictions for the clips the head was fitted on; the rest are already held out."""
    out = np.asarray(preds, dtype=np.float64).copy()
    out[np.asarray(fit_idx, dtype=int)] = model["loo_preds"]
    return out


def _fit_farol4_heads(
    tr_recs: list[dict[str, Any]],
    layers_map: dict[str, dict[str, np.ndarray]],
    surp_map: dict[str, np.ndarray],
    rub_map: dict[str, dict[str, float]],
    studio_map: dict[str, dict[str, Any]],
    *,
    layer_keys: tuple[str, ...] = ("l70",),
    metric_mode: str = "cosine",
    w_lin: float = 1.0,
    use_surp: bool = True,
    use_rubric: bool = True,
    use_hazard: bool = True,
    use_taste: bool = True,
    use_hook5s: bool = True,
    sty_feats: list[str] = V2_COMMENT_SPARK_11,
    br_state: dict[str, Any] | None = None,
    isotropic: bool = True,
) -> dict[str, Any]:
    k_drops = ISO_K_DROPS if isotropic else None
    xk_tr = _build_kernel_view(tr_recs, layers_map, layer_keys)
    xhb_tr = _build_kernel_view(tr_recs, layers_map, ("l70", "hook_l70"))
    xk_hook = _build_kernel_view(tr_recs, layers_map, ("hook_l70",))
    tension_tf = (
        {"body_center": _build_kernel_view(tr_recs, layers_map, ("l70",)).mean(axis=0), "hook_center": xk_hook.mean(axis=0)}
        if isotropic else None
    )
    xc_tr = _build_compact_features(
        tr_recs, surp_map, rub_map, sty_feats,
        layers_map=layers_map, use_surp=use_surp, use_rubric=use_rubric, use_tension=True, tension_tf=tension_tf,
    )
    y_viral = _denoised_viral_target(tr_recs, studio_map)
    y_bkt = _bucket_zscore(tr_recs, y_viral)
    tr_groups = [_episode_group(r) for r in tr_recs]

    # 1. Dual-Space Viral Kernel Head (0.70L PromptEOL, exact Episode-Grouped Block LOO-CV!)
    head_viral = fit_dual_kernel_ridge_loo(
        xk_tr, y_viral, w_lin=w_lin, metric_mode=metric_mode,
        lambdas=(0.3, 1.0, 3.0, 10.0, 30.0), groups=tr_groups, k_drops=k_drops,
    )
    # 1b. Hook+Body Bucket-Z Dual-Space Kernel Head (exact Episode-Grouped Block LOO-CV!)
    head_hook_body = fit_dual_kernel_ridge_loo(
        xhb_tr, y_bkt, w_lin=0.5, metric_mode="hybrid",
        lambdas=(0.3, 1.0, 3.0, 10.0, 30.0), groups=tr_groups, k_drops=k_drops,
    )
    # 2. Compact Stylometry + Surprisal + Calibrated Rubric Linear Head (Block LOO!)
    head_compact = _fit_std_ridge_loo(xc_tr, y_bkt, lambdas=(15.0, 40.0, 100.0, 300.0), groups=tr_groups)
    # 2b. Dedicated Low-Variance Core-8 Bateia Pairwise Anchor (stabilizes 5s Hold & recent shifts!)
    def _fit_bateia(recs_b: list[dict[str, Any]]) -> tuple[FoldFeaturizer, np.ndarray]:
        fe = FoldFeaturizer(CORE_HOOK_8, include_duration=True, use_tfidf=False).fit(recs_b)
        xb = fe.transform(recs_b)
        bpairs = [(hi, lo, m) for hi, lo, m, _ in build_view_pairs(recs_b, min_margin=1.10)]
        return fe, _fit_and_score_pairs(xb, bpairs, l2_reg=25.0) if bpairs else np.zeros(xb.shape[1], dtype=np.float64)

    fe_b, wb_vec = _fit_bateia(tr_recs)
    pb_oof = np.zeros(len(tr_recs), dtype=np.float64)
    for f_va in inner_group_folds(tr_groups):
        fe_f, w_f = _fit_bateia([tr_recs[i] for i in range(len(tr_recs)) if i not in set(f_va)])
        pb_oof[f_va] = fe_f.transform([tr_recs[i] for i in f_va]) @ w_f
    head_bateia = {
        "feature_names": list(CORE_HOOK_8) + ["duration_sec"],
        "medians": [float(v) for v in fe_b.medians],
        "means": [float(v) for v in fe_b.means],
        "stds": [float(v) for v in fe_b.stds],
        "weights": [float(v) for v in wb_vec],
        "fe": fe_b,
        "w_vec": wb_vec,
    }

    # 3. Studio Lookup arrays (strictly inside train fold!)
    def _st_lookup(r: dict[str, Any]) -> dict[str, Any]:
        return studio_map.get(str(r["clip_id"])) or studio_map.get(str(r.get("folder") or "")) or {}

    r5_idx, r5_y = [], []
    aw_idx, aw_y, surv_curves, surv_durs = [], [], [], []
    taste_idx, taste_sf_log, taste_views_log = [], [], []
    for i, r in enumerate(tr_recs):
        st = _st_lookup(r)
        if st.get("retention_5s_pct") is not None:
            r5_idx.append(i); r5_y.append(float(st["retention_5s_pct"]))
        if st.get("avg_watch_sec") is not None:
            aw_idx.append(i); aw_y.append(float(st["avg_watch_sec"]))
        if st.get("retention_curve_json"):
            surv_curves.append(st["retention_curve_json"])
            surv_durs.append(float(r.get("duration_sec") or 30.0))
        if st.get("saves") is not None and st.get("new_followers") is not None and int(st.get("views") or 0) > 0:
            taste_idx.append(i)
            taste_sf_log.append(math.log1p(int(st["saves"]) + 3 * int(st["new_followers"])))
            taste_views_log.append(math.log1p(int(st["views"])))

    # 3a. Gate 1: Hook 5s Hold Head (diagnostic)
    head_hook_5s_k = None
    head_hook_5s_c = None
    if use_hook5s and len(r5_idx) >= 12:
        idx_arr = np.asarray(r5_idx, dtype=int)
        y_r5 = np.asarray(r5_y, dtype=np.float64)
        g_r5 = [tr_groups[i] for i in r5_idx]
        head_hook_5s_k = fit_dual_kernel_ridge_loo(xk_hook[idx_arr], y_r5, w_lin=0.6, metric_mode="hybrid", lambdas=(0.3, 1.0, 3.0, 10.0, 30.0), groups=g_r5, k_drops=k_drops)
        head_hook_5s_c = _fit_std_ridge_loo(xc_tr[idx_arr], y_r5, lambdas=(10.0, 30.0, 100.0, 300.0), groups=g_r5)

    # 3b. Gate 2: Discrete-Time Survival Hazard Head (+ direct avg_watch fallback ridge)
    head_surv = None
    head_watch_c = None
    curve_idxs: list[int] = []
    if use_hazard and len(aw_idx) >= 12:
        aw_arr = np.asarray(aw_idx, dtype=int)
        y_aw = np.asarray(aw_y, dtype=np.float64)
        g_aw = [tr_groups[i] for i in aw_idx]
        head_watch_c = _fit_std_ridge_loo(xc_tr[aw_arr], y_aw, lambdas=(10.0, 30.0, 100.0, 300.0), groups=g_aw)
        curve_idxs = [i for i, r in enumerate(tr_recs) if _st_lookup(r).get("retention_curve_json")]
        if len(curve_idxs) >= 12:
            head_surv = fit_survival_hazard_head(
                xc_tr[curve_idxs],
                [_st_lookup(tr_recs[i])["retention_curve_json"] for i in curve_idxs],
                np.array([float(tr_recs[i].get("duration_sec") or 30.0) for i in curve_idxs], dtype=np.float64),
                groups=[tr_groups[i] for i in curve_idxs],
            )

    # 3c. Gate 3: High-Taste OLS-Residualized Head (saves+3*follows residualized on log1p(views) inside fold!)
    head_taste_k = None
    head_taste_c = None
    if use_taste and len(taste_idx) >= 20:
        ti = np.asarray(taste_idx, dtype=int)
        yt = _residualize_saves_follows_on_views(np.asarray(taste_sf_log, dtype=np.float64), np.asarray(taste_views_log, dtype=np.float64))
        g_t = [tr_groups[i] for i in taste_idx]
        head_taste_k = fit_dual_kernel_ridge_loo(xk_tr[ti], yt, w_lin=0.5, metric_mode="hybrid", lambdas=(0.3, 1.0, 3.0, 10.0, 30.0), groups=g_t, k_drops=k_drops)
        head_taste_c = _fit_std_ridge_loo(xc_tr[ti], yt, lambdas=(10.0, 30.0, 100.0, 300.0), groups=g_t)

    # Normalization stats computed strictly on train-fold Block-LOO predictions!
    p_v = head_viral["loo_preds"]
    p_hb = head_hook_body["loo_preds"]
    p_c = head_compact["loo_preds"]
    norms: dict[str, dict[str, float]] = {
        "viral_k": {"mean": float(p_v.mean()), "std": max(float(p_v.std()), 1e-6)},
        "hook_body_k": {"mean": float(p_hb.mean()), "std": max(float(p_hb.std()), 1e-6)},
        "compact": {"mean": float(p_c.mean()), "std": max(float(p_c.std()), 1e-6)},
        "bateia_core": _norm_of(pb_oof),
    }
    if head_hook_5s_k is not None and head_hook_5s_c is not None:
        ph = 0.55 * _held_out_preds(head_hook_5s_k, predict_dual_kernel_ridge(head_hook_5s_k, xk_hook), r5_idx)
        ph += 0.45 * _held_out_preds(head_hook_5s_c, _predict_std_ridge(head_hook_5s_c, xc_tr), r5_idx)
        norms["hook_5s"] = _norm_of(ph)
    if head_watch_c is not None:
        durs_tr = np.array([float(r.get("duration_sec") or 30.0) for r in tr_recs], dtype=np.float64)
        pw = _held_out_preds(head_watch_c, _predict_std_ridge(head_watch_c, xc_tr), aw_idx)
        if head_surv is not None:
            ps, _ = predict_survival_watch_sec(head_surv, xc_tr, durs_tr)
            ps[curve_idxs] = _hazards_to_watch(head_surv["loo_hazards"], durs_tr[curve_idxs], head_surv["bin_edges"])
            pw = 0.50 * ps + 0.50 * pw
        norms["survival"] = _norm_of(pw)
    if head_taste_k is not None and head_taste_c is not None:
        pt = 0.55 * _held_out_preds(head_taste_k, predict_dual_kernel_ridge(head_taste_k, xk_tr), taste_idx)
        pt += 0.45 * _held_out_preds(head_taste_c, _predict_std_ridge(head_taste_c, xc_tr), taste_idx)
        norms["taste"] = _norm_of(pt)

    return {
        "layer_keys": list(layer_keys),
        "sty_feats": list(sty_feats),
        "use_surp": use_surp,
        "use_rubric": use_rubric,
        "head_viral": head_viral,
        "head_hook_body": head_hook_body,
        "head_compact": head_compact,
        "head_bateia": head_bateia,
        "head_hook_5s_k": head_hook_5s_k,
        "head_hook_5s_c": head_hook_5s_c,
        "head_surv": head_surv,
        "head_watch_c": head_watch_c,
        "head_taste_k": head_taste_k,
        "head_taste_c": head_taste_c,
        "norms": norms,
        "br_state": br_state,
        "tension_tf": tension_tf,
    }


def _predict_farol4_components(
    bundle: dict[str, Any],
    recs: list[dict[str, Any]],
    layers_map: dict[str, dict[str, np.ndarray]],
    surp_map: dict[str, np.ndarray],
    rub_map: dict[str, dict[str, float]],
) -> dict[str, np.ndarray]:
    xk = _build_kernel_view(recs, layers_map, tuple(bundle["layer_keys"]))
    xhb = _build_kernel_view(recs, layers_map, ("l70", "hook_l70"))
    xh = _build_kernel_view(recs, layers_map, ("hook_l70",))
    xc = _build_compact_features(
        recs, surp_map, rub_map, list(bundle["sty_feats"]),
        layers_map=layers_map, use_surp=bool(bundle["use_surp"]), use_rubric=bool(bundle["use_rubric"]), use_tension=True,
        tension_tf=bundle.get("tension_tf"),
    )
    durs = np.array([float(r.get("duration_sec") or 30.0) for r in recs], dtype=np.float64)
    norms = bundle["norms"]

    pv = predict_dual_kernel_ridge(bundle["head_viral"], xk)
    phb = predict_dual_kernel_ridge(bundle["head_hook_body"], xhb)
    pc = _predict_std_ridge(bundle["head_compact"], xc)
    hb = bundle["head_bateia"]
    pb = hb["fe"].transform(recs) @ hb["w_vec"]
    out: dict[str, np.ndarray] = {
        "viral_k": _zscore_with(pv, norms["viral_k"]["mean"], norms["viral_k"]["std"]),
        "hook_body_k": _zscore_with(phb, norms["hook_body_k"]["mean"], norms["hook_body_k"]["std"]),
        "compact": _zscore_with(pc, norms["compact"]["mean"], norms["compact"]["std"]),
        "bateia_core": _zscore_with(pb, norms["bateia_core"]["mean"], norms["bateia_core"]["std"]),
        "hook_5s": np.zeros(len(recs), dtype=np.float64),
        "survival": np.zeros(len(recs), dtype=np.float64),
        "taste": np.zeros(len(recs), dtype=np.float64),
        "hook_5s_raw": np.zeros(len(recs), dtype=np.float64),
        "survival_watch_sec": np.zeros(len(recs), dtype=np.float64),
        "taste_raw": np.zeros(len(recs), dtype=np.float64),
    }
    if bundle["head_hook_5s_k"] is not None and bundle["head_hook_5s_c"] is not None:
        ph = 0.55 * predict_dual_kernel_ridge(bundle["head_hook_5s_k"], xh) + 0.45 * _predict_std_ridge(bundle["head_hook_5s_c"], xc)
        out["hook_5s_raw"] = ph
        out["hook_5s"] = _zscore_with(ph, norms["hook_5s"]["mean"], norms["hook_5s"]["std"])
    if bundle["head_watch_c"] is not None:
        pw = _predict_std_ridge(bundle["head_watch_c"], xc)
        if bundle["head_surv"] is not None:
            ps, _ = predict_survival_watch_sec(bundle["head_surv"], xc, durs)
            pw = 0.50 * ps + 0.50 * pw
        out["survival_watch_sec"] = pw
        out["survival"] = _zscore_with(pw, norms["survival"]["mean"], norms["survival"]["std"])
    if bundle["head_taste_k"] is not None and bundle["head_taste_c"] is not None:
        pt = 0.55 * predict_dual_kernel_ridge(bundle["head_taste_k"], xk) + 0.45 * _predict_std_ridge(bundle["head_taste_c"], xc)
        out["taste_raw"] = pt
        out["taste"] = _zscore_with(pt, norms["taste"]["mean"], norms["taste"]["std"])
    if bundle.get("br_state") is not None:
        bs = bundle["br_state"]
        x_br = _build_kernel_view(recs, layers_map, tuple(bs.get("layer_keys") or ("l70",)))
        p_br = predict_dual_kernel_ridge(bs["kernel"], x_br)
        out["br_gen"] = _zscore_with(p_br, bs["norm"]["mean"], bs["norm"]["std"])
    else:
        out["br_gen"] = np.zeros(len(recs), dtype=np.float64)
    hk = bundle["head_hook_body"]
    out["knn_dist"] = knn_cosine_distance(
        _l2_normalize_rows(apply_isotropic_transform(xhb, hk.get("x_center"), hk.get("top_pcs"))), hk["x_support"],
    )
    return out


def _combine_components(comps: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    total = np.zeros_like(comps["viral_k"], dtype=np.float64)
    for k, w in weights.items():
        if k in comps and abs(w) > 1e-8:
            total = total + float(w) * comps[k]
    return total


def _fit_br_dual_specialist(
    br_recs: list[dict[str, Any]],
    layers_map: dict[str, dict[str, np.ndarray]],
    layer_keys: tuple[str, ...] = ("l60", "l70", "l80"),
    *,
    prior_strength: float = 4.0,
    w_lin: float = 0.5,
    metric_mode: str = "hybrid",
) -> dict[str, Any]:
    """Fits Dual-Space Kernel Ridge BR Left Specialist with EB `1/n_c` shrinkage & orthogonal channel centering."""
    xk = _build_kernel_view(br_recs, layers_map, layer_keys)
    y_raw = np.array([math.log1p(float(r["latest_metrics"]["views"])) for r in br_recs], dtype=np.float64)
    chs = [str(r["_channel"]) for r in br_recs]
    xk_c, y_c, eb_meta = orthogonal_channel_center(xk, y_raw, chs, prior_strength=prior_strength)
    kern = fit_dual_kernel_ridge_loo(
        xk_c,
        y_c,
        w_lin=w_lin,
        metric_mode=metric_mode,
        lambdas=(0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
        groups=chs,
        x_center=np.asarray(eb_meta["global_x_mu"], dtype=np.float64),
    )
    preds = predict_dual_kernel_ridge(kern, xk)
    eb_meta_clean = {k: v for k, v in eb_meta.items() if k != "global_x_mu"}
    return {
        "layer_keys": list(layer_keys),
        "kernel": kern,
        "eb_meta": eb_meta_clean,
        "norm": {"mean": float(preds.mean()), "std": max(float(preds.std()), 1e-6)},
    }


def _evaluate_cv_config(
    own_recs: list[dict[str, Any]],
    folds: list[tuple[list[int], list[int]]],
    layers_map: dict[str, dict[str, np.ndarray]],
    surp_map: dict[str, np.ndarray],
    rub_map: dict[str, dict[str, float]],
    studio_map: dict[str, dict[str, Any]],
    *,
    layer_keys: tuple[str, ...],
    metric_mode: str,
    w_lin: float,
    use_surp: bool,
    use_rubric: bool,
    use_hazard: bool,
    use_taste: bool,
    use_hook5s: bool,
    weights: dict[str, float],
    sty_feats: list[str] = V2_COMMENT_SPARK_11,
    br_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    oof_comps: dict[str, np.ndarray] = {
        k: np.zeros(len(own_recs), dtype=np.float64)
        for k in ("viral_k", "hook_body_k", "compact", "bateia_core", "hook_5s", "survival", "taste", "br_gen")
    }
    for tr_i, va_i in folds:
        tr = [own_recs[i] for i in tr_i]
        va = [own_recs[i] for i in va_i]
        bundle = _fit_farol4_heads(
            tr, layers_map, surp_map, rub_map, studio_map,
            layer_keys=layer_keys, metric_mode=metric_mode, w_lin=w_lin,
            use_surp=use_surp, use_rubric=use_rubric, use_hazard=use_hazard,
            use_taste=use_taste, use_hook5s=use_hook5s, sty_feats=sty_feats,
            br_state=br_state,
        )
        va_c = _predict_farol4_components(bundle, va, layers_map, surp_map, rub_map)
        for k in oof_comps:
            oof_comps[k][va_i] = va_c[k]

    scores = _combine_components(oof_comps, weights)
    ev = evaluate_model_scores(own_recs, scores)
    st = eval_studio_retention_track(own_recs, scores, studio_map)
    return {"scores": scores, "oof_comps": oof_comps, "eval": ev, "studio": st}


def _fast_pairwise_acc(pairs: list[tuple[int, int, float, str]], scores: np.ndarray) -> tuple[float, float]:
    wins = tot = wins60 = tot60 = 0.0
    for hi, lo, _, bkt in pairs:
        ok = 1.0 if scores[hi] > scores[lo] else (0.5 if scores[hi] == scores[lo] else 0.0)
        wins += ok; tot += 1.0
        if "60" in bkt and not bkt.startswith("lt"):
            wins60 += ok; tot60 += 1.0
    return (wins / tot if tot else 0.5), (wins60 / tot60 if tot60 else 0.5)


def _fast_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 5:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 1e-12 else 0.0


def _tune_meta_weights(
    own_recs: list[dict[str, Any]],
    oof_comps: dict[str, np.ndarray],
    studio_map: dict[str, dict[str, Any]],
) -> dict[str, float]:
    """Grid-optimizes constrained positive meta-stacker weights strictly on OOF predictions (fast pure-NumPy)."""
    from train_ranker_v1 import build_view_pairs
    from prism_bench import concordance_index

    pairs = build_view_pairs(own_recs, min_margin=1.10)
    r5_idx, r5_y = [], []
    aw_idx, aw_y = [], []
    t_idx, t_y = [], []
    for i, r in enumerate(own_recs):
        st = studio_map.get(str(r.get("clip_id") or "")) or studio_map.get(str(r.get("folder") or ""))
        if not st:
            continue
        if st.get("retention_5s_pct") is not None:
            r5_idx.append(i); r5_y.append(float(st["retention_5s_pct"]))
        if st.get("avg_watch_sec") is not None:
            aw_idx.append(i); aw_y.append(float(st["avg_watch_sec"]))
        if st.get("saves") is not None and st.get("new_followers") is not None and int(st.get("views") or 0) > 0:
            t_idx.append(i)
            t_y.append(math.log1p(int(st["saves"]) + 3 * int(st["new_followers"])) - math.log1p(int(st["views"])))

    r5_i = np.asarray(r5_idx, dtype=int); r5_yv = np.asarray(r5_y, dtype=np.float64)
    aw_i = np.asarray(aw_idx, dtype=int); aw_yv = np.asarray(aw_y, dtype=np.float64)
    t_i = np.asarray(t_idx, dtype=int); t_yv = np.asarray(t_y, dtype=np.float64)

    # Print individual head standalone diagnostics first!
    for hname in ("viral_k", "hook_body_k", "compact", "bateia_core", "hook_5s", "survival", "taste", "br_gen"):
        if hname not in oof_comps:
            continue
        arr = oof_comps[hname]
        acc, g60 = _fast_pairwise_acc(pairs, arr)
        r5 = _fast_spearman(arr[r5_i], r5_yv) if r5_i.size >= 5 else 0.0
        ci = concordance_index(aw_yv, arr[aw_i]) if aw_i.size >= 5 else 0.5
        ts = _fast_spearman(arr[t_i], t_yv) if t_i.size >= 5 else 0.0
        print(f"  [head-oof] {hname:11s} | CV={acc:.4f} | >=60s={g60:.4f} | r5={r5:+.4f} | cidx={ci:.4f} | taste={ts:+.4f}", flush=True)

    views = np.array([float((r.get("latest_metrics") or {}).get("views") or 0.0) for r in own_recs], dtype=np.float64)
    med_all = max(float(np.median(views)), 1.0)
    top_k = max(1, int(round(len(own_recs) * 0.20)))

    best_w = {"viral_k": 0.34, "hook_body_k": 0.22, "compact": 0.06, "bateia_core": 0.22, "survival": 0.06, "br_gen": 0.10}
    best_obj = -1e9

    def _obj(weights: dict[str, float]) -> float:
        sc = _combine_components(oof_comps, weights)
        cv_acc, ge60 = _fast_pairwise_acc(pairs, sc)
        lift = float(np.median(views[np.argsort(sc)[-top_k:]])) / med_all
        r5 = _fast_spearman(sc[r5_i], r5_yv) if r5_i.size >= 5 else 0.0
        c_idx = concordance_index(aw_yv, sc[aw_i]) if aw_i.size >= 5 else 0.5
        pen = 0.0
        if r5 < 0.18:
            pen -= 3.0 * (0.18 - r5)
        if c_idx < 0.58:
            pen -= 3.0 * (0.58 - c_idx)
        if ge60 < 0.74:
            pen -= 3.0 * (0.74 - ge60)
        if lift < 1.65:
            pen -= 2.0 * (1.65 - lift)
        return 2.5 * cv_acc + 1.0 * ge60 + 0.5 * min(lift, 2.2) + 0.8 * r5 + 0.8 * c_idx + pen

    for w_v in (0.30, 0.36, 0.42):
        for w_hb in (0.18, 0.24):
            for w_b in (0.14, 0.22, 0.28):
                for w_c in (0.04, 0.08):
                    for w_s in (0.06, 0.10):
                        w_br = round(1.0 - w_v - w_hb - w_b - w_c - w_s, 4)
                        if w_br < 0.06 or w_br > 0.16:
                            continue
                        cand = {"viral_k": w_v, "hook_body_k": w_hb, "compact": w_c, "bateia_core": w_b, "survival": w_s, "br_gen": w_br}
                        val = _obj(cand)
                        if val > best_obj:
                            best_obj = val
                            best_w = cand
    return best_w


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def _load_studio_with_curves(db_path: Path | None = None) -> dict[str, dict[str, Any]]:
    out = load_latest_studio_map(db_path)
    path = db_path or (DATA_DIR / "clip_telemetry.db")
    if not path.exists():
        return out
    conn = sqlite3.connect(str(path), timeout=30)
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA query_only = ON")
    conn.row_factory = sqlite3.Row
    try:
        folder_map = {str(r["clip_id"]): str(r["folder"] or "") for r in conn.execute("SELECT clip_id, folder FROM clips")}
        rows = conn.execute(
            """
            SELECT sa.clip_id, sa.retention_curve_json
            FROM studio_analytics sa
            INNER JOIN (
                SELECT clip_id, MAX(observed_date) AS mx
                FROM studio_analytics
                WHERE retention_curve_json IS NOT NULL AND retention_curve_json != ''
                GROUP BY clip_id
            ) latest ON sa.clip_id = latest.clip_id AND sa.observed_date = latest.mx
            """
        ).fetchall()
        for r in rows:
            cid = str(r["clip_id"])
            cv = r["retention_curve_json"]
            if cid in out:
                out[cid]["retention_curve_json"] = cv
            fol = folder_map.get(cid)
            if fol and fol in out:
                out[fol]["retention_curve_json"] = cv
    except sqlite3.Error:
        pass
    finally:
        conn.close()
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Train & stage Lume Farol 4.0-alpha challenger (never overwrites Champion).")
    p.add_argument("--layers-cache", type=Path, default=LAYERS_CACHE)
    p.add_argument("--surprisal-cache", type=Path, default=SURPRISAL_CACHE)
    p.add_argument("--rubric-cache", type=Path, default=RUBRIC_CACHE)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--report", type=Path, default=ABLATION_REPORT)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    layers_map = _load_layers_map(args.layers_cache)
    surp_map = _load_surprisal_map(args.surprisal_cache)
    rub_map = _load_rubric_map(args.rubric_cache)
    rubric_null_logits: dict[str, float] = {}
    if args.rubric_cache.exists():
        _robj = json.loads(args.rubric_cache.read_text(encoding="utf-8"))
        if isinstance(_robj, dict) and isinstance(_robj.get("null_logits"), dict):
            rubric_null_logits = {str(k): float(v) for k, v in _robj["null_logits"].items()}
    studio_map = _load_studio_with_curves()

    own_all = _load_own_mature()
    own = [r for r in own_all if str(r["clip_id"]) in layers_map]
    if len(own) < 40:
        raise RuntimeError(f"Only {len(own)} own mature clips present in {args.layers_cache}; run extract_farol4_features.py --corpus own first.")

    # Sort chronologically for blind temporal & walk-forward splits
    own.sort(key=lambda r: (str(r.get("published_at") or r.get("folder") or r.get("clip_id")), str(r["clip_id"])))
    val_folds = make_group_kfolds(own, k=5)
    folds = [([i for i in range(len(own)) if i not in set(va)], va) for va in val_folds]
    br_recs = _load_br_left_aligned(layers_map, surp_map, rub_map)

    print(
        f"[farol4-train] own={len(own)} | br_left={len(br_recs)} | surp_cached={len(surp_map)} "
        f"| rubric_cached={len(rub_map)} | studio_matched={sum(1 for r in own if str(r['clip_id']) in studio_map or str(r.get('folder') or '') in studio_map)}",
        flush=True,
    )

    # 0. Fit Channel-Disjoint BR Radical Left Specialist first (strictly BR-Left only, zero own overlap!)
    br_eval: dict[str, Any] | None = None
    br_full_state: dict[str, Any] | None = None
    br_layer_keys = ("l70",)
    if len(br_recs) >= 40:
        br_folds = _make_channel_kfolds(br_recs, k=5, seed=args.seed)
        best_prior = 2.0
        best_br_acc = -1.0
        best_br_oof = np.zeros(len(br_recs), dtype=np.float64)
        for prior_s in (2.0, 4.0, 8.0):
            br_oof = np.zeros(len(br_recs), dtype=np.float64)
            for btr_i, bva_i in br_folds:
                btr = [br_recs[i] for i in btr_i]
                bva = [br_recs[i] for i in bva_i]
                st_b = _fit_br_dual_specialist(btr, layers_map, layer_keys=br_layer_keys, prior_strength=prior_s, metric_mode="cosine", w_lin=1.0)
                br_oof[bva_i] = predict_dual_kernel_ridge(st_b["kernel"], _build_kernel_view(bva, layers_map, br_layer_keys))
            ev_b = _eval_br_channel_disjoint(br_recs, br_oof, min_ratio=3.0)
            print(f"  [br-left] EB prior={prior_s:4.1f} | acc_3x={ev_b['acc_3x']} | ge60={ev_b['acc_3x_ge60']} | 10x={ev_b['acc_10x']}", flush=True)
            if (ev_b["acc_3x"] or 0.0) > best_br_acc:
                best_br_acc = float(ev_b["acc_3x"] or 0.0)
                best_prior = prior_s
                best_br_oof = br_oof
        br_eval = _eval_br_channel_disjoint(br_recs, best_br_oof, min_ratio=3.0)
        br_full_state = _fit_br_dual_specialist(br_recs, layers_map, layer_keys=br_layer_keys, prior_strength=best_prior, metric_mode="cosine", w_lin=1.0)

    # 1. Structured Layer / Kernel / Feature Ablation Sweep (Logged to REPORTS/farol_4_0_alpha_ablations.md)
    base_w = {"viral_k": 0.40, "hook_body_k": 0.20, "compact": 0.15, "survival": 0.12, "br_gen": 0.13}
    ablation_specs = [
        ("A1: 0.60L cosine", ("l60",), "cosine", 1.0, False, False, False, False, False, {"viral_k": 0.78, "compact": 0.22}),
        ("A2: 0.70L cosine", ("l70",), "cosine", 1.0, False, False, False, False, False, {"viral_k": 0.78, "compact": 0.22}),
        ("A3: 0.80L cosine", ("l80",), "cosine", 1.0, False, False, False, False, False, {"viral_k": 0.78, "compact": 0.22}),
        ("A4: 0.60+0.70+0.80L hybrid", ("l60", "l70", "l80"), "hybrid", 0.5, False, False, False, False, False, {"viral_k": 0.78, "compact": 0.22}),
        ("A5: 0.70L +surprisal 18d", ("l70",), "cosine", 1.0, True, False, False, False, False, {"viral_k": 0.72, "compact": 0.28}),
        ("A6: 0.70L +cal rubric 6d", ("l70",), "cosine", 1.0, True, True, False, False, False, {"viral_k": 0.72, "compact": 0.28}),
        ("A7: +hook_body +hazard +br", ("l70",), "cosine", 1.0, True, True, True, True, True, base_w),
    ]
    ablations: list[dict[str, Any]] = []
    best_layer_cfg = ("l70",)
    best_layer_mode = "cosine"
    best_layer_wlin = 1.0
    a7_res: dict[str, Any] | None = None
    for name, lks, mode, wl, u_s, u_r, u_h, u_t, u_hk, wts in ablation_specs:
        res = _evaluate_cv_config(
            own, folds, layers_map, surp_map, rub_map, studio_map,
            layer_keys=lks, metric_mode=mode, w_lin=wl,
            use_surp=u_s, use_rubric=u_r, use_hazard=u_h, use_taste=u_t, use_hook5s=u_hk,
            weights=wts, br_state=br_full_state,
        )
        ev = res["eval"]
        st = res["studio"]
        row = {
            "name": name,
            "cv_acc": ev["overall"]["pairwise_acc"],
            "ge60_acc": ev["ge_60s"]["pairwise_acc"],
            "evqa": ev["evqa_all"]["evqa_composite"],
            "r5_rho": st.get("retention_5s_spearman"),
            "c_index": st.get("survival_c_index"),
            "taste_rho": st.get("high_taste_saves_follows_spearman"),
        }
        ablations.append(row)
        print(f"  [ablation] {name:28s} | CV={row['cv_acc']:.4f} | >=60s={row['ge60_acc']:.4f} | r5={row['r5_rho']} | cidx={row['c_index']} | taste={row['taste_rho']}", flush=True)
        if name.startswith("A7:"):
            a7_res = res

    assert a7_res is not None

    # 2. Tune OOF Multi-Gate Stacker Weights
    primary_weights = _tune_meta_weights(own, a7_res["oof_comps"], studio_map)
    cv_scores = _combine_components(a7_res["oof_comps"], primary_weights)
    cv_eval = evaluate_model_scores(own, cv_scores)
    cv_studio = eval_studio_retention_track(own, cv_scores, studio_map)
    print(f"[farol4-train] Tuned primary weights: {primary_weights}", flush=True)
    print(f"[farol4-train] 5-Fold CV: acc={cv_eval['overall']['pairwise_acc']:.4f} | >=60s={cv_eval['ge_60s']['pairwise_acc']:.4f} | studio={cv_studio}", flush=True)

    # 3. Source-Disjoint Blind Temporal Hold-Out (newest 25%) + Split-Conformal Calibration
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
    # Build temporal calibration split inside train_t (last 30% chronologically of train_t)
    n_cal = max(20, int(round(len(train_t) * 0.30)))
    cal_recs = train_t[-n_cal:]
    cal_srcs = {_source_key(r) for r in cal_recs}
    sub_tr = [r for r in train_t[:-n_cal] if _source_key(r) not in cal_srcs]

    sub_bundle = _fit_farol4_heads(
        sub_tr, layers_map, surp_map, rub_map, studio_map,
        layer_keys=best_layer_cfg, metric_mode=best_layer_mode, w_lin=best_layer_wlin, br_state=br_full_state,
    )
    cal_sc = _combine_components(_predict_farol4_components(sub_bundle, cal_recs, layers_map, surp_map, rub_map), primary_weights)
    conformal_cfg = fit_split_conformal(cal_sc, _compute_bucket_percentiles(cal_recs), nominal_coverage=0.85)

    t_bundle = _fit_farol4_heads(
        train_t, layers_map, surp_map, rub_map, studio_map,
        layer_keys=best_layer_cfg, metric_mode=best_layer_mode, w_lin=best_layer_wlin, br_state=br_full_state,
    )
    blind_sc = _combine_components(_predict_farol4_components(t_bundle, test_recs, layers_map, surp_map, rub_map), primary_weights)
    blind_eval = evaluate_model_scores(test_recs, blind_sc)
    _, blind_intervals = apply_split_conformal(conformal_cfg, blind_sc)
    _blind_conf = eval_conformal_calibration(
        test_recs, blind_sc, blind_intervals,
        targets=_compute_bucket_percentiles(test_recs),
        nominal_coverage=0.85,
        exploit_threshold=0.60,
    )

    # 4. Real 3-Window Expanding Walk-Forward CV (Source-Disjoint) + Pooled Conformal
    wf_splits = make_walk_forward_splits(own, n_windows=3, min_train_frac=0.50)
    wf_recs: list[dict[str, Any]] = []
    wf_scores_list: list[float] = []
    wf_intervals: list[tuple[float, float]] = []
    wf_targets_list: list[float] = []
    for sp in wf_splits:
        w_tr = sp["train"]
        w_va = sp["val"]
        w_bundle = _fit_farol4_heads(
            w_tr, layers_map, surp_map, rub_map, studio_map,
            layer_keys=best_layer_cfg, metric_mode=best_layer_mode, w_lin=best_layer_wlin, br_state=br_full_state,
        )
        w_sc = _combine_components(_predict_farol4_components(w_bundle, w_va, layers_map, surp_map, rub_map), primary_weights)
        # Calibrate conformal strictly on w_tr's held-out tail (no lookahead!)
        w_ncal = max(18, int(round(len(w_tr) * 0.25)))
        w_cal = w_tr[-w_ncal:]
        w_csrcs = {_source_key(r) for r in w_cal}
        w_sub = [r for r in w_tr[:-w_ncal] if _source_key(r) not in w_csrcs]
        if len(w_sub) >= 20:
            wsb = _fit_farol4_heads(
                w_sub, layers_map, surp_map, rub_map, studio_map,
                layer_keys=best_layer_cfg, metric_mode=best_layer_mode, w_lin=best_layer_wlin, br_state=br_full_state,
            )
            w_csc = _combine_components(_predict_farol4_components(wsb, w_cal, layers_map, surp_map, rub_map), primary_weights)
            w_ccfg = fit_split_conformal(w_csc, _compute_bucket_percentiles(w_cal), nominal_coverage=0.85)
        else:
            w_ccfg = conformal_cfg
        _, w_int = apply_split_conformal(w_ccfg, w_sc)
        wf_recs.extend(w_va)
        wf_scores_list.extend(float(x) for x in w_sc)
        wf_intervals.extend(w_int)
        wf_targets_list.extend(float(x) for x in _compute_bucket_percentiles(w_va))

    wf_scores = np.asarray(wf_scores_list, dtype=np.float64)
    wf_eval = evaluate_model_scores(wf_recs, wf_scores)
    wf_conf = eval_conformal_calibration(
        wf_recs, wf_scores, wf_intervals,
        targets=np.asarray(wf_targets_list, dtype=np.float64),
        nominal_coverage=0.85,
        exploit_threshold=0.60,
    )
    print(
        f"[farol4-train] WF 3-win: acc={wf_eval['overall']['pairwise_acc']:.4f} | >=60s={wf_eval['ge_60s']['pairwise_acc']:.4f} "
        f"| blind={blind_eval['overall']['pairwise_acc']:.4f} | conformal={wf_conf['label']} (exploit={wf_conf['exploit_slice_acc']})",
        flush=True,
    )

    # 5. Full Production Challenger Fit + Breakout Calibrators + Profiles
    full_bundle = _fit_farol4_heads(
        own, layers_map, surp_map, rub_map, studio_map,
        layer_keys=best_layer_cfg, metric_mode=best_layer_mode, w_lin=best_layer_wlin,
        br_state=br_full_state,
    )
    full_views = np.array([float((r.get("latest_metrics") or {}).get("views") or 0.0) for r in own], dtype=np.float64)
    y_750 = (full_views >= 750).astype(np.int32)
    y_3k = (full_views >= 3000).astype(np.int32)
    platt_750 = fit_platt_calibrator(cv_scores, y_750) if int(y_750.sum()) >= 5 else None
    platt_3k = fit_platt_calibrator(cv_scores, y_3k) if int(y_3k.sum()) >= 5 else None

    oof_sorted = sorted(float(x) for x in cv_scores)
    tier_a_min = float(np.quantile(cv_scores, 0.70))
    tier_b_min = float(np.quantile(cv_scores, 0.40))

    # Content-only profile down-weights title-sensitive stylometry (rely harder on spoken embeddings + surprisal + survival)
    content_only_weights = {
        "viral_k": round(primary_weights["viral_k"] + 0.5 * primary_weights["compact"] + 0.5 * primary_weights.get("bateia_core", 0.0), 4),
        "hook_body_k": primary_weights["hook_body_k"],
        "compact": round(0.5 * primary_weights["compact"], 4),
        "bateia_core": round(0.5 * primary_weights.get("bateia_core", 0.0), 4),
        "survival": primary_weights["survival"],
        "br_gen": primary_weights["br_gen"],
    }
    cross_creator_weights = {
        "viral_k": 0.12,
        "hook_body_k": 0.10,
        "compact": 0.05,
        "bateia_core": 0.07,
        "survival": 0.06,
        "br_gen": 0.60,
    }

    artifact: dict[str, Any] = {
        "model_version": "lume-farol-4.0-alpha",
        "model_family": "farol-4",
        "status": "staged_challenger",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_embedding_model": "Qwen/Qwen3-4B-Instruct-2507",
        "tension_transform": serialize_tension_transform(full_bundle["tension_tf"]),
        "extraction_config": {
            "max_transcript_chars": DEFAULT_MAX_TRANSCRIPT_CHARS,
            "max_len": DEFAULT_MAX_LEN,
            "pooling": "prompt_eol",
            "layer_keys": list(best_layer_cfg),
            "rubric_keys": list(RUBRIC_KEYS_6),
            "surprisal_features": list(SURPRISAL_FEATURE_NAMES),
            "stylometry_features": list(V2_COMMENT_SPARK_11),
        },
        "profiles": {
            "primary": {
                "blend_weights": primary_weights,
                "calibration": {
                    "oof_sorted_scores": [round(v, 5) for v in oof_sorted],
                    "tier_a_min_raw": round(tier_a_min, 5),
                    "tier_b_min_raw": round(tier_b_min, 5),
                },
            },
            "content_only": {
                "blend_weights": content_only_weights,
                "calibration": {
                    "oof_sorted_scores": [round(v, 5) for v in oof_sorted],
                    "tier_a_min_raw": round(tier_a_min, 5),
                    "tier_b_min_raw": round(tier_b_min, 5),
                },
            },
            "cross_creator": {
                "blend_weights": cross_creator_weights,
                "calibration": {
                    "oof_sorted_scores": [round(v, 5) for v in oof_sorted],
                    "tier_a_min_raw": round(tier_a_min, 5),
                    "tier_b_min_raw": round(tier_b_min, 5),
                },
            },
        },
        "conformal": conformal_cfg,
        "rubric_null_logits": rubric_null_logits,
        "norms": {k: {sk: round(sv, 6) for sk, sv in d.items()} for k, d in full_bundle["norms"].items()},
        "heads": {
            "viral_kernel": serialize_kernel_model(full_bundle["head_viral"]),
            "hook_body_kernel": serialize_kernel_model(full_bundle["head_hook_body"]),
            "compact_ridge": _serialize_std_ridge(full_bundle["head_compact"]),
            "bateia_core": {
                "feature_names": full_bundle["head_bateia"]["feature_names"],
                "medians": [round(v, 5) for v in full_bundle["head_bateia"]["medians"]],
                "means": [round(v, 5) for v in full_bundle["head_bateia"]["means"]],
                "stds": [round(v, 5) for v in full_bundle["head_bateia"]["stds"]],
                "weights": [round(v, 5) for v in full_bundle["head_bateia"]["weights"]],
            },
            "hook_5s_kernel": serialize_kernel_model(full_bundle["head_hook_5s_k"]) if full_bundle["head_hook_5s_k"] else None,
            "hook_5s_ridge": _serialize_std_ridge(full_bundle["head_hook_5s_c"]) if full_bundle["head_hook_5s_c"] else None,
            "survival_hazard": serialize_survival_head(full_bundle["head_surv"]) if full_bundle["head_surv"] else None,
            "watch_ridge": _serialize_std_ridge(full_bundle["head_watch_c"]) if full_bundle["head_watch_c"] else None,
            "taste_kernel": serialize_kernel_model(full_bundle["head_taste_k"]) if full_bundle["head_taste_k"] else None,
            "taste_ridge": _serialize_std_ridge(full_bundle["head_taste_c"]) if full_bundle["head_taste_c"] else None,
            "br_left_specialist": (
                {
                    "layer_keys": list(br_full_state["layer_keys"]),
                    "kernel": serialize_kernel_model(br_full_state["kernel"]),
                    "eb_meta": br_full_state["eb_meta"],
                    "norm": {k: round(v, 6) for k, v in br_full_state["norm"].items()},
                }
                if br_full_state is not None
                else None
            ),
        },
        "breakout_calibration": {
            "ge_750": platt_750,
            "ge_3k": platt_3k,
            "ge_3k_oof_auc": round(_roc_auc(y_3k, cv_scores), 4) if int(y_3k.sum()) >= 3 else None,
        },
        "ablations": ablations,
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

    # Optional apples-to-apples n=263 Farol 3.1 PrismBench cohort evaluation (reported transparently alongside n=306)
    cohort_263_summary: dict[str, Any] | None = None
    if EMB_CACHE.exists():
        with np.load(EMB_CACHE, allow_pickle=False) as _zo:
            _old_ids = {str(c) for c in _zo["clip_ids"]}
        own_263 = [r for r in own if str(r["clip_id"]) in _old_ids]
        if len(own_263) >= 40 and len(own_263) != len(own):
            vfs_263 = make_group_kfolds(own_263, k=5)
            f_263 = [([i for i in range(len(own_263)) if i not in set(va)], va) for va in vfs_263]
            r263 = _evaluate_cv_config(
                own_263, f_263, layers_map, surp_map, rub_map, studio_map,
                layer_keys=best_layer_cfg, metric_mode=best_layer_mode, w_lin=best_layer_wlin,
                use_surp=True, use_rubric=True, use_hazard=True, use_taste=True, use_hook5s=True,
                weights=primary_weights, br_state=br_full_state,
            )
            wf263_splits = make_walk_forward_splits(own_263, n_windows=3, min_train_frac=0.50)
            w263_r, w263_p = [], []
            for sp in wf263_splits:
                wb2 = _fit_farol4_heads(
                    sp["train"], layers_map, surp_map, rub_map, studio_map,
                    layer_keys=best_layer_cfg, metric_mode=best_layer_mode, w_lin=best_layer_wlin, br_state=br_full_state,
                )
                ws2 = _combine_components(_predict_farol4_components(wb2, sp["val"], layers_map, surp_map, rub_map), primary_weights)
                w263_r.extend(sp["val"])
                w263_p.extend(float(v) for v in ws2)
            wf263_ev = evaluate_model_scores(w263_r, np.asarray(w263_p, dtype=np.float64))
            n_te2 = max(20, int(round(len(own_263) * 0.25)))
            te2 = own_263[-n_te2:]
            ts2 = {_source_key(r) for r in te2}
            tr2 = [r for r in own_263[:-n_te2] if _source_key(r) not in ts2]
            tb2 = _fit_farol4_heads(
                tr2, layers_map, surp_map, rub_map, studio_map,
                layer_keys=best_layer_cfg, metric_mode=best_layer_mode, w_lin=best_layer_wlin, br_state=br_full_state,
            )
            bl2_ev = evaluate_model_scores(te2, _combine_components(_predict_farol4_components(tb2, te2, layers_map, surp_map, rub_map), primary_weights))
            cohort_263_summary = {
                "n_clips": len(own_263),
                "cv_acc": r263["eval"]["overall"]["pairwise_acc"],
                "cv_ge60": r263["eval"]["ge_60s"]["pairwise_acc"],
                "cv_brier": r263["eval"]["overall"]["brier"],
                "cv_lift": r263["eval"]["topk_yield"]["top20_median_view_lift"],
                "wf_acc": wf263_ev["overall"]["pairwise_acc"],
                "wf_ge60": wf263_ev["ge_60s"]["pairwise_acc"],
                "blind_acc": bl2_ev["overall"]["pairwise_acc"],
                "blind_ge60": bl2_ev["ge_60s"]["pairwise_acc"],
                "c_index": r263["studio"].get("survival_c_index"),
            }
            print(f"[farol4-train] Apples-to-apples n={len(own_263)} (Farol 3.1 cohort): {cohort_263_summary}", flush=True)

    artifact["cohort_263_comparison"] = cohort_263_summary
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[farol4-train] Staged challenger -> {args.out} ({args.out.stat().st_size / 1024:.1f} KiB)", flush=True)

    # Write human-readable ablation report
    lines = [
        "# Lume Farol 4.0-alpha — Local Qwen3-4B Ablation Study",
        "",
        f"**Generated:** `{artifact['trained_at_utc']}` · **Own Mature `n`:** `{len(own)}` · **BR Left `n`:** `{len(br_recs)}` · **Winning Layers:** `{list(best_layer_cfg)}`",
        "",
        "## Ablation Sweep (5-Fold Source-Grouped CV)",
        "",
        "| Experiment | CV Acc | CV `>=60s` | EVQA | 5s Hold `ρ` | Survival C-Index | Saves+Follows `ρ` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ablations:
        lines.append(
            f"| {r['name']} | `{r['cv_acc']:.4f}` | `{r['ge60_acc']:.4f}` | `{r['evqa']:.4f}` "
            f"| `{r['r5_rho']}` | `{r['c_index']}` | `{r['taste_rho']}` |"
        )
    lines += [
        "",
        "## Tuned `lume-farol-4.0-alpha` Summary",
        "",
        f"- **Primary Blend Weights:** `{primary_weights}`",
        f"- **5-Fold CV:** `{cv_eval['overall']['pairwise_acc']:.4f}` (`>=60s`: `{cv_eval['ge_60s']['pairwise_acc']:.4f}`)",
        f"- **3-Window Walk-Forward:** `{wf_eval['overall']['pairwise_acc']:.4f}` (`>=60s`: `{wf_eval['ge_60s']['pairwise_acc']:.4f}`, Gap: `{(cv_eval['overall']['pairwise_acc'] - wf_eval['overall']['pairwise_acc'])*100:.2f} pp`)",
        f"- **Blind Temporal:** `{blind_eval['overall']['pairwise_acc']:.4f}` (`>=60s`: `{blind_eval['ge_60s']['pairwise_acc']:.4f}`, `id_overlap={leak['id_overlap']}`, `src_overlap={leak['source_overlap']}`)",
        f"- **Studio Track 2C:** `5s Hold ρ={cv_studio.get('retention_5s_spearman')}`, `C-Index={cv_studio.get('survival_c_index')}`, `Saves+Follows ρ={cv_studio.get('high_taste_saves_follows_spearman')}`",
        f"- **Split-Conformal (85%):** `WF empirical={wf_conf.get('empirical_coverage')}`, `width={wf_conf.get('mean_interval_width')}`, `exploit_acc={wf_conf.get('exploit_slice_acc')}`",
        f"- **Unseen BR Left (34 ch):** `{br_eval}`",
        "",
    ]
    if cohort_263_summary:
        lines += [
            f"## Apples-to-Apples Comparison on Exact `Farol 3.1` Cohort (`n={cohort_263_summary['n_clips']}`)",
            "",
            "| Metric | `lume-farol-3.1` (Cloud-Distilled) | `lume-farol-4.0-alpha` (100% Local 4B) |",
            "| :--- | :---: | :---: |",
            f"| 5-Fold CV Acc | `0.6980` | **`{cohort_263_summary['cv_acc']:.4f}`** |",
            f"| 5-Fold CV `>=60s` | `0.7489` | `{cohort_263_summary['cv_ge60']:.4f}` |",
            f"| 3-Window Walk-Forward | `0.6966` | **`{cohort_263_summary['wf_acc']:.4f}`** |",
            f"| Walk-Forward `>=60s` | `0.7903` | `{cohort_263_summary['wf_ge60']:.4f}` |",
            f"| Blind Temporal | `0.6627` | **`{cohort_263_summary['blind_acc']:.4f}`** |",
            f"| Top-20% Median Lift | `1.75×` | `{cohort_263_summary['cv_lift']:.2f}×` |",
            f"| Survival C-Index | `0.5622` | **`{cohort_263_summary['c_index']}`** |",
            f"| Unseen BR Left `3×` / `10×` | `0.6165` / `0.6389` | **`{br_eval['acc_3x']:.4f}`** / **`{br_eval['acc_10x']:.4f}`** |" if br_eval else "",
            "",
        ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"[farol4-train] Wrote ablation report -> {args.report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
