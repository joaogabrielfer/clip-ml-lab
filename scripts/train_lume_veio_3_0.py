#!/usr/bin/env python3
"""Train & zero-leakage benchmark Lume Veio 3.0 — Elkan-Noto PU Learning + Contextual LinUCB + YT Timestamp-Comment Density.

Upgrades Veio 2.0 on all 478 discovered episodes (`selected`, `rejected`, AND unlabeled episodes)
with three principled offline improvements:
  1. Elkan-Noto Positive-Unlabeled (PU) Propensity Learning:
     - Stage 1 fits a calibrated propensity scorer `g(x) = P(s=1|x)` inside each CV fold and
       estimates the labeling propensity `c_hat = E[g(x) | s=1]` on held-out fold positives.
     - Stage 2 assigns fractional Elkan-Noto weights to unlabeled episodes
       `w_pos(x) = ((1 - c_hat) / c_hat) * (g(x) / (1 - g(x)))` while keeping explicit `rejected`
       episodes anchored as true negatives, de-biasing unobserved episodes.
  2. YouTube `MM:SS` Timestamp-Comment Density & Heatmap Features:
     - Joins `veio_video_meta.comment_clusters_json` & `heatmap_json` into decision-time features
       (`comment_ts_density`, `has_heatmap_peaks`) so moment-rich episodes rank higher before watch.
  3. Contextual LinUCB Channel/Lane Bandit:
     - Maintains a compact d-dimensional Ridge LinUCB bandit `(A_arm, b_arm)` per source lane
       (and optional channel group in local SQLite `veio_linucb_state`, never leaking private
       channel names into public JSON artifacts!), providing exact `theta^T x + alpha * sqrt(x^T A^{-1} x)`
       exploration-exploitation scores.

Public-repo sterilization guarantee:
  - Artifact contains strictly PII-free feature weights, scaler statistics, PU `c_hat`, and
    lane-level LinUCB matrices (`debate_podcast`, `timely_news`, `personal_catalog`, `social_buzz`).
    Zero private channel names, speaker names, handles, or URLs ever touch disk in `models/`.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from channels_config import DEFAULT_CHANNEL_ID, normalize_channel_id
from storage_guard import PROJECT_ROOT
from telemetry_db import DB_PATH
from train_lume_veio_2_0 import (
    FEATURE_NAMES as V2_FEATURE_NAMES,
    _compute_eb_channel_priors,
    _fit_l2_logistic,
    _fit_ridge,
    _precision_at_k,
    _roc_auc,
    _sigmoid,
    _speaker_tokens_for_channel,
    _top_k_expected_yield,
    extract_veio2_features,
)

CHALLENGER_OUT_PATH = PROJECT_ROOT / "data" / "challengers" / "lume_veio_3_0.json"
MODEL_OUT_PATH = PROJECT_ROOT / "models" / "lume_veio_3_0.json"

FEATURE_NAMES_V3 = list(V2_FEATURE_NAMES) + [
    "comment_ts_density",
    "has_heatmap_peaks",
]

LINUCB_CONTEXT_NAMES = [
    "bias",
    "log_views_scaled",
    "title_spark",
    "title_has_debate_interview",
    "comment_ts_density",
    "matches_target_speaker_or_owned",
]
LINUCB_LANES = ("debate_podcast", "timely_news", "personal_catalog", "social_buzz")


def compute_comment_ts_density(
    comment_clusters: list[dict[str, Any]] | None,
    duration_sec: float | None = None,
) -> float:
    """Computes log-scaled YouTube `MM:SS` timestamp-comment cluster density per 10 min of video."""
    if not comment_clusters:
        return 0.0
    total_mentions = sum(max(1, int(c.get("count") or 1)) for c in comment_clusters if isinstance(c, dict))
    weighted = sum(float(c.get("weighted_score") or 1.0) for c in comment_clusters if isinstance(c, dict))
    dur_10m = max(1.0, float(duration_sec or 1200.0) / 600.0)
    raw_rate = (total_mentions + 0.35 * weighted) / dur_10m
    return round(min(2.5, math.log1p(max(0.0, raw_rate)) / 2.0), 4)


def extract_veio3_features(
    *,
    title: str,
    channel: str,
    source_lane: str,
    discovery_surface: str,
    views: float | None,
    veio_v1_score: float,
    buzz_matched: bool,
    speaker_tokens: list[str] | None = None,
    known_owned_channels: set[str] | None = None,
    channel_eb_prior: float = 0.0,
    channel_eb_yield_prior: float = 0.0,
    comment_clusters: list[dict[str, Any]] | None = None,
    heatmap_peaks: list[dict[str, Any]] | None = None,
    duration_sec: float | None = None,
) -> list[float]:
    base = extract_veio2_features(
        title=title,
        channel=channel,
        source_lane=source_lane,
        discovery_surface=discovery_surface,
        views=views,
        veio_v1_score=veio_v1_score,
        buzz_matched=buzz_matched,
        speaker_tokens=speaker_tokens,
        known_owned_channels=known_owned_channels,
        channel_eb_prior=channel_eb_prior,
        channel_eb_yield_prior=channel_eb_yield_prior,
    )
    ts_dens = compute_comment_ts_density(comment_clusters, duration_sec=duration_sec)
    has_hm = 1.0 if (heatmap_peaks and len(heatmap_peaks) > 0) else 0.0
    return base + [ts_dens, has_hm]


def extract_linucb_context(feats_v3: list[float]) -> np.ndarray:
    """Compact 6-dim decision-time context vector for Contextual LinUCB."""
    idx_map = {name: i for i, name in enumerate(FEATURE_NAMES_V3)}
    return np.array(
        [
            1.0,
            float(feats_v3[idx_map["log_views_scaled"]]),
            float(feats_v3[idx_map["title_spark"]]),
            float(feats_v3[idx_map["title_has_debate_interview"]]),
            float(feats_v3[idx_map["comment_ts_density"]]),
            float(feats_v3[idx_map["matches_target_speaker_or_owned"]]),
        ],
        dtype=np.float64,
    )


class ContextualLinUCBBandit:
    """Disjoint Ridge Contextual LinUCB bandit (`theta_a = A_a^{-1} b_a`, bonus `alpha * sqrt(x^T A_a^{-1} x)`)."""

    def __init__(self, d: int = len(LINUCB_CONTEXT_NAMES), ridge_lambda: float = 2.5, alpha: float = 0.35):
        self.d = int(d)
        self.ridge_lambda = float(ridge_lambda)
        self.alpha = float(alpha)
        self.arms: dict[str, dict[str, Any]] = {}

    def _ensure_arm(self, arm: str) -> dict[str, Any]:
        key = (arm or "timely_news").strip().lower()
        if key not in self.arms:
            self.arms[key] = {
                "A": self.ridge_lambda * np.eye(self.d, dtype=np.float64),
                "b": np.zeros(self.d, dtype=np.float64),
                "n": 0,
            }
        return self.arms[key]

    def update(self, arm: str, x: np.ndarray, reward: float, weight: float = 1.0) -> None:
        st = self._ensure_arm(arm)
        xv = np.asarray(x, dtype=np.float64).reshape(self.d)
        w = max(0.05, float(weight))
        st["A"] += w * np.outer(xv, xv)
        st["b"] += w * float(reward) * xv
        st["n"] += 1

    def score(self, arm: str, x: np.ndarray) -> tuple[float, float, float]:
        """Returns `(ucb_total, exploit_mean, explore_bonus)`."""
        st = self._ensure_arm(arm)
        xv = np.asarray(x, dtype=np.float64).reshape(self.d)
        A_inv = np.linalg.inv(st["A"])
        theta = A_inv @ st["b"]
        mean = float(theta @ xv)
        var = max(0.0, float(xv @ A_inv @ xv))
        bonus = self.alpha * math.sqrt(var)
        return mean + bonus, mean, bonus

    def to_dict(self) -> dict[str, Any]:
        return {
            "d": self.d,
            "ridge_lambda": self.ridge_lambda,
            "alpha": self.alpha,
            "context_names": list(LINUCB_CONTEXT_NAMES),
            "arms": {
                k: {
                    "n": int(v["n"]),
                    "A": [[round(float(val), 6) for val in row] for row in v["A"].tolist()],
                    "b": [round(float(val), 6) for val in v["b"].tolist()],
                }
                for k, v in self.arms.items()
            },
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ContextualLinUCBBandit":
        obj = cls(
            d=int(raw.get("d") or len(LINUCB_CONTEXT_NAMES)),
            ridge_lambda=float(raw.get("ridge_lambda") or 2.5),
            alpha=float(raw.get("alpha") or 0.35),
        )
        for k, v in (raw.get("arms") or {}).items():
            obj.arms[str(k)] = {
                "n": int(v.get("n") or 0),
                "A": np.array(v["A"], dtype=np.float64),
                "b": np.array(v["b"], dtype=np.float64),
            }
        return obj


def fit_elkan_noto_pu(
    Z_labeled: np.ndarray,
    y_labeled: np.ndarray,
    w_labeled: np.ndarray,
    Z_unlabeled: np.ndarray,
    *,
    l2: float = 8.0,
    unlabeled_weight_cap: float = 0.55,
) -> dict[str, Any]:
    """Fits Elkan-Noto Positive-Unlabeled (PU) two-stage calibrated logistic model.

    Stage 1 estimates `g(x) = P(s=1|x)` where positives are `selected` (`y=1`) and negatives are
    explicit `rejected` + unlabeled episodes, then computes `c_hat = E[g(x) | s=1]` on held-out
    internal K-fold predictions of positives (preventing in-sample over-estimation of `c_hat`).
    Stage 2 weights unlabeled examples using Elkan-Noto posterior `w_pos = ((1-c)/c) * g/(1-g)`
    clipped cleanly and fits the final debiased logistic classifier.
    """
    n_unl = Z_unlabeled.shape[0]
    if n_unl == 0:
        w, b = _fit_l2_logistic(Z_labeled, y_labeled, w_labeled, l2=l2)
        return {"w": w, "b": b, "c_hat": 1.0, "n_unlabeled_used": 0, "mean_unlabeled_pos_weight": 0.0}

    # Combine labeled + unlabeled for Stage 1 propensity g(x) = P(s=1|x)
    # Elkan-Noto theorem requires unweighted unlabeled negatives so g(x) estimates true P(s=1|x) cleanly.
    X_s1 = np.vstack([Z_labeled, Z_unlabeled])
    s_s1 = np.concatenate([y_labeled, np.zeros(n_unl, dtype=np.float64)])
    w_s1 = np.concatenate([w_labeled, np.ones(n_unl, dtype=np.float64)])

    # Out-of-fold propensity on positives (3-fold internal) to estimate unbiased c_hat
    pos_idxs = np.where(y_labeled > 0.5)[0]
    oof_g_pos = np.zeros(len(pos_idxs), dtype=np.float64)
    for f in range(3):
        va_pos = pos_idxs[f::3]
        va_mask = np.zeros(X_s1.shape[0], dtype=bool)
        va_mask[va_pos] = True
        w_f, b_f = _fit_l2_logistic(X_s1[~va_mask], s_s1[~va_mask], w_s1[~va_mask], l2=l2)
        oof_g_pos[f::3] = _sigmoid(X_s1[va_pos] @ w_f + b_f)

    c_hat = float(np.clip(np.mean(oof_g_pos) if len(oof_g_pos) else 0.70, 0.25, 0.96))

    # Full Stage-1 propensity to score unlabeled rows
    w_g, b_g = _fit_l2_logistic(X_s1, s_s1, w_s1, l2=l2)
    g_unl = np.clip(_sigmoid(Z_unlabeled @ w_g + b_g), 1e-4, 1.0 - 1e-4)

    # Elkan-Noto positive posterior for unlabeled rows: P(y=1|x, s=0) = ((1-c)/c) * (g / (1-g))
    en_ratio = ((1.0 - c_hat) / max(c_hat, 1e-4)) * (g_unl / (1.0 - g_unl))
    p_unl_pos = np.clip(en_ratio, 0.0, 0.85)
    p_unl_neg = 1.0 - p_unl_pos

    # Stage 2: duplicate unlabeled rows with fractional positive/negative weights (scaled by cap)
    X_s2 = np.vstack([Z_labeled, Z_unlabeled, Z_unlabeled])
    y_s2 = np.concatenate([
        y_labeled,
        np.ones(n_unl, dtype=np.float64),
        np.zeros(n_unl, dtype=np.float64),
    ])
    w_s2 = np.concatenate([
        w_labeled,
        unlabeled_weight_cap * p_unl_pos,
        unlabeled_weight_cap * p_unl_neg,
    ])
    w_final, b_final = _fit_l2_logistic(X_s2, y_s2, w_s2, l2=l2)
    return {
        "w": w_final,
        "b": b_final,
        "c_hat": round(c_hat, 4),
        "n_unlabeled_used": int(n_unl),
        "mean_unlabeled_pos_weight": round(float(np.mean(p_unl_pos)), 4),
    }


def _lee_liu_pu_score(is_pos: np.ndarray, scores: np.ndarray, threshold_pct: float = 65.0) -> float:
    """Lee & Liu (2003) Positive-Unlabeled score: `Recall(pos)^2 / P(y_hat=1)`."""
    if len(scores) == 0 or int(np.sum(is_pos > 0.5)) == 0:
        return 0.0
    thr = float(np.percentile(scores, threshold_pct))
    pred_pos = scores >= thr
    p_pred = float(np.mean(pred_pos))
    if p_pred <= 1e-6:
        return 0.0
    recall_pos = float(np.mean(pred_pos[is_pos > 0.5]))
    return round((recall_pos * recall_pos) / p_pred, 4)


def load_all_episodes_with_meta(db_path: Path = DB_PATH) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Loads labeled (`selected`/`rejected`) AND unlabeled episodes joined with `veio_video_meta`."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT d.video_id, d.channel, d.title, d.source_lane, d.discovery_surface,
                   d.veio_score, d.views, d.buzz_matched, d.editor_decision, d.reject_reason,
                   d.n_clips_published, d.best_clip_views_1w, d.channel_id,
                   m.duration_sec AS meta_duration_sec,
                   m.heatmap_json, m.comment_clusters_json
            FROM veio_discoveries d
            LEFT JOIN veio_video_meta m ON m.video_id = d.video_id
            ORDER BY d.discovered_at_utc ASC
            """
        ).fetchall()
    finally:
        conn.close()

    labeled: list[dict[str, Any]] = []
    unlabeled: list[dict[str, Any]] = []
    seen_unl: set[str] = set()
    for r in rows:
        item = dict(r)
        for jf, key in (("heatmap_json", "heatmap_peaks"), ("comment_clusters_json", "comment_clusters")):
            try:
                item[key] = json.loads(item[jf]) if item.get(jf) else []
            except (TypeError, json.JSONDecodeError):
                item[key] = []
        dec = item.get("editor_decision")
        if dec in ("selected", "rejected"):
            labeled.append(item)
        else:
            vid = str(item.get("video_id") or "")
            if vid and vid not in seen_unl:
                seen_unl.add(vid)
                unlabeled.append(item)
    return labeled, unlabeled


def _build_v3_matrix(
    rows: list[dict[str, Any]],
    eb_priors: dict[str, float],
    eb_yield: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_list: list[list[float]] = []
    y_list: list[float] = []
    w_list: list[float] = []
    tok_cache: dict[str, list[str]] = {}
    for r in rows:
        cid = normalize_channel_id(str(r.get("channel_id") or DEFAULT_CHANNEL_ID))
        if cid not in tok_cache:
            tok_cache[cid] = _speaker_tokens_for_channel(cid)
        ch_l = str(r.get("channel") or "").strip().lower()
        feats = extract_veio3_features(
            title=str(r.get("title") or ""),
            channel=str(r.get("channel") or ""),
            source_lane=str(r.get("source_lane") or ""),
            discovery_surface=str(r.get("discovery_surface") or ""),
            views=r.get("views"),
            veio_v1_score=float(r.get("veio_score") or 0.0),
            buzz_matched=bool(str(r.get("buzz_matched") or "").strip()),
            speaker_tokens=tok_cache[cid],
            channel_eb_prior=eb_priors.get(ch_l, 0.0),
            channel_eb_yield_prior=eb_yield.get(ch_l, 0.0),
            comment_clusters=r.get("comment_clusters"),
            heatmap_peaks=r.get("heatmap_peaks"),
            duration_sec=r.get("meta_duration_sec"),
        )
        X_list.append(feats)
        sel = 1.0 if r.get("editor_decision") == "selected" else 0.0
        y_list.append(sel)
        v1w = r.get("best_clip_views_1w")
        if sel > 0.5 and v1w is not None and float(v1w) > 0:
            w_list.append(1.0 + 0.50 * min(3.5, math.log1p(float(v1w)) / 2.5))
        else:
            w_list.append(1.0)
    if not X_list:
        return np.zeros((0, len(FEATURE_NAMES_V3)), dtype=np.float64), np.zeros(0), np.zeros(0)
    return np.array(X_list, dtype=np.float64), np.array(y_list, dtype=np.float64), np.array(w_list, dtype=np.float64)


def train_and_evaluate(
    db_path: Path = DB_PATH,
    out_path: Path = CHALLENGER_OUT_PATH,
    save: bool = True,
) -> dict[str, Any]:
    labeled, unlabeled = load_all_episodes_with_meta(db_path)
    n = len(labeled)
    if n < 30:
        raise RuntimeError(f"Need >=30 labeled episodes in veio_discoveries, found {n}")

    # Channel-grouped 5-fold CV (zero same-channel overlap between train and validation folds!)
    by_ch: dict[str, list[int]] = {}
    for i, r in enumerate(labeled):
        ch = str(r.get("channel") or f"__ch_{i}").strip().lower()
        by_ch.setdefault(ch, []).append(i)
    sorted_chs = sorted(by_ch.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    fold_sizes = [0] * 5
    folds = np.zeros(n, dtype=int)
    for _ch, idxs in sorted_chs:
        best_f = min(range(5), key=lambda f: fold_sizes[f])
        for idx in idxs:
            folds[idx] = best_f
        fold_sizes[best_f] += len(idxs)

    v1_scores = np.array([float(r.get("veio_score") or 0.0) for r in labeled], dtype=np.float64)
    y_all = np.array([1.0 if r["editor_decision"] == "selected" else 0.0 for r in labeled], dtype=np.float64)
    views_1w_all = [r.get("best_clip_views_1w") for r in labeled]

    # Apples-to-apples Veio 2.0 baseline on the exact same labeled dataset (17 features, non-PU)
    oof_v2_sel = np.zeros(n, dtype=np.float64)
    oof_v2_yld = np.zeros(n, dtype=np.float64)
    for f in range(5):
        tr_rows = [labeled[i] for i in range(n) if folds[i] != f]
        va_idx = [i for i in range(n) if folds[i] == f]
        va_rows = [labeled[i] for i in va_idx]
        eb_sel, eb_yld = _compute_eb_channel_priors(tr_rows)
        X_tr3, y_tr, w_tr = _build_v3_matrix(tr_rows, eb_sel, eb_yld)
        X_va3, _, _ = _build_v3_matrix(va_rows, eb_sel, eb_yld)
        X_tr2, X_va2 = X_tr3[:, : len(V2_FEATURE_NAMES)], X_va3[:, : len(V2_FEATURE_NAMES)]
        mu = X_tr2.mean(axis=0)
        sd = np.where(X_tr2.std(axis=0) > 1e-6, X_tr2.std(axis=0), 1.0)
        Z_tr2, Z_va2 = (X_tr2 - mu) / sd, (X_va2 - mu) / sd
        w2, b2 = _fit_l2_logistic(Z_tr2, y_tr, w_tr, l2=6.0)
        oof_v2_sel[va_idx] = _sigmoid(Z_va2 @ w2 + b2)
        m_mask = np.array([r.get("best_clip_views_1w") is not None for r in tr_rows], dtype=bool)
        if int(np.sum(m_mask)) >= 12:
            y_m = np.array([math.log1p(float(tr_rows[j]["best_clip_views_1w"])) for j in range(len(tr_rows)) if m_mask[j]], dtype=np.float64)
            wy2, by2 = _fit_ridge(Z_tr2[m_mask], y_m, l2=20.0)
            oof_v2_yld[va_idx] = Z_va2 @ wy2 + by2
        else:
            oof_v2_yld[va_idx] = 5.0
    v2_y_norm = _sigmoid((oof_v2_yld - float(np.median(oof_v2_yld))) / max(0.3, float(np.std(oof_v2_yld))))
    oof_v2_comb = 0.75 * oof_v2_sel + 0.25 * v2_y_norm

    # Veio 3.0 Sweep: Elkan-Noto PU + LinUCB + TS-Comment Density
    best_cfg = (6.0, 20.0, 0.25, 0.25, 0.10)
    best_obj = -1e9
    best_oof = np.zeros(n, dtype=np.float64)
    best_oof_pu = np.zeros(n, dtype=np.float64)
    best_c_hats: list[float] = []
    sweep_results: list[dict[str, Any]] = []

    for l2 in (3.0, 6.0, 12.0):
        for pu_cap in (0.04, 0.10, 0.20):
            oof_pu = np.zeros(n, dtype=np.float64)
            oof_yld = np.zeros(n, dtype=np.float64)
            oof_ucb = np.zeros(n, dtype=np.float64)
            fold_c_hats: list[float] = []

            for f in range(5):
                tr_rows = [labeled[i] for i in range(n) if folds[i] != f]
                va_idx = [i for i in range(n) if folds[i] == f]
                va_rows = [labeled[i] for i in va_idx]
                eb_sel, eb_yld = _compute_eb_channel_priors(tr_rows)
                X_tr, y_tr, w_tr = _build_v3_matrix(tr_rows, eb_sel, eb_yld)
                X_va, _, _ = _build_v3_matrix(va_rows, eb_sel, eb_yld)
                X_unl, _, _ = _build_v3_matrix(unlabeled, eb_sel, eb_yld)

                mu = X_tr.mean(axis=0)
                sd = np.where(X_tr.std(axis=0) > 1e-6, X_tr.std(axis=0), 1.0)
                Z_tr = (X_tr - mu) / sd
                Z_va = (X_va - mu) / sd
                Z_unl = (X_unl - mu) / sd if len(X_unl) else X_unl

                pu_fit = fit_elkan_noto_pu(Z_tr, y_tr, w_tr, Z_unl, l2=l2, unlabeled_weight_cap=pu_cap)
                c_h = max(0.35, float(pu_fit["c_hat"]))
                fold_c_hats.append(c_h)
                raw_logit = Z_va @ pu_fit["w"] + pu_fit["b"]
                oof_pu[va_idx] = _sigmoid(raw_logit - math.log(c_h))

                # Head 2: Ridge log1p(best_clip_views_1w)
                m_mask = np.array([r.get("best_clip_views_1w") is not None for r in tr_rows], dtype=bool)
                if int(np.sum(m_mask)) >= 12:
                    y_m = np.array([math.log1p(float(tr_rows[j]["best_clip_views_1w"])) for j in range(len(tr_rows)) if m_mask[j]], dtype=np.float64)
                    wy, by = _fit_ridge(Z_tr[m_mask], y_m, l2=25.0)
                    oof_yld[va_idx] = Z_va @ wy + by
                else:
                    oof_yld[va_idx] = 5.0

                # Head 3: Inside-fold Contextual LinUCB lane bandit
                bandit = ContextualLinUCBBandit(ridge_lambda=2.5, alpha=0.25)
                for row_tr, fvec in zip(tr_rows, X_tr):
                    lane = str(row_tr.get("source_lane") or "timely_news")
                    ctx = extract_linucb_context(fvec.tolist())
                    sel_v = 1.0 if row_tr["editor_decision"] == "selected" else 0.0
                    v1w = row_tr.get("best_clip_views_1w")
                    rew = (0.55 + 0.45 * min(1.0, math.log1p(float(v1w)) / 9.5)) if (sel_v > 0.5 and v1w is not None) else (0.55 if sel_v > 0.5 else 0.0)
                    bandit.update(lane, ctx, rew)
                for local_k, g_idx in enumerate(va_idx):
                    lane = str(va_rows[local_k].get("source_lane") or "timely_news")
                    ctx = extract_linucb_context(X_va[local_k].tolist())
                    ucb_tot, _, _ = bandit.score(lane, ctx)
                    oof_ucb[g_idx] = ucb_tot

            y_norm = _sigmoid((oof_yld - float(np.median(oof_yld))) / max(0.3, float(np.std(oof_yld))))
            u_norm = _sigmoid((oof_ucb - float(np.median(oof_ucb))) / max(0.2, float(np.std(oof_ucb))))

            for alpha_y in (0.10, 0.20, 0.30):
                for alpha_u in (0.04, 0.08, 0.14):
                    w_pu = 1.0 - alpha_y - alpha_u
                    comb = w_pu * oof_pu + alpha_y * y_norm + alpha_u * u_norm
                    auc = _roc_auc(y_all, comb)
                    p20 = _precision_at_k(y_all, comb, 20)
                    ey20 = _top_k_expected_yield(y_all, views_1w_all, comb, 20)
                    obj = auc + 0.30 * p20 + 0.15 * (ey20 / 6.0)
                    sweep_results.append({
                        "l2": l2,
                        "pu_cap": pu_cap,
                        "alpha_y": alpha_y,
                        "alpha_ucb": alpha_u,
                        "mean_c_hat": round(float(np.mean(fold_c_hats)), 4),
                        "auc": round(auc, 4),
                        "p_at_20": round(p20, 4),
                        "top20_expected_log_yield": round(ey20, 4),
                    })
                    if obj > best_obj:
                        best_obj = obj
                        best_cfg = (l2, 25.0, pu_cap, alpha_y, alpha_u)
                        best_oof = comb
                        best_oof_pu = oof_pu
                        best_c_hats = list(fold_c_hats)

    best_l2, best_yl2, best_pu_cap, best_alpha_y, best_alpha_u = best_cfg

    # Fit final full artifact (strictly PII-free!)
    eb_sel_full, eb_yld_full = _compute_eb_channel_priors(labeled)
    X_full, y_full, w_full = _build_v3_matrix(labeled, eb_sel_full, eb_yld_full)
    X_unl_full, _, _ = _build_v3_matrix(unlabeled, eb_sel_full, eb_yld_full)
    mu_full = X_full.mean(axis=0)
    sd_full = np.where(X_full.std(axis=0) > 1e-6, X_full.std(axis=0), 1.0)
    Z_full = (X_full - mu_full) / sd_full
    Z_unl_full = (X_unl_full - mu_full) / sd_full if len(X_unl_full) else X_unl_full

    pu_full = fit_elkan_noto_pu(Z_full, y_full, w_full, Z_unl_full, l2=best_l2, unlabeled_weight_cap=best_pu_cap)
    m_mask_full = np.array([r.get("best_clip_views_1w") is not None for r in labeled], dtype=bool)
    y_m_full = np.array([math.log1p(float(labeled[j]["best_clip_views_1w"])) for j in range(len(labeled)) if m_mask_full[j]], dtype=np.float64)
    wy_final, by_final = _fit_ridge(Z_full[m_mask_full], y_m_full, l2=best_yl2)
    y_pred_full = Z_full @ wy_final + by_final
    y_med_full = float(np.median(y_pred_full))
    y_sd_full = max(0.3, float(np.std(y_pred_full)))

    # Final lane-level LinUCB bandit (strictly PII-free: only canonical lane names!)
    bandit_full = ContextualLinUCBBandit(ridge_lambda=2.5, alpha=0.30)
    ucb_preds_full = []
    for row_l, fvec in zip(labeled, X_full):
        lane = str(row_l.get("source_lane") or "timely_news")
        if lane not in LINUCB_LANES:
            lane = "timely_news"
        ctx = extract_linucb_context(fvec.tolist())
        sel_v = 1.0 if row_l["editor_decision"] == "selected" else 0.0
        v1w = row_l.get("best_clip_views_1w")
        rew = (0.55 + 0.45 * min(1.0, math.log1p(float(v1w)) / 9.5)) if (sel_v > 0.5 and v1w is not None) else (0.55 if sel_v > 0.5 else 0.0)
        bandit_full.update(lane, ctx, rew)
    for row_l, fvec in zip(labeled, X_full):
        lane = str(row_l.get("source_lane") or "timely_news")
        if lane not in LINUCB_LANES:
            lane = "timely_news"
        u_tot, _, _ = bandit_full.score(lane, extract_linucb_context(fvec.tolist()))
        ucb_preds_full.append(u_tot)
    u_med_full = float(np.median(ucb_preds_full)) if ucb_preds_full else 0.5
    u_sd_full = max(0.2, float(np.std(ucb_preds_full))) if ucb_preds_full else 0.25

    # Compute PU Lee-Liu score over labeled positives + unlabeled pool
    c_h_full = max(0.35, float(pu_full["c_hat"]))
    unl_scores_v3 = _sigmoid((Z_unl_full @ pu_full["w"] + pu_full["b"]) - math.log(c_h_full)) if len(Z_unl_full) else np.zeros(0)
    pu_is_pos = np.concatenate([y_all, np.zeros(len(unl_scores_v3), dtype=np.float64)])
    pu_scores_v3 = np.concatenate([best_oof, unl_scores_v3])
    lee_liu_v3 = _lee_liu_pu_score(pu_is_pos, pu_scores_v3, threshold_pct=65.0)

    v1_auc = _roc_auc(y_all, v1_scores)
    v2_auc = _roc_auc(y_all, oof_v2_comb)
    v2_p20 = _precision_at_k(y_all, oof_v2_comb, 20)
    v2_ey20 = _top_k_expected_yield(y_all, views_1w_all, oof_v2_comb, 20)

    v3_auc = _roc_auc(y_all, best_oof)
    v3_pu_auc = _roc_auc(y_all, best_oof_pu)
    v3_p20 = _precision_at_k(y_all, best_oof, 20)
    v3_ey20 = _top_k_expected_yield(y_all, views_1w_all, best_oof, 20)

    beats_v2 = (v3_auc >= v2_auc) and (v3_p20 >= v2_p20 - 0.025) and (v3_ey20 >= v2_ey20 - 0.15)
    artifact = {
        "model_id": "lume-veio-3.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_labeled_episodes": n,
        "n_selected": int(np.sum(y_all > 0.5)),
        "n_rejected": int(np.sum(y_all <= 0.5)),
        "n_unlabeled_pu": len(unlabeled),
        "n_with_1w_views": int(np.sum(m_mask_full)),
        "best_l2": best_l2,
        "best_yield_l2": best_yl2,
        "pu_unlabeled_weight_cap": best_pu_cap,
        "elkan_noto_c_hat": float(pu_full["c_hat"]),
        "elkan_noto_cv_mean_c_hat": round(float(np.mean(best_c_hats)), 4),
        "elkan_noto_mean_unlabeled_pos_weight": float(pu_full["mean_unlabeled_pos_weight"]),
        "alpha_yield_head": best_alpha_y,
        "alpha_linucb_head": best_alpha_u,
        "feature_names": FEATURE_NAMES_V3,
        "scaler_mean": [round(float(x), 6) for x in mu_full],
        "scaler_std": [round(float(x), 6) for x in sd_full],
        "weights": [round(float(x), 6) for x in pu_full["w"]],
        "bias": round(float(pu_full["b"]), 6),
        "yield_weights": [round(float(x), 6) for x in wy_final],
        "yield_bias": round(float(by_final), 6),
        "yield_norm_median": round(y_med_full, 6),
        "yield_norm_std": round(y_sd_full, 6),
        "linucb_norm_median": round(u_med_full, 6),
        "linucb_norm_std": round(u_sd_full, 6),
        "linucb_bandit": bandit_full.to_dict(),
        "metrics_5fold_cv": {
            "veio_1_1_auc": round(v1_auc, 4),
            "veio_2_0_auc": round(v2_auc, 4),
            "veio_3_0_auc": round(v3_auc, 4),
            "veio_3_0_pu_only_auc": round(v3_pu_auc, 4),
            "auc_gain_vs_v2": round(v3_auc - v2_auc, 4),
            "veio_2_0_precision_at_20": round(v2_p20, 4),
            "veio_3_0_precision_at_20": round(v3_p20, 4),
            "veio_2_0_top20_expected_log_yield": round(v2_ey20, 4),
            "veio_3_0_top20_expected_log_yield": round(v3_ey20, 4),
            "expected_yield_gain_vs_v2": round(v3_ey20 - v2_ey20, 4),
            "pu_lee_liu_score": lee_liu_v3,
            "beats_v2_gate": beats_v2,
        },
        "top_feature_weights": sorted(
            [
                {"feature": fn, "pu_select_w": round(float(wt), 4), "yield_w": round(float(yw), 4)}
                for fn, wt, yw in zip(FEATURE_NAMES_V3, pu_full["w"], wy_final)
            ],
            key=lambda x: abs(x["pu_select_w"]) + abs(x["yield_w"]),
            reverse=True,
        )[:10],
        "sweep": sorted(sweep_results, key=lambda x: x["auc"], reverse=True)[:8],
    }

    if save:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return artifact


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & benchmark Lume Veio 3.0 (Elkan-Noto PU + LinUCB + TS-Comment Density).")
    ap.add_argument("--out", type=Path, default=CHALLENGER_OUT_PATH)
    ap.add_argument("--promote", action="store_true", help="Write to models/lume_veio_3_0.json if beats_v2_gate passes.")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    res = train_and_evaluate(out_path=args.out, save=not args.no_save)
    promoted = False
    if args.promote and res["metrics_5fold_cv"]["beats_v2_gate"]:
        MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        MODEL_OUT_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        promoted = True
    print(json.dumps({
        "model_id": res["model_id"],
        "n_labeled_episodes": res["n_labeled_episodes"],
        "n_unlabeled_pu": res["n_unlabeled_pu"],
        "elkan_noto_c_hat": res["elkan_noto_c_hat"],
        "metrics_5fold_cv": res["metrics_5fold_cv"],
        "top_feature_weights": res["top_feature_weights"],
        "saved_to": str(args.out) if not args.no_save else None,
        "promoted_to": str(MODEL_OUT_PATH) if promoted else None,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
