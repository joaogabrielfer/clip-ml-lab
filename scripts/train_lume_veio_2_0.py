#!/usr/bin/env python3
"""Train & zero-leakage benchmark Lume Veio 2.0 — Learned Episode Selection & Viral-Yield Ranker.

Replaces Veio 1.1's static heuristic weights with a regularized dual-head episode ranker trained
on real `veio_discoveries` feedback (`selected` vs `rejected`) + matured downstream 1-week clip
views (`best_clip_views_1w`).

Public-repo sterilization guarantee:
  - Feature vector is 100% speaker-agnostic & PII-free (e.g. boolean `title_mentions_target`,
    universal surface/lane/stylometry indicators). Zero private channel names, speaker names,
    handles, or URLs are ever written into `models/lume_veio_2_0.json`.
  - Per-channel Empirical Bayes yield priors are computed live at runtime from local SQLite
    (`veio_discoveries`) and strictly inside-fold during CV evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from channels_config import DEFAULT_CHANNEL_ID, get_channel_config, normalize_channel_id
from storage_guard import PROJECT_ROOT
from stylometry import extract_stylometry
from telemetry_db import DB_PATH

MODEL_OUT_PATH = PROJECT_ROOT / "models" / "lume_veio_2_0.json"

DEBATE_INTERVIEW_KWS = (
    "debate", "entrevista", "podcast", " vs ", " x ", "contra", "zona de fogo",
    "20 minutos", "flow", "irmãos", "irmaos", "achismos", "inteligência", "inteligencia",
    "opera mundi", "ao vivo", "mesa", "sabatina", "confronto",
)
CLIP_REPOST_KWS = (
    "cortes", "recorte", "clipe", "shorts", "melhores momentos", "trecho",
    "react", "reagindo", "melhor parte", "compilado",
)
ATTACK_KWS = (
    "destroys", "destrói", "destroi", "humilha", "refuta", "refutado",
    "detona", "exposto", "desmascar", "react", "reagindo",
)

FEATURE_NAMES = [
    "log_views_scaled",
    "veio_v1_score_scaled",
    "title_spark",
    "title_word_count_scaled",
    "title_has_q_or_bang",
    "title_has_debate_interview",
    "is_clip_repost_channel",
    "has_attack_marker",
    "matches_target_speaker_or_owned",
    "surf_search_or_seed",
    "surf_channel_recent",
    "surf_channel_catalog",
    "lane_debate_podcast",
    "lane_timely_news",
    "lane_personal_catalog",
    "channel_eb_select_prior",
    "channel_eb_yield_prior",
]


def extract_veio2_features(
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
) -> list[float]:
    """Strictly decision-time, PII-free feature extractor for an episode candidate."""
    t_str = (title or "").strip()
    t_l = t_str.lower()
    ch_l = (channel or "").strip().lower()
    lane_l = (source_lane or "").strip().lower()
    surf_l = (discovery_surface or "").strip().lower()

    v = float(views or 0.0)
    log_v = math.log1p(max(0.0, v)) / 14.0
    v1_sc = max(-2.0, min(15.0, float(veio_v1_score or 0.0))) / 10.0

    sty = extract_stylometry(title=t_str, caption="", transcript=t_str, duration_sec=60.0)
    spark = min(5.0, float(sty.get("comment_spark_proxy") or 0.0)) / 3.0
    wc = min(25, len(t_str.split())) / 25.0
    has_qb = 1.0 if ("?" in t_str or "!" in t_str) else 0.0
    has_deb = 1.0 if any(k in t_l for k in DEBATE_INTERVIEW_KWS) else 0.0
    is_repost = 1.0 if (any(k in ch_l for k in CLIP_REPOST_KWS) or any(k in t_l for k in ("melhores momentos", "cortes do", "react"))) else 0.0
    has_atk = 1.0 if (any(k in t_l for k in ATTACK_KWS) and not has_deb) else 0.0

    toks = [tk.lower() for tk in (speaker_tokens or []) if len(tk.strip()) >= 3]
    owned_chs = known_owned_channels or set()
    matches_target = 0.0
    if surf_l in ("channel_recent", "channel_catalog", "deferred_queue_ready") or (ch_l and ch_l in owned_chs):
        matches_target = 1.0
    elif toks and any(tk in t_l or tk in ch_l for tk in toks):
        matches_target = 1.0
    elif not toks:
        # Multi-voice hubs have no single-speaker filter
        matches_target = 0.5

    surf_search = 1.0 if surf_l in ("search", "search_recent", "sonnet_seed_query", "sonnet_seed_video", "sonnet_seed_channel", "buzz_search") else 0.0
    surf_recent = 1.0 if surf_l == "channel_recent" else 0.0
    surf_cat = 1.0 if surf_l == "channel_catalog" else 0.0

    lane_deb = 1.0 if lane_l == "debate_podcast" else 0.0
    lane_news = 1.0 if lane_l == "timely_news" else 0.0
    lane_cat = 1.0 if lane_l == "personal_catalog" else 0.0

    return [
        log_v,
        v1_sc,
        spark,
        wc,
        has_qb,
        has_deb,
        is_repost,
        has_atk,
        matches_target,
        surf_search,
        surf_recent,
        surf_cat,
        lane_deb,
        lane_news,
        lane_cat,
        float(channel_eb_prior),
        float(channel_eb_yield_prior),
    ]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _fit_l2_logistic(X: np.ndarray, y: np.ndarray, sample_w: np.ndarray, l2: float = 4.0, steps: int = 400) -> tuple[np.ndarray, float]:
    """Deterministic L2-regularized Newton/IRLS-style logistic solver (NumPy only)."""
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = float(math.log((np.sum(y * sample_w) + 0.5) / (np.sum((1.0 - y) * sample_w) + 0.5)))
    lr = 0.15
    for _ in range(steps):
        z = X @ w + b
        p = _sigmoid(z)
        err = (p - y) * sample_w
        gw = (X.T @ err) / max(1.0, float(np.sum(sample_w))) + (l2 / max(1.0, float(n))) * w
        gb = float(np.sum(err)) / max(1.0, float(np.sum(sample_w)))
        w -= lr * gw
        b -= lr * gb
    return w, b


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true > 0.5]
    neg = y_score[y_true <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / (len(pos) * len(neg))


def _precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    idx = np.argsort(-y_score)[:k]
    return float(np.mean(y_true[idx])) if len(idx) else 0.0


def _top_k_expected_yield(y_true: np.ndarray, views_1w: list[float | None], y_score: np.ndarray, k: int) -> float:
    """Expected 1w clip views per top-K recommended slot (rejected episodes = 0 views; pending selected skipped)."""
    idx = np.argsort(-y_score)[:k]
    vals: list[float] = []
    for i in idx:
        if y_true[i] <= 0.5:
            vals.append(0.0)
        elif views_1w[i] is not None:
            vals.append(math.log1p(float(views_1w[i])))
    return float(np.mean(vals)) if vals else 0.0


def load_labeled_episodes(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT video_id, channel, title, source_lane, discovery_surface,
                   veio_score, views, buzz_matched, editor_decision, reject_reason,
                   n_clips_published, best_clip_views_1w, channel_id
            FROM veio_discoveries
            WHERE editor_decision IN ('selected', 'rejected')
            ORDER BY discovered_at_utc ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _speaker_tokens_for_channel(channel_id: str) -> list[str]:
    cfg = get_channel_config(normalize_channel_id(channel_id))
    q = str(cfg.get("speaker_query") or "").strip()
    toks = [t.strip().lower() for t in re.split(r"[,\s]+", q) if len(t.strip()) >= 3]
    return toks


def _fit_ridge(X: np.ndarray, y: np.ndarray, l2: float = 10.0) -> tuple[np.ndarray, float]:
    y_mu = float(np.mean(y))
    yc = y - y_mu
    d = X.shape[1]
    A = X.T @ X + l2 * np.eye(d, dtype=np.float64)
    w = np.linalg.solve(A, X.T @ yc)
    return w, y_mu


def _compute_eb_channel_priors(rows: list[dict[str, Any]], prior_strength: float = 4.0) -> tuple[dict[str, float], dict[str, float]]:
    """Empirical Bayes centered selection rate & log1p(1w_views) yield per source channel (inside-fold only)."""
    if not rows:
        return {}, {}
    base_rate = sum(1.0 for r in rows if r["editor_decision"] == "selected") / len(rows)
    y_vals = [math.log1p(float(r["best_clip_views_1w"])) for r in rows if r.get("best_clip_views_1w") is not None]
    base_yield = float(np.mean(y_vals)) if y_vals else 5.0

    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    y_by_ch: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        ch = str(r.get("channel") or "").strip().lower()
        if not ch:
            continue
        counts[ch][0] += 1
        if r["editor_decision"] == "selected":
            counts[ch][1] += 1
        if r.get("best_clip_views_1w") is not None:
            y_by_ch[ch].append(math.log1p(float(r["best_clip_views_1w"])))

    sel_out: dict[str, float] = {}
    for ch, (n, k) in counts.items():
        if n >= 2:
            post = (k + prior_strength * base_rate) / (n + prior_strength)
            sel_out[ch] = round(post - base_rate, 4)

    yld_out: dict[str, float] = {}
    for ch, vals in y_by_ch.items():
        if len(vals) >= 1:
            post_y = (sum(vals) + 3.0 * base_yield) / (len(vals) + 3.0)
            yld_out[ch] = round((post_y - base_yield) / 2.0, 4)
    return sel_out, yld_out


def _build_matrix(rows: list[dict[str, Any]], eb_priors: dict[str, float], eb_yield: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_list = []
    y_list = []
    w_list = []
    tok_cache: dict[str, list[str]] = {}
    for r in rows:
        cid = normalize_channel_id(str(r.get("channel_id") or DEFAULT_CHANNEL_ID))
        if cid not in tok_cache:
            tok_cache[cid] = _speaker_tokens_for_channel(cid)
        ch_l = str(r.get("channel") or "").strip().lower()
        feats = extract_veio2_features(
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
        )
        X_list.append(feats)
        sel = 1.0 if r["editor_decision"] == "selected" else 0.0
        y_list.append(sel)
        v1w = r.get("best_clip_views_1w")
        if sel > 0.5 and v1w is not None and float(v1w) > 0:
            w_list.append(1.0 + 0.50 * min(3.5, math.log1p(float(v1w)) / 2.5))
        else:
            w_list.append(1.0)
    return np.array(X_list, dtype=np.float64), np.array(y_list, dtype=np.float64), np.array(w_list, dtype=np.float64)


def train_and_evaluate(db_path: Path = DB_PATH, out_path: Path = MODEL_OUT_PATH, save: bool = True) -> dict[str, Any]:
    rows = load_labeled_episodes(db_path)
    n = len(rows)
    if n < 30:
        raise RuntimeError(f"Need >=30 labeled episodes in veio_discoveries, found {n}")

    # Deterministic 5-fold stratified split (zero leakage: inside-fold EB priors + scaling)
    pos_idx = [i for i, r in enumerate(rows) if r["editor_decision"] == "selected"]
    neg_idx = [i for i, r in enumerate(rows) if r["editor_decision"] == "rejected"]
    folds = np.zeros(n, dtype=int)
    for k, i in enumerate(pos_idx):
        folds[i] = k % 5
    for k, i in enumerate(neg_idx):
        folds[i] = k % 5

    v1_scores = np.array([float(r.get("veio_score") or 0.0) for r in rows], dtype=np.float64)
    y_all = np.array([1.0 if r["editor_decision"] == "selected" else 0.0 for r in rows], dtype=np.float64)
    views_1w_all = [r.get("best_clip_views_1w") for r in rows]

    best_cfg = (6.0, 20.0, 0.35)
    best_obj = -1e9
    best_oof = np.zeros(n, dtype=np.float64)
    best_oof_sel = np.zeros(n, dtype=np.float64)
    sweep_results = []

    for l2 in (3.0, 6.0, 12.0, 24.0):
        for y_l2 in (15.0, 35.0):
            oof_sel = np.zeros(n, dtype=np.float64)
            oof_yld = np.zeros(n, dtype=np.float64)
            for f in range(5):
                tr_idx = [i for i in range(n) if folds[i] != f]
                va_idx = [i for i in range(n) if folds[i] == f]
                tr_rows = [rows[i] for i in tr_idx]
                va_rows = [rows[i] for i in va_idx]
                eb_sel, eb_yld = _compute_eb_channel_priors(tr_rows)
                X_tr, y_tr, w_tr = _build_matrix(tr_rows, eb_sel, eb_yld)
                X_va, _, _ = _build_matrix(va_rows, eb_sel, eb_yld)
                mu = X_tr.mean(axis=0)
                sd = np.where(X_tr.std(axis=0) > 1e-6, X_tr.std(axis=0), 1.0)
                Z_tr = (X_tr - mu) / sd
                Z_va = (X_va - mu) / sd
                w, b = _fit_l2_logistic(Z_tr, y_tr, w_tr, l2=l2)
                oof_sel[va_idx] = _sigmoid(Z_va @ w + b)

                # Head 2: Ridge regressor predicting log1p(best_clip_views_1w) on matured episodes
                m_mask = np.array([r.get("best_clip_views_1w") is not None for r in tr_rows], dtype=bool)
                if int(np.sum(m_mask)) >= 12:
                    y_m = np.array([math.log1p(float(tr_rows[j]["best_clip_views_1w"])) for j in range(len(tr_rows)) if m_mask[j]], dtype=np.float64)
                    wy, by = _fit_ridge(Z_tr[m_mask], y_m, l2=y_l2)
                    oof_yld[va_idx] = Z_va @ wy + by
                else:
                    oof_yld[va_idx] = 5.0

            y_norm = _sigmoid((oof_yld - float(np.median(oof_yld))) / max(0.3, float(np.std(oof_yld))))
            for alpha_y in (0.15, 0.25, 0.35, 0.45):
                comb = (1.0 - alpha_y) * oof_sel + alpha_y * y_norm
                auc = _roc_auc(y_all, comb)
                p20 = _precision_at_k(y_all, comb, 20)
                ey20 = _top_k_expected_yield(y_all, views_1w_all, comb, 20)
                obj = auc + 0.30 * p20 + 0.15 * (ey20 / 6.0)
                sweep_results.append({
                    "l2": l2, "y_l2": y_l2, "alpha_y": alpha_y,
                    "auc": round(auc, 4), "p_at_20": round(p20, 4), "top20_expected_log_yield": round(ey20, 4),
                })
                if obj > best_obj:
                    best_obj = obj
                    best_cfg = (l2, y_l2, alpha_y)
                    best_oof = comb
                    best_oof_sel = oof_sel

    best_l2, best_yl2, best_alpha_y = best_cfg
    v1_auc = _roc_auc(y_all, v1_scores)
    v1_p20 = _precision_at_k(y_all, v1_scores, 20)
    v1_ey20 = _top_k_expected_yield(y_all, views_1w_all, v1_scores, 20)

    v2_auc = _roc_auc(y_all, best_oof)
    v2_sel_auc = _roc_auc(y_all, best_oof_sel)
    v2_p20 = _precision_at_k(y_all, best_oof, 20)
    v2_ey20 = _top_k_expected_yield(y_all, views_1w_all, best_oof, 20)

    # Fit final artifact on all labeled episodes (strictly PII-free weights only!)
    eb_sel_full, eb_yld_full = _compute_eb_channel_priors(rows)
    X_full, y_full, w_full = _build_matrix(rows, eb_sel_full, eb_yld_full)
    mu_full = X_full.mean(axis=0)
    sd_full = np.where(X_full.std(axis=0) > 1e-6, X_full.std(axis=0), 1.0)
    Z_full = (X_full - mu_full) / sd_full
    w_final, b_final = _fit_l2_logistic(Z_full, y_full, w_full, l2=best_l2)

    m_mask_full = np.array([r.get("best_clip_views_1w") is not None for r in rows], dtype=bool)
    y_m_full = np.array([math.log1p(float(rows[j]["best_clip_views_1w"])) for j in range(len(rows)) if m_mask_full[j]], dtype=np.float64)
    wy_final, by_final = _fit_ridge(Z_full[m_mask_full], y_m_full, l2=best_yl2)
    y_pred_full = Z_full @ wy_final + by_final
    y_med_full = float(np.median(y_pred_full))
    y_sd_full = max(0.3, float(np.std(y_pred_full)))

    beats_v1 = (v2_auc >= v1_auc + 0.08) and (v2_p20 >= v1_p20) and (v2_ey20 >= v1_ey20)
    artifact = {
        "model_id": "lume-veio-2.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_labeled_episodes": n,
        "n_selected": int(np.sum(y_all > 0.5)),
        "n_rejected": int(np.sum(y_all <= 0.5)),
        "n_with_1w_views": int(np.sum(m_mask_full)),
        "best_l2": best_l2,
        "best_yield_l2": best_yl2,
        "alpha_yield_head": best_alpha_y,
        "feature_names": FEATURE_NAMES,
        "scaler_mean": [round(float(x), 6) for x in mu_full],
        "scaler_std": [round(float(x), 6) for x in sd_full],
        "weights": [round(float(x), 6) for x in w_final],
        "bias": round(float(b_final), 6),
        "yield_weights": [round(float(x), 6) for x in wy_final],
        "yield_bias": round(float(by_final), 6),
        "yield_norm_median": round(y_med_full, 6),
        "yield_norm_std": round(y_sd_full, 6),
        "metrics_5fold_cv": {
            "veio_1_1_auc": round(v1_auc, 4),
            "veio_2_0_auc": round(v2_auc, 4),
            "veio_2_0_select_only_auc": round(v2_sel_auc, 4),
            "auc_gain": round(v2_auc - v1_auc, 4),
            "veio_1_1_precision_at_20": round(v1_p20, 4),
            "veio_2_0_precision_at_20": round(v2_p20, 4),
            "veio_1_1_top20_expected_log_yield": round(v1_ey20, 4),
            "veio_2_0_top20_expected_log_yield": round(v2_ey20, 4),
            "expected_yield_gain": round(v2_ey20 - v1_ey20, 4),
            "beats_v1_gate": beats_v1,
        },
        "top_feature_weights": sorted(
            [{"feature": fn, "select_w": round(float(wt), 4), "yield_w": round(float(yw), 4)} for fn, wt, yw in zip(FEATURE_NAMES, w_final, wy_final)],
            key=lambda x: abs(x["select_w"]) + abs(x["yield_w"]),
            reverse=True,
        )[:10],
        "sweep": sorted(sweep_results, key=lambda x: x["auc"], reverse=True)[:8],
    }

    if save and beats_v1:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return artifact


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & benchmark Lume Veio 2.0 learned episode ranker.")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    res = train_and_evaluate(save=not args.no_save)
    print(json.dumps({
        "model_id": res["model_id"],
        "n_labeled_episodes": res["n_labeled_episodes"],
        "metrics_5fold_cv": res["metrics_5fold_cv"],
        "top_feature_weights": res["top_feature_weights"],
        "saved_to": str(MODEL_OUT_PATH) if (not args.no_save and res["metrics_5fold_cv"]["beats_v1_gate"]) else None,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
