#!/usr/bin/env python3
"""Train & export Lume Farol 3.1 Champion (7-Branch Channel-Conditioned Multi-Teacher + TikTok Studio FYP Gate).

Key upgrades over Lume Farol 3.0 (all validated strictly under zero-leakage 5-Fold Source-Episode GroupKFold,
source-disjoint blind temporal hold-out, and 5-Fold channel-disjoint unseen BR Radical Left CV):
  1. Noise-Robust TikTok-Algorithm Training Target:
     Combines log1p(views) + 0.20*log1p(comments) with low-variance TikTok Studio per-viewer engagement
     signals (+0.20*z(saves) + 0.15*z(completion_pct) + 0.08*z(avg_watch_ratio)) and margin-calibrated
     soft pairwise labels (`y = sigmoid(margin / 1.3)`) to resist TikTok seed-pool randomness.
  2. Branch 6 — TikTok Studio FYP Gate Head (`studio_fyp_branch`):
     Dedicated L2-regularized head trained directly on TikTok Studio retention & saves
     (`0.50*z(saves) + 0.30*z(completion_pct) + 0.20*z(avg_watch_ratio)`), lifting blind temporal accuracy
     by +6.6 pp and doubling unseen completion correlation, plus exposing `predicted_save_z` &
     `predicted_retention_z` editorial diagnostics at zero extra GPU cost.
  3. Branch 7 — In-Domain BR Radical Left Cross-Creator Specialist (`br_left_generalist_branch`):
     Trained on 531 clips across 34 distinct BR Radical Left channels (`>=6x` within-channel contrast)
     with its own isolated PCA-12 + stylometry + hook-tension + 5-dim rubric features (zero PCA pollution
     of primary branches), lifting channel-disjoint unseen BR Left accuracy from 54.1% -> 61.5% (+7.4 pp)
     and >=60s from 56.4% -> 63.2% (+6.8 pp).
  4. Channel-Conditioned Profiles inside ONE artifact (`models/lume_farol_3_1.json`):
     - `primary` profile: 80% noise-robust 5-branch core + 20% TikTok Studio FYP Gate Head
     - `cross_creator` profile (`multi_voice_hub`, `everyday_econ_lab`, new channels):
       15% core + 25% TikTok Studio FYP Gate Head + 60% BR Radical Left Generalist Specialist
  5. Upgraded 6-Branch Tail-Weighted Breakout Head P(>=3k views) + Platt P(>=750).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
from collections import defaultdict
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
from stylometry import extract_stylometry
from train_lume_farol_2_2 import EMB_CACHE, HOOK_EMB_CACHE, _hook_tensions
from train_lume_farol_2_3 import (
    DEFAULT_TEACHER_SLUGS as DEFAULT_TEACHERS,
    _load_npz,
    _roc_auc,
    fit_platt_calibrator,
)
import train_lume_farol_3_0 as tf30
from train_lume_farol_3_0 import (
    BEATS_CACHE,
    RUBRIC_CACHE,
    RUBRIC_KEYS_5,
    arc_features,
    committee_teacher_scores_fast,
    fast_pca_top_k,
    fit_tail_breakout_head,
    load_beats_cache,
    load_rubric_cache,
    rubric_logits_matrix,
)
from train_ranker_v1 import CORE_HOOK_8, FoldFeaturizer, build_view_pairs, make_group_kfolds
from train_ranker_v2 import V2_COMMENT_SPARK_11

BR_LEFT_JSONL = DATA_DIR / "viral_br_left_public.jsonl"
BR_LEFT_NPZ = DATA_DIR / "br_left_qwen3_4b_features.npz"
BR_LEFT_RUBRIC = DATA_DIR / "br_left_qwen3_4b_rubric.json"
OUT_ARTIFACT = MODELS_DIR / "lume_farol_3_1.json"

DEFAULT_ALPHA = 0.15
DEFAULT_MARGIN_TEMP = 1.3
STUDIO_TARGET_WEIGHTS = {"comment": 0.20, "save": 0.20, "comp": 0.15, "aw": 0.08}
STUDIO_GATE_PCA_K = 8
BR_GEN_PCA_K = 12

PRIMARY_BLEND_3_1 = {
    "probe": 0.2624,       # 0.80 * 0.328
    "pure_pca16": 0.1968,  # 0.80 * 0.246
    "bateia": 0.1968,      # 0.80 * 0.246
    "arc_payoff": 0.0640,  # 0.80 * 0.080
    "rubric": 0.0800,      # 0.80 * 0.100
    "studio": 0.2000,
    "br_gen": 0.0,
}

CROSS_CREATOR_BLEND_3_1 = {
    "probe": 0.0492,       # 0.15 * 0.328
    "pure_pca16": 0.0369,  # 0.15 * 0.246
    "bateia": 0.0369,      # 0.15 * 0.246
    "arc_payoff": 0.0120,  # 0.15 * 0.080
    "rubric": 0.0150,      # 0.15 * 0.100
    "studio": 0.2500,
    "br_gen": 0.6000,
}


def fast_pca_top_k_rsvd(mat: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic randomized top-k PCA (exact to <1e-5 for top-k, 20x faster when n, d > 450)."""
    mu = mat.mean(axis=0)
    xc = mat - mu
    n, d = xc.shape
    k_eff = min(k, n, d)
    if min(n, d) <= 450:
        return fast_pca_top_k(mat, k)
    rng = np.random.default_rng(42)
    q_dim = min(k_eff + 16, n, d)
    omega = rng.standard_normal((d, q_dim))
    q, _ = np.linalg.qr(xc @ omega, mode="reduced")
    for _ in range(2):
        q_z, _ = np.linalg.qr(xc.T @ q, mode="reduced")
        q, _ = np.linalg.qr(xc @ q_z, mode="reduced")
    _, _, vt = np.linalg.svd(q.T @ xc, full_matrices=False)
    vt = vt[:k_eff]
    for i in range(k_eff):
        idx = int(np.argmax(np.abs(vt[i])))
        if vt[i, idx] < 0:
            vt[i] = -vt[i]
    return mu, vt


def load_studio_signals(db_path: Path = DATA_DIR / "clip_telemetry.db") -> dict[str, dict[str, Any]]:
    if not db_path.exists():
        return {}
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    out: dict[str, dict[str, Any]] = {}
    try:
        for r in conn.execute(
            """
            SELECT clip_id, MAX(views) views, MAX(saves) saves, MAX(completion_pct) comp,
                   MAX(avg_watch_sec) aw, MAX(retention_2s_pct) r2, MAX(retention_5s_pct) r5
            FROM studio_analytics
            WHERE channel_id = 'primary'
            GROUP BY clip_id
            """
        ):
            out[str(r["clip_id"])] = dict(r)
    except sqlite3.Error:
        return {}
    finally:
        conn.close()
    return out


def load_br_left_corpus(
    jsonl_path: Path = BR_LEFT_JSONL,
    npz_path: Path = BR_LEFT_NPZ,
    rubric_path: Path = BR_LEFT_RUBRIC,
) -> tuple[
    list[dict[str, Any]],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, dict[str, float]],
]:
    if not (jsonl_path.exists() and npz_path.exists() and rubric_path.exists()):
        return [], {}, {}, {}, {}, {}
    rows = _load_jsonl(jsonl_path)
    z = np.load(npz_path, allow_pickle=False)
    cids = [str(c) for c in z["clip_ids"]]
    br_full = {c: v.astype(np.float32) for c, v in zip(cids, z["full"])}
    br_hook = {c: v.astype(np.float32) for c, v in zip(cids, z["hook"])}
    br_mid = {c: v.astype(np.float32) for c, v in zip(cids, z["mid"])}
    br_pay = {c: v.astype(np.float32) for c, v in zip(cids, z["payoff"])}
    br_rub = json.loads(rubric_path.read_text(encoding="utf-8"))

    clean: list[dict[str, Any]] = []
    for r in rows:
        cid = str(r.get("clip_id") or "")
        if cid not in br_full or cid not in br_hook:
            continue
        ch = str(r.get("channel") or r.get("channel_handle") or r.get("uploader") or "unknown").strip().lower()
        dur = float((r.get("production") or {}).get("duration_sec") or r.get("duration_sec") or r.get("duration") or 0.0)
        views = float(
            (r.get("latest_metrics") or {}).get("views")
            or (r.get("metrics") or {}).get("views")
            or r.get("views")
            or r.get("view_count")
            or 0.0
        )
        if views <= 0 or dur < 5.0:
            continue
        txt = r.get("text") or {}
        title = str(txt.get("title") or r.get("title") or "")
        tr = str(txt.get("transcript") or r.get("transcript") or "")
        sty = r.get("stylometry") or extract_stylometry(title=title, caption="", transcript=tr, duration_sec=dur)
        clean.append({
            "clip_id": cid,
            "_channel": ch,
            "platform": str(r.get("platform") or "youtube"),
            "production": {"duration_sec": dur},
            "duration_sec": dur,
            "latest_metrics": {"views": int(views)},
            "text": {"title": title, "transcript": tr},
            "stylometry": sty,
        })
    return clean, br_full, br_hook, br_mid, br_pay, br_rub


def build_br_within_channel_pairs(
    recs: list[dict[str, Any]],
    min_ratio: float = 6.0,
    max_per_ch: int = 35,
    seed: int = 42,
) -> list[tuple[int, int, float]]:
    rng = random.Random(seed)
    by_ch: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        by_ch[r["_channel"]].append(i)
    pairs: list[tuple[int, int, float]] = []
    for ch in sorted(by_ch.keys()):
        idxs = by_ch[ch]
        ch_pairs: list[tuple[int, int, float]] = []
        for a_i in range(len(idxs)):
            ia = idxs[a_i]
            va = float(recs[ia]["latest_metrics"]["views"])
            da = float(recs[ia]["duration_sec"])
            for b_i in range(a_i + 1, len(idxs)):
                ib = idxs[b_i]
                vb = float(recs[ib]["latest_metrics"]["views"])
                db = float(recs[ib]["duration_sec"])
                if max(da, db) / max(min(da, db), 1.0) > 2.5:
                    continue
                ratio = max(va, vb) / max(min(va, vb), 1.0)
                if ratio < min_ratio:
                    continue
                hi, lo = (ia, ib) if va > vb else (ib, ia)
                ch_pairs.append((hi, lo, min(3.5, math.log(ratio))))
        if len(ch_pairs) > max_per_ch:
            rng.shuffle(ch_pairs)
            ch_pairs = ch_pairs[:max_per_ch]
        pairs.extend(ch_pairs)
    return pairs


def make_channel_kfolds(recs: list[dict[str, Any]], k: int = 5) -> list[list[int]]:
    by_ch: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        by_ch[r["_channel"]].append(i)
    chs = sorted(by_ch.keys(), key=lambda c: (-len(by_ch[c]), c))
    folds: list[list[int]] = [[] for _ in range(k)]
    for ch in chs:
        tgt = min(range(k), key=lambda f: len(folds[f]))
        folds[tgt].extend(by_ch[ch])
    return folds


def eval_br_channel_disjoint(recs: list[dict[str, Any]], scores: np.ndarray, min_ratio: float = 3.0) -> dict[str, Any]:
    by_ch: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        by_ch[r["_channel"]].append(i)
    wins = tot = wins60 = tot60 = wins10 = tot10 = 0.0
    for ch, idxs in by_ch.items():
        for a_i in range(len(idxs)):
            ia = idxs[a_i]
            va = float(recs[ia]["latest_metrics"]["views"])
            da = float(recs[ia]["duration_sec"])
            for b_i in range(a_i + 1, len(idxs)):
                ib = idxs[b_i]
                vb = float(recs[ib]["latest_metrics"]["views"])
                db = float(recs[ib]["duration_sec"])
                ratio = max(va, vb) / max(min(va, vb), 1.0)
                if ratio < min_ratio:
                    continue
                hi, lo = (ia, ib) if va > vb else (ib, ia)
                ok = 1.0 if scores[hi] > scores[lo] else (0.5 if scores[hi] == scores[lo] else 0.0)
                wins += ok
                tot += 1.0
                if da >= 60 and db >= 60:
                    wins60 += ok
                    tot60 += 1.0
                if ratio >= 10.0:
                    wins10 += ok
                    tot10 += 1.0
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


def _sty_matrix(
    recs: list[dict[str, Any]],
    feat_names: list[str],
    meds: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    raw = np.array(
        [
            [
                np.nan if (r.get("stylometry") or {}).get(fn) is None else float((r.get("stylometry") or {})[fn])
                for fn in feat_names
            ]
            for r in recs
        ],
        dtype=np.float64,
    )
    if meds is None:
        meds = np.nanmedian(raw, axis=0)
        meds = np.where(np.isfinite(meds), meds, 0.0)
    return np.where(np.isfinite(raw), raw, meds), meds


def _fit_ridge(x: np.ndarray, y: np.ndarray, l2: float = 70.0) -> tuple[np.ndarray, float]:
    n, d = x.shape
    xb = np.hstack([x, np.ones((n, 1), dtype=np.float64)])
    reg = np.eye(d + 1, dtype=np.float64) * l2
    reg[-1, -1] = 1e-4
    w = np.linalg.solve(xb.T @ xb + reg, xb.T @ y)
    return w[:d], float(w[d])


def build_tiktok_denoised_pairs(
    recs: list[dict[str, Any]],
    studio: dict[str, dict[str, Any]],
    min_margin: float = 0.70,
) -> list[tuple[int, int, float, str]]:
    """Within-duration-bucket training pairs combining views + comments + low-variance Studio saves/retention."""
    log_v = np.array([math.log1p(float((r.get("latest_metrics") or {}).get("views") or 0.0)) for r in recs], dtype=np.float64)
    log_c = np.array([math.log1p(float((r.get("latest_metrics") or {}).get("comments") or 0.0)) for r in recs], dtype=np.float64)

    sv_vals, comp_vals, aw_vals = [], [], []
    sv_mask, comp_mask, aw_mask = [], [], []
    for r in recs:
        st = studio.get(str(r["clip_id"])) or {}
        dur = max(float((r.get("production") or {}).get("duration_sec") or 30.0), 10.0)
        if st.get("saves") is not None:
            sv_vals.append(math.log1p(float(st["saves"]))); sv_mask.append(True)
        else:
            sv_vals.append(0.0); sv_mask.append(False)
        if st.get("comp") is not None:
            comp_vals.append(float(st["comp"])); comp_mask.append(True)
        else:
            comp_vals.append(0.0); comp_mask.append(False)
        if st.get("aw") is not None:
            aw_vals.append(min(1.5, float(st["aw"]) / dur)); aw_mask.append(True)
        else:
            aw_vals.append(0.0); aw_mask.append(False)

    def _mz(vals: list[float], mask: list[bool]) -> np.ndarray:
        arr = np.array(vals, dtype=np.float64)
        m = np.array(mask, dtype=bool)
        if int(m.sum()) < 10:
            return np.zeros_like(arr)
        mu = float(arr[m].mean())
        sd = max(float(arr[m].std()), 1e-6)
        out = np.zeros_like(arr)
        out[m] = (arr[m] - mu) / sd
        return out

    target = (
        log_v
        + STUDIO_TARGET_WEIGHTS["comment"] * log_c
        + STUDIO_TARGET_WEIGHTS["save"] * _mz(sv_vals, sv_mask)
        + STUDIO_TARGET_WEIGHTS["comp"] * _mz(comp_vals, comp_mask)
        + STUDIO_TARGET_WEIGHTS["aw"] * _mz(aw_vals, aw_mask)
    )

    buckets: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        d = float((r.get("production") or {}).get("duration_sec") or 0.0)
        b = "ge60" if d >= 60.0 else ("mid" if d >= 30.0 else "short")
        buckets[b].append(i)

    pairs: list[tuple[int, int, float, str]] = []
    for b, idxs in buckets.items():
        for a in range(len(idxs)):
            ia = idxs[a]
            for c in range(a + 1, len(idxs)):
                ic = idxs[c]
                diff = abs(float(target[ia] - target[ic]))
                if diff < min_margin:
                    continue
                hi, lo = (ia, ic) if target[ia] > target[ic] else (ic, ia)
                pairs.append((hi, lo, float(min(3.5, diff)), b))
    return pairs


def fit_br_generalist_branch(
    br_tr: list[dict[str, Any]],
    br_pairs: list[tuple[int, int, float]],
    emb_m: dict[str, np.ndarray],
    hook_m: dict[str, np.ndarray],
    rub_m: dict[str, dict[str, float]],
    pca_k: int = BR_GEN_PCA_K,
    l2_reg: float = 80.0,
) -> dict[str, Any] | None:
    if not br_tr or not br_pairs:
        return None
    e_tr = np.stack([emb_m[str(r["clip_id"])] for r in br_tr], axis=0).astype(np.float64)
    emb_mu, comp = fast_pca_top_k_rsvd(e_tr, pca_k)
    ep = (e_tr - emb_mu) @ comp.T
    s_tr, s_meds = _sty_matrix(br_tr, V2_COMMENT_SPARK_11)
    t_tr = _hook_tensions(br_tr, emb_m, hook_m)
    t_default = float(np.mean(t_tr))
    rub_tr = rubric_logits_matrix(br_tr, rub_m, RUBRIC_KEYS_5)
    rub_default = rub_tr.mean(axis=0)
    dur_tr = np.array([[math.log1p(float((r.get("production") or {}).get("duration_sec") or 30.0))] for r in br_tr], dtype=np.float64)
    x_raw = np.hstack([s_tr, dur_tr, ep, t_tr, rub_tr])
    x_mu = x_raw.mean(axis=0)
    x_sd = np.where(x_raw.std(axis=0) < 1e-8, 1.0, x_raw.std(axis=0))
    x = (x_raw - x_mu) / x_sd

    diffs, ys, ws = [], [], []
    for hi, lo, m in br_pairs:
        yv = float(sigmoid(np.array([m * 0.9]))[0])
        diffs.append(x[hi] - x[lo]); ys.append(yv); ws.append(float(m))
        diffs.append(x[lo] - x[hi]); ys.append(1.0 - yv); ws.append(float(m))
    w = fit_soft_pairwise_logreg_l2(np.array(diffs), np.array(ys), np.array(ws), l2_reg=l2_reg)
    return {
        "emb_mu": emb_mu, "comp": comp, "s_meds": s_meds, "t_default": t_default,
        "rub_default": rub_default, "x_mu": x_mu, "x_sd": x_sd, "w": w,
    }


def score_br_generalist_branch(
    bst: dict[str, Any],
    recs: list[dict[str, Any]],
    emb_m: dict[str, np.ndarray],
    hook_m: dict[str, np.ndarray],
    rub_m: dict[str, dict[str, float]],
) -> np.ndarray:
    e = np.stack([emb_m[str(r["clip_id"])] for r in recs], axis=0).astype(np.float64)
    ep = (e - bst["emb_mu"]) @ bst["comp"].T
    s, _ = _sty_matrix(recs, V2_COMMENT_SPARK_11, bst["s_meds"])
    if all(str(r["clip_id"]) in hook_m for r in recs):
        t = _hook_tensions(recs, emb_m, hook_m, bst["t_default"])
    else:
        t = np.full((len(recs), 1), bst["t_default"], dtype=np.float64)
    rub = rubric_logits_matrix(recs, rub_m, RUBRIC_KEYS_5, bst["rub_default"])
    dur = np.array([[math.log1p(float((r.get("production") or {}).get("duration_sec") or 30.0))] for r in recs], dtype=np.float64)
    x_raw = np.hstack([s, dur, ep, t, rub])
    x = (x_raw - bst["x_mu"]) / bst["x_sd"]
    return x @ bst["w"]


def fit_farol_3_1_state(
    tr: list[dict[str, Any]],
    ext_tr: list[dict[str, Any]],
    ext_10x: list[tuple[int, int, float]],
    br_tr: list[dict[str, Any]],
    br_pairs: list[tuple[int, int, float]],
    emb_m: dict[str, np.ndarray],
    hook_m: dict[str, np.ndarray],
    mid_m: dict[str, np.ndarray],
    pay_m: dict[str, np.ndarray],
    rubric_m: dict[str, dict[str, float]],
    studio: dict[str, dict[str, Any]],
    comm_scores: dict[str, float] | None,
    alpha: float = DEFAULT_ALPHA,
    margin_temp: float = DEFAULT_MARGIN_TEMP,
) -> dict[str, Any]:
    """Fits all 7 Lume Farol 3.1 branches strictly on `tr` (+ ext_10x + isolated BR Left specialist)."""
    raw_own = build_tiktok_denoised_pairs(tr, studio, min_margin=0.70)
    t_vals = [comm_scores[str(r["clip_id"])] for r in tr if comm_scores and str(r["clip_id"]) in comm_scores]
    t_std = max(float(np.std(t_vals)), 1e-6) if len(t_vals) >= 10 else 1.0

    def _soft_y(hi: int, lo: int, m: float) -> float:
        base = float(sigmoid(np.array([m / margin_temp]))[0]) if margin_temp > 0 else 1.0
        if alpha <= 0.0 or not comm_scores:
            return base
        chi = comm_scores.get(str(tr[hi]["clip_id"]))
        clo = comm_scores.get(str(tr[lo]["clip_id"]))
        if chi is None or clo is None:
            return base
        pt = float(sigmoid(np.array([(chi - clo) / t_std]))[0])
        return float(np.clip((1.0 - alpha) * base + alpha * pt, 0.501, 0.999))

    # --- Branch 1: Main Probe ---
    pool = tr + ext_tr
    e_pool = np.stack([emb_m[str(r["clip_id"])] for r in pool], axis=0).astype(np.float64)
    emb_mu, pca_c = fast_pca_top_k_rsvd(e_pool, 16)
    sp, feat_meds = _sty_matrix(pool, V2_COMMENT_SPARK_11)
    xp_pool = np.hstack([sp, (e_pool - emb_mu) @ pca_c.T])
    feat_mu = xp_pool.mean(axis=0)
    feat_sd = np.where(xp_pool.std(axis=0) < 1e-8, 1.0, xp_pool.std(axis=0))

    def _b1_xf(recs: list[dict[str, Any]]) -> np.ndarray:
        s, _ = _sty_matrix(recs, V2_COMMENT_SPARK_11, feat_meds)
        e = np.stack([emb_m[str(r["clip_id"])] for r in recs], axis=0).astype(np.float64)
        return (np.hstack([s, (e - emb_mu) @ pca_c.T]) - feat_mu) / feat_sd

    t_tr = _hook_tensions(tr, emb_m, hook_m)
    t_mu, t_sd = float(np.mean(t_tr)), max(float(np.std(t_tr)), 1e-6)
    h_tr = np.stack([hook_m[str(r["clip_id"])] for r in tr], axis=0).astype(np.float64)
    h_mu, h_comp = fast_pca_top_k_rsvd(h_tr, 6)
    hp_tr = (h_tr - h_mu) @ h_comp.T
    hp_mu = hp_tr.mean(axis=0)
    hp_sd = np.where(hp_tr.std(axis=0) < 1e-8, 1.0, hp_tr.std(axis=0))

    arc_tr = arc_features(tr, emb_m, hook_m, mid_m, pay_m)
    arc_mu = arc_tr.mean(axis=0)
    arc_sd = np.where(arc_tr.std(axis=0) < 1e-8, 1.0, arc_tr.std(axis=0))
    pay_tr = np.stack([pay_m[str(r["clip_id"])] for r in tr], axis=0).astype(np.float64)
    pay_mu, pay_comp_6 = fast_pca_top_k_rsvd(pay_tr, 6)
    pp4_tr = (pay_tr - pay_mu) @ pay_comp_6[:4].T
    pp4_mu = pp4_tr.mean(axis=0)
    pp4_sd = np.where(pp4_tr.std(axis=0) < 1e-8, 1.0, pp4_tr.std(axis=0))

    xb_tr = _b1_xf(tr)
    tz_tr = (t_tr - t_mu) / t_sd
    x_tr_p = np.hstack([xb_tr, tz_tr, (hp_tr - hp_mu) / hp_sd, (arc_tr - arc_mu) / arc_sd, (pp4_tr - pp4_mu) / pp4_sd])
    x_ex_p = np.hstack([_b1_xf(ext_tr), np.zeros((len(ext_tr), 15), dtype=np.float64)])
    x_all_p = np.vstack([x_tr_p, x_ex_p])
    off = len(tr)

    diffs, ys, ws = [], [], []
    for hi, lo, m, _ in raw_own:
        yv = _soft_y(hi, lo, m)
        diffs.append(x_all_p[hi] - x_all_p[lo]); ys.append(yv); ws.append(float(m))
        diffs.append(x_all_p[lo] - x_all_p[hi]); ys.append(1.0 - yv); ws.append(float(m))
    for hi, lo, m in ext_10x:
        diffs.append(x_all_p[hi + off] - x_all_p[lo + off]); ys.append(1.0); ws.append(float(m) * 0.25)
        diffs.append(x_all_p[lo + off] - x_all_p[hi + off]); ys.append(0.0); ws.append(float(m) * 0.25)
    w_p = fit_soft_pairwise_logreg_l2(np.array(diffs), np.array(ys), np.array(ws), l2_reg=45.0)
    _, p_mean, p_std = _zscore(x_tr_p @ w_p)

    # --- Branch 2: Pure Semantic PCA-16 ---
    e_tr = np.stack([emb_m[str(r["clip_id"])] for r in tr], axis=0).astype(np.float64)
    q_mu, q_comp = fast_pca_top_k_rsvd(e_tr, 16)
    xq_raw = (e_tr - q_mu) @ q_comp.T
    q_fmu = xq_raw.mean(axis=0)
    q_fsd = np.where(xq_raw.std(axis=0) < 1e-8, 1.0, xq_raw.std(axis=0))
    xq_tr = (xq_raw - q_fmu) / q_fsd
    qd, qy, qw = [], [], []
    for hi, lo, m, _ in raw_own:
        yv = _soft_y(hi, lo, m)
        qd.append(xq_tr[hi] - xq_tr[lo]); qy.append(yv); qw.append(float(m))
        qd.append(xq_tr[lo] - xq_tr[hi]); qy.append(1.0 - yv); qw.append(float(m))
    w_q = fit_soft_pairwise_logreg_l2(np.array(qd), np.array(qy), np.array(qw), l2_reg=40.0)
    _, q_mean, q_std = _zscore(xq_tr @ w_q)

    # --- Branch 3: Core-8 Bateia ---
    fe_c = FoldFeaturizer(CORE_HOOK_8, include_duration=True, use_tfidf=False).fit(tr)
    xc_tr = fe_c.transform(tr)
    w_c = _fit_and_score_pairs(xc_tr, [(hi, lo, m) for hi, lo, m, _ in build_view_pairs(tr, min_margin=1.10)], l2_reg=15.0)
    _, c_mean, c_std = _zscore(xc_tr @ w_c)

    # --- Branch 4: 4-Beat Narrative Arc & Payoff PCA-6 ---
    pp6_tr = (pay_tr - pay_mu) @ pay_comp_6.T
    pp6_mu = pp6_tr.mean(axis=0)
    pp6_sd = np.where(pp6_tr.std(axis=0) < 1e-8, 1.0, pp6_tr.std(axis=0))
    xa_tr = np.hstack([(arc_tr - arc_mu) / arc_sd, (pp6_tr - pp6_mu) / pp6_sd])
    ad, ay, aw = [], [], []
    for hi, lo, m, _ in raw_own:
        yv = _soft_y(hi, lo, m)
        ad.append(xa_tr[hi] - xa_tr[lo]); ay.append(yv); aw.append(float(m))
        ad.append(xa_tr[lo] - xa_tr[hi]); ay.append(1.0 - yv); aw.append(float(m))
    w_a = fit_soft_pairwise_logreg_l2(np.array(ad), np.array(ay), np.array(aw), l2_reg=35.0)
    _, a_mean, a_std = _zscore(xa_tr @ w_a)

    # --- Branch 5: 5-Dim Zero-Shot Viral Rubric ---
    rub_tr = rubric_logits_matrix(tr, rubric_m, RUBRIC_KEYS_5)
    rub_mu = rub_tr.mean(axis=0)
    rub_sd = np.where(rub_tr.std(axis=0) < 1e-8, 1.0, rub_tr.std(axis=0))
    xr_tr = (rub_tr - rub_mu) / rub_sd
    rd, ry, rw = [], [], []
    for hi, lo, m, _ in raw_own:
        yv = _soft_y(hi, lo, m)
        rd.append(xr_tr[hi] - xr_tr[lo]); ry.append(yv); rw.append(float(m))
        rd.append(xr_tr[lo] - xr_tr[hi]); ry.append(1.0 - yv); rw.append(float(m))
    w_r = fit_soft_pairwise_logreg_l2(np.array(rd), np.array(ry), np.array(rw), l2_reg=35.0)
    _, r_mean, r_std = _zscore(xr_tr @ w_r)

    # --- Branch 6: TikTok Studio FYP Gate Head (Saves + Completion + Avg Watch Ratio) ---
    x_st_tr = np.hstack([xb_tr[:, : len(V2_COMMENT_SPARK_11) + STUDIO_GATE_PCA_K], tz_tr, xr_tr])
    st_idx, ys_v, yc_v, ya_v = [], [], [], []
    for i, r in enumerate(tr):
        st = studio.get(str(r["clip_id"])) or {}
        if st.get("saves") is not None and st.get("comp") is not None and st.get("aw") is not None:
            dur = max(float((r.get("production") or {}).get("duration_sec") or 30.0), 10.0)
            st_idx.append(i)
            ys_v.append(math.log1p(float(st["saves"])))
            yc_v.append(float(st["comp"]))
            ya_v.append(min(1.5, float(st["aw"]) / dur))

    studio_branch = None
    if len(st_idx) >= 25:
        ys_z, _, _ = _zscore(np.array(ys_v))
        yc_z, _, _ = _zscore(np.array(yc_v))
        ya_z, _, _ = _zscore(np.array(ya_v))
        y_fyp = 0.50 * ys_z + 0.30 * yc_z + 0.20 * ya_z
        w_s, b_s = _fit_ridge(x_st_tr[st_idx], y_fyp, l2=70.0)
        w_sv, b_sv = _fit_ridge(x_st_tr[st_idx], ys_z, l2=70.0)
        w_rt, b_rt = _fit_ridge(x_st_tr[st_idx], 0.60 * yc_z + 0.40 * ya_z, l2=70.0)
        _, s_mean, s_std = _zscore(x_st_tr @ w_s + b_s)
        _, sv_mean, sv_std = _zscore(x_st_tr @ w_sv + b_sv)
        _, rt_mean, rt_std = _zscore(x_st_tr @ w_rt + b_rt)
        studio_branch = {
            "n_studio_train": len(st_idx),
            "pca_k": STUDIO_GATE_PCA_K,
            "w_s": w_s, "b_s": b_s, "s_mean": s_mean, "s_std": s_std,
            "w_sv": w_sv, "b_sv": b_sv, "sv_mean": sv_mean, "sv_std": sv_std,
            "w_rt": w_rt, "b_rt": b_rt, "rt_mean": rt_mean, "rt_std": rt_std,
        }

    # --- Branch 7: In-Domain BR Radical Left Cross-Creator Specialist ---
    br_branch = fit_br_generalist_branch(br_tr, br_pairs, emb_m, hook_m, rubric_m, pca_k=BR_GEN_PCA_K, l2_reg=80.0)
    br_mean, br_std = 0.0, 1.0
    if br_branch is not None:
        br_ref = score_br_generalist_branch(br_branch, br_tr, emb_m, hook_m, rubric_m)
        _, br_mean, br_std = _zscore(br_ref)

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
        "studio_branch": studio_branch,
        "br_branch": br_branch, "br_mean": br_mean, "br_std": br_std,
    }


def predict_farol_3_1_branches(
    st: dict[str, Any],
    recs: list[dict[str, Any]],
    emb_m: dict[str, np.ndarray],
    hook_m: dict[str, np.ndarray],
    mid_m: dict[str, np.ndarray] | None = None,
    pay_m: dict[str, np.ndarray] | None = None,
    rubric_m: dict[str, dict[str, float]] | None = None,
    profile: str = "primary",
) -> tuple[np.ndarray, np.ndarray]:
    """Returns `(fused_score, branch_matrix_Nx7)` for either `primary` or `cross_creator` profile."""
    mid_m = mid_m or {}
    pay_m = pay_m or {}
    rubric_m = rubric_m or {}
    n = len(recs)

    s, _ = _sty_matrix(recs, V2_COMMENT_SPARK_11, st["feat_meds"])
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

    zp, _, _ = _zscore(np.hstack([xb, t_z, hp_z, arc_z, pp4_z]) @ st["w_p"], st["p_mean"], st["p_std"])
    xq = (((e - st["q_mu"]) @ st["q_comp"].T) - st["q_fmu"]) / st["q_fsd"]
    zq, _, _ = _zscore(xq @ st["w_q"], st["q_mean"], st["q_std"])
    zc, _, _ = _zscore(st["fe_c"].transform(recs) @ st["w_c"], st["c_mean"], st["c_std"])
    za, _, _ = _zscore(np.hstack([arc_z, pp6_z]) @ st["w_a"], st["a_mean"], st["a_std"]) if has_beats else (np.zeros(n), 0, 1)

    has_rubric = all(str(r["clip_id"]) in rubric_m for r in recs)
    if has_rubric:
        xr = (rubric_logits_matrix(recs, rubric_m, RUBRIC_KEYS_5, st["rub_mu"]) - st["rub_mu"]) / st["rub_sd"]
        zr, _, _ = _zscore(xr @ st["w_r"], st["r_mean"], st["r_std"])
    else:
        xr = np.zeros((n, 5), dtype=np.float64)
        zr = np.zeros(n, dtype=np.float64)

    zs = np.zeros(n, dtype=np.float64)
    if st.get("studio_branch") is not None:
        sb = st["studio_branch"]
        x_st = np.hstack([xb[:, : len(V2_COMMENT_SPARK_11) + sb["pca_k"]], t_z, xr])
        zs, _, _ = _zscore(x_st @ sb["w_s"] + sb["b_s"], sb["s_mean"], sb["s_std"])

    zbr = np.zeros(n, dtype=np.float64)
    if st.get("br_branch") is not None:
        raw_br = score_br_generalist_branch(st["br_branch"], recs, emb_m, hook_m, rubric_m)
        zbr, _, _ = _zscore(raw_br, st["br_mean"], st["br_std"])

    bw = CROSS_CREATOR_BLEND_3_1 if profile == "cross_creator" else PRIMARY_BLEND_3_1
    fused = (
        bw["probe"] * zp
        + bw["pure_pca16"] * zq
        + bw["bateia"] * zc
        + bw["arc_payoff"] * za
        + bw["rubric"] * zr
        + bw["studio"] * zs
        + bw["br_gen"] * zbr
    )
    return fused, np.column_stack([zp, zq, zc, za, zr, zs, zbr])


def train_and_export(
    teacher_slugs: list[str] = DEFAULT_TEACHERS,
    alpha: float = DEFAULT_ALPHA,
    margin_temp: float = DEFAULT_MARGIN_TEMP,
    seed: int = 42,
    out_path: Path = OUT_ARTIFACT,
) -> dict[str, Any]:
    tf30.fast_pca_top_k = fast_pca_top_k_rsvd

    emb_4b = _load_npz(EMB_CACHE)
    hook_4b = _load_npz(HOOK_EMB_CACHE)
    mid_4b, pay_4b = load_beats_cache(BEATS_CACHE)
    rubric_m = load_rubric_cache(RUBRIC_CACHE)
    studio = load_studio_signals()

    br_recs, br_full, br_hook, br_mid, br_pay, br_rub = load_br_left_corpus()
    all_emb = {**emb_4b, **br_full}
    all_hook = {**hook_4b, **br_hook}
    all_mid = {**mid_4b, **br_mid}
    all_pay = {**pay_4b, **br_pay}
    all_rub = {**rubric_m, **br_rub}

    teachers: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for slug in teacher_slugs:
        ep = DATA_DIR / f"cloud_{slug}_embeddings.npz"
        hp = DATA_DIR / f"cloud_{slug}_hook_embeddings.npz"
        if ep.exists() and hp.exists():
            teachers[slug] = (_load_npz(ep), _load_npz(hp))

    own = [
        r for r in _load_own_mature()
        if str(r["clip_id"]) in emb_4b
        and str(r["clip_id"]) in hook_4b
        and str(r["clip_id"]) in mid_4b
        and str(r["clip_id"]) in pay_4b
        and str(r["clip_id"]) in rubric_m
    ]
    ext_all = _load_external_transcribed()
    val_ch = {r["channel"] for r in _load_jsonl(DATA_DIR / "phase3_val_external_pairs.jsonl")}
    ext_tr = [r for r in ext_all if r["_channel"] not in val_ch and str(r["clip_id"]) in emb_4b]
    ext_10x = _build_ext_pairs(ext_tr, min_ratio=10.0, max_per_ch=25, seed=seed)

    teacher_ext: dict[str, tuple[list[dict[str, Any]], list[tuple[int, int, float]]]] = {}
    for slug, (em, _) in teachers.items():
        et = [r for r in ext_all if r["_channel"] not in val_ch and str(r["clip_id"]) in em]
        teacher_ext[slug] = (et, _build_ext_pairs(et, min_ratio=10.0, max_per_ch=25, seed=seed))

    def _teacher_map(tr_list: list[dict[str, Any]]) -> dict[str, float]:
        if not teachers:
            return {}
        tr_c = [r for r in tr_list if all(str(r["clip_id"]) in e and str(r["clip_id"]) in h for e, h in teachers.values())]
        if len(tr_c) < 30:
            return {}
        sc = committee_teacher_scores_fast(tr_c, teachers, teacher_ext)
        return {str(r["clip_id"]): float(s) for r, s in zip(tr_c, sc)}

    br_pairs_full = build_br_within_channel_pairs(br_recs, min_ratio=6.0, max_per_ch=35, seed=seed)

    # 1. Strict 5-Fold Source-Episode GroupKFold OOF CV on Primary Channel
    folds = make_group_kfolds(own, k=5)
    oof = np.zeros(len(own), dtype=np.float64)
    oof_branches = np.zeros((len(own), 7), dtype=np.float64)
    for vi in folds:
        vs = set(vi)
        tr = [own[i] for i in range(len(own)) if i not in vs]
        va = [own[i] for i in vi]
        st = fit_farol_3_1_state(
            tr, ext_tr, ext_10x, br_recs, br_pairs_full,
            all_emb, all_hook, all_mid, all_pay, all_rub,
            studio, _teacher_map(tr), alpha=alpha, margin_temp=margin_temp,
        )
        s_va, br_va = predict_farol_3_1_branches(st, va, all_emb, all_hook, all_mid, all_pay, all_rub, profile="primary")
        oof[vi] = s_va
        oof_branches[vi] = br_va
    cv_m = evaluate_model_scores(own, oof, seed=seed)

    # 2. Strict Blind Source-Disjoint Temporal Hold-Out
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
    st_bt = fit_farol_3_1_state(
        own_train, ext_tr, ext_10x, br_recs, br_pairs_full,
        all_emb, all_hook, all_mid, all_pay, all_rub,
        studio, _teacher_map(own_train), alpha=alpha, margin_temp=margin_temp,
    )
    s_bt, _ = predict_farol_3_1_branches(st_bt, own_test, all_emb, all_hook, all_mid, all_pay, all_rub, profile="primary")
    bt_m = evaluate_model_scores(own_test, s_bt, seed=seed)

    # 3. Permanent Channel-Disjoint 5-Fold CV on Unseen BR Radical Left Creators (cross_creator profile!)
    comm_full = _teacher_map(own)
    br_oof_cc = np.zeros(len(br_recs), dtype=np.float64)
    br_eval: dict[str, Any] = {}
    if br_recs:
        br_folds = make_channel_kfolds(br_recs, k=5)
        for vi in br_folds:
            vs = set(vi)
            tr_b = [br_recs[i] for i in range(len(br_recs)) if i not in vs]
            va_b = [br_recs[i] for i in vi]
            tp_b = build_br_within_channel_pairs(tr_b, min_ratio=6.0, max_per_ch=35, seed=seed)
            st_br = fit_farol_3_1_state(
                own, ext_tr, ext_10x, tr_b, tp_b,
                all_emb, all_hook, all_mid, all_pay, all_rub,
                studio, comm_full, alpha=alpha, margin_temp=margin_temp,
            )
            br_oof_cc[vi], _ = predict_farol_3_1_branches(
                st_br, va_b, all_emb, all_hook, all_mid, all_pay, all_rub, profile="cross_creator"
            )
        br_eval = eval_br_channel_disjoint(br_recs, br_oof_cc, min_ratio=3.0)

    # 4. Dedicated 6-Branch Tail-Weighted Breakout Head P(>=3k) + Platt P(>=750)
    views = np.array([float((r.get("latest_metrics") or {}).get("views") or 0.0) for r in own], dtype=np.float64)
    y3k = (views >= 3000.0).astype(np.float64)
    y750 = (views >= 750.0).astype(np.float64)
    oof_b6 = oof_branches[:, :6]

    p3k_nested_oof = np.zeros(len(own), dtype=np.float64)
    for vi in folds:
        vs = set(vi)
        tr_idx = [i for i in range(len(own)) if i not in vs]
        bw_f, bi_f = fit_tail_breakout_head(oof_b6[tr_idx], y3k[tr_idx], pos_weight=3.0, l2=18.0)
        p3k_nested_oof[vi] = sigmoid(oof_b6[vi] @ bw_f + bi_f)

    b3k_weights, b3k_intercept = fit_tail_breakout_head(oof_b6, y3k, pos_weight=3.0, l2=18.0)
    p3k_platt = fit_platt_calibrator(oof, y3k)
    p750_platt = fit_platt_calibrator(oof, y750)

    # 5. Production Artifact fit on 100% of mature primary + 100% of BR Radical Left corpus
    st_full = fit_farol_3_1_state(
        own, ext_tr, ext_10x, br_recs, br_pairs_full,
        all_emb, all_hook, all_mid, all_pay, all_rub,
        studio, comm_full, alpha=alpha, margin_temp=margin_temp,
    )

    oof_sorted = sorted(float(x) for x in oof)
    t_a = float(np.quantile(oof, 0.70))
    t_b = float(np.quantile(oof, 0.40))
    tier_stats: dict[str, Any] = {}
    for tier, mask in (("A", oof >= t_a), ("B", (oof >= t_b) & (oof < t_a)), ("C", oof < t_b)):
        idxs = np.where(mask)[0]
        vs_l = [int((own[i].get("latest_metrics") or {}).get("views") or 0) for i in idxs]
        cs_l = [int((own[i].get("latest_metrics") or {}).get("comments") or 0) for i in idxs]
        tier_stats[tier] = {
            "n_clips": len(vs_l),
            "median_views": int(np.median(vs_l)) if vs_l else 0,
            "mean_views": int(round(sum(vs_l) / len(vs_l))) if vs_l else 0,
            "mean_comments": round(sum(cs_l) / len(cs_l), 1) if cs_l else 0.0,
            "hit_rate_ge_3k": round(sum(1 for v in vs_l if v >= 3000) / max(len(vs_l), 1), 4),
        }

    # Cross-creator profile calibration (channel-disjoint OOF scores on 531 BR Radical Left clips!)
    cc_oof_sorted = sorted(float(x) for x in br_oof_cc) if len(br_oof_cc) else oof_sorted
    cc_t_a = float(np.quantile(cc_oof_sorted, 0.70))
    cc_t_b = float(np.quantile(cc_oof_sorted, 0.40))

    sb = st_full["studio_branch"]
    brb = st_full["br_branch"]

    artifact: dict[str, Any] = {
        "model_version": "lume-farol-3.1",
        "display_name": "Lume Farol 3.1",
        "base_embedding_model": "Qwen/Qwen3-4B-Instruct-2507",
        "distillation": {
            "teacher_committee": list(teachers.keys()),
            "alpha": alpha,
            "margin_temp": margin_temp,
            "studio_target_weights": dict(STUDIO_TARGET_WEIGHTS),
            "method": "in_fold_multi_teacher_noise_robust_tiktok_studio_bradley_terry",
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_own_mature": len(own),
        "n_studio_retention": int(sb["n_studio_train"]) if sb else 0,
        "n_br_left_clips": len(br_recs),
        "n_br_left_channels": len({r["_channel"] for r in br_recs}),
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
        "studio_fyp_branch": (
            {
                "n_studio_train": int(sb["n_studio_train"]),
                "pca_k": int(sb["pca_k"]),
                "weights": [round(float(x), 6) for x in sb["w_s"]],
                "intercept": round(float(sb["b_s"]), 6),
                "norm": {"mean": float(sb["s_mean"]), "std": float(sb["s_std"])},
                "save_weights": [round(float(x), 6) for x in sb["w_sv"]],
                "save_intercept": round(float(sb["b_sv"]), 6),
                "save_norm": {"mean": float(sb["sv_mean"]), "std": float(sb["sv_std"])},
                "retention_weights": [round(float(x), 6) for x in sb["w_rt"]],
                "retention_intercept": round(float(sb["b_rt"]), 6),
                "retention_norm": {"mean": float(sb["rt_mean"]), "std": float(sb["rt_std"])},
            }
            if sb
            else None
        ),
        "br_left_generalist_branch": (
            {
                "emb_mean": [round(float(x), 6) for x in brb["emb_mu"]],
                "pca_components": [[round(float(v), 6) for v in row] for row in brb["comp"]],
                "sty_medians": [float(x) for x in brb["s_meds"]],
                "tension_default": float(brb["t_default"]),
                "rubric_defaults": [float(x) for x in brb["rub_default"]],
                "x_means": [float(x) for x in brb["x_mu"]],
                "x_stds": [float(x) for x in brb["x_sd"]],
                "weights": [round(float(x), 6) for x in brb["w"]],
                "norm": {"mean": float(st_full["br_mean"]), "std": float(st_full["br_std"])},
            }
            if brb
            else None
        ),
        "blend_weights": dict(PRIMARY_BLEND_3_1),
        "calibration": {
            "oof_sorted_scores": [round(x, 6) for x in oof_sorted],
            "tier_a_min_raw": round(t_a, 6),
            "tier_b_min_raw": round(t_b, 6),
            "tier_a_min_pct": 70.0,
            "tier_b_min_pct": 40.0,
            "tier_oof_stats": tier_stats,
        },
        "cross_creator_profile": {
            "blend_weights": dict(CROSS_CREATOR_BLEND_3_1),
            "calibration": {
                "oof_sorted_scores": [round(x, 6) for x in cc_oof_sorted],
                "tier_a_min_raw": round(cc_t_a, 6),
                "tier_b_min_raw": round(cc_t_b, 6),
                "tier_a_min_pct": 70.0,
                "tier_b_min_pct": 40.0,
            },
        },
        "breakout_calibration": {
            "ge_3k": {
                "threshold_views": 3000,
                "base_rate": round(float(np.mean(y3k)), 4),
                "slope": round(float(p3k_platt["slope"]), 6),
                "intercept": round(float(p3k_platt["intercept"]), 6),
                "oof_roc_auc": _roc_auc(y3k, oof),
                "tail_6branch_head": {
                    "branch_order": ["probe", "pure_pca16", "bateia", "arc_payoff", "rubric", "studio"],
                    "weights": [round(float(x), 6) for x in b3k_weights],
                    "intercept": round(float(b3k_intercept), 6),
                    "pos_weight": 3.0,
                    "l2": 18.0,
                    "nested_oof_roc_auc": _roc_auc(y3k, p3k_nested_oof),
                    "nested_oof_brier": round(float(np.mean((p3k_nested_oof - y3k) ** 2)), 4),
                },
            },
            "ge_750": {
                "threshold_views": 750,
                "base_rate": round(float(np.mean(y750)), 4),
                "slope": round(float(p750_platt["slope"]), 6),
                "intercept": round(float(p750_platt["intercept"]), 6),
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
                "srocc": bt_m["evqa_all"]["srocc"],
                "evqa_composite": bt_m["evqa_all"]["evqa_composite"],
            },
            "unseen_br_left_channel_disjoint": br_eval,
            "breakout_3k_oof_roc_auc": _roc_auc(y3k, oof),
            "breakout_3k_tail_head_nested_auc": _roc_auc(y3k, p3k_nested_oof),
            "top10_750_oof_roc_auc": _roc_auc(y750, oof),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return artifact["eval_summary"]


def main() -> int:
    p = argparse.ArgumentParser(description="Train & export Lume Farol 3.1 Champion artifact.")
    p.add_argument("--teachers", nargs="+", default=list(DEFAULT_TEACHERS))
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    p.add_argument("--margin-temp", type=float, default=DEFAULT_MARGIN_TEMP)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=OUT_ARTIFACT)
    args = p.parse_args()

    summary = train_and_export(
        teacher_slugs=args.teachers,
        alpha=args.alpha,
        margin_temp=args.margin_temp,
        seed=args.seed,
        out_path=args.out,
    )
    print(json.dumps({"artifact": str(args.out), **summary}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
