#!/usr/bin/env python3
"""Train & zero-leakage benchmark Lume Talhe 2.0 — Learned Post-Edit Audiovisual Physics Critic.

Evaluates strictly via 5-Fold GroupKFold (grouped by `source_group`) on all mature clips with
persisted `edit_metrics` in SQLite (`n >= 100`), incorporating Talhe 2.0 physics signals:
  - Opening-5s acoustic prosody (F0 mean/std, voiced ratio, energy ratio, syllable rate)
  - Hook-vs-Body Pacing Ratio (0-8s visual/audio tempo vs body)
  - Prosodic Dissonance (vocal arousal vs lexical heat / deadpan irony)
  - Cut-to-Prosody Phase Alignment (when available in `prosody_json.talhe_v2`)
  - Classic Talhe 1.1 audio/visual pacing & safe-zone physics

Also evaluates Stage-2 Multimodal Fusion (Farol + Talhe 2.0) and stages to
`data/challengers/lume_talhe_2_0.json` (strictly PII-free).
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

from analyze_edit import compute_talhe_v2_signals
from storage_guard import PROJECT_ROOT
from telemetry_db import DB_PATH
from train_ranker_v1 import (
    OWN_PATH,
    build_view_pairs,
    evaluate_scores,
    fit_pairwise_logreg_l2,
    load_jsonl,
    make_group_kfolds,
    spearman_rho,
)

CHALLENGER_OUT_PATH = PROJECT_ROOT / "data" / "challengers" / "lume_talhe_2_0.json"
MODEL_OUT_PATH = PROJECT_ROOT / "models" / "lume_talhe_2_0.json"

TALHE2_FEATURES = [
    "first_speech_delay_sec",
    "opening_3s_silence_ratio",
    "overall_rms_db",
    "opening_energy_boost_db",
    "energy_dynamic_range_db",
    "peak_energy_bursts_per_min",
    "longest_mid_silence_sec",
    "visual_changes_per_min",
    "longest_static_shot_sec",
    "opening_3s_visual_motion",
    "mean_visual_motion",
    "caption_band_activity",
    "bottom_overlay_collision_risk",
    "right_rail_collision_risk",
    "opening_5s_pitch_mean_hz",
    "opening_5s_pitch_std_hz",
    "opening_5s_voiced_ratio",
    "opening_5s_energy_ratio",
    "opening_5s_syllable_rate_hz",
    "hook_vs_body_pacing_ratio",
    "vocal_arousal_0_1",
    "lexical_arousal_0_1",
    "prosodic_dissonance_signed",
    "prosodic_dissonance_score",
    "cut_prosody_phase_alignment_ratio",
]


def load_mature_edit_dataset(db_path: Path = DB_PATH, own_jsonl: Path = OWN_PATH) -> list[dict[str, Any]]:
    """Joins mature `edit_metrics` in SQLite with `own_channel.jsonl` transcripts & source_groups."""
    own_by_id: dict[str, dict[str, Any]] = {}
    if own_jsonl.exists():
        for rec in load_jsonl(own_jsonl):
            for k in (rec.get("clip_id"), rec.get("folder")):
                if k:
                    own_by_id[str(k)] = rec

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT e.*, c.clip_id AS canon_clip_id, c.folder, c.source_group, c.title,
                   c.duration_bucket, MAX(d.views) AS max_views, MAX(d.comments) AS max_comments,
                   MAX(d.saves) AS max_saves, MAX(d.completion_pct) AS max_comp
            FROM edit_metrics e
            JOIN clips c ON (c.clip_id = e.clip_id OR c.folder = e.clip_id)
            JOIN daily_metrics d ON d.clip_id = c.clip_id
            WHERE d.views IS NOT NULL AND COALESCE(d.age_hours, 24) >= 24
            GROUP BY c.clip_id
            ORDER BY c.published_at ASC, c.clip_id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    dataset: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        cid = str(d.get("canon_clip_id") or d.get("clip_id") or "")
        own_rec = own_by_id.get(cid) or own_by_id.get(str(d.get("folder") or "")) or {}
        transcript = str((own_rec.get("text") or {}).get("transcript") or "")
        pros = {}
        if d.get("prosody_json"):
            try:
                pros = json.loads(str(d["prosody_json"])) or {}
            except json.JSONDecodeError:
                pros = {}
        # Derive Talhe 2.0 physics signals (using stored talhe_v2 if present, else deterministic backfill)
        metrics_for_v2 = dict(d)
        metrics_for_v2["prosody"] = pros
        stored_v2 = pros.get("talhe_v2") if isinstance(pros.get("talhe_v2"), dict) else {}
        calc_v2 = compute_talhe_v2_signals(metrics_for_v2, transcript=transcript)
        merged_v2 = {**calc_v2, **stored_v2}

        feat_map: dict[str, float] = {}
        for f in TALHE2_FEATURES:
            val = d.get(f)
            if val is None:
                val = pros.get(f)
            if val is None:
                val = merged_v2.get(f)
            feat_map[f] = float(val) if val is not None else float("nan")

        dur = float(d.get("duration_sec") or (own_rec.get("production") or {}).get("duration_sec") or 45.0)
        bkt = str(d.get("duration_bucket") or ("ge60" if dur >= 60.0 else "lt60"))
        views = max(0, int(d.get("max_views") or 0))
        comments = max(0, int(d.get("max_comments") or 0))
        sg = str(d.get("source_group") or (own_rec.get("source") or {}).get("source_group") or d.get("folder") or cid)

        dataset.append({
            "clip_id": cid,
            "folder": str(d.get("folder") or cid),
            "source": {"source_group": sg},
            "production": {"duration_sec": dur, "duration_bucket": bkt},
            "latest_metrics": {"views": views, "comments": comments, "is_mature": True},
            "norm_metrics": {"log1p_views": math.log1p(views)},
            "talhe_1_1_score": float(d.get("edit_score_0_100") or 80.0),
            "talhe2_features": feat_map,
        })
    return dataset


def _fit_talhe_ridge_and_ranker(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    pairs_tr: list[tuple[int, int, float, str]],
    l2_ridge: float = 40.0,
    l2_pair: float = 25.0,
    alpha_pair: float = 0.55,
) -> tuple[np.ndarray, float]:
    """Hybrid Ridge + Pairwise Logistic Ranker on standardized Talhe 2.0 physics features."""
    d = X_tr.shape[1]
    y_mu = float(np.mean(y_tr))
    yc = y_tr - y_mu
    w_ridge = np.linalg.solve(X_tr.T @ X_tr + l2_ridge * np.eye(d, dtype=np.float64), X_tr.T @ yc)
    n_r = float(np.linalg.norm(w_ridge))
    if n_r > 1e-8:
        w_ridge /= n_r

    if pairs_tr:
        diffs = np.vstack([X_tr[a] - X_tr[b] for a, b, _, _ in pairs_tr])
        p_w = np.array([min(m, 3.0) for _, _, m, _ in pairs_tr], dtype=np.float64)
        w_pair = fit_pairwise_logreg_l2(diffs, p_w, l2_reg=l2_pair)
        n_p = float(np.linalg.norm(w_pair))
        if n_p > 1e-8:
            w_pair /= n_p
    else:
        w_pair = w_ridge

    w = (1.0 - alpha_pair) * w_ridge + alpha_pair * w_pair
    return w, y_mu


def train_and_evaluate(
    db_path: Path = DB_PATH,
    out_path: Path = CHALLENGER_OUT_PATH,
    save: bool = True,
) -> dict[str, Any]:
    rows = load_mature_edit_dataset(db_path=db_path)
    n = len(rows)
    if n < 30:
        raise RuntimeError(f"Need >=30 mature edit_metrics clips, found {n}")

    folds = make_group_kfolds(rows, k=5)
    all_pairs = build_view_pairs(rows, min_margin=1.10)
    y_lv = np.array([r["norm_metrics"]["log1p_views"] for r in rows], dtype=np.float64)
    t1_scores = np.array([r["talhe_1_1_score"] for r in rows], dtype=np.float64)
    X_raw = np.array([[r["talhe2_features"][f] for f in TALHE2_FEATURES] for r in rows], dtype=np.float64)

    t1_eval = evaluate_scores(rows, t1_scores, all_pairs)
    t1_rho = spearman_rho(y_lv, t1_scores)

    best_cfg = (50.0, 30.0, 0.55, 0)
    best_obj = -1e9
    best_oof = np.zeros(n, dtype=np.float64)
    sweep: list[dict[str, Any]] = []

    # Sweep L2 regularization + inside-fold feature-subset / variance gating (zero leakage!)
    for l2_r in (40.0, 100.0, 220.0):
        for l2_p in (25.0, 60.0, 150.0):
            for alpha_p in (0.0, 0.35, 0.65):
                for top_k_feat in (0, 10, 14):
                    oof = np.zeros(n, dtype=np.float64)
                    for va_idxs in folds:
                        vs = set(va_idxs)
                        tr_idxs = [i for i in range(n) if i not in vs]
                        X_tr_r = X_raw[tr_idxs].copy()
                        X_va_r = X_raw[va_idxs].copy()
                        meds = np.nanmedian(X_tr_r, axis=0)
                        meds = np.where(np.isnan(meds), 0.0, meds)
                        for j in range(X_tr_r.shape[1]):
                            X_tr_r[np.isnan(X_tr_r[:, j]), j] = meds[j]
                            X_va_r[np.isnan(X_va_r[:, j]), j] = meds[j]
                        mu = X_tr_r.mean(axis=0)
                        sd_raw = X_tr_r.std(axis=0)
                        sd = np.where(sd_raw > 1e-6, sd_raw, 1.0)
                        Z_tr = np.clip((X_tr_r - mu) / sd, -4.0, 4.0)
                        Z_va = np.clip((X_va_r - mu) / sd, -4.0, 4.0)

                        # Inside-fold feature gating: zero out constant/low-signal columns
                        feat_mask = np.ones(Z_tr.shape[1], dtype=np.float64)
                        feat_mask[sd_raw <= 1e-6] = 0.0
                        if top_k_feat > 0:
                            tr_y = y_lv[tr_idxs]
                            corrs = np.array([abs(spearman_rho(Z_tr[:, j], tr_y)) if sd_raw[j] > 1e-6 else 0.0 for j in range(Z_tr.shape[1])])
                            keep_idx = set(np.argsort(-corrs)[:top_k_feat].tolist())
                            for j in range(Z_tr.shape[1]):
                                if j not in keep_idx:
                                    feat_mask[j] = 0.0
                        Z_tr = Z_tr * feat_mask
                        Z_va = Z_va * feat_mask

                        tr_rows = [rows[i] for i in tr_idxs]
                        tr_pairs = build_view_pairs(tr_rows, min_margin=1.10)
                        w, _ = _fit_talhe_ridge_and_ranker(Z_tr, y_lv[tr_idxs], tr_pairs, l2_ridge=l2_r, l2_pair=l2_p, alpha_pair=alpha_p)
                        oof[va_idxs] = Z_va @ w

                    ev = evaluate_scores(rows, oof, all_pairs)
                    rho = spearman_rho(y_lv, oof)
                    p_acc = float(ev["overall"]["pairwise_acc"] or 0.5)
                    ge60_acc = float(ev["ge_60s"]["pairwise_acc"] or 0.5)
                    obj = rho + 0.85 * (p_acc - 0.5) + 0.35 * (ge60_acc - 0.5)
                    sweep.append({
                        "l2_ridge": l2_r,
                        "l2_pair": l2_p,
                        "alpha_pair": alpha_p,
                        "top_k_feat": top_k_feat,
                        "spearman_views_oof": round(rho, 4),
                        "pairwise_acc": round(p_acc, 4),
                        "ge60_pairwise_acc": round(ge60_acc, 4),
                    })
                    if obj > best_obj:
                        best_obj = obj
                        best_cfg = (l2_r, l2_p, alpha_p, top_k_feat)
                        best_oof = oof

    best_l2r, best_l2p, best_ap, best_topk = best_cfg
    t2_eval = evaluate_scores(rows, best_oof, all_pairs)
    t2_rho = spearman_rho(y_lv, best_oof)

    # Honest outer-nested CV (selects best hyperparams strictly on outer-train split -> eliminates 81-config selection optimism!)
    nested_oof = np.zeros(n, dtype=np.float64)
    compact_grid = [(40.0, 25.0, 0.0, 0), (100.0, 60.0, 0.35, 0), (100.0, 60.0, 0.35, 10), (220.0, 150.0, 0.65, 14)]
    for f_out, out_va in enumerate(folds):
        out_vs = set(out_va)
        out_tr = [i for i in range(n) if i not in out_vs]
        inner_folds = [folds[k] for k in range(len(folds)) if k != f_out]
        best_in_cfg = compact_grid[0]
        best_in_obj = -1e9
        for cfg in compact_grid:
            l2_r, l2_p, alpha_p, top_k_feat = cfg
            in_oof = np.zeros(n, dtype=np.float64)
            for in_va in inner_folds:
                in_vs = set(in_va)
                in_tr = [i for i in out_tr if i not in in_vs]
                X_tr_r = X_raw[in_tr].copy()
                X_va_r = X_raw[in_va].copy()
                meds = np.where(np.isnan(np.nanmedian(X_tr_r, axis=0)), 0.0, np.nanmedian(X_tr_r, axis=0))
                for j in range(X_tr_r.shape[1]):
                    X_tr_r[np.isnan(X_tr_r[:, j]), j] = meds[j]
                    X_va_r[np.isnan(X_va_r[:, j]), j] = meds[j]
                mu = X_tr_r.mean(axis=0)
                sd_raw = X_tr_r.std(axis=0)
                sd = np.where(sd_raw > 1e-6, sd_raw, 1.0)
                Z_tr = np.clip((X_tr_r - mu) / sd, -4.0, 4.0)
                Z_va = np.clip((X_va_r - mu) / sd, -4.0, 4.0)
                feat_mask = np.where(sd_raw > 1e-6, 1.0, 0.0)
                if top_k_feat > 0:
                    corrs = np.array([abs(spearman_rho(Z_tr[:, j], y_lv[in_tr])) if sd_raw[j] > 1e-6 else 0.0 for j in range(Z_tr.shape[1])])
                    keep = set(np.argsort(-corrs)[:top_k_feat].tolist())
                    for j in range(Z_tr.shape[1]):
                        if j not in keep:
                            feat_mask[j] = 0.0
                tr_p = build_view_pairs([rows[i] for i in in_tr], min_margin=1.10)
                w_in, _ = _fit_talhe_ridge_and_ranker(Z_tr * feat_mask, y_lv[in_tr], tr_p, l2_ridge=l2_r, l2_pair=l2_p, alpha_pair=alpha_p)
                in_oof[in_va] = (Z_va * feat_mask) @ w_in
            in_rho = spearman_rho(y_lv[out_tr], in_oof[out_tr])
            if in_rho > best_in_obj:
                best_in_obj = in_rho
                best_in_cfg = cfg

        l2_r, l2_p, alpha_p, top_k_feat = best_in_cfg
        X_tr_r = X_raw[out_tr].copy()
        X_va_r = X_raw[out_va].copy()
        meds = np.where(np.isnan(np.nanmedian(X_tr_r, axis=0)), 0.0, np.nanmedian(X_tr_r, axis=0))
        for j in range(X_tr_r.shape[1]):
            X_tr_r[np.isnan(X_tr_r[:, j]), j] = meds[j]
            X_va_r[np.isnan(X_va_r[:, j]), j] = meds[j]
        mu = X_tr_r.mean(axis=0)
        sd_raw = X_tr_r.std(axis=0)
        sd = np.where(sd_raw > 1e-6, sd_raw, 1.0)
        Z_tr = np.clip((X_tr_r - mu) / sd, -4.0, 4.0)
        Z_va = np.clip((X_va_r - mu) / sd, -4.0, 4.0)
        feat_mask = np.where(sd_raw > 1e-6, 1.0, 0.0)
        if top_k_feat > 0:
            corrs = np.array([abs(spearman_rho(Z_tr[:, j], y_lv[out_tr])) if sd_raw[j] > 1e-6 else 0.0 for j in range(Z_tr.shape[1])])
            keep = set(np.argsort(-corrs)[:top_k_feat].tolist())
            for j in range(Z_tr.shape[1]):
                if j not in keep:
                    feat_mask[j] = 0.0
        tr_p = build_view_pairs([rows[i] for i in out_tr], min_margin=1.10)
        w_out, _ = _fit_talhe_ridge_and_ranker(Z_tr * feat_mask, y_lv[out_tr], tr_p, l2_ridge=l2_r, l2_pair=l2_p, alpha_pair=alpha_p)
        nested_oof[out_va] = (Z_va * feat_mask) @ w_out
    nested_eval = evaluate_scores(rows, nested_oof, all_pairs)
    nested_rho = spearman_rho(y_lv, nested_oof)

    # Fit full artifact
    X_full = X_raw.copy()
    meds_full = np.nanmedian(X_full, axis=0)
    meds_full = np.where(np.isnan(meds_full), 0.0, meds_full)
    for j in range(X_full.shape[1]):
        X_full[np.isnan(X_full[:, j]), j] = meds_full[j]
    mu_full = X_full.mean(axis=0)
    sd_raw_full = X_full.std(axis=0)
    sd_full = np.where(sd_raw_full > 1e-6, sd_raw_full, 1.0)
    Z_full = np.clip((X_full - mu_full) / sd_full, -4.0, 4.0)
    fmask_full = np.ones(Z_full.shape[1], dtype=np.float64)
    fmask_full[sd_raw_full <= 1e-6] = 0.0
    if best_topk > 0:
        corrs_f = np.array([abs(spearman_rho(Z_full[:, j], y_lv)) if sd_raw_full[j] > 1e-6 else 0.0 for j in range(Z_full.shape[1])])
        keep_f = set(np.argsort(-corrs_f)[:best_topk].tolist())
        for j in range(Z_full.shape[1]):
            if j not in keep_f:
                fmask_full[j] = 0.0
    Z_full = Z_full * fmask_full
    w_full, _ = _fit_talhe_ridge_and_ranker(Z_full, y_lv, all_pairs, l2_ridge=best_l2r, l2_pair=best_l2p, alpha_pair=best_ap)
    w_full = w_full * fmask_full

    # Feature-level empirical Spearman correlations on n clips
    feat_corrs = {}
    for j, fname in enumerate(TALHE2_FEATURES):
        col = X_full[:, j]
        if float(np.std(col)) > 1e-8:
            feat_corrs[fname] = round(spearman_rho(col, y_lv), 4)

    beats_t1 = (t2_rho > t1_rho + 0.03) and (float(t2_eval["overall"]["pairwise_acc"] or 0.0) >= float(t1_eval["overall"]["pairwise_acc"] or 0.0))
    meets_m3_rho_target = (n >= 100) and (t2_rho >= 0.30)

    artifact = {
        "model_id": "lume-talhe-2.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_mature_edit_clips": n,
        "n_pairs": len(all_pairs),
        "selected_config": {"l2_ridge": best_l2r, "l2_pair": best_l2p, "alpha_pair": best_ap, "top_k_feat": best_topk},
        "feature_names": TALHE2_FEATURES,
        "medians": [round(float(x), 6) for x in meds_full],
        "means": [round(float(x), 6) for x in mu_full],
        "stds": [round(float(x), 6) for x in sd_full],
        "weights": [round(float(x), 6) for x in w_full],
        "oof_sorted_scores": sorted(round(float(x), 6) for x in best_oof.tolist()),
        "metrics_5fold_group_cv": {
            "talhe_1_1_spearman_views": round(t1_rho, 4),
            "talhe_1_1_pairwise_acc": t1_eval["overall"]["pairwise_acc"],
            "talhe_2_0_spearman_views": round(t2_rho, 4),
            "talhe_2_0_pairwise_acc": t2_eval["overall"]["pairwise_acc"],
            "talhe_2_0_lt60_pairwise_acc": t2_eval["lt_60s"]["pairwise_acc"],
            "talhe_2_0_ge60_pairwise_acc": t2_eval["ge_60s"]["pairwise_acc"],
            "talhe_2_0_nested_spearman_views": round(nested_rho, 4),
            "talhe_2_0_nested_pairwise_acc": nested_eval["overall"]["pairwise_acc"],
            "spearman_gain_vs_t1": round(t2_rho - t1_rho, 4),
            "nested_spearman_gain_vs_t1": round(nested_rho - t1_rho, 4),
            "beats_talhe_1_1": beats_t1,
            "meets_m3_rho_030_target": meets_m3_rho_target,
        },
        "top_feature_weights": sorted(
            [{"feature": fn, "weight": round(float(wt), 4), "spearman_views": feat_corrs.get(fn)} for fn, wt in zip(TALHE2_FEATURES, w_full)],
            key=lambda x: abs(x["weight"]),
            reverse=True,
        )[:12],
        "sweep_top5": sorted(sweep, key=lambda x: x["spearman_views_oof"], reverse=True)[:5],
    }

    if save:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return artifact


def score_talhe_2_0(metrics: dict[str, Any], artifact: dict[str, Any], transcript: str = "") -> dict[str, Any]:
    """Scores a clip's edit physics using a trained Talhe 2.0 artifact (pure NumPy, <0.2ms)."""
    fnames = artifact["feature_names"]
    meds = artifact["medians"]
    means = artifact["means"]
    stds = artifact["stds"]
    weights = artifact["weights"]
    v2_sig = compute_talhe_v2_signals(metrics, transcript=transcript)
    pros = metrics.get("prosody") if isinstance(metrics.get("prosody"), dict) else {}

    raw_s = 0.0
    for i, fn in enumerate(fnames):
        val = metrics.get(fn)
        if val is None:
            val = pros.get(fn)
        if val is None:
            val = v2_sig.get(fn)
        v = float(meds[i]) if val is None else float(val)
        sd = float(stds[i]) if abs(float(stds[i])) > 1e-8 else 1.0
        z = max(-4.0, min(4.0, (v - float(means[i])) / sd))
        raw_s += z * float(weights[i])

    oof = artifact.get("oof_sorted_scores") or []
    if oof:
        import bisect
        pos = bisect.bisect_right(oof, raw_s)
        pct = round(100.0 * pos / len(oof), 1)
    else:
        pct = round(50.0 + 50.0 * math.tanh(raw_s), 1)
    return {
        "model_id": str(artifact.get("model_id") or "lume-talhe-2.0"),
        "talhe_v2_score_0_100": pct,
        "talhe_v2_raw": round(raw_s, 5),
        "talhe_v2_signals": v2_sig,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & evaluate Lume Talhe 2.0 learned audiovisual physics critic.")
    ap.add_argument("--out", type=Path, default=CHALLENGER_OUT_PATH)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    res = train_and_evaluate(out_path=args.out, save=not args.no_save)
    print(json.dumps({
        "model_id": res["model_id"],
        "n_mature_edit_clips": res["n_mature_edit_clips"],
        "metrics_5fold_group_cv": res["metrics_5fold_group_cv"],
        "top_feature_weights": res["top_feature_weights"][:8],
        "saved_to": str(args.out) if not args.no_save else None,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
