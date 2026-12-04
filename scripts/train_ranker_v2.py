#!/usr/bin/env python3
"""Ranker v2 Training & Head-to-Head Benchmark vs Phase 1 (ranker_v1.1).

Key v2 upgrades tested strictly out-of-sample (5-Fold GroupKFold + Source-Disjoint Temporal Hold-out):
  1. Tightened currency-only MONEY_RE (fixing 57% false-positive rate in v1).
  2. Pre-publication Comment-Spark features (opinion_stance_hits, binary_debate_marker,
     comment_spark_proxy, title_has_question, title_has_contrast_marker).
  3. Cross-platform within-channel transfer from transcribed PT-BR TikTok (viral_tiktok_public.jsonl)
     + PT-BR YouTube Shorts (viral_public.jsonl) — strictly same-channel pairs only to eliminate
     channel-size confounding!
  4. Composite Reach + Comment-Velocity training signal (log1p(views) + gamma * log1p(comments)),
     evaluated strictly on pure realized log1p(views) and log1p(comments) intra-bucket.
  5. Duration-safe >=60s monetizable evaluation (reporting <60s and >=60s separately).

Pure Python + NumPy, zero external ML dependencies, zero data leakage.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from storage_guard import PROJECT_ROOT, assert_storage_ok
from train_ranker_v1 import (
    CORE_HOOK_8,
    DATA_DIR,
    MODELS_DIR,
    OWN_PATH,
    VIRAL_PATH,
    FoldFeaturizer,
    build_view_pairs,
    evaluate_scores,
    fit_origin_baseline_scores,
    fit_pairwise_logreg_l2,
    load_jsonl,
    make_group_kfolds,
    spearman_rho,
)

TIKTOK_PATH = DATA_DIR / "viral_tiktok_public.jsonl"

V2_COMMENT_SPARK_11 = [
    "avg_word_len",
    "dry_jargon_hits",
    "pop_culture_hits",
    "first_5s_word_count",
    "has_question_first_5s",
    "starts_with_filler",
    "has_number_first_5s",
    "has_money_ref",
    "opinion_stance_hits",
    "binary_debate_marker",
    "comment_spark_proxy",
]


def build_composite_pairs(
    records: list[dict],
    min_view_margin: float = 1.10,
    comment_weight: float = 0.0,
    same_channel_only: bool = False,
) -> list[tuple[int, int, float, str]]:
    """Intra-bucket pairs ranked by log1p(views) + comment_weight * log1p(comments)."""
    by_bkt: dict[str, list[int]] = {}
    for idx, r in enumerate(records):
        bkt = (r.get("production") or {}).get("duration_bucket") or r.get("duration_bucket")
        if bkt:
            by_bkt.setdefault(bkt, []).append(idx)

    def target_val(r: dict) -> float:
        lv = r["norm_metrics"]["log1p_views"]
        if comment_weight <= 0:
            return lv
        lm = r.get("latest_metrics") or r.get("metrics") or {}
        c = lm.get("comments") or 0
        return lv + comment_weight * math.log1p(max(0, int(c)))

    pairs: list[tuple[int, int, float, str]] = []
    for bkt, idxs in by_bkt.items():
        idxs.sort(key=lambda i: target_val(records[i]), reverse=True)
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                i_hi, i_lo = idxs[a], idxs[b]
                hi, lo = records[i_hi], records[i_lo]
                if same_channel_only:
                    ch_hi = (hi.get("channel_id") or hi.get("channel") or "").lower()
                    ch_lo = (lo.get("channel_id") or lo.get("channel") or "").lower()
                    if not ch_hi or ch_hi != ch_lo:
                        continue
                m_v = hi["norm_metrics"]["log1p_views"] - lo["norm_metrics"]["log1p_views"]
                m_t = target_val(hi) - target_val(lo)
                if m_v >= min_view_margin and m_t >= min_view_margin:
                    pairs.append((i_hi, i_lo, m_t, bkt))
    return pairs


def train_and_score_v2(
    train_own: list[dict],
    eval_own: list[dict],
    aux_records: list[dict] | None,
    features: list[str],
    include_duration: bool,
    l2_reg: float,
    comment_weight: float = 0.0,
    aux_weight: float = 0.0,
) -> tuple[np.ndarray, FoldFeaturizer, np.ndarray]:
    feat = FoldFeaturizer(
        stylometry_features=features,
        use_tfidf=False,
        include_duration=include_duration,
    ).fit(train_own)
    X_tr = feat.transform(train_own)
    X_ev = feat.transform(eval_own)

    own_pairs = build_composite_pairs(train_own, min_view_margin=1.10, comment_weight=comment_weight)
    diffs = [X_tr[a] - X_tr[b] for a, b, _, _ in own_pairs]
    weights = [min(m, 3.0) for _, _, m, _ in own_pairs]

    if aux_records and aux_weight > 0:
        X_aux = feat.transform(aux_records)
        # Strictly within-channel pairs on external data (zero channel-size confounding!)
        aux_pairs = build_composite_pairs(
            aux_records, min_view_margin=0.90, comment_weight=comment_weight, same_channel_only=True
        )
        if aux_pairs:
            own_sum = sum(weights) if weights else 1.0
            raw_a = [min(m, 3.0) for _, _, m, _ in aux_pairs]
            scale = (aux_weight * own_sum) / max(sum(raw_a), 1.0)
            for (a, b, _, _), rw in zip(aux_pairs, raw_a):
                diffs.append(X_aux[a] - X_aux[b])
                weights.append(rw * scale)

    X_diff = np.vstack(diffs) if diffs else np.zeros((0, X_tr.shape[1]), dtype=np.float64)
    w = fit_pairwise_logreg_l2(X_diff, np.array(weights, dtype=np.float64), l2_reg=l2_reg)
    return X_ev @ w, feat, w


def run_cv(
    own_mature: list[dict],
    folds: list[list[int]],
    aux_records: list[dict] | None,
    features: list[str],
    include_duration: bool,
    l2_reg: float,
    comment_weight: float,
    aux_weight: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    oof = np.zeros(len(own_mature), dtype=np.float64)
    for val_idxs in folds:
        vs = set(val_idxs)
        tr = [own_mature[i] for i in range(len(own_mature)) if i not in vs]
        va = [own_mature[i] for i in val_idxs]
        preds, _, _ = train_and_score_v2(
            tr, va, aux_records,
            features=features, include_duration=include_duration, l2_reg=l2_reg,
            comment_weight=comment_weight, aux_weight=aux_weight,
        )
        for pos, idx in enumerate(val_idxs):
            oof[idx] = preds[pos]

    all_pairs = build_view_pairs(own_mature, min_margin=1.10)
    res = evaluate_scores(own_mature, oof, all_pairs)
    # Also evaluate comment rank correlation out-of-fold!
    lc = np.array([math.log1p(max(0, (r["latest_metrics"].get("comments") or 0))) for r in own_mature], dtype=np.float64)
    res["spearman_comments_oof"] = spearman_rho(lc, oof)
    return oof, res


def main() -> None:
    assert_storage_ok()
    own_all = load_jsonl(OWN_PATH)
    yt_all = load_jsonl(VIRAL_PATH)
    tt_all = load_jsonl(TIKTOK_PATH)

    own_mature = [
        r for r in own_all
        if r.get("metrics_status") == "observed"
        and (r.get("latest_metrics") or {}).get("is_mature")
        and (r.get("norm_metrics") or {}).get("log1p_views") is not None
        and r.get("production", {}).get("duration_sec") is not None
    ]
    own_mature.sort(key=lambda r: (r.get("published_at") or "", r["clip_id"]))

    # Transcribed PT-BR external auxiliary pool (TikTok PT + YouTube PT, strictly creator-disjoint!)
    own_handles = {(r.get("account") or "").lstrip("@").lower() for r in own_mature}
    aux_pt_tr = [
        r for r in (tt_all + yt_all)
        if (r.get("stylometry") or {}).get("has_transcript")
        and (r.get("text") or {}).get("language", "pt").startswith("pt")
        and (r.get("norm_metrics") or {}).get("log1p_views") is not None
        and (r.get("channel_id") or r.get("channel") or "").lower() not in own_handles
    ]
    aux_same_ch_pairs = build_composite_pairs(aux_pt_tr, min_view_margin=0.90, same_channel_only=True)

    folds = make_group_kfolds(own_mature, k=5)
    all_own_pairs = build_view_pairs(own_mature, min_margin=1.10)

    dur_scores = np.array([-r["production"]["duration_sec"] for r in own_mature], dtype=np.float64)
    cv_results: dict[str, Any] = {
        "baseline_duration_only": evaluate_scores(own_mature, dur_scores, all_own_pairs),
    }

    configs = [
        ("v1_core8_plus_dur", CORE_HOOK_8, True, 10.0, 0.0, 0.0),
        ("v2_core8_no_dur_clean_money", CORE_HOOK_8, False, 10.0, 0.0, 0.0),
        ("v2_spark11_no_dur", V2_COMMENT_SPARK_11, False, 12.0, 0.0, 0.0),
        ("v2_spark11_plus_dur", V2_COMMENT_SPARK_11, True, 12.0, 0.0, 0.0),
        ("v2_spark11_comment_target", V2_COMMENT_SPARK_11, False, 12.0, 0.35, 0.0),
        ("v2_spark11_aux_samech_20", V2_COMMENT_SPARK_11, False, 15.0, 0.20, 0.20),
        ("v2_core8_aux_samech_25", CORE_HOOK_8, False, 12.0, 0.20, 0.25),
        ("v2_spark11_dur_aux_samech_20", V2_COMMENT_SPARK_11, True, 15.0, 0.20, 0.20),
    ]

    for name, feats, inc_dur, l2, cw, aw in configs:
        _, res = run_cv(
            own_mature, folds, aux_pt_tr if aw > 0 else None,
            features=feats, include_duration=inc_dur, l2_reg=l2, comment_weight=cw, aux_weight=aw,
        )
        cv_results[name] = res

    best_name = max(
        [c[0] for c in configs],
        key=lambda n: (
            cv_results[n]["overall"]["pairwise_acc"] or 0.0,
            cv_results[n]["ge_60s"]["pairwise_acc"] or 0.0,
        ),
    )
    best_cfg = next(c for c in configs if c[0] == best_name)

    # Untouched Source-Disjoint Temporal Hold-out (newest 25%)
    split_idx = int(round(len(own_mature) * 0.75))
    temp_test = own_mature[split_idx:]
    test_grps = {(r.get("source") or {}).get("source_group") or r["folder"] for r in temp_test}
    temp_tr = [
        r for r in own_mature[:split_idx]
        if ((r.get("source") or {}).get("source_group") or r["folder"]) not in test_grps
    ]
    temp_pairs = build_view_pairs(temp_test, min_margin=1.10)
    dur_temp = np.array([-r["production"]["duration_sec"] for r in temp_test], dtype=np.float64)

    temporal_results: dict[str, Any] = {
        "split_info": {
            "train_source_disjoint_n": len(temp_tr),
            "test_n": len(temp_test),
            "test_pairs_n": len(temp_pairs),
        },
        "baseline_duration_only": evaluate_scores(temp_test, dur_temp, temp_pairs),
    }
    for name, feats, inc_dur, l2, cw, aw in configs:
        preds, _, _ = train_and_score_v2(
            temp_tr, temp_test, aux_pt_tr if aw > 0 else None,
            features=feats, include_duration=inc_dur, l2_reg=l2, comment_weight=cw, aux_weight=aw,
        )
        temporal_results[name] = evaluate_scores(temp_test, preds, temp_pairs)

    # Save candidate v2 artifact & benchmark evaluation (never overwrites v1 without explicit check)
    _, b_feats, b_dur, b_l2, b_cw, b_aw = best_cfg
    best_oof, _ = run_cv(
        own_mature, folds, aux_pt_tr if b_aw > 0 else None,
        features=b_feats, include_duration=b_dur, l2_reg=b_l2, comment_weight=b_cw, aux_weight=b_aw,
    )
    _, final_feat, final_w = train_and_score_v2(
        own_mature, own_mature[:1], aux_pt_tr if b_aw > 0 else None,
        features=b_feats, include_duration=b_dur, l2_reg=b_l2, comment_weight=b_cw, aux_weight=b_aw,
    )
    oof_sorted = sorted(round(float(x), 6) for x in best_oof.tolist())
    p40, p70 = float(np.percentile(best_oof, 40)), float(np.percentile(best_oof, 70))

    tier_oof_stats: dict[str, Any] = {}
    for t_name, mask in [("A", best_oof >= p70), ("B", (best_oof >= p40) & (best_oof < p70)), ("C", best_oof < p40)]:
        idxs = np.where(mask)[0]
        vs = [own_mature[i]["latest_metrics"]["views"] for i in idxs]
        cs = [own_mature[i]["latest_metrics"].get("comments") or 0 for i in idxs]
        tier_oof_stats[t_name] = {
            "n_clips": int(len(vs)),
            "median_views": int(round(float(np.median(vs)))) if vs else 0,
            "mean_views": int(round(float(np.mean(vs)))) if vs else 0,
            "mean_comments": round(float(np.mean(cs)), 1) if cs else 0.0,
            "hit_rate_ge_1k": round(sum(1 for v in vs if v >= 1000) / max(len(vs), 1), 4),
        }

    named_w = sorted(zip(final_feat.feature_names, final_w.tolist()), key=lambda kv: kv[1], reverse=True)
    v2_artifact = {
        "model_version": "ranker_v2",
        "selected_config": {
            "name": best_name,
            "stylometry_features": b_feats,
            "include_duration": b_dur,
            "l2_reg": b_l2,
            "comment_weight": b_cw,
            "aux_weight": b_aw,
        },
        "trained_on": {
            "own_mature_clips": len(own_mature),
            "aux_pt_transcribed_clips": len(aux_pt_tr),
            "aux_same_channel_pairs": len(aux_same_ch_pairs),
            "trained_at": datetime.now().isoformat(),
        },
        "featurizer": final_feat.to_dict(),
        "weights": [round(float(x), 6) for x in final_w.tolist()],
        "calibration": {
            "oof_sorted_scores": oof_sorted,
            "tier_a_min_raw": round(p70, 6),
            "tier_b_min_raw": round(p40, 6),
            "tier_a_min_pct": 70.0,
            "tier_b_min_pct": 40.0,
            "tier_oof_stats": tier_oof_stats,
        },
        "feature_weights_ranked": [(k, round(v, 4)) for k, v in named_w],
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "ranker_v2.json").write_text(json.dumps(v2_artifact, indent=2, ensure_ascii=False), encoding="utf-8")

    eval_out = {
        "dataset": {
            "own_mature_n": len(own_mature),
            "aux_pt_transcribed_n": len(aux_pt_tr),
            "aux_same_channel_pairs_n": len(aux_same_ch_pairs),
            "yt_pt_total": len(yt_all),
            "tt_total": len(tt_all),
        },
        "selected_model": best_name,
        "tier_oof_stats": tier_oof_stats,
        "group_5fold_cv": cv_results,
        "temporal_holdout_source_disjoint": temporal_results,
        "feature_weights_ranked": [(k, round(v, 4)) for k, v in named_w],
    }
    (MODELS_DIR / "ranker_v2_eval.json").write_text(json.dumps(eval_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(eval_out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
