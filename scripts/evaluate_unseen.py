#!/usr/bin/env python3
"""Blind zero-shot evaluation of Ranker v1 on clips 100% outside the training set.

Evaluates models/ranker_v1.json (trained strictly on Track A mature clips) on:
  1) External public PT-BR YouTube Shorts with full transcripts (data/viral_public.jsonl) —
     ZERO overlap with training; measures overall & within-channel intra-bucket pairwise accuracy,
     Spearman rank correlation, and median/mean views by Tier A/B/C.
  2) Newly published immature Track A clips (<24h at training time, excluded from training).

Saves structured evaluation report to models/unseen_eval.json.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from score_candidates import DEFAULT_MODEL, load_model, score_record
from storage_guard import PROJECT_ROOT
from train_ranker_v1 import OWN_PATH, VIRAL_PATH, load_jsonl, spearman_rho

OUT_EVAL = PROJECT_ROOT / "models" / "unseen_eval.json"


def eval_pairwise(items: list[dict], score_key: str, min_margin: float = 1.0, same_channel_only: bool = False) -> dict[str, Any]:
    by_bkt: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_bkt[it["duration_bucket"]].append(it)

    correct = []
    pair_details = []
    for bkt, grp in by_bkt.items():
        grp.sort(key=lambda x: x["log1p_views"], reverse=True)
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                hi, lo = grp[i], grp[j]
                if same_channel_only and hi["channel"] != lo["channel"]:
                    continue
                margin = hi["log1p_views"] - lo["log1p_views"]
                if margin < min_margin:
                    continue
                diff = hi[score_key] - lo[score_key]
                ok = 1.0 if diff > 0 else (0.5 if diff == 0 else 0.0)
                correct.append(ok)
                pair_details.append({
                    "bucket": bkt,
                    "channel_hi": hi["channel"],
                    "channel_lo": lo["channel"],
                    "hi_title": hi["title"][:55],
                    "hi_views": hi["views"],
                    "hi_score": hi[score_key],
                    "lo_title": lo["title"][:55],
                    "lo_views": lo["views"],
                    "lo_score": lo[score_key],
                    "correct": ok == 1.0,
                })
    return {
        "n_pairs": len(correct),
        "pairwise_acc": round(float(np.mean(correct)), 4) if correct else None,
        "sample_pairs": pair_details[:8],
    }


def main() -> None:
    model = load_model(DEFAULT_MODEL)
    viral = load_jsonl(VIRAL_PATH)
    own = load_jsonl(OWN_PATH)

    # Conjunto cego 1: Shorts públicos PT-BR com transcrição (nunca vistos no treino!)
    unseen_yt_raw = [r for r in viral if (r.get("stylometry") or {}).get("has_transcript")]
    unseen_yt: list[dict[str, Any]] = []
    for r in unseen_yt_raw:
        sc = score_record(r, model)
        views = int(r["metrics"]["views"])
        unseen_yt.append({
            "clip_id": r["clip_id"],
            "channel": r["channel"],
            "niche": r["niche_tag"],
            "title": r["text"]["title"],
            "url": r["url"],
            "duration_sec": r["duration_sec"],
            "duration_bucket": r["duration_bucket"],
            "views": views,
            "log1p_views": math.log1p(views),
            "channel_rel_log_views": (r.get("norm_metrics") or {}).get("channel_relative_log_views"),
            "viral_score_0_100": sc["viral_score_0_100"],
            "tier": sc["tier"],
            "raw_score": sc["raw_score"],
            "neg_duration": -float(r["duration_sec"]),
            "top_pos": sc["top_positive_drivers"][:2],
            "top_neg": sc["top_negative_drivers"][:2],
            "warnings": sc["editorial_warnings"],
        })

    y_all = np.array([x["log1p_views"] for x in unseen_yt], dtype=np.float64)
    s_ranker = np.array([x["raw_score"] for x in unseen_yt], dtype=np.float64)
    s_dur = np.array([x["neg_duration"] for x in unseen_yt], dtype=np.float64)

    rel_items = [x for x in unseen_yt if x["channel_rel_log_views"] is not None]
    y_rel = np.array([x["channel_rel_log_views"] for x in rel_items], dtype=np.float64)
    s_rel_r = np.array([x["raw_score"] for x in rel_items], dtype=np.float64)
    s_rel_d = np.array([x["neg_duration"] for x in rel_items], dtype=np.float64)

    tier_summary: dict[str, Any] = {}
    for t in ("A", "B", "C"):
        sub = [x for x in unseen_yt if x["tier"] == t]
        vs = [x["views"] for x in sub]
        tier_summary[t] = {
            "n": len(sub),
            "median_views": int(statistics.median(vs)) if vs else 0,
            "mean_views": int(statistics.mean(vs)) if vs else 0,
            "max_views": max(vs) if vs else 0,
        }

    # Pares intra-canal (mesmo canal, sem restrição rígida de bucket para ampliar amostra + intra-bucket)
    by_ch: dict[str, list[dict]] = defaultdict(list)
    for x in unseen_yt:
        by_ch[x["channel"]].append(x)
    same_ch_any_bkt_r, same_ch_any_bkt_d = [], []
    same_ch_examples = []
    for ch, lst in sorted(by_ch.items()):
        lst.sort(key=lambda x: x["views"], reverse=True)
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                hi, lo = lst[i], lst[j]
                if hi["log1p_views"] - lo["log1p_views"] < 0.7:
                    continue
                ok_r = 1.0 if hi["raw_score"] > lo["raw_score"] else (0.5 if hi["raw_score"] == lo["raw_score"] else 0.0)
                ok_d = 1.0 if hi["neg_duration"] > lo["neg_duration"] else (0.5 if hi["neg_duration"] == lo["neg_duration"] else 0.0)
                same_ch_any_bkt_r.append(ok_r)
                same_ch_any_bkt_d.append(ok_d)
                same_ch_examples.append({
                    "channel": ch,
                    "hi": f"{hi['title'][:45]} ({hi['views']:,} views, score={hi['viral_score_0_100']}, T{hi['tier']})",
                    "lo": f"{lo['title'][:45]} ({lo['views']:,} views, score={lo['viral_score_0_100']}, T{lo['tier']})",
                    "ranker_correct": ok_r == 1.0,
                })

    # Blind set 2: newly published immature Track A clips (<24h, excluded from training)
    unseen_own_new = []
    for r in own:
        if r.get("metrics_status") == "observed" and not (r.get("latest_metrics") or {}).get("is_mature"):
            sc = score_record(r, model)
            lm = r["latest_metrics"]
            unseen_own_new.append({
                "folder": r["folder"],
                "title": r["text"]["title"],
                "duration_sec": r["production"]["duration_sec"],
                "age_hours": lm.get("age_hours_at_obs"),
                "views": lm.get("views"),
                "likes": lm.get("likes"),
                "viral_score_0_100": sc["viral_score_0_100"],
                "tier": sc["tier"],
                "warnings": sc["editorial_warnings"],
            })

    # Casos mais ilustrativos (top previstos e bottom previstos)
    by_pred = sorted(unseen_yt, key=lambda x: x["raw_score"], reverse=True)
    report = {
        "external_youtube_ptbr_unseen": {
            "n_clips": len(unseen_yt),
            "n_channels": len(by_ch),
            "spearman_views_ranker": spearman_rho(y_all, s_ranker),
            "spearman_views_duration": spearman_rho(y_all, s_dur),
            "spearman_channel_relative_ranker": spearman_rho(y_rel, s_rel_r),
            "spearman_channel_relative_duration": spearman_rho(y_rel, s_rel_d),
            "intra_bucket_all_ranker": eval_pairwise(unseen_yt, "raw_score", min_margin=1.0, same_channel_only=False),
            "intra_bucket_all_duration": eval_pairwise(unseen_yt, "neg_duration", min_margin=1.0, same_channel_only=False),
            "intra_bucket_same_channel_ranker": eval_pairwise(unseen_yt, "raw_score", min_margin=0.7, same_channel_only=True),
            "intra_bucket_same_channel_duration": eval_pairwise(unseen_yt, "neg_duration", min_margin=0.7, same_channel_only=True),
            "same_channel_any_bucket": {
                "n_pairs": len(same_ch_any_bkt_r),
                "ranker_acc": round(float(np.mean(same_ch_any_bkt_r)), 4) if same_ch_any_bkt_r else None,
                "duration_acc": round(float(np.mean(same_ch_any_bkt_d)), 4) if same_ch_any_bkt_d else None,
                "examples": same_ch_examples[:12],
            },
            "tier_summary": tier_summary,
            "top_6_predicted": [
                {k: x[k] for k in ("channel", "title", "duration_sec", "views", "viral_score_0_100", "tier", "top_pos")}
                for x in by_pred[:6]
            ],
            "bottom_6_predicted": [
                {k: x[k] for k in ("channel", "title", "duration_sec", "views", "viral_score_0_100", "tier", "top_neg")}
                for x in by_pred[-6:]
            ],
        },
        "own_channel_immature_unseen": unseen_own_new,
    }

    OUT_EVAL.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
