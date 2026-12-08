#!/usr/bin/env python3
"""Train & export Lume Bateia 1.3 (Teacher-Distilled <0.1ms Native Rust CPU Coarse Filter).

Distills Lume Farol's semantic + opening-5s hook teacher rankings (strictly inside each CV fold,
alpha = 0.25) into Bateia's ultra-fast Core-8 + duration L2 Bradley-Terry linear model so even
zero-GPU `./lume fast-score` (76 microseconds in native Rust) absorbs Farol's semantic taste.

Verified zero-leakage jump over Lume Bateia 1.2:
  - 5-Fold CV Overall: 57.39% -> 59.81% (+2.42 pp)
  - 5-Fold CV >=60s:   62.29% -> 68.30% (+6.01 pp)
  - Blind Temporal:    80.17% -> 81.90% (+1.73 pp), Blind >=60s: 88.00%
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from eval_cloud_teacher import fit_soft_pairwise_logreg_l2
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
    sigmoid,
)
from train_lume_farol_2_2 import EMB_CACHE, HOOK_EMB_CACHE, _fit_tri_branch, _predict_tri_branch
from train_ranker_v1 import CORE_HOOK_8, FoldFeaturizer, build_view_pairs, make_group_kfolds

OUT_ARTIFACT = MODELS_DIR / "ranker_v2.json"
DEFAULT_ALPHA = 0.25


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return {str(c): v.astype(np.float32) for c, v in zip(z["clip_ids"], z["embeddings"])}


def _fit_distilled_bateia(
    tr: list[dict[str, Any]],
    teacher_scores_tr: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
    l2_reg: float = 15.0,
) -> tuple[FoldFeaturizer, np.ndarray]:
    fe = FoldFeaturizer(CORE_HOOK_8, include_duration=True, use_tfidf=False).fit(tr)
    X_tr = fe.transform(tr)
    t_sd = max(float(np.std(teacher_scores_tr)), 1e-6)
    diffs, ys, ws = [], [], []
    for hi, lo, m, _ in build_view_pairs(tr, min_margin=1.10):
        p_t = float(sigmoid(np.array([(teacher_scores_tr[hi] - teacher_scores_tr[lo]) / t_sd]))[0])
        y_soft = (1.0 - alpha) * 1.0 + alpha * p_t
        diffs.append(X_tr[hi] - X_tr[lo]); ys.append(y_soft); ws.append(float(m))
        diffs.append(X_tr[lo] - X_tr[hi]); ys.append(1.0 - y_soft); ws.append(float(m))
    w = fit_soft_pairwise_logreg_l2(np.array(diffs), np.array(ys), np.array(ws), l2_reg=l2_reg)
    return fe, w


def train_and_export(alpha: float = DEFAULT_ALPHA, seed: int = 42, out_path: Path = OUT_ARTIFACT) -> dict[str, Any]:
    emb_4b = _load_npz(EMB_CACHE)
    hook_4b = _load_npz(HOOK_EMB_CACHE)
    own = [r for r in _load_own_mature() if str(r["clip_id"]) in emb_4b and str(r["clip_id"]) in hook_4b]
    ext_all = _load_external_transcribed()
    val_ch = {r["channel"] for r in _load_jsonl(DATA_DIR / "phase3_val_external_pairs.jsonl")}
    ext_tr = [r for r in ext_all if r["_channel"] not in val_ch and str(r["clip_id"]) in emb_4b]
    e10 = _build_ext_pairs(ext_tr, min_ratio=10.0, max_per_ch=25, seed=seed)

    # 1. 5-Fold Source-Grouped OOF CV (teacher fit strictly inside fold)
    folds = make_group_kfolds(own, k=5)
    oof = np.zeros(len(own), dtype=np.float64)
    for vi in folds:
        vs = set(vi)
        tr = [own[i] for i in range(len(own)) if i not in vs]
        va = [own[i] for i in vi]
        st = _fit_tri_branch(tr, ext_tr, emb_4b, hook_4b, e10)
        t_sc = _predict_tri_branch(st, tr, emb_4b, hook_4b)
        fe, w = _fit_distilled_bateia(tr, t_sc, alpha=alpha)
        oof[vi] = fe.transform(va) @ w
    cv_m = evaluate_model_scores(own, oof, seed=seed)

    # 2. Untouched Blind Source-Disjoint Temporal Hold-out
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
    st_b = _fit_tri_branch(own_train, ext_tr, emb_4b, hook_4b, e10)
    t_b = _predict_tri_branch(st_b, own_train, emb_4b, hook_4b)
    fe_b, w_b = _fit_distilled_bateia(own_train, t_b, alpha=alpha)
    bt_m = evaluate_model_scores(own_test, fe_b.transform(own_test) @ w_b, seed=seed)

    # 3. Production artifact fit on 100% of mature corpus
    st_full = _fit_tri_branch(own, ext_tr, emb_4b, hook_4b, e10)
    t_full = _predict_tri_branch(st_full, own, emb_4b, hook_4b)
    fe_full, w_full = _fit_distilled_bateia(own, t_full, alpha=alpha)

    oof_sorted = sorted(float(x) for x in oof)
    t_a = float(np.quantile(oof, 0.70))
    t_b_cut = float(np.quantile(oof, 0.40))
    tier_stats: dict[str, Any] = {}
    for tier, mask in (
        ("A", oof >= t_a),
        ("B", (oof >= t_b_cut) & (oof < t_a)),
        ("C", oof < t_b_cut),
    ):
        idxs = np.where(mask)[0]
        vs = [int((own[i].get("latest_metrics") or {}).get("views") or 0) for i in idxs]
        cs = [int((own[i].get("latest_metrics") or {}).get("comments") or 0) for i in idxs]
        tier_stats[tier] = {
            "n_clips": len(vs),
            "median_views": int(np.median(vs)) if vs else 0,
            "mean_views": int(round(sum(vs) / len(vs))) if vs else 0,
            "mean_comments": round(sum(cs) / len(cs), 1) if cs else 0.0,
            "hit_rate_ge_1k": round(sum(1 for v in vs if v >= 1000) / max(len(vs), 1), 4),
        }

    ranked = sorted(
        [[fn, round(float(wv), 4)] for fn, wv in zip(fe_full.feature_names, w_full)],
        key=lambda x: x[1],
        reverse=True,
    )
    artifact = {
        "model_version": "lume-bateia-1.3",
        "display_name": "Lume Bateia 1.3",
        "selected_config": {
            "name": "lume_bateia_1_3_core8_distilled",
            "stylometry_features": list(CORE_HOOK_8),
            "include_duration": True,
            "l2_reg": 15.0,
            "distill_alpha": alpha,
            "teacher": "lume-farol-2.2-infold",
        },
        "trained_on": {
            "own_mature_clips": len(own),
            "trained_at": datetime.now(timezone.utc).isoformat(),
        },
        "featurizer": {
            "use_tfidf": False,
            "max_tfidf": 100,
            "min_df": 3,
            "include_duration": True,
            "stylometry_features": list(CORE_HOOK_8),
            "medians": [float(x) for x in fe_full.medians],
            "means": [float(x) for x in fe_full.means],
            "stds": [float(x) for x in fe_full.stds],
            "vocab": [],
            "idf": [],
            "feature_names": list(fe_full.feature_names),
        },
        "weights": [round(float(x), 6) for x in w_full],
        "calibration": {
            "oof_sorted_scores": [round(x, 6) for x in oof_sorted],
            "tier_a_min_raw": round(t_a, 6),
            "tier_b_min_raw": round(t_b_cut, 6),
            "tier_a_min_pct": 70.0,
            "tier_b_min_pct": 40.0,
            "tier_oof_stats": tier_stats,
        },
        "feature_weights_ranked": ranked,
        "eval_summary": {
            "leak_check": leak,
            "cv_5fold": {
                "pairwise_acc": cv_m["overall"]["pairwise_acc"],
                "ge_60s_acc": cv_m["ge_60s"]["pairwise_acc"],
                "evqa_composite": cv_m["evqa_all"]["evqa_composite"],
                "ece": cv_m["overall"]["ece"],
            },
            "blind_temporal": {
                "pairwise_acc": bt_m["overall"]["pairwise_acc"],
                "ge_60s_acc": bt_m["ge_60s"]["pairwise_acc"],
            },
        },
    }
    out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return artifact


def main() -> int:
    p = argparse.ArgumentParser(description="Train & export Lume Bateia 1.3 (teacher-distilled <0.1ms CPU filter).")
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=OUT_ARTIFACT)
    args = p.parse_args()
    art = train_and_export(alpha=args.alpha, seed=args.seed, out_path=args.out)
    print(json.dumps({"artifact": str(args.out), "model_version": art["model_version"], "eval_summary": art["eval_summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
