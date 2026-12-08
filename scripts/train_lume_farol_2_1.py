#!/usr/bin/env python3
"""Train & export Lume Farol 2.1 Champion (formerly Prism Oracle 2.1 Candidate).

Architecture:
  - Semantic Branch (60%): Frozen Qwen3-4B-Instruct-2507 embeddings -> inside-fold PCA-16
    + Stylometry-11 comment-spark features, trained with L2 Bradley-Terry on primary channel
    composite pairs + high-contrast (>=10x) within-channel external transfer pairs.
  - Fast Stylometry Branch (40%): Core-8 stylometry + duration (Lume Bateia 1.0 recipe),
    z-standardized strictly inside each fold before blending.

Zero-leakage guarantees:
  - 5-Fold Source-Episode GroupKFold CV on all mature primary-channel clips
  - Source-disjoint newest 25% blind temporal hold-out (id_overlap=0, source_overlap=0)
  - Channel-disjoint unseen external creators
  - All PCA, imputation, z-scaling, and blend normalization fit strictly inside training folds.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from prism_bench import (
    DATA_DIR,
    MODELS_DIR,
    InsideFoldProbeFeaturizer,
    _build_ext_pairs,
    _fit_and_score_pairs,
    _load_external_transcribed,
    _load_jsonl,
    _load_own_mature,
    _source_key,
    assert_zero_leakage,
    evaluate_model_scores,
)
from train_ranker_v1 import (
    CORE_HOOK_8,
    FoldFeaturizer,
    build_view_pairs,
    make_group_kfolds,
)
from train_ranker_v2 import V2_COMMENT_SPARK_11, build_composite_pairs

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
EMB_CACHE = DATA_DIR / "qwen3_4b_embeddings.npz"
OUT_ARTIFACT = MODELS_DIR / "lume_farol_2_1.json"


def train_and_export(seed: int = 42, out_path: Path = OUT_ARTIFACT) -> dict[str, Any]:
    own_mature = _load_own_mature()
    ext_all = _load_external_transcribed()
    if not EMB_CACHE.exists():
        raise FileNotFoundError(f"Missing embedding cache: {EMB_CACHE}")

    npz = np.load(EMB_CACHE, allow_pickle=False)
    emb_map = {str(cid): vec.astype(np.float32) for cid, vec in zip(npz["clip_ids"], npz["embeddings"])}

    own_emb = [r for r in own_mature if str(r["clip_id"]) in emb_map]
    val_pairs_jsonl = _load_jsonl(DATA_DIR / "phase3_val_external_pairs.jsonl")
    val_channels = {r["channel"] for r in val_pairs_jsonl}
    ext_train_emb = [r for r in ext_all if r["_channel"] not in val_channels and str(r["clip_id"]) in emb_map]

    # 1. 5-Fold Source-Grouped OOF evaluation (for leak-free calibration & metrics)
    folds = make_group_kfolds(own_emb, k=5)
    ext_pairs_10x = _build_ext_pairs(ext_train_emb, min_ratio=10.0, max_per_ch=25, seed=seed)
    oof = np.zeros(len(own_emb), dtype=np.float64)

    for val_idx in folds:
        val_set = set(val_idx)
        tr = [own_emb[i] for i in range(len(own_emb)) if i not in val_set]
        va = [own_emb[i] for i in val_idx]

        fe_p = InsideFoldProbeFeaturizer(pca_k=16, use_sty=True, use_emb=True).fit(tr + ext_train_emb, emb_map)
        X_tr_p = fe_p.transform(tr, emb_map)
        own_p = [(hi, lo, m) for hi, lo, m, _ in build_composite_pairs(tr, comment_weight=0.20)]
        if ext_pairs_10x:
            X_ex_p = fe_p.transform(ext_train_emb, emb_map)
            off = len(tr)
            w_p = _fit_and_score_pairs(
                np.vstack([X_tr_p, X_ex_p]),
                own_p + [(hi + off, lo + off, m * 0.25) for hi, lo, m in ext_pairs_10x],
                l2_reg=45.0,
            )
        else:
            w_p = _fit_and_score_pairs(X_tr_p, own_p, l2_reg=45.0)
        sp_tr = X_tr_p @ w_p
        sp_va = fe_p.transform(va, emb_map) @ w_p

        fe_c = FoldFeaturizer(CORE_HOOK_8, include_duration=True, use_tfidf=False).fit(tr)
        X_tr_c = fe_c.transform(tr)
        w_c = _fit_and_score_pairs(X_tr_c, [(hi, lo, m) for hi, lo, m, _ in build_view_pairs(tr, min_margin=1.10)], l2_reg=15.0)
        sc_tr = X_tr_c @ w_c
        sc_va = fe_c.transform(va) @ w_c

        zp = (sp_va - float(np.mean(sp_tr))) / max(float(np.std(sp_tr)), 1e-6)
        zs = (sc_va - float(np.mean(sc_tr))) / max(float(np.std(sc_tr)), 1e-6)
        oof[val_idx] = 0.60 * zp + 0.40 * zs

    cv_metrics = evaluate_model_scores(own_emb, oof, seed=seed)

    # 2. Blind Source-Disjoint Temporal Hold-out verification
    own_sorted = sorted(own_emb, key=lambda r: str(r.get("published_at") or ""))
    sp = int(len(own_sorted) * 0.75)
    own_test = own_sorted[sp:]
    ts = {_source_key(r) for r in own_test}
    own_train = [r for r in own_sorted[:sp] if _source_key(r) not in ts]
    leak = assert_zero_leakage(
        {str(r["clip_id"]) for r in own_train},
        {str(r["clip_id"]) for r in own_test},
        {_source_key(r) for r in own_train},
        ts,
    )

    fe_pt = InsideFoldProbeFeaturizer(pca_k=16, use_sty=True, use_emb=True).fit(own_train + ext_train_emb, emb_map)
    X_own_pt = fe_pt.transform(own_train, emb_map)
    own_pt = [(hi, lo, m) for hi, lo, m, _ in build_composite_pairs(own_train, comment_weight=0.20)]
    if ext_pairs_10x:
        X_ex_pt = fe_pt.transform(ext_train_emb, emb_map)
        off_t = len(own_train)
        w_pt = _fit_and_score_pairs(
            np.vstack([X_own_pt, X_ex_pt]),
            own_pt + [(hi + off_t, lo + off_t, m * 0.25) for hi, lo, m in ext_pairs_10x],
            l2_reg=45.0,
        )
    else:
        w_pt = _fit_and_score_pairs(X_own_pt, own_pt, l2_reg=45.0)
    sp_tr_t = X_own_pt @ w_pt
    sp_te_t = fe_pt.transform(own_test, emb_map) @ w_pt

    fe_ct = FoldFeaturizer(CORE_HOOK_8, include_duration=True, use_tfidf=False).fit(own_train)
    X_own_ct = fe_ct.transform(own_train)
    w_ct = _fit_and_score_pairs(X_own_ct, [(hi, lo, m) for hi, lo, m, _ in build_view_pairs(own_train, min_margin=1.10)], l2_reg=15.0)
    sc_tr_t = X_own_ct @ w_ct
    sc_te_t = fe_ct.transform(own_test) @ w_ct

    zp_te = (sp_te_t - float(np.mean(sp_tr_t))) / max(float(np.std(sp_tr_t)), 1e-6)
    zs_te = (sc_te_t - float(np.mean(sc_tr_t))) / max(float(np.std(sc_tr_t)), 1e-6)
    blind_metrics = evaluate_model_scores(own_test, 0.60 * zp_te + 0.40 * zs_te, seed=seed)

    # 3. Fit final production weights on 100% of mature embedded corpus
    fe_prod_p = InsideFoldProbeFeaturizer(pca_k=16, use_sty=True, use_emb=True).fit(own_emb + ext_train_emb, emb_map)
    X_all_p = fe_prod_p.transform(own_emb, emb_map)
    all_own_p = [(hi, lo, m) for hi, lo, m, _ in build_composite_pairs(own_emb, comment_weight=0.20)]
    if ext_pairs_10x:
        X_all_ex = fe_prod_p.transform(ext_train_emb, emb_map)
        off_a = len(own_emb)
        w_prod_p = _fit_and_score_pairs(
            np.vstack([X_all_p, X_all_ex]),
            all_own_p + [(hi + off_a, lo + off_a, m * 0.25) for hi, lo, m in ext_pairs_10x],
            l2_reg=45.0,
        )
    else:
        w_prod_p = _fit_and_score_pairs(X_all_p, all_own_p, l2_reg=45.0)
    sp_all = X_all_p @ w_prod_p

    fe_prod_c = FoldFeaturizer(CORE_HOOK_8, include_duration=True, use_tfidf=False).fit(own_emb)
    X_all_c = fe_prod_c.transform(own_emb)
    w_prod_c = _fit_and_score_pairs(X_all_c, [(hi, lo, m) for hi, lo, m, _ in build_view_pairs(own_emb, min_margin=1.10)], l2_reg=15.0)
    sc_all = X_all_c @ w_prod_c

    oof_sorted = sorted(float(x) for x in oof)
    tier_a_min = float(np.quantile(oof, 0.70))
    tier_b_min = float(np.quantile(oof, 0.40))

    artifact = {
        "model_version": "lume-farol-2.1",
        "display_name": "Lume Farol 2.1",
        "legacy_alias": "prism-oracle-2.1",
        "architecture": "hybrid_qwen3_4b_pca16_sty11_plus_bateia_core8",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_embedding_model": DEFAULT_BASE_MODEL,
        "n_own_mature": len(own_emb),
        "n_ext_transfer_clips": len(ext_train_emb),
        "n_ext_10x_pairs": len(ext_pairs_10x),
        "blend_weights": {"probe": 0.60, "bateia": 0.40},
        "probe_norm": {"mean": round(float(np.mean(sp_all)), 6), "std": round(float(np.std(sp_all)), 6)},
        "bateia_norm": {"mean": round(float(np.mean(sc_all)), 6), "std": round(float(np.std(sc_all)), 6)},
        # Primary semantic probe branch (matches score_v2_0 schema)
        "stylometry_features": list(V2_COMMENT_SPARK_11),
        "pca_k": 16,
        "feat_medians": [round(float(x), 6) for x in fe_prod_p.medians],
        "emb_mean": [round(float(x), 6) for x in fe_prod_p.emb_mean],
        "pca_components": [[round(float(v), 6) for v in row] for row in fe_prod_p.pca_comp],
        "feat_means": [round(float(x), 6) for x in fe_prod_p.means],
        "feat_stds": [round(float(x), 6) for x in fe_prod_p.stds],
        "weights": [round(float(x), 6) for x in w_prod_p],
        # Fast Bateia Core-8 branch
        "bateia_branch": {
            "feature_names": list(fe_prod_c.feature_names),
            "medians": [round(float(x), 6) for x in fe_prod_c.medians],
            "means": [round(float(x), 6) for x in fe_prod_c.means],
            "stds": [round(float(x), 6) for x in fe_prod_c.stds],
            "weights": [round(float(x), 6) for x in w_prod_c],
        },
        "calibration": {
            "oof_sorted_scores": [round(x, 6) for x in oof_sorted],
            "tier_a_min_raw": round(tier_a_min, 6),
            "tier_b_min_raw": round(tier_b_min, 6),
        },
        "eval_summary": {
            "leak_check": leak,
            "cv_5fold": {
                "pairwise_acc": cv_metrics["overall"]["pairwise_acc"],
                "ci95": cv_metrics["overall"]["ci95"],
                "ge_60s_acc": cv_metrics["ge_60s"]["pairwise_acc"],
                "evqa_composite": cv_metrics["evqa_all"]["evqa_composite"],
                "spearman_comments": cv_metrics["spearman_comments"],
                "ece": cv_metrics["overall"]["ece"],
                "brier": cv_metrics["overall"]["brier"],
                "tier_ab_vs_c_view_lift": cv_metrics["tier_ab_vs_c_view_lift"],
            },
            "blind_temporal": {
                "n_pairs": blind_metrics["overall"]["n_pairs"],
                "pairwise_acc": blind_metrics["overall"]["pairwise_acc"],
                "ge_60s_acc": blind_metrics["ge_60s"]["pairwise_acc"],
            },
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return artifact


def main() -> int:
    p = argparse.ArgumentParser(description="Train & export Lume Farol 2.1 Champion artifact.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=OUT_ARTIFACT)
    args = p.parse_args()
    art = train_and_export(seed=args.seed, out_path=args.out)
    print(json.dumps({"artifact": str(args.out), "model_version": art["model_version"], "eval_summary": art["eval_summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
