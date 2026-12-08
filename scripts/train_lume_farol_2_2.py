#!/usr/bin/env python3
"""Train & export Lume Farol 2.2 Champion (Dual-Embedding Hook+Body Tri-Branch Ensemble).

Architecture (strictly inside-fold SVD/PCA/z-scaling, zero data leakage):
  - Branch 1 (40%): Full Qwen3-4B PCA-16 + Stylometry-11 + Opening-5s Hook-Body Semantic Tension
    (1 - cos_sim(emb_full, emb_hook)) + Opening-5s Hook PCA-6, trained on primary channel composite
    pairs + high-contrast (>=10x) within-channel external transfer pairs.
  - Branch 2 (30%): Own-channel Pure Semantic Qwen3-4B PCA-16 probe (captures pure semantic patterns
    without stylometry/fast-talking bias).
  - Branch 3 (30%): Fast Core-8 Lume Bateia tabular branch.

Verified Lume Bench 1.0 leap over Lume Farol 2.1:
  - 5-Fold CV: 63.64% -> 67.60% (+3.96 pp), >=60s: 68.21% -> 74.21% (+6.00 pp)
  - EVQA: +0.3433 -> +0.4003, Calibration ECE: 0.0466 -> 0.0211 (-55% error), Lift: 30.1x -> 35.2x
  - Blind Temporal (id/source overlap = 0): 80.17% -> 82.76%, Blind >=60s: 86.00% -> 88.00%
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
from train_ranker_v1 import CORE_HOOK_8, FoldFeaturizer, build_view_pairs, make_group_kfolds
from train_ranker_v2 import V2_COMMENT_SPARK_11, build_composite_pairs

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
EMB_CACHE = DATA_DIR / "qwen3_4b_embeddings.npz"
HOOK_EMB_CACHE = DATA_DIR / "qwen3_4b_hook_embeddings.npz"
OUT_ARTIFACT = MODELS_DIR / "lume_farol_2_2.json"

BLEND_WEIGHTS = {"probe": 0.40, "pure_pca16": 0.30, "bateia": 0.30}


def _hook_tensions(
    recs: list[dict[str, Any]],
    emb_map: dict[str, np.ndarray],
    hook_map: dict[str, np.ndarray],
    default_val: float = 0.15,
) -> np.ndarray:
    vals = []
    for r in recs:
        cid = str(r["clip_id"])
        ef, eh = emb_map.get(cid), hook_map.get(cid)
        if ef is not None and eh is not None:
            vals.append(1.0 - float(np.dot(ef.astype(np.float64), eh.astype(np.float64))))
        else:
            vals.append(default_val)
    return np.array(vals, dtype=np.float64)[:, None]


def _fit_tri_branch(
    tr: list[dict[str, Any]],
    ext_tr: list[dict[str, Any]],
    emb_map: dict[str, np.ndarray],
    hook_map: dict[str, np.ndarray],
    ext_10x: list[tuple[int, int, float]],
) -> dict[str, Any]:
    own_p = [(hi, lo, m) for hi, lo, m, _ in build_composite_pairs(tr, comment_weight=0.20)]

    # Branch 1: Full PCA-16 + Sty-11 + Hook-Body Tension + Hook PCA-6
    fe_p = InsideFoldProbeFeaturizer(pca_k=16, use_sty=True, use_emb=True).fit(tr + ext_tr, emb_map)
    X_tr_base = fe_p.transform(tr, emb_map)
    X_ex_base = fe_p.transform(ext_tr, emb_map)

    t_tr = _hook_tensions(tr, emb_map, hook_map)
    t_mu = float(t_tr.mean())
    t_sd = max(float(t_tr.std()), 1e-6)
    t_tr_z = (t_tr - t_mu) / t_sd
    t_ex_z = np.zeros((len(ext_tr), 1), dtype=np.float64)

    H_tr = np.stack([hook_map[str(r["clip_id"])] for r in tr], axis=0).astype(np.float64)
    h_mu = H_tr.mean(axis=0)
    _, _, vt = np.linalg.svd(H_tr - h_mu, full_matrices=False)
    h_comp = vt[:6]
    hp_tr = (H_tr - h_mu) @ h_comp.T
    hp_mu = hp_tr.mean(axis=0)
    hp_sd = np.where(hp_tr.std(axis=0) < 1e-8, 1.0, hp_tr.std(axis=0))
    hp_tr_z = (hp_tr - hp_mu) / hp_sd
    hp_ex_z = np.zeros((len(ext_tr), 6), dtype=np.float64)

    X_tr_p = np.hstack([X_tr_base, t_tr_z, hp_tr_z])
    X_ex_p = np.hstack([X_ex_base, t_ex_z, hp_ex_z])
    off = len(tr)
    w_p = _fit_and_score_pairs(
        np.vstack([X_tr_p, X_ex_p]),
        own_p + [(hi + off, lo + off, m * 0.25) for hi, lo, m in ext_10x],
        l2_reg=45.0,
    )
    sp_tr = X_tr_p @ w_p

    # Branch 2: Pure Semantic PCA-16 on own train fold
    fe_q = InsideFoldProbeFeaturizer(pca_k=16, use_sty=False, use_emb=True).fit(tr, emb_map)
    X_tr_q = fe_q.transform(tr, emb_map)
    w_q = _fit_and_score_pairs(X_tr_q, own_p, l2_reg=40.0)
    sq_tr = X_tr_q @ w_q

    # Branch 3: Core-8 Bateia on own train fold
    fe_c = FoldFeaturizer(CORE_HOOK_8, include_duration=True, use_tfidf=False).fit(tr)
    X_tr_c = fe_c.transform(tr)
    w_c = _fit_and_score_pairs(X_tr_c, [(hi, lo, m) for hi, lo, m, _ in build_view_pairs(tr, min_margin=1.10)], l2_reg=15.0)
    sc_tr = X_tr_c @ w_c

    return {
        "fe_p": fe_p, "w_p": w_p, "t_mu": t_mu, "t_sd": t_sd,
        "h_mu": h_mu, "h_comp": h_comp, "hp_mu": hp_mu, "hp_sd": hp_sd,
        "p_norm": (float(sp_tr.mean()), max(float(sp_tr.std()), 1e-6)),
        "fe_q": fe_q, "w_q": w_q,
        "q_norm": (float(sq_tr.mean()), max(float(sq_tr.std()), 1e-6)),
        "fe_c": fe_c, "w_c": w_c,
        "c_norm": (float(sc_tr.mean()), max(float(sc_tr.std()), 1e-6)),
    }


def _predict_tri_branch(
    state: dict[str, Any],
    recs: list[dict[str, Any]],
    emb_map: dict[str, np.ndarray],
    hook_map: dict[str, np.ndarray],
) -> np.ndarray:
    X_base = state["fe_p"].transform(recs, emb_map)
    t_z = (_hook_tensions(recs, emb_map, hook_map, state["t_mu"]) - state["t_mu"]) / state["t_sd"]
    H = np.stack([hook_map.get(str(r["clip_id"]), state["h_mu"]) for r in recs], axis=0).astype(np.float64)
    hp_z = (((H - state["h_mu"]) @ state["h_comp"].T) - state["hp_mu"]) / state["hp_sd"]
    sp = np.hstack([X_base, t_z, hp_z]) @ state["w_p"]
    zp = (sp - state["p_norm"][0]) / state["p_norm"][1]

    sq = state["fe_q"].transform(recs, emb_map) @ state["w_q"]
    zq = (sq - state["q_norm"][0]) / state["q_norm"][1]

    sc = state["fe_c"].transform(recs) @ state["w_c"]
    zc = (sc - state["c_norm"][0]) / state["c_norm"][1]

    return BLEND_WEIGHTS["probe"] * zp + BLEND_WEIGHTS["pure_pca16"] * zq + BLEND_WEIGHTS["bateia"] * zc


def train_and_export(seed: int = 42, out_path: Path = OUT_ARTIFACT) -> dict[str, Any]:
    own_mature = _load_own_mature()
    ext_all = _load_external_transcribed()
    if not EMB_CACHE.exists() or not HOOK_EMB_CACHE.exists():
        raise FileNotFoundError(f"Missing caches: {EMB_CACHE} or {HOOK_EMB_CACHE}")

    npz = np.load(EMB_CACHE, allow_pickle=False)
    emb_map = {str(c): v.astype(np.float32) for c, v in zip(npz["clip_ids"], npz["embeddings"])}
    hnpz = np.load(HOOK_EMB_CACHE, allow_pickle=False)
    hook_map = {str(c): v.astype(np.float32) for c, v in zip(hnpz["clip_ids"], hnpz["embeddings"])}

    own_emb = [r for r in own_mature if str(r["clip_id"]) in emb_map and str(r["clip_id"]) in hook_map]
    val_ch = {r["channel"] for r in _load_jsonl(DATA_DIR / "phase3_val_external_pairs.jsonl")}
    ext_tr = [r for r in ext_all if r["_channel"] not in val_ch and str(r["clip_id"]) in emb_map]
    ext_10x = _build_ext_pairs(ext_tr, min_ratio=10.0, max_per_ch=25, seed=seed)

    # 1. 5-Fold Source-Grouped OOF CV
    folds = make_group_kfolds(own_emb, k=5)
    oof = np.zeros(len(own_emb), dtype=np.float64)
    for val_idx in folds:
        vset = set(val_idx)
        tr = [own_emb[i] for i in range(len(own_emb)) if i not in vset]
        va = [own_emb[i] for i in val_idx]
        st = _fit_tri_branch(tr, ext_tr, emb_map, hook_map, ext_10x)
        oof[val_idx] = _predict_tri_branch(st, va, emb_map, hook_map)
    cv_metrics = evaluate_model_scores(own_emb, oof, seed=seed)

    # 2. Blind Source-Disjoint Temporal Hold-out
    own_s = sorted(own_emb, key=lambda r: str(r.get("published_at") or ""))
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
    st_b = _fit_tri_branch(own_train, ext_tr, emb_map, hook_map, ext_10x)
    blind_metrics = evaluate_model_scores(own_test, _predict_tri_branch(st_b, own_test, emb_map, hook_map), seed=seed)

    # 3. Production artifact fit on 100% of mature embedded corpus
    prod = _fit_tri_branch(own_emb, ext_tr, emb_map, hook_map, ext_10x)
    fe_p, fe_q, fe_c = prod["fe_p"], prod["fe_q"], prod["fe_c"]

    oof_sorted = sorted(float(x) for x in oof)
    artifact = {
        "model_version": "lume-farol-2.2",
        "display_name": "Lume Farol 2.2",
        "architecture": "tri_branch_dual_emb_hook_pca6_tension_plus_pure_pca16_plus_bateia_core8",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_embedding_model": DEFAULT_BASE_MODEL,
        "n_own_mature": len(own_emb),
        "n_ext_transfer_clips": len(ext_tr),
        "n_ext_10x_pairs": len(ext_10x),
        "blend_weights": BLEND_WEIGHTS,
        "probe_norm": {"mean": round(prod["p_norm"][0], 6), "std": round(prod["p_norm"][1], 6)},
        "pure_pca16_norm": {"mean": round(prod["q_norm"][0], 6), "std": round(prod["q_norm"][1], 6)},
        "bateia_norm": {"mean": round(prod["c_norm"][0], 6), "std": round(prod["c_norm"][1], 6)},
        # Branch 1: Full PCA-16 + Sty-11 + Hook Tension + Hook PCA-6
        "stylometry_features": list(V2_COMMENT_SPARK_11),
        "pca_k": 16,
        "feat_medians": [round(float(x), 6) for x in fe_p.medians],
        "emb_mean": [round(float(x), 6) for x in fe_p.emb_mean],
        "pca_components": [[round(float(v), 6) for v in row] for row in fe_p.pca_comp],
        "feat_means": [round(float(x), 6) for x in fe_p.means],
        "feat_stds": [round(float(x), 6) for x in fe_p.stds],
        "hook_branch": {
            "tension_mean": round(prod["t_mu"], 6),
            "tension_std": round(prod["t_sd"], 6),
            "hook_pca_k": 6,
            "hook_emb_mean": [round(float(x), 6) for x in prod["h_mu"]],
            "hook_pca_components": [[round(float(v), 6) for v in row] for row in prod["h_comp"]],
            "hook_pca_means": [round(float(x), 6) for x in prod["hp_mu"]],
            "hook_pca_stds": [round(float(x), 6) for x in prod["hp_sd"]],
        },
        "weights": [round(float(x), 6) for x in prod["w_p"]],
        # Branch 2: Pure Semantic Own-Channel PCA-16
        "pure_pca16_branch": {
            "emb_mean": [round(float(x), 6) for x in fe_q.emb_mean],
            "pca_components": [[round(float(v), 6) for v in row] for row in fe_q.pca_comp],
            "means": [round(float(x), 6) for x in fe_q.means],
            "stds": [round(float(x), 6) for x in fe_q.stds],
            "weights": [round(float(x), 6) for x in prod["w_q"]],
        },
        # Branch 3: Core-8 Bateia
        "bateia_branch": {
            "feature_names": list(fe_c.feature_names),
            "medians": [round(float(x), 6) for x in fe_c.medians],
            "means": [round(float(x), 6) for x in fe_c.means],
            "stds": [round(float(x), 6) for x in fe_c.stds],
            "weights": [round(float(x), 6) for x in prod["w_c"]],
        },
        "calibration": {
            "oof_sorted_scores": [round(x, 6) for x in oof_sorted],
            "tier_a_min_raw": round(float(np.quantile(oof, 0.70)), 6),
            "tier_b_min_raw": round(float(np.quantile(oof, 0.40)), 6),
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
    p = argparse.ArgumentParser(description="Train & export Lume Farol 2.2 Champion artifact.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=OUT_ARTIFACT)
    args = p.parse_args()
    art = train_and_export(seed=args.seed, out_path=args.out)
    print(json.dumps({"artifact": str(args.out), "model_version": art["model_version"], "eval_summary": art["eval_summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
