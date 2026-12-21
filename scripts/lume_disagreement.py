#!/usr/bin/env python3
"""Lume PMDC Disagreement Sampler — Active-Learning Pair Selector for Lume Crivo.

Inspired by Pairwise Maximum Discrepancy Competition (PMDC) & SURE:
  - Scores mature clips with both Lume Farol 2.1 (semantic+stylometry hybrid) and Lume Bateia 1.2
    (fast CPU stylometry) using cached embeddings (zero GPU needed, <1s).
  - Identifies clips & comparable duration-bucket pairs where the two models disagree MOST sharply.
  - Surfaces high-uncertainty pairs so owner judgments in Lume Crivo deliver maximum training signal.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from prism_bench import DATA_DIR, MODELS_DIR, _load_own_mature
from score_candidates import load_model, score_record

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from lume_core.artifacts import load_model_artifact

FAROL_3_0_PATH = MODELS_DIR / "lume_farol_3_0.json"
FAROL_2_3_PATH = MODELS_DIR / "lume_farol_2_3.json"
FAROL_2_2_PATH = MODELS_DIR / "lume_farol_2_2.json"
FAROL_PATH = (
    FAROL_3_0_PATH if FAROL_3_0_PATH.exists()
    else (FAROL_2_3_PATH if FAROL_2_3_PATH.exists() else (FAROL_2_2_PATH if FAROL_2_2_PATH.exists() else (MODELS_DIR / "lume_farol_2_1.json")))
)
BATEIA_PATH = MODELS_DIR / "ranker_v2.json"
EMB_CACHE = DATA_DIR / "qwen3_4b_embeddings.npz"
HOOK_EMB_CACHE = DATA_DIR / "qwen3_4b_hook_embeddings.npz"
BEATS_CACHE = DATA_DIR / "qwen3_4b_beats_embeddings.npz"
RUBRIC_CACHE = DATA_DIR / "qwen3_4b_rubric_features.json"


def score_farol_cached(
    artifact: dict[str, Any],
    rec: dict[str, Any],
    vec: np.ndarray,
    hook_vec: np.ndarray | None = None,
    mid_vec: np.ndarray | None = None,
    pay_vec: np.ndarray | None = None,
    rubric: dict[str, float] | None = None,
) -> float:
    parts: list[np.ndarray] = []
    sty_feats = artifact.get("stylometry_features") or []
    st = rec.get("stylometry") or {}
    if sty_feats:
        meds = artifact["feat_medians"]
        parts.append(np.array([meds[i] if st.get(fn) is None else float(st[fn]) for i, fn in enumerate(sty_feats)], dtype=np.float64))
    pca_comps = np.array(artifact["pca_components"], dtype=np.float64)
    emb_mean = np.array(artifact["emb_mean"], dtype=np.float64)
    vf = vec.astype(np.float64)
    if pca_comps.size > 0:
        parts.append((vf - emb_mean) @ pca_comps.T)
    x = np.concatenate(parts)
    means = np.array(artifact["feat_means"], dtype=np.float64)
    stds = np.array(artifact["feat_stds"], dtype=np.float64)
    z = (x - means) / np.where(stds < 1e-8, 1.0, stds)

    hook_b = artifact.get("hook_branch")
    hv = None
    if hook_b:
        hv = hook_vec.astype(np.float64) if hook_vec is not None else np.array(hook_b["hook_emb_mean"], dtype=np.float64)
        tens = (1.0 - float(np.dot(vf, hv))) if hook_vec is not None else float(hook_b["tension_mean"])
        t_z = (tens - float(hook_b["tension_mean"])) / max(float(hook_b["tension_std"]), 1e-6)
        hp = (hv - np.array(hook_b["hook_emb_mean"], dtype=np.float64)) @ np.array(hook_b["hook_pca_components"], dtype=np.float64).T
        hp_s = np.array(hook_b["hook_pca_stds"], dtype=np.float64)
        hp_z = (hp - np.array(hook_b["hook_pca_means"], dtype=np.float64)) / np.where(hp_s < 1e-8, 1.0, hp_s)
        z = np.concatenate([z, np.array([t_z], dtype=np.float64), hp_z])

    beats_ext = artifact.get("probe_beats_extension")
    arc_vals = None
    pv = None
    if beats_ext or artifact.get("arc_payoff_branch"):
        if hv is not None and mid_vec is not None and pay_vec is not None:
            mv = mid_vec.astype(np.float64)
            pv = pay_vec.astype(np.float64)
            arc_vals = np.array([
                1.0 - float(np.dot(hv, mv)),
                1.0 - float(np.dot(mv, pv)),
                1.0 - float(np.dot(hv, pv)),
                1.0 - float(np.dot(vf, pv)),
            ], dtype=np.float64)
        if beats_ext:
            if arc_vals is not None and pv is not None:
                a_s = np.array(beats_ext["arc_stds"], dtype=np.float64)
                arc_z1 = (arc_vals - np.array(beats_ext["arc_means"], dtype=np.float64)) / np.where(a_s < 1e-8, 1.0, a_s)
                pp4 = (pv - np.array(beats_ext["payoff_emb_mean"], dtype=np.float64)) @ np.array(beats_ext["payoff_pca4_components"], dtype=np.float64).T
                pp4_s = np.array(beats_ext["payoff_pca4_stds"], dtype=np.float64)
                pp4_z = (pp4 - np.array(beats_ext["payoff_pca4_means"], dtype=np.float64)) / np.where(pp4_s < 1e-8, 1.0, pp4_s)
                z = np.concatenate([z, arc_z1, pp4_z])
            else:
                z = np.concatenate([z, np.zeros(8, dtype=np.float64)])

    probe_raw = float(z @ np.array(artifact["weights"], dtype=np.float64))

    bateia = artifact.get("bateia_branch")
    pure_q = artifact.get("pure_pca16_branch")
    arc_b = artifact.get("arc_payoff_branch")
    rubric_b = artifact.get("rubric_branch")
    if bateia:
        pn, bn = artifact["probe_norm"], artifact["bateia_norm"]
        bw = artifact.get("blend_weights") or {"probe": 0.60, "bateia": 0.40}
        raw = float(bw.get("probe", 0.60)) * ((probe_raw - float(pn["mean"])) / max(float(pn["std"]), 1e-6))
        if pure_q and bw.get("pure_pca16", 0.0) > 0.0:
            qx = (vf - np.array(pure_q["emb_mean"], dtype=np.float64)) @ np.array(pure_q["pca_components"], dtype=np.float64).T
            qs = np.array(pure_q["stds"], dtype=np.float64)
            qz = (qx - np.array(pure_q["means"], dtype=np.float64)) / np.where(qs < 1e-8, 1.0, qs)
            q_raw = float(qz @ np.array(pure_q["weights"], dtype=np.float64))
            qn = artifact["pure_pca16_norm"]
            raw += float(bw["pure_pca16"]) * ((q_raw - float(qn["mean"])) / max(float(qn["std"]), 1e-6))
        b_vals = []
        for i, fn in enumerate(bateia["feature_names"]):
            v = rec.get("duration_sec") if fn == "duration_sec" else st.get(fn)
            b_vals.append(bateia["medians"][i] if v is None else float(v))
        bx = np.array(b_vals, dtype=np.float64)
        bz = (bx - np.array(bateia["means"])) / np.where(np.array(bateia["stds"]) < 1e-8, 1.0, np.array(bateia["stds"]))
        b_raw = float(bz @ np.array(bateia["weights"], dtype=np.float64))
        raw += float(bw.get("bateia", 0.40)) * ((b_raw - float(bn["mean"])) / max(float(bn["std"]), 1e-6))
        if arc_b and bw.get("arc_payoff", 0.0) > 0.0 and arc_vals is not None and pv is not None:
            as_ = np.array(arc_b["arc_stds"], dtype=np.float64)
            az = (arc_vals - np.array(arc_b["arc_means"], dtype=np.float64)) / np.where(as_ < 1e-8, 1.0, as_)
            pp6 = (pv - np.array(arc_b["payoff_emb_mean"], dtype=np.float64)) @ np.array(arc_b["payoff_pca6_components"], dtype=np.float64).T
            pp6_s = np.array(arc_b["payoff_pca6_stds"], dtype=np.float64)
            pp6_z = (pp6 - np.array(arc_b["payoff_pca6_means"], dtype=np.float64)) / np.where(pp6_s < 1e-8, 1.0, pp6_s)
            a_raw = float(np.concatenate([az, pp6_z]) @ np.array(arc_b["weights"], dtype=np.float64))
            an = artifact["arc_payoff_norm"]
            raw += float(bw["arc_payoff"]) * ((a_raw - float(an["mean"])) / max(float(an["std"]), 1e-6))
        if rubric_b and bw.get("rubric", 0.0) > 0.0 and rubric:
            r_logits = np.array([
                math.log(float(np.clip(rubric.get(k, 0.5), 1e-4, 1.0 - 1e-4)) / (1.0 - float(np.clip(rubric.get(k, 0.5), 1e-4, 1.0 - 1e-4))))
                for k in rubric_b["keys"]
            ], dtype=np.float64)
            rs = np.array(rubric_b["stds"], dtype=np.float64)
            rz = (r_logits - np.array(rubric_b["means"], dtype=np.float64)) / np.where(rs < 1e-8, 1.0, rs)
            r_raw = float(rz @ np.array(rubric_b["weights"], dtype=np.float64))
            rn = artifact["rubric_norm"]
            raw += float(bw["rubric"]) * ((r_raw - float(rn["mean"])) / max(float(rn["std"]), 1e-6))
    else:
        raw = probe_raw

    oof = artifact["calibration"]["oof_sorted_scores"]
    return round(100.0 * bisect.bisect_right(oof, raw) / max(len(oof), 1), 1)


def find_disagreement_pairs(top_k: int = 10) -> dict[str, Any]:
    if not FAROL_PATH.exists() or not BATEIA_PATH.exists() or not EMB_CACHE.exists():
        return {"status": "missing_artifacts", "pairs": []}

    farol = load_model_artifact(FAROL_PATH)
    bateia = load_model(BATEIA_PATH)
    npz = np.load(EMB_CACHE, allow_pickle=False)
    emb_map = {str(cid): vec for cid, vec in zip(npz["clip_ids"], npz["embeddings"])}
    hook_map: dict[str, np.ndarray] = {}
    if HOOK_EMB_CACHE.exists():
        hnpz = np.load(HOOK_EMB_CACHE, allow_pickle=False)
        hook_map = {str(cid): vec for cid, vec in zip(hnpz["clip_ids"], hnpz["embeddings"])}
    mid_map: dict[str, np.ndarray] = {}
    pay_map: dict[str, np.ndarray] = {}
    if BEATS_CACHE.exists():
        bnpz = np.load(BEATS_CACHE, allow_pickle=False)
        mid_map = {str(cid): vec for cid, vec in zip(bnpz["clip_ids"], bnpz["mid_embeddings"])}
        pay_map = {str(cid): vec for cid, vec in zip(bnpz["clip_ids"], bnpz["payoff_embeddings"])}
    rubric_map: dict[str, dict[str, float]] = (
        json.loads(RUBRIC_CACHE.read_text(encoding="utf-8")) if RUBRIC_CACHE.exists() else {}
    )

    scored: list[dict[str, Any]] = []
    for r in _load_own_mature():
        cid = str(r.get("clip_id") or "")
        if cid not in emb_map:
            continue
        sf = score_farol_cached(farol, r, emb_map[cid], hook_map.get(cid), mid_map.get(cid), pay_map.get(cid), rubric_map.get(cid))
        sb = float(score_record(r, bateia)["viral_score_0_100"])
        scored.append({
            "clip_id": cid,
            "duration_bucket": str(r.get("duration_bucket") or ""),
            "farol_pct": sf,
            "bateia_pct": round(sb, 1),
            "abs_gap": round(abs(sf - sb), 1),
        })

    # Find intra-bucket pairs where Farol prefers A while Bateia strongly prefers B
    pairs: list[dict[str, Any]] = []
    for i in range(len(scored)):
        for j in range(i + 1, len(scored)):
            a, b = scored[i], scored[j]
            if a["duration_bucket"] != b["duration_bucket"]:
                continue
            df = a["farol_pct"] - b["farol_pct"]
            db = a["bateia_pct"] - b["bateia_pct"]
            if df * db < 0:
                discrepancy = round(min(abs(df), abs(db)) + 0.5 * abs(df - db), 1)
                pairs.append({
                    "clip_a_id": a["clip_id"],
                    "clip_b_id": b["clip_id"],
                    "duration_bucket": a["duration_bucket"],
                    "farol_diff": round(df, 1),
                    "bateia_diff": round(db, 1),
                    "pmdc_discrepancy": discrepancy,
                })

    pairs.sort(key=lambda x: -x["pmdc_discrepancy"])
    return {
        "n_clips_evaluated": len(scored),
        "n_disagreeing_pairs": len(pairs),
        "mean_abs_gap": round(float(np.mean([s["abs_gap"] for s in scored])), 2) if scored else 0.0,
        "top_pmdc_pairs": pairs[:top_k],
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Find highest-disagreement pairs (PMDC) between Lume Farol 2.1 and Lume Bateia 1.2.")
    p.add_argument("--top", type=int, default=10)
    args = p.parse_args()
    print(json.dumps(find_disagreement_pairs(top_k=args.top), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
