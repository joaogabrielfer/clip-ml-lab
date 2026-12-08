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
from pathlib import Path
from typing import Any

import numpy as np

from prism_bench import DATA_DIR, MODELS_DIR, _load_own_mature
from score_candidates import load_model, score_record

FAROL_PATH = MODELS_DIR / "lume_farol_2_1.json"
BATEIA_PATH = MODELS_DIR / "ranker_v2.json"
EMB_CACHE = DATA_DIR / "qwen3_4b_embeddings.npz"


def score_farol_cached(artifact: dict[str, Any], rec: dict[str, Any], vec: np.ndarray) -> float:
    parts: list[np.ndarray] = []
    sty_feats = artifact.get("stylometry_features") or []
    st = rec.get("stylometry") or {}
    if sty_feats:
        meds = artifact["feat_medians"]
        parts.append(np.array([meds[i] if st.get(fn) is None else float(st[fn]) for i, fn in enumerate(sty_feats)], dtype=np.float64))
    pca_comps = np.array(artifact["pca_components"], dtype=np.float64)
    emb_mean = np.array(artifact["emb_mean"], dtype=np.float64)
    if pca_comps.size > 0:
        parts.append((vec.astype(np.float64) - emb_mean) @ pca_comps.T)
    x = np.concatenate(parts)
    means = np.array(artifact["feat_means"], dtype=np.float64)
    stds = np.array(artifact["feat_stds"], dtype=np.float64)
    z = (x - means) / np.where(stds < 1e-8, 1.0, stds)
    probe_raw = float(z @ np.array(artifact["weights"], dtype=np.float64))

    bateia = artifact.get("bateia_branch")
    if bateia:
        b_vals = []
        for i, fn in enumerate(bateia["feature_names"]):
            v = rec.get("duration_sec") if fn == "duration_sec" else st.get(fn)
            b_vals.append(bateia["medians"][i] if v is None else float(v))
        bx = np.array(b_vals, dtype=np.float64)
        bz = (bx - np.array(bateia["means"])) / np.where(np.array(bateia["stds"]) < 1e-8, 1.0, np.array(bateia["stds"]))
        b_raw = float(bz @ np.array(bateia["weights"], dtype=np.float64))
        pn, bn = artifact["probe_norm"], artifact["bateia_norm"]
        bw = artifact.get("blend_weights") or {"probe": 0.60, "bateia": 0.40}
        raw = float(bw["probe"]) * ((probe_raw - float(pn["mean"])) / max(float(pn["std"]), 1e-6)) + float(bw["bateia"]) * (
            (b_raw - float(bn["mean"])) / max(float(bn["std"]), 1e-6)
        )
    else:
        raw = probe_raw

    oof = artifact["calibration"]["oof_sorted_scores"]
    return round(100.0 * bisect.bisect_right(oof, raw) / max(len(oof), 1), 1)


def find_disagreement_pairs(top_k: int = 10) -> dict[str, Any]:
    if not FAROL_PATH.exists() or not BATEIA_PATH.exists() or not EMB_CACHE.exists():
        return {"status": "missing_artifacts", "pairs": []}

    farol = json.loads(FAROL_PATH.read_text(encoding="utf-8"))
    bateia = load_model(BATEIA_PATH)
    npz = np.load(EMB_CACHE, allow_pickle=False)
    emb_map = {str(cid): vec for cid, vec in zip(npz["clip_ids"], npz["embeddings"])}

    scored: list[dict[str, Any]] = []
    for r in _load_own_mature():
        cid = str(r.get("clip_id") or "")
        if cid not in emb_map:
            continue
        sf = score_farol_cached(farol, r, emb_map[cid])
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
