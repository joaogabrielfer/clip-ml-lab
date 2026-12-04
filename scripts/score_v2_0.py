#!/usr/bin/env python3
"""v2.0 Production Scorer — Fused Stylometry-11 + Frozen Qwen3-4B-Instruct-2507 PCA-24 Probe.

Scores candidate clips (single CLI clip, transcript file, or Markdown proposals) in ~0.25s/clip
on a 6 GB GPU using `models/v2_0_probe.json` (60.27% 5-Fold GroupKFold CV, 76.14% blind
source-disjoint temporal hold-out), with optional `--log-prediction` logging to
`scripts/prediction_tracker.py` for 1-day (24h) and 1-week (168h) calibration tracking.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from build_phase3_dataset import _clip_card
from prediction_tracker import log_prediction
from storage_guard import PROJECT_ROOT
from stylometry import duration_bucket, extract_stylometry

PROBE_PATH = PROJECT_ROOT / "models" / "v2_0_probe.json"


def _embed_prompt(rec: dict[str, Any]) -> str:
    return (
        "Analyze the viral hook, conversational tension, debate spark, and clarity of this short-form clip:\n"
        + _clip_card(rec, max_transcript_chars=520)
    )


def load_v2_0_scorer(probe_path: Path = PROBE_PATH):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    artifact = json.loads(probe_path.read_text(encoding="utf-8"))
    base_model = artifact["base_embedding_model"]

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_cfg,
        device_map={"": 0} if torch.cuda.is_available() else "auto",
        dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
    )
    model.eval()
    return artifact, model.model, tokenizer


def score_record_v2_0(artifact: dict[str, Any], backbone, tokenizer, rec: dict[str, Any]) -> dict[str, Any]:
    import torch

    text = _embed_prompt(rec)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(backbone.device)
    with torch.no_grad():
        h = backbone(**inputs, use_cache=False).last_hidden_state[0].float()
        m = h.mean(dim=0)
        l = h[-1]
        vec = 0.5 * (m / (m.norm() + 1e-8) + l / (l.norm() + 1e-8))
        vec = (vec / (vec.norm() + 1e-8)).cpu().numpy().astype(np.float64)

    parts: list[np.ndarray] = []
    sty_feats = artifact.get("stylometry_features") or []
    if sty_feats:
        st = rec.get("stylometry") or {}
        meds = artifact["feat_medians"]
        vals = [meds[i] if st.get(fn) is None else float(st[fn]) for i, fn in enumerate(sty_feats)]
        parts.append(np.array(vals, dtype=np.float64))

    pca_comps = np.array(artifact["pca_components"], dtype=np.float64)
    emb_mean = np.array(artifact["emb_mean"], dtype=np.float64)
    if pca_comps.size > 0:
        parts.append((vec - emb_mean) @ pca_comps.T)

    x = np.concatenate(parts)
    means = np.array(artifact["feat_means"], dtype=np.float64)
    stds = np.array(artifact["feat_stds"], dtype=np.float64)
    z = (x - means) / np.where(stds < 1e-8, 1.0, stds)
    w = np.array(artifact["weights"], dtype=np.float64)
    raw_score = float(z @ w)

    cal = artifact["calibration"]
    oof_sorted = cal["oof_sorted_scores"]
    pct = 100.0 * bisect.bisect_right(oof_sorted, raw_score) / max(len(oof_sorted), 1)
    tier = "A" if raw_score >= cal["tier_a_min_raw"] else ("B" if raw_score >= cal["tier_b_min_raw"] else "C")
    return {
        "clip_id": rec.get("clip_id", "candidate"),
        "title": (rec.get("text") or {}).get("title", ""),
        "duration_sec": float(rec.get("duration_sec") or 0.0),
        "duration_bucket": rec.get("duration_bucket") or duration_bucket(float(rec.get("duration_sec") or 0.0)),
        "model_version": "v2.0_fused_qwen3_4b_probe",
        "viral_score_0_100": round(pct, 1),
        "tier": tier,
        "raw_score": round(raw_score, 5),
        "comment_spark_proxy": (rec.get("stylometry") or {}).get("comment_spark_proxy"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Score candidate clip(s) with the v2.0 Fused Qwen3-4B Probe.")
    parser.add_argument("--clip-id", type=str, default="candidate")
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--transcript", type=str, default="")
    parser.add_argument("--transcript-file", type=Path, default=None)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--lang", type=str, default="pt")
    parser.add_argument("--log-prediction", action="store_true", help="Log score to 1d/1w calibration tracker.")
    parser.add_argument("--probe", type=Path, default=PROBE_PATH)
    args = parser.parse_args()

    tr = args.transcript
    if args.transcript_file and args.transcript_file.exists():
        tr = args.transcript_file.read_text(encoding="utf-8").strip()
    if not tr:
        raise SystemExit("Provide --transcript or --transcript-file.")

    f3 = " ".join(tr.split()[:10])
    f5 = " ".join(tr.split()[:18])
    sty = extract_stylometry(
        title=args.title,
        caption="",
        transcript=tr,
        duration_sec=args.duration,
        first_3s_text=f3,
        first_5s_text=f5,
    )
    rec = {
        "clip_id": args.clip_id,
        "duration_sec": args.duration,
        "duration_bucket": duration_bucket(args.duration),
        "text": {"title": args.title, "transcript": tr, "first_5s_text": f5, "language": args.lang},
        "stylometry": sty,
    }

    artifact, backbone, tokenizer = load_v2_0_scorer(args.probe)
    out = score_record_v2_0(artifact, backbone, tokenizer, rec)
    if args.log_prediction:
        log_prediction(
            clip_id=args.clip_id,
            model_version="v2.0_fused_qwen3_4b_probe",
            predicted_score_0_100=out["viral_score_0_100"],
            predicted_tier=out["tier"],
            predicted_comment_spark=out.get("comment_spark_proxy"),
            title=args.title,
            duration_sec=args.duration,
        )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
