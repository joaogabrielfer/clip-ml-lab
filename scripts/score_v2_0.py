#!/usr/bin/env python3
"""Lume Farol 2.1 Champion Scorer (backward-compatible with Lume Farol 2.0 / Prism Oracle 2.0).

Scores candidate clips in ~0.25s/clip on a 6 GB GPU using `models/lume_farol_2_1.json`
(Hybrid Frozen Qwen3-4B PCA-16 + Stylometry-11 + >=10x Transfer + Core-8 Bateia;
63.64% 5-Fold GroupKFold CV, 80.17% blind temporal, 86.00% blind >=60s, 30.1x lift),
with optional `--log-prediction` logging to `scripts/prediction_tracker.py`.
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

DEFAULT_2_3 = PROJECT_ROOT / "models" / "lume_farol_2_3.json"
DEFAULT_2_2 = PROJECT_ROOT / "models" / "lume_farol_2_2.json"
DEFAULT_2_1 = PROJECT_ROOT / "models" / "lume_farol_2_1.json"
PROBE_PATH = (
    DEFAULT_2_3 if DEFAULT_2_3.exists()
    else (DEFAULT_2_2 if DEFAULT_2_2.exists() else (DEFAULT_2_1 if DEFAULT_2_1.exists() else (PROJECT_ROOT / "models" / "v2_0_probe.json")))
)


def _embed_prompt(rec: dict[str, Any]) -> str:
    return (
        "Analyze the viral hook, conversational tension, debate spark, and clarity of this short-form clip:\n"
        + _clip_card(rec, max_transcript_chars=520)
    )


def _hook_prompt(rec: dict[str, Any]) -> str:
    txt = rec.get("text") or {}
    title = (txt.get("title") or "").strip()
    f5 = (txt.get("first_5s_text") or "").strip()
    if not f5:
        f5 = " ".join((txt.get("transcript") or "").strip().split()[:20])
    return (
        "Analyze the scroll-stopping hook, tension, and curiosity gap of the opening 5 seconds of this short-form clip:\n"
        f"Title: {title}\nOpening 5s: {f5}"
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


def _encode_vec(backbone, tokenizer, text: str, max_length: int) -> np.ndarray:
    import torch

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(backbone.device)
    with torch.no_grad():
        h = backbone(**inputs, use_cache=False).last_hidden_state[0].float()
        m = h.mean(dim=0)
        l = h[-1]
        vec = 0.5 * (m / (m.norm() + 1e-8) + l / (l.norm() + 1e-8))
        return (vec / (vec.norm() + 1e-8)).cpu().numpy().astype(np.float64)


def score_record_v2_0(artifact: dict[str, Any], backbone, tokenizer, rec: dict[str, Any]) -> dict[str, Any]:
    vec = _encode_vec(backbone, tokenizer, _embed_prompt(rec), max_length=256)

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

    # Lume Farol 2.2: append Opening-5s Hook-Body Semantic Tension + Hook PCA-6
    hook_b = artifact.get("hook_branch")
    hook_tension = None
    if hook_b:
        hvec = _encode_vec(backbone, tokenizer, _hook_prompt(rec), max_length=128)
        hook_tension = 1.0 - float(np.dot(vec, hvec))
        t_z = (hook_tension - float(hook_b["tension_mean"])) / max(float(hook_b["tension_std"]), 1e-6)
        h_mean = np.array(hook_b["hook_emb_mean"], dtype=np.float64)
        h_comps = np.array(hook_b["hook_pca_components"], dtype=np.float64)
        hp = (hvec - h_mean) @ h_comps.T
        hp_m = np.array(hook_b["hook_pca_means"], dtype=np.float64)
        hp_s = np.array(hook_b["hook_pca_stds"], dtype=np.float64)
        hp_z = (hp - hp_m) / np.where(hp_s < 1e-8, 1.0, hp_s)
        z = np.concatenate([z, np.array([t_z], dtype=np.float64), hp_z])

    w = np.array(artifact["weights"], dtype=np.float64)
    probe_raw = float(z @ w)

    # Support Lume Farol 2.1 (2-branch) and 2.2 (3-branch: probe + pure_pca16 + bateia)
    bateia = artifact.get("bateia_branch")
    pure_q = artifact.get("pure_pca16_branch")
    if bateia:
        pn = artifact["probe_norm"]
        blend = artifact.get("blend_weights") or {"probe": 0.60, "bateia": 0.40}
        zp = (probe_raw - float(pn["mean"])) / max(float(pn["std"]), 1e-6)
        raw_score = float(blend.get("probe", 0.60)) * zp

        if pure_q and blend.get("pure_pca16", 0.0) > 0.0:
            qm = np.array(pure_q["emb_mean"], dtype=np.float64)
            qc = np.array(pure_q["pca_components"], dtype=np.float64)
            qx = (vec - qm) @ qc.T
            qz = (qx - np.array(pure_q["means"], dtype=np.float64)) / np.where(
                np.array(pure_q["stds"], dtype=np.float64) < 1e-8, 1.0, np.array(pure_q["stds"], dtype=np.float64)
            )
            q_raw = float(qz @ np.array(pure_q["weights"], dtype=np.float64))
            qn = artifact["pure_pca16_norm"]
            zq = (q_raw - float(qn["mean"])) / max(float(qn["std"]), 1e-6)
            raw_score += float(blend["pure_pca16"]) * zq

        st = rec.get("stylometry") or {}
        b_vals = []
        for i, fn in enumerate(bateia["feature_names"]):
            v = rec.get("duration_sec") if fn == "duration_sec" else st.get(fn)
            b_vals.append(bateia["medians"][i] if v is None else float(v))
        bx = np.array(b_vals, dtype=np.float64)
        bm = np.array(bateia["means"], dtype=np.float64)
        bs = np.array(bateia["stds"], dtype=np.float64)
        bz = (bx - bm) / np.where(bs < 1e-8, 1.0, bs)
        bw = np.array(bateia["weights"], dtype=np.float64)
        bateia_raw = float(bz @ bw)
        bn = artifact["bateia_norm"]
        zb = (bateia_raw - float(bn["mean"])) / max(float(bn["std"]), 1e-6)
        raw_score += float(blend.get("bateia", 0.40)) * zb
    else:
        raw_score = probe_raw

    model_ver = str(artifact.get("model_version") or "lume-farol-2.0")
    cal = artifact["calibration"]
    oof_sorted = cal["oof_sorted_scores"]
    pct = 100.0 * bisect.bisect_right(oof_sorted, raw_score) / max(len(oof_sorted), 1)
    tier = "A" if raw_score >= cal["tier_a_min_raw"] else ("B" if raw_score >= cal["tier_b_min_raw"] else "C")
    out = {
        "clip_id": rec.get("clip_id", "candidate"),
        "title": (rec.get("text") or {}).get("title", ""),
        "duration_sec": float(rec.get("duration_sec") or 0.0),
        "duration_bucket": rec.get("duration_bucket") or duration_bucket(float(rec.get("duration_sec") or 0.0)),
        "model_version": model_ver,
        "viral_score_0_100": round(pct, 1),
        "tier": tier,
        "raw_score": round(raw_score, 5),
        "comment_spark_proxy": (rec.get("stylometry") or {}).get("comment_spark_proxy"),
    }
    if hook_tension is not None:
        out["hook_body_tension"] = round(hook_tension, 4)
    bcal = artifact.get("breakout_calibration") or {}
    if "ge_3k" in bcal:
        z3 = float(bcal["ge_3k"]["slope"]) * raw_score + float(bcal["ge_3k"]["intercept"])
        out["p_breakout_3k"] = round(float(1.0 / (1.0 + np.exp(-np.clip(z3, -25.0, 25.0)))), 4)
    if "ge_750" in bcal:
        z7 = float(bcal["ge_750"]["slope"]) * raw_score + float(bcal["ge_750"]["intercept"])
        out["p_top10_750"] = round(float(1.0 / (1.0 + np.exp(-np.clip(z7, -25.0, 25.0)))), 4)
    return out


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
    parser.add_argument("--cold", action="store_true", help="Bypass warm local GPU worker and load model directly.")
    args = parser.parse_args()

    tr = args.transcript
    if args.transcript_file and args.transcript_file.exists():
        tr = args.transcript_file.read_text(encoding="utf-8").strip()
    if not tr:
        raise SystemExit("Provide --transcript or --transcript-file.")

    # Auto-route to persistent warm GPU worker (`./lume worker`) for ~200ms scoring when available
    if not args.cold and args.probe == PROBE_PATH:
        import urllib.request

        try:
            payload = json.dumps({
                "clip_id": args.clip_id,
                "title": args.title,
                "transcript": tr,
                "duration_sec": args.duration,
                "lang": args.lang,
                "log_prediction": args.log_prediction,
            }).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:8766/score",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                if resp.status == 200:
                    print(resp.read().decode("utf-8"))
                    return 0
        except Exception:
            pass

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
            model_version=out["model_version"],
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
