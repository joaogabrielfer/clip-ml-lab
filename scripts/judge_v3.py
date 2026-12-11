#!/usr/bin/env python3
"""Lume Quilate 1.1 — Symmetric Zero-Shot Pairwise Tie-Breaker Judge.

Upgraded to local 4-bit `Qwen/Qwen3.5-4B` (with automatic fallback to `Qwen/Qwen3-4B` or
`Qwen/Qwen2.5-3B-Instruct`), using strict A/B + B/A position-debiased logit comparison
with opening-5s hook & debate-spark awareness.

Supports:
  1. Direct symmetric A/B comparison between two candidate cuts/hooks (`--compare-ab`).
  2. Candidate scoring & ranking against fixed channel anchor clips (`--score-candidate`),
     with optional automatic logging to `scripts/prediction_tracker.py` (`--log-prediction`)
     for 1-day (24h) and 1-week (168h) predicted-vs-actual calibration.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from build_phase3_dataset import format_pair_prompt
from prediction_tracker import log_prediction
from storage_guard import PROJECT_ROOT
from stylometry import duration_bucket
from train_phase3_qlora import _get_ab_token_ids, _swap_prompt_ab, score_pair_prob_a

ADAPTER_DIR = PROJECT_ROOT / "models" / "phase3_qlora_adapter"
EVAL_PATH = PROJECT_ROOT / "models" / "phase3_qlora_eval.json"
OWN_PATH = PROJECT_ROOT / "data" / "own_channel.jsonl"


DEFAULT_QUILATE_MODEL = "Qwen/Qwen3.5-4B"


def _resolve_default_model() -> str:
    """Prefer local Qwen/Qwen3.5-4B (Quilate 1.1) when weights are cached; fall back to Qwen3-4B / 2.5-3B."""
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    for cand in ("Qwen/Qwen3.5-4B", "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen2.5-3B-Instruct"):
        mdir = hub / f"models--{cand.replace('/', '--')}"
        if mdir.exists() and any(mdir.glob("snapshots/*/*.safetensors")):
            return cand
    if EVAL_PATH.exists():
        return str(json.loads(EVAL_PATH.read_text(encoding="utf-8")).get("base_model") or DEFAULT_QUILATE_MODEL)
    return DEFAULT_QUILATE_MODEL


def load_qlora_judge(adapter_dir: Path = ADAPTER_DIR, base_model: str | None = None, use_adapter: bool = False):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if base_model is None:
        if use_adapter and EVAL_PATH.exists():
            base_model = json.loads(EVAL_PATH.read_text(encoding="utf-8")).get("base_model")
        base_model = base_model or _resolve_default_model()

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    tok_src = str(adapter_dir) if (use_adapter and adapter_dir.exists()) else base_model
    tokenizer = AutoTokenizer.from_pretrained(tok_src, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_cfg,
        device_map={"": 0} if torch.cuda.is_available() else "auto",
        dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir)) if (use_adapter and adapter_dir.exists()) else base
    model.eval()
    return model, tokenizer


def compare_two_clips(model, tokenizer, clip_a: dict[str, Any], clip_b: dict[str, Any]) -> dict[str, Any]:
    id_a, id_b = _get_ab_token_ids(tokenizer)
    prompt = format_pair_prompt(clip_a, clip_b)
    p_fwd = score_pair_prob_a(model, tokenizer, prompt, id_a, id_b)
    p_rev_a = score_pair_prob_a(model, tokenizer, _swap_prompt_ab(prompt), id_a, id_b)
    prob_a = 0.5 * (p_fwd + (1.0 - p_rev_a))
    return {
        "prob_a_wins": round(prob_a, 4),
        "prob_b_wins": round(1.0 - prob_a, 4),
        "winner": "A" if prob_a >= 0.5 else "B",
        "forward_prob_a": round(p_fwd, 4),
        "reverse_prob_a": round(1.0 - p_rev_a, 4),
    }


def _select_anchor_clips(duration_sec: float, n_anchors: int = 6) -> list[dict[str, Any]]:
    """Selects stratified quantile anchor clips from the primary channel in the matching duration class."""
    if not OWN_PATH.exists():
        return []
    rows = [json.loads(l) for l in OWN_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    want_ge60 = duration_sec >= 60.0
    pool = []
    for r in rows:
        lm = r.get("latest_metrics") or {}
        if r.get("metrics_status") != "observed" or lm.get("views") is None:
            continue
        if not (lm.get("is_mature") or float(lm.get("age_hours_at_obs") or 0) >= 24.0):
            continue
        dur = float((r.get("production") or {}).get("duration_sec") or 0.0)
        if (dur >= 60.0) != want_ge60:
            continue
        if not ((r.get("text") or {}).get("transcript") or "").strip():
            continue
        r = dict(r)
        r["duration_sec"] = dur
        r["_views"] = int(lm["views"])
        pool.append(r)
    if not pool:
        return []
    pool.sort(key=lambda x: x["_views"])
    if len(pool) <= n_anchors:
        return pool
    idxs = [int(round(i * (len(pool) - 1) / (n_anchors - 1))) for i in range(n_anchors)]
    return [pool[i] for i in idxs]


def score_single_clip(model, tokenizer, clip: dict[str, Any], n_anchors: int = 6) -> dict[str, Any]:
    anchors = _select_anchor_clips(float(clip.get("duration_sec") or 45.0), n_anchors=n_anchors)
    if not anchors:
        return {"score_0_100": 50.0, "tier": "B", "anchors_compared": 0}
    win_probs = []
    anchor_details = []
    for anc in anchors:
        res = compare_two_clips(model, tokenizer, clip, anc)
        win_probs.append(res["prob_a_wins"])
        anchor_details.append({
            "anchor_id": anc.get("clip_id"),
            "anchor_views": anc["_views"],
            "prob_candidate_beats_anchor": res["prob_a_wins"],
        })
    score_0_100 = round(100.0 * sum(win_probs) / len(win_probs), 1)
    tier = "A" if score_0_100 >= 65.0 else ("B" if score_0_100 >= 42.0 else "C")
    return {
        "score_0_100": score_0_100,
        "tier": tier,
        "anchors_compared": len(anchors),
        "anchor_comparisons": anchor_details,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Lume Quilate 1.1 — Symmetric A/B pairwise clip tie-breaker.")
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--transcript", type=str, default="")
    parser.add_argument("--transcript-file", type=Path, default=None)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--lang", type=str, default="pt")
    parser.add_argument("--clip-id", type=str, default="candidate")
    parser.add_argument("--log-prediction", action="store_true", help="Log score to 1d/1w calibration tracker.")
    parser.add_argument("--title-b", type=str, default="", help="Provide for direct A/B comparison.")
    parser.add_argument("--transcript-b", type=str, default="")
    parser.add_argument("--duration-b", type=float, default=60.0)
    parser.add_argument("--model", type=str, default=None, help="Override backbone (default: Qwen/Qwen3.5-4B).")
    parser.add_argument("--use-adapter", action="store_true", help="Load rejected QLoRA adapter (default: zero-shot symmetric logit judge).")
    args = parser.parse_args()

    tr_a = args.transcript
    if args.transcript_file and args.transcript_file.exists():
        tr_a = args.transcript_file.read_text(encoding="utf-8").strip()

    clip_a = {
        "clip_id": args.clip_id,
        "duration_sec": args.duration,
        "duration_bucket": duration_bucket(args.duration),
        "text": {"title": args.title, "transcript": tr_a, "first_5s_text": " ".join(tr_a.split()[:18]), "language": args.lang},
    }

    model, tokenizer = load_qlora_judge(base_model=args.model, use_adapter=args.use_adapter)
    model_tag = "lume-quilate-1.0-qlora" if args.use_adapter else "lume-quilate-1.1"

    if args.transcript_b or args.title_b:
        clip_b = {
            "clip_id": "candidate_b",
            "duration_sec": args.duration_b,
            "duration_bucket": duration_bucket(args.duration_b),
            "text": {
                "title": args.title_b,
                "transcript": args.transcript_b or tr_a,
                "first_5s_text": " ".join((args.transcript_b or tr_a).split()[:18]),
                "language": args.lang,
            },
        }
        out = compare_two_clips(model, tokenizer, clip_a, clip_b)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    scored = score_single_clip(model, tokenizer, clip_a)
    if args.log_prediction:
        log_prediction(
            clip_id=args.clip_id,
            model_version=model_tag,
            predicted_score_0_100=scored["score_0_100"],
            predicted_tier=scored["tier"],
            title=args.title,
            duration_sec=args.duration,
        )
    print(json.dumps(scored, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
