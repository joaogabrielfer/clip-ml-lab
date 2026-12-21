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
import math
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


# ---------------------------------------------------------------------------
# Lume Quilate 2.0 — Conformal-Gated Trigger + 3-Question Micro-Rubric + Bradley-Terry Log-Odds
# ---------------------------------------------------------------------------

QUILATE_V2_MICRO_RUBRIC: list[tuple[str, float, str]] = [
    (
        "hook_stop",
        0.40,
        "Criterion: OPENING SCROLL-STOP HOOK (0-5s). Which clip immediately grabs attention with stronger tension, specificity, or curiosity in the first 5 seconds?",
    ),
    (
        "debate_spark",
        0.35,
        "Criterion: DEBATE & COMMENT SPARK. Which clip is more likely to provoke strong opinions, disagreement, saves, or shares in TikTok comments?",
    ),
    (
        "clarity_payoff",
        0.25,
        "Criterion: STANDALONE CLARITY & PAYOFF. Which clip makes complete sense without outside context and lands a cleaner rhetorical payoff?",
    ),
]


def should_trigger_quilate(
    conformal_a: tuple[float, float] | dict[str, Any] | None,
    conformal_b: tuple[float, float] | dict[str, Any] | None,
    *,
    min_overlap_margin: float = 0.0,
    max_half_width: float | None = None,
) -> dict[str, Any]:
    """Conformal gating rule: triggers Quilate ONLY when Farol's conformal intervals overlap.

    Accepts `(lo, hi)` tuples or Farol prediction dicts containing `conformal_low`/`conformal_high`
    (or `viral_score_0_100` + `conformal_q_hat`). Optional `max_half_width` caps wide marginal
    intervals (e.g. `0.10` on `[0, 1]` percentile scale -> `64.2%` GPU call savings on OOF pairs).
    """
    def _bounds(obj: tuple[float, float] | dict[str, Any] | None) -> tuple[float, float] | None:
        lo_hi: tuple[float, float] | None = None
        if obj is None:
            return None
        if isinstance(obj, (tuple, list)) and len(obj) == 2:
            lo, hi = float(obj[0]), float(obj[1])
            lo_hi = (min(lo, hi), max(lo, hi))
        elif isinstance(obj, dict):
            if obj.get("conformal_low") is not None and obj.get("conformal_high") is not None:
                lo, hi = float(obj["conformal_low"]), float(obj["conformal_high"])
                lo_hi = (min(lo, hi), max(lo, hi))
            elif obj.get("viral_score_0_100") is not None and obj.get("conformal_q_hat") is not None:
                s = float(obj["viral_score_0_100"])
                q = abs(float(obj["conformal_q_hat"]))
                lo_hi = (s - q, s + q)
        if lo_hi is not None and max_half_width is not None and max_half_width > 0.0:
            mid = 0.5 * (lo_hi[0] + lo_hi[1])
            half = min(0.5 * (lo_hi[1] - lo_hi[0]), float(max_half_width))
            lo_hi = (mid - half, mid + half)
        return lo_hi

    ba = _bounds(conformal_a)
    bb = _bounds(conformal_b)
    if ba is None or bb is None:
        return {"trigger": True, "reason": "no_conformal_bounds", "overlap_width": None, "farol_clear_winner": None}

    overlap = min(ba[1], bb[1]) - max(ba[0], bb[0])
    if overlap >= -abs(min_overlap_margin):
        return {
            "trigger": True,
            "reason": "conformal_intervals_overlap",
            "overlap_width": round(overlap, 4),
            "farol_clear_winner": None,
        }
    clear_winner = "A" if ba[0] > bb[1] else "B"
    return {
        "trigger": False,
        "reason": "disjoint_conformal_intervals",
        "overlap_width": round(overlap, 4),
        "farol_clear_winner": clear_winner,
    }


def simulate_conformal_gating_savings(
    scores: list[float],
    q_hat: float,
    *,
    pair_indices: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Benchmarks exact Quilate GPU call reduction across pairs given Farol scores & conformal half-width."""
    n = len(scores)
    pairs = pair_indices if pair_indices is not None else [(i, j) for i in range(n) for j in range(i + 1, n)]
    if not pairs:
        return {"n_pairs": 0, "triggered": 0, "skipped": 0, "savings_pct": 0.0}
    triggered = 0
    for i, j in pairs:
        g = should_trigger_quilate(
            (scores[i] - q_hat, scores[i] + q_hat),
            (scores[j] - q_hat, scores[j] + q_hat),
        )
        if g["trigger"]:
            triggered += 1
    skipped = len(pairs) - triggered
    return {
        "n_pairs": len(pairs),
        "triggered": triggered,
        "skipped": skipped,
        "savings_pct": round(100.0 * skipped / len(pairs), 2),
    }


def format_micro_rubric_prompt(clip_a: dict[str, Any], clip_b: dict[str, Any], criterion_instruction: str) -> str:
    """Formats a single focused micro-rubric comparison prompt preserving exact A/B swap markers."""
    base = format_pair_prompt(clip_a, clip_b)
    return f"{criterion_instruction}\n\n{base}"


def aggregate_bradley_terry_log_odds(
    criterion_probs: dict[str, float],
    weights: dict[str, float] | None = None,
    eps: float = 1e-4,
) -> dict[str, Any]:
    """Aggregates symmetric pairwise probabilities across micro-rubric criteria via Bradley-Terry log-odds.

    Each criterion probability `p_k = P(A > B | k)` maps to BT strength difference
    `delta_k = log(p_k / (1 - p_k))`, then combines linearly `delta_BT = sum_k w_k * delta_k`
    and maps back to calibrated probability `P_BT(A > B) = sigmoid(delta_BT)`.
    """
    w_map = weights or {name: wt for name, wt, _ in QUILATE_V2_MICRO_RUBRIC}
    total_w = 0.0
    bt_log_odds = 0.0
    per_criterion_logits: dict[str, float] = {}
    for name, p_raw in criterion_probs.items():
        w = float(w_map.get(name, 1.0))
        p = max(eps, min(1.0 - eps, float(p_raw)))
        logit = math.log(p / (1.0 - p))
        per_criterion_logits[name] = round(logit, 4)
        bt_log_odds += w * logit
        total_w += w
    if total_w > 0.0:
        bt_log_odds /= total_w
    prob_a = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, bt_log_odds))))
    return {
        "prob_a_wins": round(prob_a, 4),
        "prob_b_wins": round(1.0 - prob_a, 4),
        "bt_log_odds": round(bt_log_odds, 4),
        "winner": "A" if prob_a >= 0.5 else "B",
        "per_criterion_log_odds": per_criterion_logits,
    }


def compare_two_clips_v2(
    model,
    tokenizer,
    clip_a: dict[str, Any],
    clip_b: dict[str, Any],
    *,
    conformal_a: tuple[float, float] | dict[str, Any] | None = None,
    conformal_b: tuple[float, float] | dict[str, Any] | None = None,
    scorer_fn: Any | None = None,
) -> dict[str, Any]:
    """Lume Quilate 2.0: Conformal-Gated 3-Question Micro-Rubric with Position-Swap Debiasing & BT Log-Odds."""
    gate = should_trigger_quilate(conformal_a, conformal_b)
    if not gate["trigger"]:
        win = str(gate["farol_clear_winner"] or "A")
        return {
            "engine": "lume-quilate-2.0",
            "skipped_by_conformal": True,
            "conformal_gate": gate,
            "winner": win,
            "prob_a_wins": 1.0 if win == "A" else 0.0,
            "prob_b_wins": 0.0 if win == "A" else 1.0,
            "bt_log_odds": 6.0 if win == "A" else -6.0,
            "criteria": {},
        }

    id_a, id_b = (0, 1) if scorer_fn is not None else _get_ab_token_ids(tokenizer)
    crit_probs: dict[str, float] = {}
    crit_details: dict[str, dict[str, float]] = {}
    swap_biases: list[float] = []

    for name, _wt, instruction in QUILATE_V2_MICRO_RUBRIC:
        prompt = format_micro_rubric_prompt(clip_a, clip_b, instruction)
        swapped = _swap_prompt_ab(prompt)
        if scorer_fn is not None:
            p_fwd = float(scorer_fn(prompt))
            p_rev_a = float(scorer_fn(swapped))
        else:
            p_fwd = score_pair_prob_a(model, tokenizer, prompt, id_a, id_b)
            p_rev_a = score_pair_prob_a(model, tokenizer, swapped, id_a, id_b)
        p_rev = 1.0 - p_rev_a
        p_sym = 0.5 * (p_fwd + p_rev)
        crit_probs[name] = p_sym
        swap_biases.append(abs(p_fwd - p_rev))
        crit_details[name] = {
            "prob_a_sym": round(p_sym, 4),
            "forward_prob_a": round(p_fwd, 4),
            "reverse_prob_a": round(p_rev, 4),
        }

    agg = aggregate_bradley_terry_log_odds(crit_probs)
    return {
        "engine": "lume-quilate-2.0",
        "skipped_by_conformal": False,
        "conformal_gate": gate,
        "mean_position_swap_bias": round(sum(swap_biases) / max(1, len(swap_biases)), 4),
        "criteria": crit_details,
        **agg,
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
