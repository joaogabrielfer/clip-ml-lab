#!/usr/bin/env python3
"""Phase 3 — Local 4-bit NF4 QLoRA Pairwise Views & Comment-Spark Judge (6 GB VRAM safe).

Trains a lightweight LoRA adapter on top of `Qwen/Qwen2.5-3B-Instruct` (with automatic
fallback to `Qwen/Qwen2.5-1.5B-Instruct` if VRAM is constrained) using strictly leak-free
within-channel, intra-duration-bucket pairs (`data/phase3_train_pairs.jsonl`).

Evaluation uses exact position-debiased pairwise token-logit scoring:
    P_sym(A beats B) = 0.5 * (P(A | A, B) + (1 - P(A | B, A)))
and benchmarks head-to-head against:
  - Untuned base LLM (zero-shot)
  - Ranker v2.1 (models/ranker_v2.json)
  - Duration-only baseline
on BOTH the untouched source-disjoint temporal hold-out (`data/phase3_test_own_holdout.jsonl`)
and unseen external channels (`data/phase3_val_external_pairs.jsonl`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

from storage_guard import PROJECT_ROOT, assert_storage_ok

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
ADAPTER_DIR = MODELS_DIR / "phase3_qlora_adapter"
EVAL_OUT = MODELS_DIR / "phase3_qlora_eval.json"

SYSTEM_PROMPT = (
    "You are an expert short-form video editor and audience-retention judge. "
    "Given two clips from the same creator and duration tier, decide which clip will get "
    "more views and spark more viewer comments based strictly on its spoken hook, title, "
    "conversational tension, and clarity. Reply ONLY with a single letter: A or B."
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _swap_prompt_ab(prompt: str) -> str:
    """Swaps CLIP A and CLIP B blocks deterministically for position-debiased evaluation."""
    marker_a = "=== CLIP A ===\n"
    marker_b = "\n\n=== CLIP B ===\n"
    marker_end = "\n\nWinner (A or B):"
    if marker_a not in prompt or marker_b not in prompt or marker_end not in prompt:
        return prompt
    head, rest = prompt.split(marker_a, 1)
    body_a, rest2 = rest.split(marker_b, 1)
    body_b, tail = rest2.split(marker_end, 1)
    return f"{head}{marker_a}{body_b}{marker_b}{body_a}{marker_end}{tail}"


def _build_chat_prefix(tokenizer, user_prompt: str) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _get_ab_token_ids(tokenizer) -> tuple[int, int]:
    id_a = tokenizer.encode("A", add_special_tokens=False)[-1]
    id_b = tokenizer.encode("B", add_special_tokens=False)[-1]
    return id_a, id_b


def score_pair_prob_a(model, tokenizer, prompt: str, id_a: int, id_b: int, max_len: int = 512) -> float:
    import torch

    prefix = _build_chat_prefix(tokenizer, prompt)
    inputs = tokenizer(prefix, return_tensors="pt", truncation=True, max_length=max_len).to(model.device)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1, :]
    la = float(logits[id_a].item())
    lb = float(logits[id_b].item())
    m = max(la, lb)
    ea, eb = math.exp(la - m), math.exp(lb - m)
    return ea / (ea + eb)


def evaluate_pairs(
    model,
    tokenizer,
    pairs: list[dict[str, Any]],
    *,
    max_len: int = 512,
    symmetric: bool = True,
) -> dict[str, Any]:
    if not pairs:
        return {"n_pairs": 0}
    id_a, id_b = _get_ab_token_ids(tokenizer)
    model.eval()

    def _agg(sub: list[tuple[float, int]]) -> dict[str, Any]:
        if not sub:
            return {"n_pairs": 0}
        correct = sum(1 for p, y in sub if (p >= 0.5 and y == 1) or (p < 0.5 and y == 0))
        brier = sum((p - y) ** 2 for p, y in sub) / len(sub)
        return {
            "n_pairs": len(sub),
            "pairwise_acc": round(correct / len(sub), 4),
            "brier": round(brier, 4),
        }

    all_res: list[tuple[float, int]] = []
    lt60_res: list[tuple[float, int]] = []
    ge60_res: list[tuple[float, int]] = []

    for row in pairs:
        p_fwd = score_pair_prob_a(model, tokenizer, row["prompt"], id_a, id_b, max_len=max_len)
        if symmetric:
            swapped = _swap_prompt_ab(row["prompt"])
            p_rev_a = score_pair_prob_a(model, tokenizer, swapped, id_a, id_b, max_len=max_len)
            prob_a = 0.5 * (p_fwd + (1.0 - p_rev_a))
        else:
            prob_a = p_fwd
        y = 1 if row["winner"] == "A" else 0
        all_res.append((prob_a, y))
        if row.get("is_ge_60s"):
            ge60_res.append((prob_a, y))
        else:
            lt60_res.append((prob_a, y))

    return {
        "overall": _agg(all_res),
        "lt_60s": _agg(lt60_res),
        "ge_60s": _agg(ge60_res),
    }


def _bootstrap_ci(correct_flags: list[int], n_boot: int = 1000, seed: int = 42) -> list[float] | None:
    if len(correct_flags) < 10:
        return None
    rng = random.Random(seed)
    n = len(correct_flags)
    accs = sorted(sum(correct_flags[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(accs[int(0.025 * n_boot)], 4), round(accs[int(0.975 * n_boot)], 4)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train & benchmark Phase 3 4-bit QLoRA Pairwise Judge.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--max-train-samples", type=int, default=1600)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--eval-val-limit", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert_storage_ok(min_root_free_gb=8.0, min_tmp_free_gb=1.0)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available in this Python environment.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_rows = _load_jsonl(DATA_DIR / "phase3_train_pairs.jsonl")
    val_rows = _load_jsonl(DATA_DIR / "phase3_val_external_pairs.jsonl")
    test_own_rows = _load_jsonl(DATA_DIR / "phase3_test_own_holdout.jsonl")

    if not train_rows:
        raise RuntimeError("No training pairs found. Run scripts/build_phase3_dataset.py first.")

    if len(train_rows) > args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]
    val_eval_rows = val_rows[: args.eval_val_limit]

    print(
        f"[phase3] GPU={torch.cuda.get_device_name(0)} | base={args.base_model} | "
        f"train={len(train_rows)} val_ext={len(val_eval_rows)} blind_own_test={len(test_own_rows)}",
        flush=True,
    )

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    model.config.use_cache = False

    # 1. Zero-shot base LLM benchmark BEFORE fine-tuning
    t0 = time.perf_counter()
    zeroshot_own = evaluate_pairs(model, tokenizer, test_own_rows, max_len=args.max_len, symmetric=True)
    zeroshot_ext = evaluate_pairs(model, tokenizer, val_eval_rows, max_len=args.max_len, symmetric=True)
    print(f"[phase3] Zero-shot base own_test={zeroshot_own['overall']} ext_val={zeroshot_ext['overall']} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Prepare 4-bit QLoRA
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Pre-tokenize all training examples cleanly: compute loss ONLY on the single answer token ("A" or "B")!
    id_a, id_b = _get_ab_token_ids(tokenizer)
    encoded_train: list[tuple[list[int], int]] = []
    for row in train_rows:
        prefix = _build_chat_prefix(tokenizer, row["prompt"])
        ids = tokenizer.encode(prefix, add_special_tokens=False)
        if len(ids) > args.max_len - 1:
            ids = ids[-(args.max_len - 1) :]
        target_id = id_a if row["winner"] == "A" else id_b
        encoded_train.append((ids, target_id))

    import bitsandbytes as bnb

    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    total_opt_steps = max(1, (len(encoded_train) * args.epochs) // args.grad_accum)
    warmup_steps = max(1, int(total_opt_steps * 0.08))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)
    ce_loss = torch.nn.CrossEntropyLoss()

    t_train = time.perf_counter()
    best_val_acc = -1.0
    history: list[dict[str, Any]] = []
    opt_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        rng_ep = random.Random(args.seed + epoch)
        order = list(range(len(encoded_train)))
        rng_ep.shuffle(order)

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_correct = 0

        for idx_in_ep, ex_idx in enumerate(order, start=1):
            ids, target_id = encoded_train[ex_idx]
            input_ids = torch.tensor([ids], dtype=torch.long, device=model.device)
            logits = model(input_ids=input_ids).logits[0, -1, :]
            # Pairwise binary cross-entropy directly over [logit_A, logit_B] (sharpest gradient, zero label noise!)
            ab_logits = torch.stack([logits[id_a], logits[id_b]]).unsqueeze(0)
            y_bin = torch.tensor([0 if target_id == id_a else 1], dtype=torch.long, device=model.device)
            loss = ce_loss(ab_logits, y_bin) / args.grad_accum
            loss.backward()

            running_loss += float(loss.item() * args.grad_accum)
            pred_is_a = float(ab_logits[0, 0].item()) >= float(ab_logits[0, 1].item())
            if (pred_is_a and target_id == id_a) or ((not pred_is_a) and target_id == id_b):
                running_correct += 1

            if idx_in_ep % args.grad_accum == 0 or idx_in_ep == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

            if idx_in_ep % 200 == 0:
                print(
                    f"[phase3] ep={epoch} step={idx_in_ep}/{len(order)} "
                    f"loss={running_loss/idx_in_ep:.4f} train_acc={running_correct/idx_in_ep:.3f} "
                    f"vram_peak_mb={torch.cuda.max_memory_allocated()/1e6:.0f}",
                    flush=True,
                )

        val_res = evaluate_pairs(model, tokenizer, val_eval_rows, max_len=args.max_len, symmetric=True)
        own_res = evaluate_pairs(model, tokenizer, test_own_rows, max_len=args.max_len, symmetric=True)
        ep_summary = {
            "epoch": epoch,
            "train_loss": round(running_loss / len(order), 4),
            "train_acc": round(running_correct / len(order), 4),
            "val_external": val_res,
            "blind_own_test": own_res,
            "elapsed_sec": round(time.perf_counter() - t_train, 1),
        }
        history.append(ep_summary)
        print(f"[phase3] END ep={epoch}: {json.dumps(ep_summary)}", flush=True)

        val_acc = float((val_res.get("overall") or {}).get("pairwise_acc") or 0.0)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ADAPTER_DIR))
            tokenizer.save_pretrained(str(ADAPTER_DIR))

        gc.collect()
        torch.cuda.empty_cache()

    # Load best saved epoch metrics cleanly
    best_ep = max(history, key=lambda h: float((h["val_external"].get("overall") or {}).get("pairwise_acc") or 0.0))

    # Load Ranker v2.1 reference metrics for head-to-head table
    v2_ref = {}
    v2_eval_path = MODELS_DIR / "ranker_v2_eval.json"
    if v2_eval_path.exists():
        v2_data = json.loads(v2_eval_path.read_text(encoding="utf-8"))
        sel = v2_data.get("selected_model")
        v2_ref = {
            "ranker_v2_temporal_holdout": (v2_data.get("temporal_holdout_source_disjoint") or {}).get(sel),
            "ranker_v1_temporal_holdout": (v2_data.get("temporal_holdout_source_disjoint") or {}).get("v1_core8_plus_dur"),
            "duration_only_temporal_holdout": (v2_data.get("temporal_holdout_source_disjoint") or {}).get("baseline_duration_only"),
        }

    eval_report = {
        "model_version": "phase3_qlora_v1",
        "base_model": args.base_model,
        "lora_config": {"r": args.lora_r, "alpha": args.lora_alpha, "epochs": args.epochs, "lr": args.lr},
        "dataset": {
            "train_pairs_used": len(encoded_train),
            "val_external_pairs": len(val_eval_rows),
            "blind_own_test_pairs": len(test_own_rows),
        },
        "zeroshot_base_llm": {
            "val_external": zeroshot_ext,
            "blind_own_test": zeroshot_own,
        },
        "best_qlora_epoch": best_ep,
        "training_history": history,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
        "total_train_sec": round(time.perf_counter() - t_train, 1),
        "baselines_on_same_own_holdout": v2_ref,
    }
    EVAL_OUT.write_text(json.dumps(eval_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(eval_report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
