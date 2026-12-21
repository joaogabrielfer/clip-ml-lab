#!/usr/bin/env python3
"""Extract & incrementally cache isolated Lume Farol 4.0-alpha local Qwen3-4B features.

Strictly isolated from Champion Farol 3.1 caches (`data/qwen3_4b_*.npz`). Writes:
  1. `data/farol4_qwen3_4b_layers.npz`   — PromptEOL hidden states at 0.60L/0.70L/0.80L + hook_l70 (2400 chars)
  2. `data/farol4_surprisal.npz`         — 18-dim token-level S(t)/H(t) surprisal/entropy curve from the SAME forward pass
  3. `data/farol4_rubric_calibrated.json`— 6-dim rubric logits with all questions packed in one forward (`farol4_forward.py`) + null-clip calibration

Also supports `--content-only` (for pre-Lapida Propose 2.0) and `--benchmark-latency` (20-clip speedup vs Farol 3.1).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from farol4_features_core import check_json_meta_compatible, check_npz_meta_compatible, expected_meta
from farol4_forward import extract_single_clip_farol4, get_yes_no_tensors, score_null_rubric
from prism_bench import DATA_DIR, PROJECT_ROOT, _load_jsonl, _load_own_mature

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
LAYERS_CACHE = DATA_DIR / "farol4_qwen3_4b_layers.npz"
SURPRISAL_CACHE = DATA_DIR / "farol4_surprisal.npz"
RUBRIC_CACHE = DATA_DIR / "farol4_rubric_calibrated.json"
BR_LEFT_JSONL = DATA_DIR / "viral_br_left_public.jsonl"


def _load_br_left_records() -> list[dict[str, Any]]:
    rows = _load_jsonl(BR_LEFT_JSONL)
    out: list[dict[str, Any]] = []
    for r in rows:
        tr = ((r.get("text") or {}).get("transcript") or r.get("transcript") or "").strip()
        if not tr:
            continue
        r = dict(r)
        if "text" not in r:
            r["text"] = {"title": r.get("title") or "", "transcript": tr, "language": "pt"}
        if "duration_sec" not in r:
            r["duration_sec"] = float((r.get("production") or {}).get("duration_sec") or r.get("duration") or 0.0)
        out.append(r)
    return out


def _load_layers_npz(path: Path) -> dict[str, dict[str, np.ndarray]]:
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as z:
        ids = [str(c) for c in z["clip_ids"]]
        keys = [k for k in z.files if k not in ("clip_ids", "meta_json")]
        loaded = {k: z[k].astype(np.float32) for k in keys}
    out: dict[str, dict[str, np.ndarray]] = {}
    for i, cid in enumerate(ids):
        out[cid] = {k: loaded[k][i] for k in keys}
    return out


def _save_layers_npz(path: Path, data: dict[str, dict[str, np.ndarray]], meta: dict[str, Any]) -> None:
    ids = sorted(data.keys())
    if not ids:
        return
    keys = sorted(data[ids[0]].keys())
    arrays: dict[str, Any] = {
        "clip_ids": np.array(ids),
        "meta_json": np.array(json.dumps(meta, sort_keys=True)),
    }
    for k in keys:
        arrays[k] = np.stack([data[cid][k] for cid in ids], axis=0).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def _load_surprisal_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    z = np.load(path, allow_pickle=False)
    return {str(c): v.astype(np.float32) for c, v in zip(z["clip_ids"], z["features"])}


def _save_surprisal_npz(path: Path, data: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    ids = sorted(data.keys())
    if not ids:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        clip_ids=np.array(ids),
        features=np.stack([data[cid] for cid in ids], axis=0).astype(np.float32),
        meta_json=np.array(json.dumps(meta, sort_keys=True)),
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Extract isolated Lume Farol 4.0-alpha Qwen3-4B features.")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--corpus", choices=["own", "br_left", "all"], default="all")
    p.add_argument("--skip-rubric", action="store_true")
    p.add_argument("--force-rebuild", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--save-every", type=int, default=40)
    p.add_argument("--content-only", action="store_true", help="Strip titles for pre-Lapida content-only cache.")
    p.add_argument("--benchmark-latency", type=int, default=0, help="Measure N-clip latency & peak VRAM then exit.")
    p.add_argument("--compare-farol3", action="store_true", help="Also time Champion Farol 3.1 on the same N clips in --benchmark-latency mode.")
    args = p.parse_args()

    include_title = not args.content_only
    suffix_tag = "_content" if args.content_only else ""
    layers_path = DATA_DIR / f"farol4_qwen3_4b_layers{suffix_tag}.npz"
    surp_path = DATA_DIR / f"farol4_surprisal{suffix_tag}.npz"
    rubric_path = DATA_DIR / f"farol4_rubric_calibrated{suffix_tag}.json"

    meta = expected_meta(args.model, include_title=include_title)
    if args.benchmark_latency == 0:
        check_npz_meta_compatible(layers_path, meta, force_rebuild=args.force_rebuild)
        check_npz_meta_compatible(surp_path, meta, force_rebuild=args.force_rebuild)
        if not args.skip_rubric:
            check_json_meta_compatible(rubric_path, meta, force_rebuild=args.force_rebuild)

    records: list[dict[str, Any]] = []
    if args.corpus in ("own", "all"):
        records.extend(_load_own_mature())
    if args.corpus in ("br_left", "all"):
        records.extend(_load_br_left_records())

    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for r in records:
        cid = str(r.get("clip_id") or "")
        if cid and cid not in seen:
            seen.add(cid)
            uniq.append(r)

    if args.force_rebuild or args.benchmark_latency > 0:
        layers_map: dict[str, dict[str, np.ndarray]] = {}
        surp_map: dict[str, np.ndarray] = {}
        rubric_obj: dict[str, Any] = {"_meta": meta, "null_logits": {}, "clips": {}}
    else:
        layers_map = _load_layers_npz(layers_path)
        surp_map = _load_surprisal_npz(surp_path)
        rubric_obj = (
            json.loads(rubric_path.read_text(encoding="utf-8"))
            if rubric_path.exists()
            else {"_meta": meta, "null_logits": {}, "clips": {}}
        )
        rubric_obj.setdefault("clips", {})

    if args.benchmark_latency > 0:
        todo = uniq[: args.benchmark_latency]
    else:
        todo = [
            r for r in uniq
            if str(r["clip_id"]) not in layers_map
            or str(r["clip_id"]) not in surp_map
            or (not args.skip_rubric and str(r["clip_id"]) not in rubric_obj["clips"])
        ]
        if args.limit > 0:
            todo = todo[: args.limit]

    print(
        f"[farol4-extract] corpus={args.corpus} | unique={len(uniq)} | cached_layers={len(layers_map)} "
        f"| cached_rubric={len(rubric_obj['clips'])} | todo={len(todo)} | include_title={include_title}",
        flush=True,
    )
    if not todo:
        print("[farol4-extract] Everything already cached 100%!", flush=True)
        return 0

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t_load = time.perf_counter()
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_cfg,
        device_map={"": 0} if torch.cuda.is_available() else "auto",
        dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
    )
    model.eval()
    yes_t, no_t = get_yes_no_tensors(tok, model.device)
    print(f"[farol4-extract] Model loaded in {time.perf_counter() - t_load:.1f}s (yes={len(yes_t)}, no={len(no_t)})", flush=True)

    # Empty-clip null-logit calibration baseline (eliminates Yes/No prior skew!)
    null_logits: dict[str, float] = rubric_obj.get("null_logits") or {}
    if not args.skip_rubric and (not null_logits or args.force_rebuild or args.benchmark_latency > 0):
        null_logits = score_null_rubric(model, tok, yes_t, no_t)
        rubric_obj["null_logits"] = null_logits
        print(f"[farol4-extract] Null-clip baseline logits: {null_logits}", flush=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for idx, r in enumerate(todo, 1):
        cid = str(r["clip_id"])
        res = extract_single_clip_farol4(
            model,
            tok,
            r,
            yes_t,
            no_t,
            null_logits=null_logits,
            include_title=include_title,
            skip_rubric=args.skip_rubric,
        )
        layers_map[cid] = res["layers"]
        surp_map[cid] = res["surprisal"]
        if not args.skip_rubric:
            rubric_obj["clips"][cid] = {
                "raw": res["rubric_raw_logits"],
                "cal": res["rubric_cal_logits"],
                "prob": res["rubric_cal_probs"],
            }
        if args.benchmark_latency == 0 and (idx % args.save_every == 0 or idx == len(todo)):
            _save_layers_npz(layers_path, layers_map, meta)
            _save_surprisal_npz(surp_path, surp_map, meta)
            if not args.skip_rubric:
                rubric_obj["_meta"] = meta
                rubric_path.write_text(json.dumps(rubric_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            elapsed = time.perf_counter() - t0
            print(
                f"[farol4-extract] {idx}/{len(todo)} | {elapsed / idx:.3f}s/clip | total={elapsed:.1f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0
    summary: dict[str, Any] = {
        "ok": True,
        "n_processed": len(todo),
        "elapsed_sec": round(elapsed, 2),
        "sec_per_clip": round(elapsed / max(len(todo), 1), 4),
        "peak_vram_mb": round(peak_mb, 1),
        "benchmark_mode": args.benchmark_latency > 0,
    }
    if args.benchmark_latency > 0 and args.compare_farol3:
        from score_v2_0 import PROBE_PATH, attach_full_causal_lm, score_record_v2_0

        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from lume_core.artifacts import load_model_artifact

        art3 = load_model_artifact(PROBE_PATH)
        attach_full_causal_lm(model)
        t3 = time.perf_counter()
        for r in todo:
            score_record_v2_0(art3, model.model, tok, r)
        el3 = time.perf_counter() - t3
        summary["farol3_model_version"] = art3.get("model_version")
        summary["farol3_elapsed_sec"] = round(el3, 2)
        summary["farol3_sec_per_clip"] = round(el3 / max(len(todo), 1), 4)
        summary["speedup_x"] = round(el3 / max(elapsed, 1e-6), 2)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
