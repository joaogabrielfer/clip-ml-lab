#!/usr/bin/env python3
"""Lume Cloud Teacher (Modal) — Zero-Cost ($30/mo Free Tier) Cloud Embedding Extraction.

Runs large SOTA open-weight backbones (e.g. `Qwen/Qwen3-Embedding-8B`, `Qwen/Qwen3-VL-Embedding-8B`,
or `Qwen/Qwen4-35B-A3B`) on ephemeral Modal cloud GPUs (`L40S` 48GB or `A100-80GB`) to extract
frozen Full-Clip + Opening-5s Hook embeddings for the entire Clip ML Lab corpus (~1,842 clips)
in ~1-4 minutes (~$0.08-$0.45 out of Modal's $30/month free Starter credits).

Privacy & safety invariants:
  - Sends ONLY anonymized clip text cards (`clip_id`, `full_prompt`, `hook_prompt`).
  - Zero raw video/audio files, zero SQLite databases, zero `.env` secrets uploaded.
  - Saves compact `.npz` files into local gitignored `data/cloud_<slug>_*.npz`.

One-time setup (2 commands):
  .venv/bin/pip install modal
  .venv/bin/modal setup

Run:
  ./lume cloud --model Qwen/Qwen3-Embedding-8B --gpu L40S
  ./lume cloud --model Qwen/Qwen4-35B-A3B --gpu A100-80GB --load-4bit
  ./lume cloud-eval --slug qwen3-embedding-8b
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Any

# Allow importing local helpers when invoked locally via `modal run scripts/modal_teacher.py`
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def model_slug(model_id: str) -> str:
    base = model_id.split("/")[-1].lower()
    return re.sub(r"[^a-z0-9]+", "-", base).strip("-")


def build_extraction_payloads(include_external: bool = True, include_br_left: bool = True) -> list[dict[str, str]]:
    """Builds minimal text-only payloads locally from mature own + BR Left + external transcribed corpora."""
    import json
    from build_phase3_dataset import _clip_card
    from prism_bench import _load_external_transcribed, _load_own_mature
    from storage_guard import PROJECT_ROOT

    records = _load_own_mature()
    if include_br_left:
        br_path = PROJECT_ROOT / "data" / "viral_br_left_public.jsonl"
        if br_path.exists():
            for ln in br_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                    if (r.get("text") or {}).get("transcript"):
                        records.append(r)
                except json.JSONDecodeError:
                    continue
    if include_external:
        records = records + _load_external_transcribed()

    seen: set[str] = set()
    payloads: list[dict[str, str]] = []
    for rec in records:
        cid = str(rec.get("clip_id") or "")
        if not cid or cid in seen:
            continue
        seen.add(cid)
        txt = rec.get("text") or {}
        title = (txt.get("title") or "").strip()
        f5 = (txt.get("first_5s_text") or "").strip()
        if not f5:
            f5 = " ".join((txt.get("transcript") or "").strip().split()[:20])
        full_prompt = (
            "Analyze the viral hook, conversational tension, debate spark, and clarity of this short-form clip:\n"
            + _clip_card(rec, max_transcript_chars=520)
        )
        hook_prompt = (
            "Analyze the scroll-stopping hook, tension, and curiosity gap of the opening 5 seconds of this short-form clip:\n"
            f"Title: {title}\nOpening 5s: {f5}"
        )
        payloads.append({
            "clip_id": cid,
            "is_own": "1" if rec.get("folder") else "0",
            "full_prompt": full_prompt,
            "hook_prompt": hook_prompt,
        })
    return payloads


def _remote_extract_impl(
    payloads: list[dict[str, str]],
    model_id: str,
    load_4bit: bool,
    batch_size: int,
    extract_hooks_for_all: bool,
) -> dict[str, Any]:
    import io
    import os
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

    os.environ["HF_HOME"] = "/hf-cache"
    t0 = time.perf_counter()
    print(f"[modal] GPU={torch.cuda.get_device_name(0)} | loading {model_id} (4bit={load_4bit})...", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left" if "embedding" in model_id.lower() else "right"

    kwargs: dict[str, Any] = {
        "device_map": {"": 0} if load_4bit else "auto",
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
    }
    if load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = None
    load_errors: list[str] = []
    # Prefer AutoModelForMultimodalLM for Muse-Glimmer / VLM models; AutoModel for pure embedders
    candidate_loaders: list[tuple[str, Any]] = []
    import transformers as _tf
    if "muse-glimmer" in model_id.lower() or "vl" in model_id.lower():
        for cls_name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModel", "AutoModelForCausalLM"):
            cls_obj = getattr(_tf, cls_name, None)
            if cls_obj is not None:
                candidate_loaders.append((cls_name, cls_obj))
    else:
        candidate_loaders.append(("AutoModel", AutoModel))
        for cls_name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM", "AutoModelForCausalLM"):
            cls_obj = getattr(_tf, cls_name, None)
            if cls_obj is not None:
                candidate_loaders.append((cls_name, cls_obj))

    for cls_name, cls_obj in candidate_loaders:
        try:
            model = cls_obj.from_pretrained(model_id, **kwargs)
            print(f"[modal] Loaded via {cls_name} ({type(model).__name__})", flush=True)
            break
        except Exception as exc:
            load_errors.append(f"{cls_name}: {exc}")

    if model is None:
        raise RuntimeError("Failed to load model with all AutoModel loaders:\n" + "\n".join(load_errors))

    # For ConditionalGeneration / VLM wrappers, unwrap the text backbone when safe to avoid computing huge lm_head logits
    encoder = model
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        encoder = model.model.language_model
        print(f"[modal] Using unwrapped text backbone: {type(encoder).__name__}", flush=True)
    elif hasattr(model, "language_model"):
        encoder = model.language_model
        print(f"[modal] Using unwrapped text backbone: {type(encoder).__name__}", flush=True)

    encoder.eval()
    is_dedicated_embedder = "embedding" in model_id.lower()

    def _encode_batch(texts: list[str], max_len: int) -> np.ndarray:
        vecs = []
        dev = next(encoder.parameters()).device
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            enc = {k: v.to(dev) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
            with torch.no_grad():
                out = encoder(**enc, use_cache=False, output_hidden_states=True)
                if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
                    h = out.last_hidden_state.float()  # [B, T, D]
                else:
                    h = out.hidden_states[-1].float()  # [B, T, D]
                mask = enc["attention_mask"].unsqueeze(-1).float()
                if is_dedicated_embedder:
                    # Last-token pooling (official Qwen3-Embedding pooling)
                    if tok.padding_side == "left":
                        v = h[:, -1, :]
                    else:
                        seq_idx = enc["attention_mask"].sum(dim=1) - 1
                        v = h[torch.arange(h.size(0), device=h.device), seq_idx]
                else:
                    # Mean + last-token hybrid pooling matching local Lume Farol
                    mean_v = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                    seq_idx = enc["attention_mask"].sum(dim=1) - 1
                    last_v = h[torch.arange(h.size(0), device=h.device), seq_idx]
                    mean_v = mean_v / mean_v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    last_v = last_v / last_v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    v = 0.5 * (mean_v + last_v)
                v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                vecs.append(v.cpu().numpy().astype(np.float32))
            if (i // batch_size) % 15 == 0:
                print(f"[modal] encoded {min(i + batch_size, len(texts))}/{len(texts)} (len={max_len})", flush=True)
        return np.vstack(vecs)

    clip_ids = np.array([p["clip_id"] for p in payloads])
    full_vecs = _encode_batch([p["full_prompt"] for p in payloads], max_len=256)

    hook_payloads = payloads if extract_hooks_for_all else [p for p in payloads if p["is_own"] == "1"]
    hook_ids = np.array([p["clip_id"] for p in hook_payloads])
    hook_vecs = _encode_batch([p["hook_prompt"] for p in hook_payloads], max_len=128)

    buf_full = io.BytesIO()
    np.savez_compressed(buf_full, clip_ids=clip_ids, embeddings=full_vecs)
    buf_hook = io.BytesIO()
    np.savez_compressed(buf_hook, clip_ids=hook_ids, embeddings=hook_vecs)

    elapsed = round(time.perf_counter() - t0, 1)
    return {
        "model_id": model_id,
        "gpu_name": torch.cuda.get_device_name(0),
        "dim": int(full_vecs.shape[1]),
        "n_full": int(len(clip_ids)),
        "n_hook": int(len(hook_ids)),
        "elapsed_sec": elapsed,
        "full_npz_bytes": buf_full.getvalue(),
        "hook_npz_bytes": buf_hook.getvalue(),
    }


try:
    import modal

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.5.0",
            "transformers>=5.15.0",
            "accelerate>=1.0.0",
            "bitsandbytes>=0.45.0",
            "huggingface_hub>=0.30.0",
            "numpy>=1.26.0",
            "sentencepiece",
            "safetensors",
            "pillow",
            "einops",
            "tiktoken",
            "hf_xet",
        )
        .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    )
    hf_vol = modal.Volume.from_name("lume-hf-cache", create_if_missing=True)
    app = modal.App("lume-cloud-teacher", image=image)

    @app.function(gpu="L40S", memory=32768, timeout=1800, volumes={"/hf-cache": hf_vol})
    def extract_l40s(
        payloads: list[dict[str, str]],
        model_id: str,
        load_4bit: bool = False,
        batch_size: int = 16,
        extract_hooks_for_all: bool = False,
    ) -> dict[str, Any]:
        try:
            return _remote_extract_impl(payloads, model_id, load_4bit, batch_size, extract_hooks_for_all)
        finally:
            hf_vol.commit()

    @app.function(gpu="A100-80GB", memory=65536, timeout=1800, volumes={"/hf-cache": hf_vol})
    def extract_a100_80g(
        payloads: list[dict[str, str]],
        model_id: str,
        load_4bit: bool = False,
        batch_size: int = 16,
        extract_hooks_for_all: bool = False,
    ) -> dict[str, Any]:
        try:
            return _remote_extract_impl(payloads, model_id, load_4bit, batch_size, extract_hooks_for_all)
        finally:
            hf_vol.commit()

    @app.local_entrypoint()
    def main(
        model: str = "Qwen/Qwen3-Embedding-8B",
        gpu: str = "L40S",
        load_4bit: bool = False,
        batch_size: int = 16,
        own_only: bool = False,
        hooks_for_all: bool = False,
        incremental: bool = False,
    ) -> None:
        import io
        import numpy as np
        from storage_guard import PROJECT_ROOT

        slug = model_slug(model)
        data_dir = PROJECT_ROOT / "data"
        full_path = data_dir / f"cloud_{slug}_embeddings.npz"
        hook_path = data_dir / f"cloud_{slug}_hook_embeddings.npz"

        existing_full: dict[str, np.ndarray] = {}
        existing_hook: dict[str, np.ndarray] = {}
        if incremental and full_path.exists():
            z = np.load(full_path, allow_pickle=False)
            existing_full = {str(c): v.astype(np.float32) for c, v in zip(z["clip_ids"], z["embeddings"])}
        if incremental and hook_path.exists():
            zh = np.load(hook_path, allow_pickle=False)
            existing_hook = {str(c): v.astype(np.float32) for c, v in zip(zh["clip_ids"], zh["embeddings"])}

        all_payloads = build_extraction_payloads(include_external=not own_only)
        if incremental and existing_full:
            payloads = [
                p for p in all_payloads
                if p["clip_id"] not in existing_full
                or (p["is_own"] == "1" and p["clip_id"] not in existing_hook)
            ]
            if not payloads:
                print(f"[lume cloud] Incremental check: 0 missing clips for {slug} ({len(existing_full)} full, {len(existing_hook)} hooks cached).")
                return
            print(f"[lume cloud] Incremental mode: sending ONLY {len(payloads)} new/missing clips (out of {len(all_payloads)}) to Modal ({gpu}) for {model}...")
        else:
            payloads = all_payloads
            print(f"[lume cloud] Sending {len(payloads)} anonymized text cards to Modal ({gpu}) for {model}...")

        fn = extract_a100_80g if gpu.upper().startswith("A100") else extract_l40s
        res = fn.remote(
            payloads=payloads,
            model_id=model,
            load_4bit=load_4bit,
            batch_size=batch_size,
            extract_hooks_for_all=hooks_for_all,
        )

        if incremental and (existing_full or existing_hook):
            new_full_z = np.load(io.BytesIO(res["full_npz_bytes"]), allow_pickle=False)
            for c, v in zip(new_full_z["clip_ids"], new_full_z["embeddings"]):
                existing_full[str(c)] = v.astype(np.float32)
            new_hook_z = np.load(io.BytesIO(res["hook_npz_bytes"]), allow_pickle=False)
            for c, v in zip(new_hook_z["clip_ids"], new_hook_z["embeddings"]):
                existing_hook[str(c)] = v.astype(np.float32)

            f_ids = sorted(existing_full.keys())
            h_ids = sorted(existing_hook.keys())
            np.savez_compressed(
                full_path,
                clip_ids=np.array(f_ids),
                embeddings=np.stack([existing_full[k] for k in f_ids], axis=0),
            )
            np.savez_compressed(
                hook_path,
                clip_ids=np.array(h_ids),
                embeddings=np.stack([existing_hook[k] for k in h_ids], axis=0),
            )
            n_full_total, n_hook_total = len(f_ids), len(h_ids)
        else:
            full_path.write_bytes(res["full_npz_bytes"])
            hook_path.write_bytes(res["hook_npz_bytes"])
            n_full_total, n_hook_total = res["n_full"], res["n_hook"]

        rate = 2.50 if gpu.upper().startswith("A100") else 1.95
        est_usd = round((res["elapsed_sec"] / 3600.0) * rate, 3)
        print(
            f"\n[lume cloud] DONE in {res['elapsed_sec']}s on {res['gpu_name']} (est. ~${est_usd:.3f} of $30/mo free credit)\n"
            f"  dim={res['dim']} | full={n_full_total} -> {full_path}\n"
            f"  hooks={n_hook_total} -> {hook_path}\n"
            f"\nNext step — run zero-leakage bake-off & distillation check:\n"
            f"  ./lume cloud-eval --slug {slug}\n"
        )

except ImportError:
    if __name__ == "__main__":
        print(
            "Modal SDK is not installed yet. Run these 2 commands once (Modal gives $30/month free):\n"
            "  .venv/bin/pip install modal\n"
            "  .venv/bin/modal setup\n"
            "Then run:\n"
            "  ./lume cloud --model Qwen/Qwen3-Embedding-8B --gpu L40S"
        )
        raise SystemExit(1)
