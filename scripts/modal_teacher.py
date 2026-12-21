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


def resolve_teacher_config(
    model_id: str,
    *,
    max_transcript_chars: int = 2400,
    max_len: int = 768,
    hook_max_len: int = 192,
    layer_frac: float | None = None,
    pooling: str = "auto",
) -> dict[str, Any]:
    """Resolves extraction defaults consistently for payload building, remote encoding, and cache validation."""
    is_emb = "embedding" in model_id.lower()
    eff_pooling = ("last" if is_emb else "prompt_eol") if pooling == "auto" else str(pooling)
    if eff_pooling not in ("last", "prompt_eol", "hybrid"):
        raise ValueError(f"Unsupported pooling={eff_pooling!r} (expected auto|last|prompt_eol|hybrid)")
    eff_layer_frac = (1.0 if is_emb else 0.70) if layer_frac is None else float(layer_frac)
    if not (0.1 <= eff_layer_frac <= 1.0):
        raise ValueError(f"layer_frac must be in [0.1, 1.0], got {eff_layer_frac}")
    return {
        "model_id": model_id,
        "max_transcript_chars": int(max_transcript_chars),
        "max_len": int(max_len),
        "hook_max_len": int(hook_max_len),
        "layer_frac": round(eff_layer_frac, 4),
        "pooling": eff_pooling,
    }


def _check_npz_meta_compatibility(
    npz_path: Path,
    expected_meta: dict[str, Any],
    *,
    force_rebuild: bool = False,
) -> None:
    """Fails loudly if incremental merge would mix vectors from incompatible extraction configs."""
    import json
    import numpy as np

    if force_rebuild or not npz_path.exists():
        return
    z = np.load(npz_path, allow_pickle=False)
    if "meta_json" not in z.files:
        raise ValueError(
            f"Refusing incremental merge into legacy cache {npz_path} (missing meta_json). "
            "Pass --force-rebuild to re-extract with the unified schema."
        )
    raw = z["meta_json"]
    cached = json.loads(str(raw.item() if getattr(raw, "ndim", 0) == 0 else raw[0]))
    keys_to_match = ("model_id", "max_transcript_chars", "max_len", "layer_frac", "pooling")
    diffs = {k: (cached.get(k), expected_meta.get(k)) for k in keys_to_match if cached.get(k) != expected_meta.get(k)}
    if diffs:
        raise ValueError(
            f"Refusing incremental merge into {npz_path}: extraction config mismatch {diffs}. "
            "Pass --force-rebuild to rebuild cleanly."
        )


def build_extraction_payloads(
    include_external: bool = True,
    include_br_left: bool = True,
    *,
    max_transcript_chars: int = 2400,
    pooling: str = "auto",
    model_id: str = "",
) -> list[dict[str, str]]:
    """Builds minimal text-only payloads locally from mature own + BR Left + external transcribed corpora."""
    import json
    from build_phase3_dataset import _clip_card
    from prism_bench import _load_external_transcribed, _load_own_mature
    from storage_guard import PROJECT_ROOT

    eff_pooling = resolve_teacher_config(model_id or "causal", pooling=pooling)["pooling"]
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

    suffix = "\nResumo do potencial viral em uma palavra:" if eff_pooling == "prompt_eol" else ""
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
            + _clip_card(rec, max_transcript_chars=max_transcript_chars)
            + suffix
        )
        hook_prompt = (
            "Analyze the scroll-stopping hook, tension, and curiosity gap of the opening 5 seconds of this short-form clip:\n"
            f"Title: {title}\nOpening 5s: {f5}"
            + suffix
        )
        payloads.append({
            "clip_id": cid,
            "is_own": "1" if rec.get("folder") else "0",
            "full_prompt": full_prompt,
            "hook_prompt": hook_prompt,
        })
    return payloads


def select_hidden_layer(hidden_states: Any, layer_frac: float) -> tuple[int, Any]:
    """Selects intermediate hidden state index (e.g. 0.70L) clamped safely within [1, L]."""
    n_states = len(hidden_states)
    if n_states <= 1 or layer_frac >= 0.9999:
        idx = n_states - 1
    else:
        idx = max(1, min(n_states - 1, round(layer_frac * (n_states - 1))))
    return idx, hidden_states[idx]


def _remote_extract_impl(
    payloads: list[dict[str, str]],
    model_id: str,
    load_4bit: bool,
    batch_size: int,
    extract_hooks_for_all: bool,
    max_transcript_chars: int = 2400,
    max_len: int = 768,
    hook_max_len: int = 192,
    layer_frac: float | None = None,
    pooling: str = "auto",
) -> dict[str, Any]:
    import io
    import json
    import os
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

    os.environ["HF_HOME"] = "/hf-cache"
    cfg = resolve_teacher_config(
        model_id,
        max_transcript_chars=max_transcript_chars,
        max_len=max_len,
        hook_max_len=hook_max_len,
        layer_frac=layer_frac,
        pooling=pooling,
    )
    eff_pooling = cfg["pooling"]
    eff_layer_frac = cfg["layer_frac"]

    t0 = time.perf_counter()
    print(
        f"[modal] GPU={torch.cuda.get_device_name(0)} | loading {model_id} "
        f"(4bit={load_4bit}, pooling={eff_pooling}, layer_frac={eff_layer_frac}, max_len={max_len})...",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left" if eff_pooling in ("last", "prompt_eol") else "right"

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
    chosen_layer_idx: int | None = None

    def _encode_batch(texts: list[str], cur_max_len: int) -> np.ndarray:
        nonlocal chosen_layer_idx
        vecs = []
        dev = next(encoder.parameters()).device
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=cur_max_len)
            enc = {k: v.to(dev) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
            with torch.no_grad():
                out = encoder(**enc, use_cache=False, output_hidden_states=True)
                if getattr(out, "hidden_states", None):
                    l_idx, h_raw = select_hidden_layer(out.hidden_states, eff_layer_frac)
                    chosen_layer_idx = l_idx
                    h = h_raw.float()  # [B, T, D]
                elif hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
                    h = out.last_hidden_state.float()
                else:
                    raise RuntimeError("Encoder returned neither hidden_states nor last_hidden_state")
                mask = enc["attention_mask"].unsqueeze(-1).float()
                if eff_pooling in ("last", "prompt_eol"):
                    if tok.padding_side == "left":
                        v = h[:, -1, :]
                    else:
                        seq_idx = enc["attention_mask"].sum(dim=1) - 1
                        v = h[torch.arange(h.size(0), device=h.device), seq_idx]
                else:
                    # Legacy hybrid mean + last-token pooling
                    mean_v = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                    seq_idx = enc["attention_mask"].sum(dim=1) - 1
                    last_v = h[torch.arange(h.size(0), device=h.device), seq_idx]
                    mean_v = mean_v / mean_v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    last_v = last_v / last_v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    v = 0.5 * (mean_v + last_v)
                v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                vecs.append(v.cpu().numpy().astype(np.float32))
            if (i // batch_size) % 15 == 0:
                print(f"[modal] encoded {min(i + batch_size, len(texts))}/{len(texts)} (len={cur_max_len})", flush=True)
        return np.vstack(vecs)

    clip_ids = np.array([p["clip_id"] for p in payloads])
    full_vecs = _encode_batch([p["full_prompt"] for p in payloads], cur_max_len=cfg["max_len"])

    hook_payloads = payloads if extract_hooks_for_all else [p for p in payloads if p["is_own"] == "1"]
    hook_ids = np.array([p["clip_id"] for p in hook_payloads])
    hook_vecs = _encode_batch([p["hook_prompt"] for p in hook_payloads], cur_max_len=cfg["hook_max_len"])

    meta = {**cfg, "layer_idx": chosen_layer_idx}
    meta_json_arr = np.array(json.dumps(meta, sort_keys=True))

    buf_full = io.BytesIO()
    np.savez_compressed(buf_full, clip_ids=clip_ids, embeddings=full_vecs, meta_json=meta_json_arr)
    buf_hook = io.BytesIO()
    np.savez_compressed(buf_hook, clip_ids=hook_ids, embeddings=hook_vecs, meta_json=meta_json_arr)

    elapsed = round(time.perf_counter() - t0, 1)
    return {
        "model_id": model_id,
        "gpu_name": torch.cuda.get_device_name(0),
        "dim": int(full_vecs.shape[1]),
        "n_full": int(len(clip_ids)),
        "n_hook": int(len(hook_ids)),
        "meta": meta,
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
        max_transcript_chars: int = 2400,
        max_len: int = 768,
        hook_max_len: int = 192,
        layer_frac: float | None = None,
        pooling: str = "auto",
    ) -> dict[str, Any]:
        try:
            return _remote_extract_impl(
                payloads,
                model_id,
                load_4bit,
                batch_size,
                extract_hooks_for_all,
                max_transcript_chars=max_transcript_chars,
                max_len=max_len,
                hook_max_len=hook_max_len,
                layer_frac=layer_frac,
                pooling=pooling,
            )
        finally:
            hf_vol.commit()

    @app.function(gpu="A100-80GB", memory=65536, timeout=1800, volumes={"/hf-cache": hf_vol})
    def extract_a100_80g(
        payloads: list[dict[str, str]],
        model_id: str,
        load_4bit: bool = False,
        batch_size: int = 16,
        extract_hooks_for_all: bool = False,
        max_transcript_chars: int = 2400,
        max_len: int = 768,
        hook_max_len: int = 192,
        layer_frac: float | None = None,
        pooling: str = "auto",
    ) -> dict[str, Any]:
        try:
            return _remote_extract_impl(
                payloads,
                model_id,
                load_4bit,
                batch_size,
                extract_hooks_for_all,
                max_transcript_chars=max_transcript_chars,
                max_len=max_len,
                hook_max_len=hook_max_len,
                layer_frac=layer_frac,
                pooling=pooling,
            )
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
        max_transcript_chars: int = 2400,
        max_len: int = 768,
        hook_max_len: int = 192,
        layer_frac: float = -1.0,
        pooling: str = "auto",
        force_rebuild: bool = False,
        out_prefix: str = "cloud",
    ) -> None:
        import io
        import json
        import numpy as np
        from storage_guard import PROJECT_ROOT

        eff_lf = None if layer_frac < 0 else layer_frac
        cfg = resolve_teacher_config(
            model,
            max_transcript_chars=max_transcript_chars,
            max_len=max_len,
            hook_max_len=hook_max_len,
            layer_frac=eff_lf,
            pooling=pooling,
        )

        slug = model_slug(model)
        data_dir = PROJECT_ROOT / "data"
        full_path = data_dir / f"{out_prefix}_{slug}_embeddings.npz"
        hook_path = data_dir / f"{out_prefix}_{slug}_hook_embeddings.npz"

        existing_full: dict[str, np.ndarray] = {}
        existing_hook: dict[str, np.ndarray] = {}
        if incremental and not force_rebuild:
            _check_npz_meta_compatibility(full_path, cfg, force_rebuild=force_rebuild)
            _check_npz_meta_compatibility(hook_path, cfg, force_rebuild=force_rebuild)
            if full_path.exists():
                z = np.load(full_path, allow_pickle=False)
                existing_full = {str(c): v.astype(np.float32) for c, v in zip(z["clip_ids"], z["embeddings"])}
            if hook_path.exists():
                zh = np.load(hook_path, allow_pickle=False)
                existing_hook = {str(c): v.astype(np.float32) for c, v in zip(zh["clip_ids"], zh["embeddings"])}

        all_payloads = build_extraction_payloads(
            include_external=not own_only,
            max_transcript_chars=cfg["max_transcript_chars"],
            pooling=cfg["pooling"],
            model_id=model,
        )
        if incremental and not force_rebuild and existing_full:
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
            print(f"[lume cloud] Sending {len(payloads)} anonymized text cards to Modal ({gpu}) for {model} (pooling={cfg['pooling']}, layer_frac={cfg['layer_frac']}, max_len={cfg['max_len']})...")

        fn = extract_a100_80g if gpu.upper().startswith("A100") else extract_l40s
        res = fn.remote(
            payloads=payloads,
            model_id=model,
            load_4bit=load_4bit,
            batch_size=batch_size,
            extract_hooks_for_all=hooks_for_all,
            max_transcript_chars=cfg["max_transcript_chars"],
            max_len=cfg["max_len"],
            hook_max_len=cfg["hook_max_len"],
            layer_frac=cfg["layer_frac"],
            pooling=cfg["pooling"],
        )

        if incremental and not force_rebuild and (existing_full or existing_hook):
            new_full_z = np.load(io.BytesIO(res["full_npz_bytes"]), allow_pickle=False)
            for c, v in zip(new_full_z["clip_ids"], new_full_z["embeddings"]):
                existing_full[str(c)] = v.astype(np.float32)
            new_hook_z = np.load(io.BytesIO(res["hook_npz_bytes"]), allow_pickle=False)
            for c, v in zip(new_hook_z["clip_ids"], new_hook_z["embeddings"]):
                existing_hook[str(c)] = v.astype(np.float32)

            f_ids = sorted(existing_full.keys())
            h_ids = sorted(existing_hook.keys())
            meta_json_arr = np.array(json.dumps(res.get("meta") or cfg, sort_keys=True))
            np.savez_compressed(
                full_path,
                clip_ids=np.array(f_ids),
                embeddings=np.stack([existing_full[k] for k in f_ids], axis=0),
                meta_json=meta_json_arr,
            )
            np.savez_compressed(
                hook_path,
                clip_ids=np.array(h_ids),
                embeddings=np.stack([existing_hook[k] for k in h_ids], axis=0),
                meta_json=meta_json_arr,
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
