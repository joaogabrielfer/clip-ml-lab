#!/usr/bin/env python3
"""Modal Viral Edit Playbook Reverse-Engineer (`meta-models/Muse-Glimmer-1.5-30B` ViT-G/14 Video Perception).

Takes dense opening-10s JPEG keyframes (1 fps) + Talhe pacing telemetry + transcript of top viral
short-form commentary clips harvested in `/storage/clip-ml-multimodal-cache/` (or `/storage/clip-ml-posted-media/`)
and uses frozen `meta-models/Muse-Glimmer-1.5-30B` on Modal A100-80GB (reusing `/hf-cache` volume) to
reverse-engineer their exact editing anatomy into our Composable Multi-Track Timeline DSL JSON.

Outputs:
  - `data/viral_edit_playbook.jsonl` (gitignored locally): structured Timeline DSL blueprints + rhetorical
    editing lessons used for (1) RAG Edit Direction and (2) distilling the local 4B Edit Director.

Run:
  .venv/bin/modal run scripts/modal_viral_playbook.py --max-clips 25
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

PROJECT_ROOT = SCRIPTS_DIR.parent
DEFAULT_FEATURES_JSONL = PROJECT_ROOT / "data" / "multimodal_external_features.jsonl"
DEFAULT_OWN_FEATURES_JSONL = PROJECT_ROOT / "data" / "multimodal_own_features.jsonl"
DEFAULT_PLAYBOOK_OUT = PROJECT_ROOT / "data" / "viral_edit_playbook.jsonl"
DEFAULT_VISION_EMB_OUT = PROJECT_ROOT / "data" / "cloud_muse-glimmer-1-5-30b_vision_embeddings.npz"

REVERSE_ENGINEER_PROMPT = """You are an elite short-form video editor (TikTok / Reels / Shorts) reverse-engineering a high-performing viral clip.
You are shown 1-fps keyframes of the opening seconds (`Time: 0s`, `1s`, `2s`, ...) plus its real edit telemetry.

Analyze HOW this specific clip was edited to hold attention and reply with ONE valid JSON object containing these exact 8 keys (filled with concrete observations from THESE frames — never repeat placeholder text):
- hook_mechanism: one of cold_mid_sentence, provocative_question, confrontation, stat_shock, humor_contrast, visual_pattern_interrupt
- pacing_style: one of rapid_punch_in, calm_authority, debate_ping_pong, dynamic_zoom_story
- camera_moves: array of objects with t_sec (number), mode (speaker_closeup, wide, split_2cam, punch_in, slow_push, or freeze_frame), and why (brief factual reason from the frames)
- audio_rhythm_cues: array of objects with t_sec (number), op (j_cut, l_cut, silence_drop, emphasis_burst, or music_bed), and why
- graphic_overlays: array of objects with t_sec (number), type (headline_card, stat_callout, quote_highlight, source_badge, or word_pop), placement (top_safe, center_safe, or lower_safe), and text_pattern
- caption_style: one of bold_word_pop, clean_two_line, high_contrast_box, minimal
- why_it_worked_editorially: 2 concise factual sentences explaining the transferable editing technique in this clip
- reusable_rule_for_4b_editor: 1 concrete actionable rule a local 4B editor can copy

Output ONLY the single JSON object with no markdown fences and no extra commentary."""


def load_viral_frame_payloads(
    features_jsonl: Path = DEFAULT_FEATURES_JSONL,
    *,
    max_clips: int = 25,
    existing_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    if not features_jsonl.exists():
        return []
    rows = []
    skip = existing_ids or set()
    for ln in features_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        cid = str(r.get("clip_id") or "")
        if not r.get("ok") or not cid or cid in skip:
            continue
        if r.get("contrast_role") != "viral_top":
            continue
        fpaths = [Path(p) for p in (r.get("frame_paths") or []) if Path(p).exists()]
        if len(fpaths) < 4:
            continue
        rows.append((int(r.get("views") or 0), r, fpaths[:8]))

    rows.sort(key=lambda x: x[0], reverse=True)
    payloads: list[dict[str, Any]] = []
    for views, r, fpaths in rows[:max_clips]:
        frame_bytes = [fp.read_bytes() for fp in fpaths]
        tm = r.get("talhe_metrics") or {}
        tp = r.get("talhe_prosody") or {}
        summary_txt = (
            f"Views: {views:,} | Channel: {r.get('channel')} | Platform: {r.get('platform')}\n"
            f"Duration: {tm.get('duration_sec')}s | Visual cuts/min: {tm.get('visual_changes_per_min')} | "
            f"Longest static shot: {tm.get('longest_static_shot_sec')}s | Opening 3s silence: {tm.get('opening_3s_silence_ratio')}\n"
            f"Opening energy boost dB: {tm.get('opening_energy_boost_db')} | Prosody: {json.dumps(tp, ensure_ascii=False)[:220]}\n"
            f"Title: {str(r.get('title') or '')[:140]}"
        )
        payloads.append({
            "clip_id": str(r["clip_id"]),
            "channel": str(r.get("channel") or ""),
            "views": views,
            "summary_txt": summary_txt,
            "frame_jpegs": frame_bytes,
        })
    return payloads


def _is_schema_placeholder(obj: dict[str, Any]) -> bool:
    """Reject template-echo outputs containing pipe-delimited enum lists or placeholder strings."""
    hm = str(obj.get("hook_mechanism") or "")
    ps = str(obj.get("pacing_style") or "")
    why = str(obj.get("why_it_worked_editorially") or "").lower()
    if "|" in hm or "|" in ps:
        return True
    if "2 concise" in why or "transferable editing technique" in why:
        return True
    return False


def extract_timeline_json(raw_text: str) -> dict[str, Any] | None:
    """Robustly extract the Timeline DSL JSON object even if the model emits
    thinking text, markdown fences, stray `{}` markers, or multiple blocks."""
    text = (raw_text or "").strip()
    if not text:
        return None
    decoder = json.JSONDecoder()
    candidates: list[tuple[int, dict[str, Any]]] = []
    pos = 0
    while True:
        idx = text.find("{", pos)
        if idx < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, idx)
            if isinstance(obj, dict) and obj and not _is_schema_placeholder(obj):
                candidates.append((idx, obj))
            pos = max(idx + 1, end)
        except json.JSONDecodeError:
            pos = idx + 1
    if not candidates:
        return None
    # Prefer the block with the most schema keys; break ties by LAST occurrence (post-reasoning answer)
    schema_keys = {"hook_mechanism", "pacing_style", "camera_moves", "why_it_worked_editorially"}
    candidates.sort(key=lambda pair: (len(schema_keys.intersection(pair[1].keys())), len(pair[1]), pair[0]), reverse=True)
    return candidates[0][1]


def load_vision_embed_payloads(
    jsonl_paths: list[Path],
    *,
    existing_ids: set[str] | None = None,
    max_frames_per_clip: int = 6,
) -> list[dict[str, Any]]:
    """Loads compact opening-10s keyframes for frozen ViT-G/14 visual embedding extraction."""
    skip = existing_ids or set()
    seen: set[str] = set()
    payloads: list[dict[str, Any]] = []
    for jp in jsonl_paths:
        if not jp.exists():
            continue
        for ln in jp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            cid = str(r.get("clip_id") or "").strip()
            if not r.get("ok") or not cid or cid in skip or cid in seen:
                continue
            fpaths = [Path(p) for p in (r.get("frame_paths") or []) if Path(p).exists()]
            if len(fpaths) < 2:
                continue
            # Evenly sample up to max_frames_per_clip across opening 10s
            if len(fpaths) > max_frames_per_clip:
                step = (len(fpaths) - 1) / max(1, max_frames_per_clip - 1)
                fpaths = [fpaths[int(round(i * step))] for i in range(max_frames_per_clip)]
            seen.add(cid)
            payloads.append({
                "clip_id": cid,
                "source_type": str(r.get("source_type") or "external_br_left"),
                "frame_jpegs": [fp.read_bytes() for fp in fpaths],
            })
    return payloads


def _extract_vision_embeddings_remote(
    model: Any,
    processor: Any,
    vision_payloads: list[dict[str, Any]],
    batch_images: int = 24,
) -> dict[str, Any]:
    """Forward-only frozen ViT-G/14 visual embeddings: mean_vec + temporal_delta_vec per clip."""
    import io
    import numpy as np
    import torch
    from PIL import Image

    if not vision_payloads:
        return {"clip_ids": [], "source_types": [], "mean_vecs": [], "delta_vecs": [], "dim": 0}

    t0 = time.perf_counter()
    # Flatten all images with clip spans so ViT runs at full batched GPU throughput
    flat_imgs: list[Any] = []
    spans: list[tuple[int, int, str, str]] = []
    for item in vision_payloads:
        start = len(flat_imgs)
        for b in item["frame_jpegs"]:
            try:
                flat_imgs.append(Image.open(io.BytesIO(b)).convert("RGB"))
            except Exception:
                continue
        end = len(flat_imgs)
        if end > start:
            spans.append((start, end, item["clip_id"], item["source_type"]))

    print(f"[modal-vision] Extracting ViT-G/14 embeddings for {len(spans)} clips ({len(flat_imgs)} frames)...", flush=True)
    img_proc = getattr(processor, "image_processor", processor)
    vision_device = next(model.parameters()).device

    def _pool_tensor_or_seq(x: Any) -> torch.Tensor:
        if isinstance(x, (list, tuple)):
            vecs = []
            for t in x:
                tf = t.float()
                while tf.ndim > 1:
                    tf = tf.mean(dim=0)
                vecs.append(tf)
            return torch.stack(vecs, dim=0)
        tf = x.float()
        if tf.ndim == 3:
            return tf.mean(dim=1)
        if tf.ndim > 3:
            return tf.mean(dim=tuple(range(1, tf.ndim - 1)))
        return tf

    def _encode_batch(pil_batch: list[Any]) -> np.ndarray:
        vis_in = img_proc(images=pil_batch, return_tensors="pt")
        vis_in = {k: v.to(vision_device) if hasattr(v, "to") else v for k, v in vis_in.items()}
        with torch.no_grad():
            if hasattr(model, "get_image_features"):
                out = model.get_image_features(**{k: v for k, v in vis_in.items() if k in ("pixel_values", "image_grid_thw", "pixel_attention_mask", "spatial_shapes")})
                if hasattr(out, "pooler_output") and out.pooler_output is not None:
                    pooled = _pool_tensor_or_seq(out.pooler_output)
                elif hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
                    pooled = _pool_tensor_or_seq(out.last_hidden_state)
                else:
                    pooled = _pool_tensor_or_seq(out)
            else:
                vt = getattr(getattr(model, "model", model), "vision_tower", None) or getattr(model, "vision_tower", None)
                if vt is None:
                    raise RuntimeError("No get_image_features or vision_tower found on model")
                vout = vt(**vis_in)
                hs = vout.last_hidden_state if hasattr(vout, "last_hidden_state") else vout[0]
                pooled = _pool_tensor_or_seq(hs)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
        return pooled.cpu().numpy().astype(np.float32)

    all_frame_vecs: list[np.ndarray] = []
    for i in range(0, len(flat_imgs), batch_images):
        all_frame_vecs.append(_encode_batch(flat_imgs[i : i + batch_images]))
        if ((i // batch_images) + 1) % 8 == 0:
            print(f"[modal-vision] encoded {min(i + batch_images, len(flat_imgs))}/{len(flat_imgs)} frames ({time.perf_counter()-t0:.1f}s)", flush=True)

    frame_mat = np.vstack(all_frame_vecs) if all_frame_vecs else np.zeros((0, 0), dtype=np.float32)
    clip_ids: list[str] = []
    source_types: list[str] = []
    mean_vecs: list[np.ndarray] = []
    delta_vecs: list[np.ndarray] = []
    for st, en, cid, stype in spans:
        sub = frame_mat[st:en]
        m_v = sub.mean(axis=0)
        m_n = float(np.linalg.norm(m_v))
        if m_n > 1e-8:
            m_v = m_v / m_n
        if len(sub) >= 2:
            d_v = np.abs(sub[1:] - sub[:-1]).mean(axis=0)
            d_n = float(np.linalg.norm(d_v))
            if d_n > 1e-8:
                d_v = d_v / d_n
        else:
            d_v = np.zeros_like(m_v)
        clip_ids.append(cid)
        source_types.append(stype)
        mean_vecs.append(m_v.astype(np.float16))
        delta_vecs.append(d_v.astype(np.float16))

    dim = int(frame_mat.shape[1]) if frame_mat.ndim == 2 else 0
    print(f"[modal-vision] DONE {len(clip_ids)} clips (dim={dim}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        "clip_ids": clip_ids,
        "source_types": source_types,
        "mean_vecs": np.vstack(mean_vecs).astype(np.float16) if mean_vecs else np.zeros((0, 0), dtype=np.float16),
        "delta_vecs": np.vstack(delta_vecs).astype(np.float16) if delta_vecs else np.zeros((0, 0), dtype=np.float16),
        "dim": dim,
    }


def _remote_playbook_only_impl(
    payloads: list[dict[str, Any]],
    model_id: str,
) -> list[dict[str, Any]]:
    """Fast, non-reasoning VLM Timeline DSL reverse-engineer (e.g. Qwen2.5-VL-7B-Instruct, ~2-3s/clip)."""
    import io
    import os
    os.environ["HF_HOME"] = "/hf-cache"
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.perf_counter()
    print(f"[modal-playbook] Loading {model_id} on {torch.cuda.get_device_name(0)}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        device_map="auto",
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()
    print(f"[modal-playbook] Loaded in {time.perf_counter()-t0:.1f}s. Reverse-engineering {len(payloads)} viral clips...", flush=True)

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(payloads):
        imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in item["frame_jpegs"]]
        content: list[dict[str, Any]] = []
        for s_idx, img in enumerate(imgs):
            content.append({"type": "text", "text": f"Time: {s_idx}s"})
            content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": f"\nCLIP TELEMETRY:\n{item['summary_txt']}\n\n{REVERSE_ENGINEER_PROMPT}"})

        messages = [{"role": "user", "content": content}]
        try:
            text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text_prompt], images=imgs, padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **inputs,
                    max_new_tokens=550,
                    do_sample=False,
                )
            prompt_len = inputs["input_ids"].shape[1]
            raw_out = processor.decode(gen[0][prompt_len:], skip_special_tokens=True).strip()
            parsed = extract_timeline_json(raw_out)
            ok = isinstance(parsed, dict) and ("hook_mechanism" in parsed or "pacing_style" in parsed)
            rec: dict[str, Any] = {
                "clip_id": item["clip_id"],
                "channel": item["channel"],
                "views": item["views"],
                "teacher_model": model_id,
                "ok": ok,
                "timeline_dsl": parsed if parsed is not None else {},
            }
            if not ok:
                rec["raw_preview"] = raw_out[:600]
            results.append(rec)
        except Exception as exc:
            results.append({
                "clip_id": item["clip_id"],
                "channel": item["channel"],
                "views": item["views"],
                "teacher_model": model_id,
                "ok": False,
                "error": str(exc)[:240],
            })
        if (idx + 1) % 5 == 0 or idx + 1 == len(payloads):
            print(f"[modal-playbook] analyzed {idx+1}/{len(payloads)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return results


def _remote_reverse_engineer_impl(
    payloads: list[dict[str, Any]],
    vision_payloads: list[dict[str, Any]],
    model_id: str,
) -> dict[str, Any]:
    import io
    import os
    os.environ["HF_HOME"] = "/hf-cache"
    import torch
    from PIL import Image
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    t0 = time.perf_counter()
    print(f"[modal-playbook] Loading {model_id} on {torch.cuda.get_device_name(0)}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        device_map="auto",
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()
    print(f"[modal-playbook] Loaded in {time.perf_counter()-t0:.1f}s.", flush=True)

    vision_out = _extract_vision_embeddings_remote(model, processor, vision_payloads)

    print(f"[modal-playbook] Reverse-engineering {len(payloads)} viral clips...", flush=True)
    results: list[dict[str, Any]] = []
    soft_budget_sec = 1600.0
    for idx, item in enumerate(payloads):
        if time.perf_counter() - t0 > soft_budget_sec:
            print(f"[modal-playbook] Reached soft budget ({soft_budget_sec:.0f}s) at {idx}/{len(payloads)}; returning completed items safely.", flush=True)
            break
        imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in item["frame_jpegs"]]
        content: list[dict[str, Any]] = []
        for s_idx, img in enumerate(imgs):
            content.append({"type": "text", "text": f"Time: {s_idx}s"})
            content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": f"\nCLIP TELEMETRY:\n{item['summary_txt']}\n\n{REVERSE_ENGINEER_PROMPT}"})

        messages = [{"role": "user", "content": content}]
        try:
            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **inputs,
                    max_new_tokens=700,
                    do_sample=False,
                )
            prompt_len = inputs["input_ids"].shape[1]
            raw_out = processor.decode(gen[0][prompt_len:], skip_special_tokens=True).strip()
            parsed = extract_timeline_json(raw_out)
            ok = isinstance(parsed, dict) and ("hook_mechanism" in parsed or "pacing_style" in parsed)
            rec: dict[str, Any] = {
                "clip_id": item["clip_id"],
                "channel": item["channel"],
                "views": item["views"],
                "teacher_model": model_id,
                "ok": ok,
                "timeline_dsl": parsed if parsed is not None else {},
            }
            if not ok:
                rec["raw_preview"] = raw_out[:600]
            results.append(rec)
        except Exception as exc:
            results.append({
                "clip_id": item["clip_id"],
                "channel": item["channel"],
                "views": item["views"],
                "teacher_model": model_id,
                "ok": False,
                "error": str(exc)[:240],
            })
        if (idx + 1) % 5 == 0 or idx + 1 == len(payloads):
            print(f"[modal-playbook] analyzed {idx+1}/{len(payloads)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return {"playbook_results": results, "vision_embeddings": vision_out}


try:
    import modal

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.5.0",
            "torchvision",
            "transformers>=5.15.0",
            "accelerate>=1.0.0",
            "huggingface_hub>=0.30.0",
            "pillow",
            "numpy>=1.26.0",
            "sentencepiece",
            "safetensors",
            "einops",
            "tiktoken",
            "hf_xet",
        )
        .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/hf-cache"})
    )
    hf_vol = modal.Volume.from_name("lume-hf-cache", create_if_missing=True)
    app = modal.App("lume-viral-playbook", image=image)

    @app.function(gpu="A100-80GB", memory=65536, timeout=2400, volumes={"/hf-cache": hf_vol})
    def reverse_engineer_a100(
        payloads: list[dict[str, Any]],
        vision_payloads: list[dict[str, Any]],
        model_id: str,
    ) -> dict[str, Any]:
        try:
            return _remote_reverse_engineer_impl(payloads, vision_payloads, model_id)
        finally:
            hf_vol.commit()

    @app.function(gpu="A100-40GB", memory=32768, timeout=900, volumes={"/hf-cache": hf_vol})
    def playbook_vlm_a100(
        payloads: list[dict[str, Any]],
        model_id: str,
    ) -> list[dict[str, Any]]:
        try:
            return _remote_playbook_only_impl(payloads, model_id)
        finally:
            hf_vol.commit()

    @app.local_entrypoint()
    def main(
        model: str = "meta-models/Muse-Glimmer-1.5-30B",
        playbook_model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        max_clips: int = 25,
        vision_embed: bool = True,
    ) -> None:
        import numpy as np

        existing_ok: dict[str, dict[str, Any]] = {}
        if DEFAULT_PLAYBOOK_OUT.exists():
            for ln in DEFAULT_PLAYBOOK_OUT.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                    if r.get("ok") and r.get("clip_id"):
                        existing_ok[str(r["clip_id"])] = r
                except json.JSONDecodeError:
                    continue

        existing_vis_ids: set[str] = set()
        prev_vis: dict[str, Any] | None = None
        if vision_embed and DEFAULT_VISION_EMB_OUT.exists():
            try:
                npz = np.load(DEFAULT_VISION_EMB_OUT, allow_pickle=False)
                prev_ids = [str(x) for x in npz["clip_ids"].tolist()]
                existing_vis_ids = set(prev_ids)
                prev_vis = {
                    "clip_ids": prev_ids,
                    "source_types": [str(x) for x in npz["source_types"].tolist()],
                    "mean_vecs": npz["mean_embeddings"],
                    "delta_vecs": npz["delta_embeddings"],
                }
            except Exception:
                prev_vis = None

        payloads = (
            load_viral_frame_payloads(DEFAULT_FEATURES_JSONL, max_clips=max_clips, existing_ids=set(existing_ok.keys()))
            if max_clips > 0
            else []
        )
        vision_payloads = (
            load_vision_embed_payloads(
                [DEFAULT_OWN_FEATURES_JSONL, DEFAULT_FEATURES_JSONL],
                existing_ids=existing_vis_ids,
                max_frames_per_clip=6,
            )
            if vision_embed
            else []
        )
        if not payloads and not vision_payloads:
            print("[modal-playbook] Nothing new to process (all vision embeddings & playbooks cached).")
            return

        t0 = time.perf_counter()
        results: list[dict[str, Any]] = []
        vis_res: dict[str, Any] = {}

        if vision_payloads:
            print(f"[modal-vision] Sending {len(vision_payloads)} clips for ViT-G/14 vision embeddings ({model})...")
            out = reverse_engineer_a100.remote([], vision_payloads, model)
            vis_res = out.get("vision_embeddings") or {}

        if payloads:
            print(f"[modal-playbook] Sending {len(payloads)} top viral clips for Timeline DSL reverse-engineering ({playbook_model})...")
            results = playbook_vlm_a100.remote(payloads, playbook_model)

        # Save merged vision embeddings
        new_vids = list(vis_res.get("clip_ids") or [])
        if new_vids:
            all_ids = (prev_vis["clip_ids"] if prev_vis else []) + new_vids
            all_types = (prev_vis["source_types"] if prev_vis else []) + list(vis_res["source_types"])
            m_new = np.asarray(vis_res["mean_vecs"], dtype=np.float16)
            d_new = np.asarray(vis_res["delta_vecs"], dtype=np.float16)
            m_all = np.vstack([prev_vis["mean_vecs"], m_new]) if prev_vis and len(prev_vis["clip_ids"]) else m_new
            d_all = np.vstack([prev_vis["delta_vecs"], d_new]) if prev_vis and len(prev_vis["clip_ids"]) else d_new
            DEFAULT_VISION_EMB_OUT.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                DEFAULT_VISION_EMB_OUT,
                clip_ids=np.array(all_ids, dtype=object),
                source_types=np.array(all_types, dtype=object),
                mean_embeddings=m_all,
                delta_embeddings=d_all,
            )
            print(
                f"[modal-vision] Saved {len(all_ids)} total clip vision embeddings "
                f"(dim={m_all.shape[1]}, +{len(new_vids)} new) -> {DEFAULT_VISION_EMB_OUT}"
            )

        ok_cnt = 0
        for r in results:
            if r.get("ok") and r.get("clip_id"):
                ok_cnt += 1
                existing_ok[str(r["clip_id"])] = r
        if results:
            DEFAULT_PLAYBOOK_OUT.parent.mkdir(parents=True, exist_ok=True)
            failed_new = [r for r in results if not r.get("ok")]
            with DEFAULT_PLAYBOOK_OUT.open("w", encoding="utf-8") as fh:
                for r in existing_ok.values():
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                for r in failed_new:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(
            f"[modal-playbook] DONE in {time.perf_counter()-t0:.1f}s -> "
            f"{ok_cnt}/{len(results)} Timeline DSLs + {len(new_vids)} ViT-G/14 vision embeddings saved."
        )

except ImportError:
    pass
