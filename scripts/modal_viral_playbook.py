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
DEFAULT_PLAYBOOK_OUT = PROJECT_ROOT / "data" / "viral_edit_playbook.jsonl"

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


def _remote_reverse_engineer_impl(payloads: list[dict[str, Any]], model_id: str) -> list[dict[str, Any]]:
    import io
    import os
    import torch
    from PIL import Image
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    os.environ["HF_HOME"] = "/hf-cache"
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
    print(f"[modal-playbook] Loaded in {time.perf_counter()-t0:.1f}s. Analyzing {len(payloads)} viral clips...", flush=True)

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
                    max_new_tokens=1400,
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
        .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    )
    hf_vol = modal.Volume.from_name("lume-hf-cache", create_if_missing=True)
    app = modal.App("lume-viral-playbook", image=image)

    @app.function(gpu="A100-80GB", memory=65536, timeout=1800, volumes={"/hf-cache": hf_vol})
    def reverse_engineer_a100(payloads: list[dict[str, Any]], model_id: str) -> list[dict[str, Any]]:
        try:
            return _remote_reverse_engineer_impl(payloads, model_id)
        finally:
            hf_vol.commit()

    @app.local_entrypoint()
    def main(
        model: str = "meta-models/Muse-Glimmer-1.5-30B",
        max_clips: int = 20,
    ) -> None:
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

        payloads = load_viral_frame_payloads(
            DEFAULT_FEATURES_JSONL, max_clips=max_clips, existing_ids=set(existing_ok.keys())
        )
        if not payloads:
            print("[modal-playbook] No new viral clips with keyframes found. Run scripts/harvest_multimodal_corpus.py first.")
            return
        print(f"[modal-playbook] Sending {len(payloads)} top viral clips (8 frames each) to Modal A100-80GB ({model})...")
        t0 = time.perf_counter()
        results = reverse_engineer_a100.remote(payloads, model)
        ok_cnt = 0
        for r in results:
            if r.get("ok") and r.get("clip_id"):
                ok_cnt += 1
                existing_ok[str(r["clip_id"])] = r
        DEFAULT_PLAYBOOK_OUT.parent.mkdir(parents=True, exist_ok=True)
        # Write clean deduplicated ok rows + any newly failed rows for diagnostics
        failed_new = [r for r in results if not r.get("ok")]
        with DEFAULT_PLAYBOOK_OUT.open("w", encoding="utf-8") as fh:
            for r in existing_ok.values():
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            for r in failed_new:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[modal-playbook] DONE in {time.perf_counter()-t0:.1f}s -> {ok_cnt}/{len(results)} parsed Timeline DSLs saved to {DEFAULT_PLAYBOOK_OUT}")

except ImportError:
    pass
