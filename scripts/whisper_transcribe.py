#!/usr/bin/env python3
"""Ephemeral local faster-whisper transcriber for Lume Veio 1.1.

Converts a temporary audio file into a standard WEBVTT (.vtt) file for
captionless YouTube episodes/livestreams, then exits immediately.

Safety & VRAM invariants:
  - Never downloads or stores media itself; caller owns the ephemeral /tmp dir.
  - Auto-selects CUDA int8 only when sufficient free VRAM is available so it
    never collides with the warm Qwen3-4B worker, with automatic CPU int8 fallback.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def fmt_vtt_ts(sec: float) -> str:
    s = max(0.0, float(sec))
    hh = int(s // 3600)
    mm = int((s % 3600) // 60)
    rem = s - (hh * 3600 + mm * 60)
    return f"{hh:02d}:{mm:02d}:{rem:06.3f}"


def pick_device(requested: str, min_free_vram_mb: int = 1200) -> tuple[str, str]:
    req = requested.strip().lower()
    if req == "cpu":
        return "cpu", "int8"
    if req in ("auto", "cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                free_mb = free_b / (1024 * 1024)
                if req == "cuda" or free_mb >= min_free_vram_mb:
                    return "cuda", "int8"
        except Exception:
            pass
    return "cpu", "int8"


def transcribe_to_vtt(
    audio_path: Path,
    out_vtt: Path,
    model_name: str = "small",
    language: str = "pt",
    device: str = "auto",
    beam_size: int = 1,
    offset_sec: float = 0.0,
) -> dict:
    from faster_whisper import WhisperModel

    t0 = time.monotonic()
    dev, ctype = pick_device(device)

    def _run(d: str, ct: str):
        model = WhisperModel(model_name, device=d, compute_type=ct)
        segs, info = model.transcribe(
            str(audio_path),
            language=language or None,
            beam_size=beam_size,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 450},
            condition_on_previous_text=False,
        )
        lines = ["WEBVTT", ""]
        n_segs = 0
        last_end = 0.0
        for seg in segs:
            txt = (seg.text or "").strip()
            if not txt:
                continue
            st = float(seg.start) + offset_sec
            en = float(seg.end) + offset_sec
            if en <= st:
                en = st + 0.4
            lines.append(f"{fmt_vtt_ts(st)} --> {fmt_vtt_ts(en)}")
            lines.append(txt)
            lines.append("")
            n_segs += 1
            last_end = max(last_end, float(seg.end))
        out_vtt.parent.mkdir(parents=True, exist_ok=True)
        out_vtt.write_text("\n".join(lines), encoding="utf-8")
        return n_segs, last_end, getattr(info, "duration", last_end), getattr(info, "language", language)

    used_dev, used_ct = dev, ctype
    try:
        n_segs, last_end, audio_dur, detected_lang = _run(dev, ctype)
    except Exception as exc:
        if dev == "cuda":
            used_dev, used_ct = "cpu", "int8"
            n_segs, last_end, audio_dur, detected_lang = _run("cpu", "int8")
        else:
            raise exc

    elapsed = round(time.monotonic() - t0, 2)
    return {
        "ok": True,
        "out_vtt": str(out_vtt),
        "model": model_name,
        "device": used_dev,
        "compute_type": used_ct,
        "language": detected_lang,
        "segments": n_segs,
        "audio_duration_sec": round(float(audio_dur or last_end or 0.0), 1),
        "offset_sec": round(float(offset_sec), 1),
        "elapsed_sec": elapsed,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Ephemeral local faster-whisper VTT transcriber for Lume Veio.")
    p.add_argument("--audio", type=Path, required=True, help="Path to temporary audio file")
    p.add_argument("--out-vtt", type=Path, required=True, help="Output .vtt transcript path")
    p.add_argument("--model", type=str, default="small", help="faster-whisper model (default: small)")
    p.add_argument("--lang", type=str, default="pt", help="Language code (default: pt)")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--beam-size", type=int, default=1)
    p.add_argument("--offset-sec", type=float, default=0.0, help="Timestamp offset to add if audio is a trimmed slice")
    args = p.parse_args()

    if not args.audio.exists():
        print(json.dumps({"ok": False, "error": f"audio not found: {args.audio}"}))
        return 1
    try:
        res = transcribe_to_vtt(
            audio_path=args.audio,
            out_vtt=args.out_vtt,
            model_name=args.model,
            language=args.lang,
            device=args.device,
            beam_size=args.beam_size,
            offset_sec=args.offset_sec,
        )
        print(json.dumps(res, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
