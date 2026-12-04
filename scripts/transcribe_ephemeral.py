#!/usr/bin/env python3
"""Ephemeral local audio-only ASR transcriber for pending JSONL records (faster-whisper + instant /tmp cleanup).

Storage & safety policy (strictly enforced):
- Runs storage_guard.assert_storage_ok() before starting.
- Downloads ONLY tiny low-bitrate audio (`-f worstaudio`, ~250-500 KB per 60s clip) into `/tmp/clip-ml-tmp/<run_id>/` (RAM).
- Transcribes locally with faster-whisper (zero cloud API spend, zero YouTube timedtext 429).
- Deletes the temporary audio file IMMEDIATELY inside a `finally:` block after each clip, then runs
  `cleanup_media.py` audit guaranteeing 0 residual media files on disk or /tmp.
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from storage_guard import PROJECT_ROOT, assert_storage_ok, managed_tmp_dir, purge_forbidden_media
from stylometry import extract_stylometry


def decode_audio_ffmpeg(audio_path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Decodes any audio/video container to 16 kHz mono float32 PCM in RAM via ffmpeg (avoids PyAV compat issues)."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v", "error",
        "-i", str(audio_path),
        "-f", "f32le",
        "-ac", "1",
        "-ar", str(sample_rate),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=30)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def download_tiny_audio(url: str, vid: str, work_dir: Path) -> Path | None:
    out_tmpl = str(work_dir / f"{vid}.%(ext)s")
    cmd = [
        "yt-dlp",
        "-f", "worstaudio[ext=m4a]/worstaudio/bestaudio",
        "--no-playlist",
        "--no-warnings",
        "--socket-timeout", "20",
        "--max-filesize", "8M",
        "-o", out_tmpl,
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if proc.returncode != 0:
            return None
    except subprocess.TimeoutExpired:
        return None
    files = sorted(glob.glob(str(work_dir / f"{vid}.*")))
    return Path(files[0]) if files else None


def transcribe_audio_file(audio_path: Path, whisper_model, lang: str | None) -> dict:
    audio_pcm = decode_audio_ffmpeg(audio_path, sample_rate=16000)
    if audio_pcm.size < 1600:
        return {"transcript": "", "first_3s_text": "", "first_5s_text": "", "srt_cues_count": 0, "first_cue_start_sec": None, "speech_duration_sec": 0.0}
    segments, info = whisper_model.transcribe(
        audio_pcm,
        language=lang if lang in ("pt", "en") else None,
        beam_size=1,
        vad_filter=True,
    )
    cues: list[tuple[float, float, str]] = []
    for seg in segments:
        txt = (seg.text or "").strip()
        if txt:
            cues.append((float(seg.start), float(seg.end), txt))
    if not cues:
        return {"transcript": "", "first_3s_text": "", "first_5s_text": "", "srt_cues_count": 0, "first_cue_start_sec": None, "speech_duration_sec": 0.0}

    t0 = cues[0][0]
    f3 = " ".join(txt for st, _, txt in cues if st <= 3.2).strip()
    f5 = " ".join(txt for st, _, txt in cues if st <= 5.2).strip()
    speech_dur = sum(max(0.0, en - st) for st, en, _ in cues)
    return {
        "transcript": " ".join(txt for _, _, txt in cues).strip(),
        "first_3s_text": f3,
        "first_5s_text": f5,
        "srt_cues_count": len(cues),
        "first_cue_start_sec": round(t0, 2),
        "speech_duration_sec": round(speech_dur, 2),
        "detected_language": getattr(info, "language", lang),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ephemeral /tmp audio-only faster-whisper backfill (zero media retained).")
    parser.add_argument("jsonl", type=Path, help="Target JSONL (e.g., data/viral_public.jsonl or data/viral_tiktok_public.jsonl).")
    parser.add_argument("--limit", type=int, default=25, help="Max clips to transcribe in this run.")
    parser.add_argument("--model-size", type=str, default="small", help="faster-whisper model size (tiny, base, small).")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--compute-type", type=str, default="int8")
    parser.add_argument("--lang", type=str, default="", help="Force language ('pt' or 'en'); default uses record language.")
    args = parser.parse_args()

    assert_storage_ok()
    from faster_whisper import WhisperModel

    device = args.device
    if device == "auto":
        device = "cpu"
        try:
            import ctypes
            import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0:
                ctypes.CDLL("libcublas.so.12")
                device = "cuda"
        except Exception:
            device = "cpu"

    whisper_model = WhisperModel(args.model_size, device=device, compute_type=args.compute_type, cpu_threads=6)
    records = [json.loads(l) for l in args.jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    done = 0
    failed = 0
    t_start = time.perf_counter()

    with managed_tmp_dir("ephemeral-asr") as work_dir:
        for rec in records:
            if done >= args.limit:
                break
            if (rec.get("stylometry") or {}).get("has_transcript"):
                continue
            url = rec.get("url")
            vid = rec.get("video_id") or rec["clip_id"]
            if not url:
                continue
            lang = args.lang or (rec.get("text") or {}).get("language") or "pt"
            lang = lang[:2].lower() if lang else "pt"

            audio_path = None
            try:
                audio_path = download_tiny_audio(url, vid, work_dir)
                if not audio_path or not audio_path.exists():
                    failed += 1
                    continue
                parsed = transcribe_audio_file(audio_path, whisper_model, lang)
                if len(parsed["transcript"].split()) >= 12:
                    rec["text"].update({
                        "transcript": parsed["transcript"],
                        "transcript_source": f"ephemeral_whisper_{args.model_size}",
                        "first_3s_text": parsed["first_3s_text"],
                        "first_5s_text": parsed["first_5s_text"],
                        "srt_cues_count": parsed["srt_cues_count"],
                        "first_cue_start_sec": parsed["first_cue_start_sec"],
                        "speech_duration_sec": parsed["speech_duration_sec"],
                    })
                    rec["stylometry"] = extract_stylometry(
                        title=rec["text"].get("title", ""),
                        caption=rec["text"].get("description", ""),
                        transcript=parsed["transcript"],
                        duration_sec=rec["duration_sec"],
                        first_3s_text=parsed["first_3s_text"],
                        first_5s_text=parsed["first_5s_text"],
                        first_cue_start_sec=parsed["first_cue_start_sec"],
                        speech_duration_sec=parsed["speech_duration_sec"],
                    )
                    done += 1
                    if done % 5 == 0:
                        args.jsonl.write_text(
                            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                            encoding="utf-8",
                        )
                        print(f"[asr] {done}/{args.limit} transcribed (device={device}, elapsed={time.perf_counter()-t_start:.1f}s)", flush=True)
                else:
                    failed += 1
            finally:
                # Immediately destroy temporary audio file
                for f in glob.glob(str(work_dir / f"{vid}.*")):
                    try:
                        Path(f).unlink()
                    except OSError:
                        pass

    args.jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    cleanup_audit = purge_forbidden_media(dry_run=False)
    print(json.dumps({
        "jsonl": str(args.jsonl),
        "device": device,
        "model_size": args.model_size,
        "transcribed_now": done,
        "failed": failed,
        "total_with_transcript": sum(1 for r in records if (r.get("stylometry") or {}).get("has_transcript")),
        "total_records": len(records),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "cleanup_audit": cleanup_audit,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
