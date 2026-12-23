#!/usr/bin/env python3
"""Ephemeral local audio-only ASR transcriber for pending JSONL records (faster-whisper + instant /tmp cleanup).

Storage & safety policy (strictly enforced):
- Runs storage_guard.assert_storage_ok() before starting.
- Downloads ONLY tiny low-bitrate audio (original-language track, ~250-500 KB per 60s clip) into `/tmp/clip-ml-tmp/<run_id>/` (RAM).
- Decodes to 16 kHz mono float32 PCM in RAM via ffmpeg and deletes the temporary audio file IMMEDIATELY inside a `finally:` block.
- Prefetches audio concurrently across worker threads while the GPU/CPU Whisper model transcribes continuously.
- Runs `cleanup_media.py` audit at exit guaranteeing 0 residual media files on disk or /tmp.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from storage_guard import assert_storage_ok, managed_tmp_dir, purge_forbidden_media
from stylometry import extract_stylometry

# Smallest audio-only track in the ORIGINAL language. `worstaudio` must never be used: yt-dlp ranks language first,
# so on auto-dubbed YouTube videos the "worst" track is always an AI dub, never the real speaker.
ORIGINAL_AUDIO_ARGS = ("-f", "ba[ext=m4a]/ba", "-S", "lang,+size,+br")


def preload_venv_cuda_libs() -> bool:
    """Preloads pip-installed NVIDIA cuBLAS/cuDNN shared libraries from the active venv if present."""
    site_dirs = [Path(p) for p in sys.path if "site-packages" in p]
    loaded_cublas = False
    for sd in site_dirs:
        nvidia_dir = sd / "nvidia"
        if not nvidia_dir.exists():
            continue
        for pattern in ("cublas/lib/libcublas*.so.12", "cudnn/lib/libcudnn*.so.9", "cuda_runtime/lib/libcudart.so.12"):
            for lib in sorted(nvidia_dir.glob(pattern)):
                try:
                    ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                    if "libcublas.so.12" in lib.name:
                        loaded_cublas = True
                except OSError:
                    continue
    if not loaded_cublas:
        try:
            ctypes.CDLL("libcublas.so.12", mode=ctypes.RTLD_GLOBAL)
            loaded_cublas = True
        except OSError:
            pass
    return loaded_cublas


def decode_audio_ffmpeg(audio_path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Decodes any audio/video container to 16 kHz mono float32 PCM in RAM via ffmpeg."""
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
        *ORIGINAL_AUDIO_ARGS,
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


def fetch_pcm_ephemeral(url: str, vid: str, work_dir: Path) -> np.ndarray:
    """Downloads tiny audio into /tmp, decodes to PCM in RAM, and destroys the temp file immediately."""
    try:
        audio_path = download_tiny_audio(url, vid, work_dir)
        if not audio_path or not audio_path.exists():
            return np.zeros(0, dtype=np.float32)
        return decode_audio_ffmpeg(audio_path, sample_rate=16000)
    except Exception:
        return np.zeros(0, dtype=np.float32)
    finally:
        for f in glob.glob(str(work_dir / f"{vid}.*")):
            try:
                Path(f).unlink()
            except OSError:
                pass


def extract_acoustic_features(audio_pcm: np.ndarray, sample_rate: int = 16000) -> dict:
    """Computes zero-retention acoustic delivery features directly from RAM PCM before deletion."""
    if audio_pcm.size < sample_rate:
        return {}
    frame_len = int(sample_rate * 0.05)  # 50 ms frames
    n_frames = audio_pcm.size // frame_len
    if n_frames < 10:
        return {}
    frames = audio_pcm[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    p10, p50, p90 = np.percentile(db, [10, 50, 90])
    active_thresh = max(p10 + 6.0, p50 - 12.0, -45.0)
    active_mask = db >= active_thresh

    # Opening 0-3s window (60 frames @ 50ms)
    open_frames = min(n_frames, int(3.0 / 0.05))
    open_db = db[:open_frames]
    open_active = active_mask[:open_frames]

    # Count distinct high-energy vocal emphasis bursts (> p90 - 2 dB, separated by >= 0.4s)
    burst_thresh = p90 - 2.0
    bursts = 0
    cooldown = 0
    for val in db:
        if cooldown > 0:
            cooldown -= 1
            continue
        if val >= burst_thresh and val > active_thresh + 4.0:
            bursts += 1
            cooldown = 8  # 400 ms min spacing

    dur_min = max((n_frames * 0.05) / 60.0, 1e-3)
    overall_rms_db = float(np.mean(db[active_mask])) if np.any(active_mask) else float(p50)
    opening_rms_db = float(np.mean(open_db[open_active])) if np.any(open_active) else float(np.mean(open_db))

    return {
        "opening_3s_silence_ratio": round(float(1.0 - np.mean(open_active)), 4),
        "opening_3s_rms_db": round(opening_rms_db, 2),
        "overall_rms_db": round(overall_rms_db, 2),
        "opening_energy_boost_db": round(opening_rms_db - overall_rms_db, 2),
        "energy_dynamic_range_db": round(float(p90 - p10), 2),
        "peak_energy_bursts_per_min": round(bursts / dur_min, 2),
        "speech_activity_ratio": round(float(np.mean(active_mask)), 4),
    }


def transcribe_pcm(audio_pcm: np.ndarray, whisper_model, lang: str | None) -> dict:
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


def select_pending_records(
    records: list[dict],
    *,
    limit: int = 25,
    max_attempts: int = 3,
    retry_failed: bool = False,
) -> list[dict]:
    """Selects untranscribed records prioritizing newest clips with fewest prior failed attempts.

    Prevents oldest permanently-failing/geo-blocked clips from starving newly collected clips.
    """
    candidates: list[tuple[int, int, dict]] = []
    for idx, r in enumerate(records):
        if ((r.get("text") or {}).get("transcript") or "").strip():
            continue
        if not r.get("url"):
            continue
        attempts = int(r.get("asr_attempts") or 0)
        if not retry_failed and attempts >= max_attempts:
            continue
        candidates.append((attempts, -idx, r))
    candidates.sort(key=lambda item: (item[0], item[1]))
    selected = [item[2] for item in candidates]
    return selected[:limit] if limit > 0 else selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Ephemeral /tmp audio-only faster-whisper backfill (zero media retained).")
    parser.add_argument("jsonl", type=Path, help="Target JSONL (e.g., data/viral_public.jsonl or data/viral_tiktok_public.jsonl).")
    parser.add_argument("--limit", type=int, default=25, help="Max clips to transcribe in this run (0 = all pending).")
    parser.add_argument("--max-attempts", type=int, default=3, help="Skip clips that already failed ASR this many times.")
    parser.add_argument("--retry-failed", action="store_true", help="Include clips that reached --max-attempts.")
    parser.add_argument("--model-size", type=str, default="small", help="faster-whisper model size (tiny, base, small).")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--compute-type", type=str, default="auto", help="auto (float16 on cuda, int8 on cpu), float16, int8_float16, int8.")
    parser.add_argument("--lang", type=str, default="", help="Force language ('pt' or 'en'); default uses record language.")
    parser.add_argument("--prefetch", type=int, default=4, help="Concurrent audio download/decode prefetch workers.")
    parser.add_argument("--checkpoint-every", type=int, default=15, help="Write JSONL checkpoint every N transcribed clips.")
    args = parser.parse_args()

    assert_storage_ok()
    preload_venv_cuda_libs()
    from faster_whisper import WhisperModel

    device = args.device
    if device == "auto":
        device = "cpu"
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0 and preload_venv_cuda_libs():
                device = "cuda"
        except Exception:
            device = "cpu"

    compute_type = args.compute_type
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"

    try:
        whisper_model = WhisperModel(args.model_size, device=device, compute_type=compute_type, cpu_threads=6)
    except Exception:
        device = "cpu"
        compute_type = "int8"
        whisper_model = WhisperModel(args.model_size, device=device, compute_type=compute_type, cpu_threads=6)

    records = [json.loads(l) for l in args.jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    pending = select_pending_records(
        records,
        limit=args.limit,
        max_attempts=args.max_attempts,
        retry_failed=args.retry_failed,
    )

    done = 0
    failed = 0
    t_start = time.perf_counter()

    with managed_tmp_dir("ephemeral-asr") as work_dir:
        workers = max(1, min(args.prefetch, 6))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # Rolling bounded window so at most (workers * 2) PCM arrays sit in RAM
            in_flight: list[tuple[dict, object]] = []
            idx = 0
            window = workers * 2

            while idx < len(pending) or in_flight:
                while idx < len(pending) and len(in_flight) < window:
                    rec = pending[idx]
                    idx += 1
                    vid = str(rec.get("video_id") or rec["clip_id"]).replace("/", "_")
                    fut = pool.submit(fetch_pcm_ephemeral, rec["url"], vid, work_dir)
                    in_flight.append((rec, fut))

                rec, fut = in_flight.pop(0)
                audio_pcm = fut.result()
                if audio_pcm.size < 1600:
                    rec["asr_attempts"] = int(rec.get("asr_attempts") or 0) + 1
                    rec["asr_last_error"] = "empty_audio"
                    failed += 1
                    continue

                lang = args.lang or (rec.get("text") or {}).get("language") or "pt"
                lang = lang[:2].lower() if lang else "pt"
                try:
                    parsed = transcribe_pcm(audio_pcm, whisper_model, lang)
                except Exception as exc:
                    rec["asr_attempts"] = int(rec.get("asr_attempts") or 0) + 1
                    rec["asr_last_error"] = f"whisper_error:{type(exc).__name__}"
                    failed += 1
                    continue

                if len(parsed["transcript"].split()) >= 10:
                    rec.pop("asr_last_error", None)
                    rec["acoustics"] = extract_acoustic_features(audio_pcm, sample_rate=16000)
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
                    if done % args.checkpoint_every == 0:
                        args.jsonl.write_text(
                            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                            encoding="utf-8",
                        )
                        rate = done / max(time.perf_counter() - t_start, 0.1)
                        print(
                            f"[asr] {done}/{len(pending)} done (failed={failed}, device={device}/{compute_type}, "
                            f"{rate:.2f} clips/s, elapsed={time.perf_counter()-t_start:.1f}s)",
                            flush=True,
                        )
                else:
                    rec["asr_attempts"] = int(rec.get("asr_attempts") or 0) + 1
                    rec["asr_last_error"] = "too_few_words"
                    failed += 1

    args.jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    cleanup_audit = purge_forbidden_media(dry_run=False)
    print(json.dumps({
        "jsonl": str(args.jsonl),
        "device": device,
        "compute_type": compute_type,
        "model_size": args.model_size,
        "transcribed_now": done,
        "failed": failed,
        "total_with_transcript": sum(1 for r in records if ((r.get("text") or {}).get("transcript") or "").strip()),
        "total_records": len(records),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "cleanup_audit": cleanup_audit,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
