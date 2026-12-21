#!/usr/bin/env python3
"""Stage-1 (pre-edit) vocal delivery features measured on the RAW source window of a clip.

`Talhe` measures prosody on finished renders, i.e. after silences were cut and loudness was normalized, and only
once the edit already exists. This module measures the same moment in the original episode, so the identical
features are available for training (published clips keep `source_window`) and for scoring un-edited candidates.

  - Zero media on disk: `yt-dlp -g` resolves the public HLS audio once per episode and `ffmpeg` reads only the
    segments covering the window into RAM. Episodes without HLS stream their ~49 kbps track to RAM. No cookies.
  - Level-invariant scalars only (dB relative to the window, semitones relative to the speaker), so microphone
    gain or a source channel's loudness cannot act as a channel-identity shortcut.
  - Results are cached per `(video_id, start, end)` in SQLite `source_prosody`.

Usage:
  python3 scripts/source_prosody.py --backfill-own            # all mature own clips with a known source window
  python3 scripts/source_prosody.py --video-id X --start 120.5 --end 171
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from telemetry_db import DB_PATH, connect_db

SOURCE_PROSODY_VERSION = "source-prosody-1"
SAMPLE_RATE = 16000
MAX_WINDOW_SEC = 90.0
OPENING_SEC = 5.0

SOURCE_PROSODY_FEATURES = [
    "open5_energy_rel_db",      # opening loudness vs rest of the window
    "open5_silence_ratio",      # share of non-speech frames in the opening
    "speech_onset_delay_sec",   # dead air before the first sustained speech
    "open5_pitch_rel_st",       # opening median F0 vs window median (semitones)
    "open5_pitch_std_st",       # opening intonation spread (semitones)
    "open5_syllable_rate_hz",   # syllable-nucleus rate in the opening
    "window_pitch_std_st",      # overall intonation spread (semitones)
    "window_dynamic_range_db",  # p90 - p10 of frame loudness over speech
]

_TS = re.compile(r"(\d{1,2}):(\d{2}):(\d{2}(?:\.\d+)?)")


# ---------------------------------------------------------------------------
# Source windows
# ---------------------------------------------------------------------------

def parse_source_window(raw: Any) -> tuple[float, float] | None:
    """First kept segment of a manifest `source_window` (string, flat list or list of `[start, end]` pairs).

    Jump-cut manifests list several segments; the opening always comes from the first one. When that segment is too
    short to give a body to compare against, the window extends to the end of the last segment.
    """
    text = raw if isinstance(raw, str) else json.dumps(raw or [])
    marks = [int(h) * 3600 + int(m) * 60 + float(s) for h, m, s in _TS.findall(text)]
    if len(marks) < 2 or marks[1] <= marks[0]:
        return None
    start, end = marks[0], marks[1]
    if end - start < 2 * OPENING_SEC:
        end = max(marks[: len(marks) // 2 * 2])
    return (start, end) if end - start >= OPENING_SEC else None


# ---------------------------------------------------------------------------
# Audio access (RAM only)
# ---------------------------------------------------------------------------

# HLS is segmented, so a window deep inside a 4 h live costs a few seconds. The plain HTTPS formats are throttled to
# ~2x realtime for range reads, so they are only used as a whole-track fallback. `-drc` variants are never
# requested: their dynamic-range compression would distort the loudness features.
# Plain ids only exist on single-language videos. Auto-dubbed videos suffix them (`233-0`, `233-1`, ...), and there
# only the track marked "original" is the real speaker.
HLS_FORMATS = "233/234/wa[protocol^=m3u8][format_note*=original]"
DIRECT_FORMATS = "139/249/250/140/251/wa[format_note*=original][format_note!*=DRC]"
MAX_FALLBACK_SIZE = "90M"


def _yt_dlp(args: list[str], timeout_sec: int) -> bytes:
    cmd = ["yt-dlp", "--no-playlist", "--no-warnings", "--quiet", "--socket-timeout", "20", *args]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_sec)
    except (OSError, subprocess.TimeoutExpired):
        return b""
    return proc.stdout if proc.returncode == 0 else b""


def open_episode_audio(video_url: str) -> str | bytes | None:
    """HLS playlist URL when available, otherwise the whole low-bitrate track held in RAM."""
    hls = _yt_dlp(["-g", "-f", HLS_FORMATS, video_url], 60).decode().split()
    if hls:
        return hls[0]
    return _yt_dlp(["-f", DIRECT_FORMATS, "--max-filesize", MAX_FALLBACK_SIZE, "-o", "-", video_url], 240) or None


def read_pcm(audio: str | bytes, start_sec: float, end_sec: float, timeout_sec: int = 90) -> np.ndarray:
    seek = ["-ss", f"{start_sec:.2f}"]
    # A pipe cannot be seeked, so in-RAM tracks are decoded from the start and trimmed on output.
    source = ["-i", "pipe:0", *seek] if isinstance(audio, bytes) else [*seek, "-i", audio]
    cmd = [
        "ffmpeg", "-v", "error", *source, "-t", f"{min(end_sec - start_sec, MAX_WINDOW_SEC):.2f}",
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1",
    ]
    stdin = {"input": audio} if isinstance(audio, bytes) else {"stdin": subprocess.DEVNULL}
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_sec, **stdin)
    except (OSError, subprocess.TimeoutExpired):
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout[: len(proc.stdout) // 4 * 4], dtype=np.float32)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def _frame(pcm: np.ndarray, size: int, hop: int) -> np.ndarray:
    n = 1 + (pcm.size - size) // hop
    return pcm[np.arange(size)[None, :] + hop * np.arange(n)[:, None]]


def _f0_track(frames: np.ndarray, voiced_min: float = 0.5) -> np.ndarray:
    """Normalized-autocorrelation F0 per frame (75-400 Hz), NaN when unvoiced."""
    size = frames.shape[1]
    x = (frames - frames.mean(axis=1, keepdims=True)) * np.hanning(size)
    spec = np.abs(np.fft.rfft(x, n=2 * size, axis=1)) ** 2
    ac = np.fft.irfft(spec, axis=1)[:, :size]
    win_ac = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(size), n=2 * size)) ** 2)[:size]
    lo, hi = SAMPLE_RATE // 400, SAMPLE_RATE // 75
    norm = ac[:, lo:hi] / np.maximum(ac[:, :1], 1e-9) / (win_ac[lo:hi] / win_ac[0])
    peak = norm.max(axis=1)
    # Shortest lag within 90% of the best peak avoids octave-down errors.
    lag = lo + np.argmax(norm >= 0.9 * peak[:, None], axis=1)
    # Walk up to the local maximum of that first qualifying slope.
    for _ in range(12):
        nxt = np.minimum(lag + 1, hi - 1)
        rows = np.arange(lag.size)
        lag = np.where(norm[rows, nxt - lo] > norm[rows, lag - lo], nxt, lag)
    return np.where(peak >= voiced_min, SAMPLE_RATE / lag, np.nan)


def _spread(st: np.ndarray) -> float | None:
    """Robust spread (IQR scaled to sigma): residual octave errors must not dominate."""
    if st.size < 15:
        return None
    q1, q3 = np.percentile(st, [25, 75])
    return float((q3 - q1) / 1.349)


def compute_source_prosody(pcm: np.ndarray) -> dict[str, float | None]:
    """Computes `SOURCE_PROSODY_FEATURES`; undefined pitch statistics are `None`, never a fake zero."""
    if pcm.size < int(SAMPLE_RATE * OPENING_SEC):
        return {}
    hop = SAMPLE_RATE // 100
    frames = _frame(pcm.astype(np.float64), 4 * hop, hop)  # 40 ms windows, 10 ms hop
    db = 20.0 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-6)
    p10, p95 = np.percentile(db, [10, 95])
    if p95 < -60.0:  # digital silence / failed stream
        return {}
    active = db >= max(p95 - 25.0, min(p10 + 6.0, p95 - 10.0))
    n5 = int(OPENING_SEC * 100)
    if active.sum() < 100:
        return {}

    run = np.convolve(active.astype(int), np.ones(15, dtype=int), mode="valid") >= 13  # ~150 ms sustained
    onset = float(np.argmax(run)) / 100.0 if run.any() else len(active) / 100.0

    f0 = np.where(active, _f0_track(frames), np.nan)
    voiced = np.isfinite(f0)
    pitch_rel = pitch_std = window_std = None
    if voiced.sum() >= 50:
        st = 12.0 * np.log2(np.where(voiced, f0, 1.0) / np.median(f0[voiced]))
        window_std = _spread(st[voiced])
        opening = st[:n5][voiced[:n5]]
        if opening.size >= 15:
            pitch_rel, pitch_std = float(np.median(opening)), _spread(opening)

    # Syllable nuclei: local maxima of the ~70 ms smoothed envelope with a >=2 dB dip since the previous one.
    env = np.convolve(db[:n5], np.ones(7) / 7.0, mode="same")
    nuclei, trough = 0, env[0]
    for i in range(1, env.size - 1):
        trough = min(trough, env[i])
        if active[i] and env[i] >= env[i - 1] and env[i] > env[i + 1] and env[i] - trough >= 2.0:
            nuclei += 1
            trough = env[i]

    open_active = active[:n5]
    body = db[n5:][active[n5:]] if active[n5:].sum() >= 50 else db[active]
    spoken = db[active]
    out: dict[str, float | None] = {
        "open5_energy_rel_db": float(db[:n5][open_active].mean() - body.mean()) if open_active.any() else None,
        "open5_silence_ratio": float(1.0 - open_active.mean()),
        "speech_onset_delay_sec": onset,
        "open5_pitch_rel_st": pitch_rel,
        "open5_pitch_std_st": pitch_std,
        "open5_syllable_rate_hz": nuclei / OPENING_SEC,
        "window_pitch_std_st": window_std,
        "window_dynamic_range_db": float(np.percentile(spoken, 90) - np.percentile(spoken, 10)),
    }
    return {k: (None if v is None else round(v, 4)) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def _ensure_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS source_prosody (
            video_id TEXT NOT NULL,
            start_sec REAL NOT NULL,
            end_sec REAL NOT NULL,
            extractor_version TEXT NOT NULL,
            analyzed_at_utc TEXT NOT NULL,
            features_json TEXT NOT NULL,
            PRIMARY KEY (video_id, start_sec, end_sec)
        )
        """
    )


def _key(video_id: str, start: float, end: float) -> tuple[str, float, float]:
    return str(video_id), round(float(start), 2), round(float(end), 2)


def load_source_prosody(db_path: Path = DB_PATH) -> dict[tuple[str, float, float], dict[str, Any]]:
    conn = connect_db(db_path)
    try:
        _ensure_table(conn)
        rows = conn.execute(
            "SELECT video_id, start_sec, end_sec, features_json FROM source_prosody WHERE extractor_version = ?",
            (SOURCE_PROSODY_VERSION,),
        ).fetchall()
    finally:
        conn.close()
    return {_key(r[0], r[1], r[2]): json.loads(r[3]) for r in rows}


def save_source_prosody(rows: list[tuple[tuple[str, float, float], dict[str, Any]]], db_path: Path = DB_PATH) -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn = connect_db(db_path)
    try:
        _ensure_table(conn)
        conn.executemany(
            "INSERT OR REPLACE INTO source_prosody VALUES (?, ?, ?, ?, ?, ?)",
            [(*k, SOURCE_PROSODY_VERSION, now, json.dumps(f)) for k, f in rows],
        )
        conn.commit()
    finally:
        conn.close()


def measure_windows(
    windows: list[tuple[str, str, float, float]],
    *,
    db_path: Path = DB_PATH,
    episode_workers: int = 3,
    verbose: bool = False,
) -> dict[tuple[str, float, float], dict[str, Any]]:
    """Returns features for `(video_id, video_url, start, end)` windows, measuring only what is not cached.

    Failures (removed/private episode, network) are simply absent from the result and retried on the next call.
    """
    cache = load_source_prosody(db_path)
    wanted = {_key(v, s, e): url for v, url, s, e in windows}
    out = {k: cache[k] for k in wanted if k in cache}
    by_episode: dict[tuple[str, str], list[tuple[str, float, float]]] = defaultdict(list)
    for k, url in wanted.items():
        if k not in out:
            by_episode[(k[0], url)].append(k)

    def _episode(item: tuple[tuple[str, str], list[tuple[str, float, float]]]) -> list[tuple[tuple[str, float, float], dict[str, Any]]]:
        (vid, url), keys = item
        audio = open_episode_audio(url)
        if audio is None:
            if verbose:
                print(f"[source-prosody] {vid}: audio unavailable ({len(keys)} windows)", flush=True)
            return []
        feats = [(k, compute_source_prosody(read_pcm(audio, k[1], k[2]))) for k in keys]
        done = [(k, f) for k, f in feats if f]
        if verbose:
            print(f"[source-prosody] {vid}: {len(done)}/{len(keys)} windows", flush=True)
        return done

    with ThreadPoolExecutor(max_workers=episode_workers) as pool:
        for done in pool.map(_episode, by_episode.items()):
            if done:
                save_source_prosody(done, db_path)
                out.update(done)
    return out


def own_clip_windows(records: list[dict[str, Any]]) -> dict[str, tuple[str, str, float, float]]:
    """`clip_id -> (video_id, url, start, end)` for own clips whose manifest keeps the source window."""
    out: dict[str, tuple[str, str, float, float]] = {}
    for r in records:
        src = r.get("source") or {}
        win = parse_source_window(src.get("source_window"))
        vid = str(src.get("source_id") or "")
        if win and re.fullmatch(r"[\w-]{11}", vid):
            out[str(r["clip_id"])] = (vid, f"https://www.youtube.com/watch?v={vid}", *win)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure pre-edit vocal delivery on raw source windows (RAM only).")
    ap.add_argument("--backfill-own", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--video-id")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    args = ap.parse_args()

    if args.backfill_own:
        from prism_bench import _load_own_mature

        windows = list(own_clip_windows(_load_own_mature()).values())
        windows = windows[: args.limit] if args.limit else windows
        t0 = time.perf_counter()
        got = measure_windows(windows, verbose=True)
        n = len({_key(v, s, e) for v, _, s, e in windows})
        print(json.dumps({"ok": True, "windows": n, "measured": len(got), "elapsed_sec": round(time.perf_counter() - t0, 1)}))
        return 0
    if not (args.video_id and args.start is not None and args.end is not None):
        ap.error("pass --backfill-own or --video-id/--start/--end")
    url = f"https://www.youtube.com/watch?v={args.video_id}"
    got = measure_windows([(args.video_id, url, args.start, args.end)])
    print(json.dumps(next(iter(got.values()), {"ok": False, "error": "audio unavailable"}), indent=2))
    return 0 if got else 1


if __name__ == "__main__":
    raise SystemExit(main())
