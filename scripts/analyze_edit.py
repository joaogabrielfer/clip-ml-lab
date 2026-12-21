#!/usr/bin/env python3
"""Post-Edit Video & Audio Critic + Adaptive Editing Policy Learner (`analyze_edit.py`).

Runs AFTER editing and BEFORE publishing on any rendered `.mp4`/`.mov`/`.mkv`/`.webm`:
  1. Layer 1 (Fast deterministic `ffprobe` + `ffmpeg` in-RAM pipes + NumPy, ~1.5-2.5s/clip, 0 VRAM, 0 temp files):
     - Audio hook & pacing: first-speech delay (dead air), opening 3s silence, loudness (RMS dB),
       opening energy boost, vocal dynamic range, emphasis bursts/min, clipping distortion, mid-clip silences.
     - Visual rhythm & framing: 9:16 vertical check, scene-cut / zoom / B-roll frequency (`visual_changes_per_min`;
       hard cuts via global frame diff + punch-in/scale changes via local spikes of 1-ZNCC on the central
       foreground box, reported separately as `hard_cuts_count` / `punch_in_changes_count`),
       longest static shot (with exact start timestamp), opening 3s motion, caption-band activity, and
       TikTok UI safe-zone collision risk (bottom overlay + right button rail).
  2. Actionable Edit Gate: evaluates metrics against `models/edit_policy.json`, returns `edit_score_0_100`,
     `edit_status` (`PASS` | `WARN` | `FAIL`), and concrete machine-readable `edit_actions` with timestamps
     so an autonomous editing agent can fix issues before publishing.
  3. Optional Layer 2 (`--vision`): samples 3 keyframes in RAM and runs local 4-bit multimodal `Qwen/Qwen3.5-4B`
     to critique caption legibility, speaker framing, and opening scroll-stop visual appeal.
  4. Closed-Loop Adaptation:
     - `--clip-id <id> --log-db` persists all metrics into `data/clip_telemetry.db` (`edit_metrics` table)
       so metrics survive after rendered `.mp4` files are deleted post-upload.
     - `--learn-policy` correlates stored `edit_metrics` against real `1d`/`1w` views & comments in SQLite
       and updates `models/edit_policy.json` with channel-specific optimal targets for `<60s` and `>=60s`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from storage_guard import PROJECT_ROOT
from telemetry_db import DB_PATH, connect_db

POLICY_PATH = PROJECT_ROOT / "models" / "edit_policy.json"

DEFAULT_POLICY: dict[str, Any] = {
    "policy_version": "prism-cutter-1.0",
    "updated_at_utc": None,
    "learned_from_n_clips": 0,
    "rules": {
        "require_vertical_9_16": True,
        "max_first_speech_delay_sec": 0.30,
        "fail_first_speech_delay_sec": 0.65,
        "max_opening_3s_silence_ratio": 0.25,
        "min_overall_rms_db": -22.0,
        "max_overall_rms_db": -7.5,
        "max_clipping_ratio": 0.005,
        "max_longest_mid_silence_sec": 0.85,
        "max_longest_static_shot_sec_lt60": 9.0,
        "max_longest_static_shot_sec_ge60": 13.0,
        "min_visual_changes_per_min_lt60": 6.0,
        "min_visual_changes_per_min_ge60": 4.0,
        "max_bottom_overlay_collision_risk": 0.35,
        "max_right_rail_collision_risk": 0.32,
        "min_energy_dynamic_range_db": 8.0,
    },
    "empirical_correlations": {},
}


def load_policy(policy_path: Path = POLICY_PATH) -> dict[str, Any]:
    if policy_path.exists():
        try:
            return json.loads(policy_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return json.loads(json.dumps(DEFAULT_POLICY))


def probe_video_meta(video_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration,bit_rate:stream=codec_type,width,height,r_frame_rate,bit_rate",
        "-of", "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {video_path}: {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    fmt = data.get("format") or {}
    vstream = next((s for s in (data.get("streams") or []) if s.get("codec_type") == "video"), {})
    width = int(vstream.get("width") or 0)
    height = int(vstream.get("height") or 0)
    fps = 0.0
    rfr = str(vstream.get("r_frame_rate") or "0/1")
    if "/" in rfr:
        num, den = rfr.split("/", 1)
        if float(den) > 0:
            fps = round(float(num) / float(den), 2)
    dur = round(float(fmt.get("duration") or 0.0), 2)
    br = float(vstream.get("bit_rate") or fmt.get("bit_rate") or 0.0) / 1000.0
    aspect = round(width / height, 4) if height > 0 else 0.0
    is_vertical = 1 if (height > width and 0.50 <= aspect <= 0.65) else 0
    return {
        "duration_sec": dur,
        "width": width,
        "height": height,
        "fps": fps,
        "aspect_ratio": aspect,
        "is_vertical_9_16": is_vertical,
        "video_bitrate_kbps": round(br, 1),
    }


def analyze_audio_stream(video_path: Path, sample_rate: int = 16000) -> dict[str, Any]:
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-i", str(video_path),
        "-vn", "-f", "f32le", "-ac", "1", "-ar", str(sample_rate),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=45)
    if proc.returncode != 0 or not proc.stdout:
        return {}
    pcm = np.frombuffer(proc.stdout, dtype=np.float32)
    if pcm.size < sample_rate // 2:
        return {}

    frame_sec = 0.05  # 50 ms frames
    frame_len = int(sample_rate * frame_sec)
    n_frames = pcm.size // frame_len
    if n_frames < 5:
        return {}
    frames = pcm[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    p10, p50, p90 = np.percentile(db, [10, 50, 90])
    active_thresh = max(p10 + 6.0, p50 - 12.0, -45.0)
    active = db >= active_thresh

    # First speech delay (exact opening dead-air before 2 consecutive active frames = 100ms)
    first_speech_idx = 0
    for i in range(n_frames - 1):
        if active[i] and active[i + 1]:
            first_speech_idx = i
            break
    else:
        first_speech_idx = n_frames
    first_speech_delay = round(first_speech_idx * frame_sec, 2)

    open_n = min(n_frames, int(3.0 / frame_sec))
    open_db = db[:open_n]
    open_act = active[:open_n]

    overall_rms_db = float(np.mean(db[active])) if np.any(active) else float(p50)
    opening_rms_db = float(np.mean(open_db[open_act])) if np.any(open_act) else float(np.mean(open_db))

    # Mid-clip silence runs (ignoring leading and trailing silence)
    last_active_idx = max((i for i in range(n_frames) if active[i]), default=0)
    longest_mid_sil = 0.0
    mid_sil_ge_06 = 0
    cur_sil = 0
    for i in range(first_speech_idx, last_active_idx + 1):
        if not active[i]:
            cur_sil += 1
        else:
            if cur_sil > 0:
                sec = cur_sil * frame_sec
                if sec > longest_mid_sil:
                    longest_mid_sil = sec
                if sec >= 0.60:
                    mid_sil_ge_06 += 1
                cur_sil = 0

    # Vocal emphasis bursts per minute
    burst_thresh = p90 - 2.0
    bursts = 0
    cooldown = 0
    for val in db:
        if cooldown > 0:
            cooldown -= 1
            continue
        if val >= burst_thresh and val > active_thresh + 4.0:
            bursts += 1
            cooldown = 8

    dur_min = max((n_frames * frame_sec) / 60.0, 1e-3)
    clipping_ratio = float(np.mean(np.abs(pcm) >= 0.985))

    # Opening-5s Acoustic Prosody (pure NumPy autocorrelation F0 + cadence — feeds Lume Farol 3.0)
    open5_n = min(n_frames, int(5.0 / frame_sec))
    f0_vals: list[float] = []
    min_lag = max(1, int(sample_rate / 360.0))  # 360 Hz upper vocal F0
    max_lag = min(frame_len - 1, int(sample_rate / 75.0))  # 75 Hz lower vocal F0
    for i in range(open5_n):
        if not active[i]:
            continue
        seg = frames[i] - float(np.mean(frames[i]))
        energy = float(np.dot(seg, seg))
        if energy < 1e-6:
            continue
        ac = np.correlate(seg, seg, mode="full")[frame_len - 1 :]
        win = ac[min_lag : max_lag + 1]
        if win.size == 0:
            continue
        best_rel = int(np.argmax(win))
        if float(win[best_rel]) / energy >= 0.35:
            f0_vals.append(float(sample_rate) / float(min_lag + best_rel))

    open5_rms = rms[:open5_n]
    open5_mean_rms = float(np.mean(open5_rms)) if open5_rms.size else 0.0
    full_mean_rms = float(np.mean(rms)) if rms.size else 1e-6
    # Syllable/emphasis cadence via local RMS peaks in opening 5s
    syl_peaks = 0
    if open5_rms.size >= 3:
        pk_thresh = max(float(np.percentile(open5_rms, 55)), 1e-4)
        for i in range(1, open5_rms.size - 1):
            if open5_rms[i] >= pk_thresh and open5_rms[i] > open5_rms[i - 1] and open5_rms[i] >= open5_rms[i + 1]:
                syl_peaks += 1
    open5_sec = max(open5_n * frame_sec, 0.5)
    prosody = {
        "opening_5s_pitch_mean_hz": round(float(np.mean(f0_vals)), 1) if f0_vals else 0.0,
        "opening_5s_pitch_std_hz": round(float(np.std(f0_vals)), 1) if len(f0_vals) >= 3 else 0.0,
        "opening_5s_voiced_ratio": round(len(f0_vals) / max(open5_n, 1), 4),
        "opening_5s_energy_ratio": round(open5_mean_rms / max(full_mean_rms, 1e-6), 4),
        "opening_5s_syllable_rate_hz": round(syl_peaks / open5_sec, 2),
    }

    # Talhe 2.0 acoustic boundary timestamps (silence transitions & RMS step jumps) + 0-8s vs 8s+ energy
    pause_transitions: list[float] = []
    for i in range(1, n_frames):
        if bool(active[i]) != bool(active[i - 1]):
            pause_transitions.append(round(i * frame_sec, 2))
        elif abs(float(db[i]) - float(db[i - 1])) >= 9.0:
            pause_transitions.append(round(i * frame_sec, 2))
    open8_n = min(n_frames, int(8.0 / frame_sec))
    open8_rms = float(np.mean(rms[:open8_n])) if open8_n > 0 else full_mean_rms
    body8_rms = float(np.mean(rms[open8_n:])) if n_frames > open8_n else full_mean_rms
    hook_8s_energy_ratio = round(open8_rms / max(body8_rms, 1e-6), 4)

    return {
        "first_speech_delay_sec": first_speech_delay,
        "opening_3s_silence_ratio": round(float(1.0 - np.mean(open_act)), 4),
        "overall_rms_db": round(overall_rms_db, 2),
        "opening_3s_rms_db": round(opening_rms_db, 2),
        "opening_energy_boost_db": round(opening_rms_db - overall_rms_db, 2),
        "energy_dynamic_range_db": round(float(p90 - p10), 2),
        "peak_energy_bursts_per_min": round(bursts / dur_min, 2),
        "clipping_ratio": round(clipping_ratio, 5),
        "longest_mid_silence_sec": round(longest_mid_sil, 2),
        "mid_silence_count_ge_0_6s": int(mid_sil_ge_06),
        "hook_8s_energy_ratio": hook_8s_energy_ratio,
        "_pause_transition_times_sec": pause_transitions[:400],
        "prosody": prosody,
    }


def analyze_visual_stream(video_path: Path, sample_fps: float = 2.0, w: int = 90, h: int = 160) -> dict[str, Any]:
    """Decodes low-res grayscale frames in RAM to measure cuts, static shots, motion & TikTok UI safe-zones."""
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-i", str(video_path),
        "-vf", f"fps={sample_fps},scale={w}:{h}",
        "-pix_fmt", "gray",
        "-f", "rawvideo",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=60)
    if proc.returncode != 0 or not proc.stdout:
        return {}
    frame_bytes = w * h
    n_frames = len(proc.stdout) // frame_bytes
    if n_frames < 3:
        return {}

    frames = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, h, w).astype(np.float32) / 255.0
    diffs = np.abs(frames[1:] - frames[:-1])  # [n-1, h, w]
    frame_motion = diffs.mean(axis=(1, 2))  # global mean L1 diff per step

    # Adaptive visual change detector (jump cuts, B-roll switches, punch-in zooms)
    med_m = float(np.median(frame_motion))
    mad_m = float(np.median(np.abs(frame_motion - med_m))) + 1e-4
    cut_thresh = max(0.11, med_m + 3.5 * mad_m)
    hard_cut_idxs = {i + 1 for i, m in enumerate(frame_motion) if m >= cut_thresh}

    # Punch-in / scale-change detector. Zoom cuts over a blurred-background composite barely move the
    # global mean diff (often < 0.11), but they rearrange structure inside the central foreground box.
    # Lighting-invariant structural dissimilarity = 1 - ZNCC between consecutive samples, flagged as a
    # change only when it is a local spike (talking-head motion raises the local baseline instead).
    fg = frames[:, int(h * 0.18) : int(h * 0.80), int(w * 0.10) : int(w * 0.90)]
    fg_z = (fg - fg.mean(axis=(1, 2), keepdims=True)) / (fg.std(axis=(1, 2), keepdims=True) + 1e-4)
    struct_dissim = 1.0 - (fg_z[1:] * fg_z[:-1]).mean(axis=(1, 2))
    zoom_idxs: set[int] = set()
    n_steps = len(struct_dissim)
    for i in range(n_steps):
        nb = np.concatenate([struct_dissim[max(0, i - 5) : max(0, i - 1)], struct_dissim[i + 2 : i + 6]])
        if nb.size < 3:
            continue
        loc_med = float(np.median(nb))
        loc_mad = float(np.median(np.abs(nb - loc_med))) + 1e-3
        d = float(struct_dissim[i])
        if d >= 0.25 and d >= 1.8 * loc_med and d >= loc_med + max(0.15, 4.0 * loc_mad):
            zoom_idxs.add(i + 1)
    zoom_only = {z for z in zoom_idxs if not any(abs(z - c) <= 1 for c in hard_cut_idxs)}
    cut_idxs = sorted(hard_cut_idxs | zoom_only)

    # Longest static shot (gap between consecutive visual changes)
    boundaries = [0] + cut_idxs + [n_frames - 1]
    longest_static_sec = 0.0
    longest_static_start = 0.0
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        gap_sec = (b - a) / sample_fps
        if gap_sec > longest_static_sec:
            longest_static_sec = gap_sec
            longest_static_start = a / sample_fps

    # Caption band (readable lower-middle zone y = 52%..76%, x = 10%..84%)
    y_c0, y_c1 = int(h * 0.52), int(h * 0.76)
    x_c0, x_c1 = int(w * 0.10), int(w * 0.84)
    caption_activity = float(diffs[:, y_c0:y_c1, x_c0:x_c1].mean())

    # High-contrast edge energy in TikTok UI collision zones (bottom 20% + right 14% rail)
    grad_x = np.abs(frames[:, :, 1:] - frames[:, :, :-1])
    grad_y = np.abs(frames[:, 1:, :] - frames[:, :-1, :])
    edge_map = 0.5 * (grad_x[:, :-1, :] + grad_y[:, :, :-1])
    global_edge = float(edge_map.mean()) + 1e-5

    bottom_edge = float(edge_map[:, int(h * 0.80) :, :].mean())
    right_edge = float(edge_map[:, int(h * 0.40) : int(h * 0.85), int(w * 0.86) :].mean())
    # Normalized collision risk [0..1] combining bright sharp text edges in UI zones
    bottom_high = float((edge_map[:, int(h * 0.80) :, :] > 0.18).mean())
    right_high = float((edge_map[:, int(h * 0.40) : int(h * 0.85), int(w * 0.86) :] > 0.18).mean())
    bottom_risk = min(1.0, round(0.5 * (bottom_edge / (global_edge * 2.5)) + 2.5 * bottom_high, 4))
    right_risk = min(1.0, round(0.5 * (right_edge / (global_edge * 2.5)) + 2.5 * right_high, 4))

    open_steps = min(len(frame_motion), int(3.0 * sample_fps))
    open8_steps = min(len(frame_motion), int(8.0 * sample_fps))
    dur_sec_vis = max(n_frames / sample_fps, 0.5)
    dur_min = max(dur_sec_vis / 60.0, 1e-3)
    cut_timestamps = [round(idx / sample_fps, 2) for idx in cut_idxs]
    hook_8s_cuts = sum(1 for ts in cut_timestamps if ts <= 8.0)
    body_cuts = len(cut_timestamps) - hook_8s_cuts
    hook_8s_vpm = hook_8s_cuts / max(min(8.0, dur_sec_vis) / 60.0, 1e-3)
    body_dur_min = max((dur_sec_vis - 8.0) / 60.0, 1e-3) if dur_sec_vis > 8.5 else dur_min
    body_vpm = (body_cuts / body_dur_min) if dur_sec_vis > 8.5 else (len(cut_timestamps) / dur_min)
    hook_8s_motion = float(frame_motion[:open8_steps].mean()) if open8_steps > 0 else float(frame_motion.mean())
    body_motion = float(frame_motion[open8_steps:].mean()) if len(frame_motion) > open8_steps else float(frame_motion.mean())

    return {
        "scene_cuts_count": len(cut_idxs),
        "hard_cuts_count": len(hard_cut_idxs),
        "punch_in_changes_count": len(zoom_only),
        "visual_changes_per_min": round(len(cut_idxs) / dur_min, 2),
        "longest_static_shot_sec": round(longest_static_sec, 2),
        "longest_static_shot_start_sec": round(longest_static_start, 2),
        "opening_3s_visual_motion": round(float(frame_motion[:open_steps].mean()), 4),
        "mean_visual_motion": round(float(frame_motion.mean()), 4),
        "hook_8s_vpm": round(hook_8s_vpm, 2),
        "body_vpm": round(body_vpm, 2),
        "hook_8s_motion_ratio": round(hook_8s_motion / max(body_motion, 1e-4), 4),
        "_cut_timestamps_sec": cut_timestamps[:200],
        "caption_band_activity": round(caption_activity, 4),
        "bottom_overlay_collision_risk": bottom_risk,
        "right_rail_collision_risk": right_risk,
    }


_HIGH_AROUSAL_LEX = (
    "absurdo", "mentira", "golpe", "escândalo", "escandalo", "vergonha", "ridículo",
    "ridiculo", "destruiu", "acabou", "roubo", "bilhões", "bilhoes", "crise", "miséria",
    "miseria", "fome", "exploração", "exploracao", "impossível", "impossivel", "nunca",
    "pior", "surreal", "revolta", "crime", "covardia",
)


def compute_talhe_v2_signals(
    metrics: dict[str, Any],
    *,
    transcript: str = "",
    phase_tolerance_sec: float = 0.40,
) -> dict[str, Any]:
    """Computes Talhe 2.0 audiovisual physics signals:
      1. Cut-to-Prosody Phase Alignment (fraction of cuts landing near pause/energy transitions).
      2. Hook-vs-Body Pacing Ratio (0-8s visual/energy tempo vs 8s+ body).
      3. Prosodic Dissonance (arousal mismatch between calm/intense vocal delivery and lexical heat).
    """
    cuts = [float(t) for t in (metrics.get("_cut_timestamps_sec") or [])]
    pauses = [float(t) for t in (metrics.get("_pause_transition_times_sec") or [])]
    aligned = 0
    jarring = 0
    if cuts and pauses:
        for ct in cuts:
            if any(abs(ct - pt) <= phase_tolerance_sec for pt in pauses):
                aligned += 1
            else:
                jarring += 1
        phase_align_ratio = round(aligned / len(cuts), 4)
    elif cuts:
        phase_align_ratio = 0.5
    else:
        phase_align_ratio = 1.0

    hook_vpm = float(metrics.get("hook_8s_vpm") or metrics.get("visual_changes_per_min") or 0.0)
    body_vpm = float(metrics.get("body_vpm") or metrics.get("visual_changes_per_min") or 0.0)
    vpm_ratio = (hook_vpm + 1.0) / (body_vpm + 1.0)
    mot_ratio = float(metrics.get("hook_8s_motion_ratio") or (
        float(metrics.get("opening_3s_visual_motion") or 0.0) / max(float(metrics.get("mean_visual_motion") or 0.0), 1e-4)
        if metrics.get("mean_visual_motion") else 1.0
    ))
    eng_ratio = float(metrics.get("hook_8s_energy_ratio") or (metrics.get("prosody") or {}).get("opening_5s_energy_ratio") or 1.0)
    hook_vs_body_pacing = round(
        0.45 * min(3.0, max(0.2, vpm_ratio))
        + 0.35 * min(3.0, max(0.2, mot_ratio))
        + 0.20 * min(3.0, max(0.2, eng_ratio)),
        4,
    )

    # Vocal arousal proxy (normalized 0..1) from dynamic range + energy boost + pitch std
    dyn_db = float(metrics.get("energy_dynamic_range_db") or 12.0)
    boost_db = float(metrics.get("opening_energy_boost_db") or 0.0)
    pitch_std = float((metrics.get("prosody") or {}).get("opening_5s_pitch_std_hz") or 28.0)
    vocal_arousal = max(0.0, min(1.0, 0.45 * ((dyn_db - 6.0) / 16.0) + 0.30 * ((boost_db + 3.0) / 8.0) + 0.25 * (pitch_std / 60.0)))

    # Lexical heat / emotional polarity (normalized 0..1) from transcript
    txt_l = (transcript or "").lower()
    if txt_l.strip():
        n_words = max(1, len(txt_l.split()))
        lex_hits = sum(1 for kw in _HIGH_AROUSAL_LEX if kw in txt_l)
        punct_heat = txt_l.count("!") + 0.7 * txt_l.count("?")
        lexical_arousal = max(0.0, min(1.0, (lex_hits * 0.22 + punct_heat * 0.14) * min(1.5, 45.0 / n_words)))
        # Signed dissonance: + = deadpan irony (high lexical heat, calm delivery); abs = total contrast
        signed_dissonance = round(lexical_arousal - vocal_arousal, 4)
        abs_dissonance = round(abs(signed_dissonance), 4)
    else:
        lexical_arousal = 0.0
        signed_dissonance = 0.0
        abs_dissonance = 0.0

    return {
        "cut_prosody_phase_alignment_ratio": phase_align_ratio,
        "jarring_mid_word_cuts_count": int(jarring),
        "hook_vs_body_pacing_ratio": hook_vs_body_pacing,
        "hook_8s_vpm_ratio": round(min(4.0, vpm_ratio), 4),
        "vocal_arousal_0_1": round(vocal_arousal, 4),
        "lexical_arousal_0_1": round(lexical_arousal, 4),
        "prosodic_dissonance_signed": signed_dissonance,
        "prosodic_dissonance_score": abs_dissonance,
    }


def evaluate_edit(metrics: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    rules = policy.get("rules") or DEFAULT_POLICY["rules"]
    dur = float(metrics.get("duration_sec") or 0.0)
    is_ge60 = dur >= 60.0

    score = 100.0
    actions: list[dict[str, Any]] = []
    has_fail = False

    if rules.get("require_vertical_9_16", True) and not metrics.get("is_vertical_9_16"):
        score -= 30.0
        has_fail = True
        actions.append({
            "severity": "fail",
            "action": "fix_aspect_ratio",
            "detail": f"Expected 9:16 vertical video, got {metrics.get('width')}x{metrics.get('height')} (aspect={metrics.get('aspect_ratio')}).",
        })

    delay = float(metrics.get("first_speech_delay_sec") or 0.0)
    if delay > float(rules["fail_first_speech_delay_sec"]):
        score -= 22.0
        has_fail = True
        actions.append({
            "severity": "fail",
            "action": "trim_opening_silence",
            "at_sec": 0.0,
            "trim_sec": round(delay - 0.10, 2),
            "detail": f"Severe opening dead air ({delay:.2f}s before speech). Trim first {delay - 0.10:.2f}s.",
        })
    elif delay > float(rules["max_first_speech_delay_sec"]):
        score -= 10.0
        actions.append({
            "severity": "warn",
            "action": "trim_opening_silence",
            "at_sec": 0.0,
            "trim_sec": round(delay - 0.10, 2),
            "detail": f"Noticeable opening silence ({delay:.2f}s). Tightening start improves 3s retention.",
        })

    rms_db = metrics.get("overall_rms_db")
    if rms_db is not None:
        if rms_db < float(rules["min_overall_rms_db"]):
            gain = round(-14.0 - float(rms_db), 1)
            score -= 12.0
            actions.append({
                "severity": "warn",
                "action": "boost_audio_loudness",
                "gain_db": gain,
                "detail": f"Audio too quiet ({rms_db:.1f} dB RMS). Normalize loudness (+{gain} dB target).",
            })
        elif rms_db > float(rules["max_overall_rms_db"]):
            score -= 8.0
            actions.append({
                "severity": "warn",
                "action": "reduce_audio_gain",
                "detail": f"Audio overly loud/compressed ({rms_db:.1f} dB RMS).",
            })

    clip_ratio = float(metrics.get("clipping_ratio") or 0.0)
    if clip_ratio > float(rules["max_clipping_ratio"]):
        score -= 12.0
        actions.append({
            "severity": "warn",
            "action": "apply_audio_limiter",
            "detail": f"Audio clipping detected ({clip_ratio*100:.2f}% samples >= 0.985). Apply -1 dB true-peak limiter.",
        })

    mid_sil = float(metrics.get("longest_mid_silence_sec") or 0.0)
    if mid_sil > float(rules["max_longest_mid_silence_sec"]):
        score -= 8.0
        actions.append({
            "severity": "warn",
            "action": "tighten_mid_silence_gap",
            "detail": f"Longest mid-clip silence is {mid_sil:.2f}s ({metrics.get('mid_silence_count_ge_0_6s')} gaps >=0.6s). Jump-cut dead pauses.",
        })

    max_static = float(rules["max_longest_static_shot_sec_ge60"] if is_ge60 else rules["max_longest_static_shot_sec_lt60"])
    static_sec = float(metrics.get("longest_static_shot_sec") or 0.0)
    if static_sec > max_static:
        score -= 12.0
        st_at = float(metrics.get("longest_static_shot_start_sec") or 0.0)
        actions.append({
            "severity": "warn",
            "action": "insert_visual_change",
            "at_sec": round(st_at + static_sec * 0.5, 1),
            "detail": f"Static shot lasts {static_sec:.1f}s starting at {st_at:.1f}s (target <= {max_static:.0f}s). Add punch-in zoom, cut, or B-roll.",
        })

    min_vpm = float(rules["min_visual_changes_per_min_ge60"] if is_ge60 else rules["min_visual_changes_per_min_lt60"])
    vpm = float(metrics.get("visual_changes_per_min") or 0.0)
    if dur >= 18.0 and vpm < min_vpm:
        score -= 8.0
        actions.append({
            "severity": "warn",
            "action": "increase_visual_pacing",
            "detail": f"Low visual pacing ({vpm:.1f} changes/min vs target >= {min_vpm:.1f}/min).",
        })

    if float(metrics.get("bottom_overlay_collision_risk") or 0.0) > float(rules["max_bottom_overlay_collision_risk"]):
        score -= 10.0
        actions.append({
            "severity": "warn",
            "action": "raise_captions_above_bottom_ui",
            "detail": f"High bottom-20% visual edge density ({metrics.get('bottom_overlay_collision_risk')}). Keep captions above TikTok description overlay.",
        })

    if float(metrics.get("right_rail_collision_risk") or 0.0) > float(rules["max_right_rail_collision_risk"]):
        score -= 6.0
        actions.append({
            "severity": "warn",
            "action": "pad_right_safe_zone",
            "detail": f"Right-rail UI collision risk ({metrics.get('right_rail_collision_risk')}). Add right margin for like/comment buttons.",
        })

    score = max(0.0, min(100.0, round(score, 1)))
    status = "FAIL" if (has_fail or score < 60.0) else ("WARN" if (actions or score < 82.0) else "PASS")
    return {"edit_score_0_100": score, "edit_status": status, "edit_actions": actions}


def run_optional_vision_critique(video_path: Path, model_id: str = "Qwen/Qwen3.5-4B") -> dict[str, Any]:
    """Optional Layer 2 multimodal critique on 3 keyframes decoded in RAM (0 temp image files)."""
    dur = probe_video_meta(video_path).get("duration_sec") or 10.0
    timestamps = [0.5, min(3.0, dur * 0.25), dur * 0.5]
    frames_pil = []
    from PIL import Image
    import io

    for ts in timestamps:
        cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-ss", f"{ts:.2f}",
            "-i", str(video_path), "-frames:v", "1",
            "-vf", "scale=360:-1", "-f", "image2pipe", "-vcodec", "png", "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=20)
        if proc.returncode == 0 and proc.stdout:
            frames_pil.append(Image.open(io.BytesIO(proc.stdout)).convert("RGB"))
    if not frames_pil:
        return {"status": "no_frames_decoded"}

    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, AutoModelForImageTextToText

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, quantization_config=bnb, device_map={"": 0})
    prompt = (
        "Inspect these 3 vertical short-form video frames (0.5s, 3s, midpoint). "
        "Rate 1-5: caption_legibility, framing_quality, scroll_stop_hook. "
        "Respond ONLY with compact JSON: {\"caption_legibility\":1-5,\"framing_quality\":1-5,\"scroll_stop_hook\":1-5,\"top_visual_fix\":\"...\"}"
    )
    messages = [{"role": "user", "content": [{"type": "image"} for _ in frames_pil] + [{"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=frames_pil, return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=120, do_sample=False)
    decoded = processor.batch_decode(gen[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)[0].strip()
    return {"model": model_id, "raw_critique": decoded}


def save_edit_metrics_to_db(clip_id: str, metrics: dict[str, Any], eval_res: dict[str, Any], vision: dict[str, Any] | None = None, db_path: Path = DB_PATH) -> None:
    conn = connect_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    with conn:
        conn.execute(
            """
            INSERT INTO edit_metrics (
                clip_id, analyzed_at_utc, duration_sec, width, height, fps, is_vertical_9_16,
                video_bitrate_kbps, first_speech_delay_sec, opening_3s_silence_ratio,
                overall_rms_db, opening_3s_rms_db, opening_energy_boost_db, energy_dynamic_range_db,
                peak_energy_bursts_per_min, clipping_ratio, longest_mid_silence_sec, mid_silence_count_ge_0_6s,
                scene_cuts_count, visual_changes_per_min, longest_static_shot_sec, longest_static_shot_start_sec,
                opening_3s_visual_motion, mean_visual_motion, caption_band_activity,
                bottom_overlay_collision_risk, right_rail_collision_risk,
                edit_score_0_100, edit_status, actions_json, vision_feedback_json, prosody_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(clip_id) DO UPDATE SET
                analyzed_at_utc=excluded.analyzed_at_utc,
                duration_sec=excluded.duration_sec,
                width=excluded.width,
                height=excluded.height,
                fps=excluded.fps,
                is_vertical_9_16=excluded.is_vertical_9_16,
                video_bitrate_kbps=excluded.video_bitrate_kbps,
                first_speech_delay_sec=excluded.first_speech_delay_sec,
                opening_3s_silence_ratio=excluded.opening_3s_silence_ratio,
                overall_rms_db=excluded.overall_rms_db,
                opening_3s_rms_db=excluded.opening_3s_rms_db,
                opening_energy_boost_db=excluded.opening_energy_boost_db,
                energy_dynamic_range_db=excluded.energy_dynamic_range_db,
                peak_energy_bursts_per_min=excluded.peak_energy_bursts_per_min,
                clipping_ratio=excluded.clipping_ratio,
                longest_mid_silence_sec=excluded.longest_mid_silence_sec,
                mid_silence_count_ge_0_6s=excluded.mid_silence_count_ge_0_6s,
                scene_cuts_count=excluded.scene_cuts_count,
                visual_changes_per_min=excluded.visual_changes_per_min,
                longest_static_shot_sec=excluded.longest_static_shot_sec,
                longest_static_shot_start_sec=excluded.longest_static_shot_start_sec,
                opening_3s_visual_motion=excluded.opening_3s_visual_motion,
                mean_visual_motion=excluded.mean_visual_motion,
                caption_band_activity=excluded.caption_band_activity,
                bottom_overlay_collision_risk=excluded.bottom_overlay_collision_risk,
                right_rail_collision_risk=excluded.right_rail_collision_risk,
                edit_score_0_100=excluded.edit_score_0_100,
                edit_status=excluded.edit_status,
                actions_json=excluded.actions_json,
                vision_feedback_json=COALESCE(excluded.vision_feedback_json, edit_metrics.vision_feedback_json),
                prosody_json=COALESCE(excluded.prosody_json, edit_metrics.prosody_json)
            """,
            (
                clip_id, now_iso,
                metrics.get("duration_sec"), metrics.get("width"), metrics.get("height"),
                metrics.get("fps"), metrics.get("is_vertical_9_16"), metrics.get("video_bitrate_kbps"),
                metrics.get("first_speech_delay_sec"), metrics.get("opening_3s_silence_ratio"),
                metrics.get("overall_rms_db"), metrics.get("opening_3s_rms_db"),
                metrics.get("opening_energy_boost_db"), metrics.get("energy_dynamic_range_db"),
                metrics.get("peak_energy_bursts_per_min"), metrics.get("clipping_ratio"),
                metrics.get("longest_mid_silence_sec"), metrics.get("mid_silence_count_ge_0_6s"),
                metrics.get("scene_cuts_count"), metrics.get("visual_changes_per_min"),
                metrics.get("longest_static_shot_sec"), metrics.get("longest_static_shot_start_sec"),
                metrics.get("opening_3s_visual_motion"), metrics.get("mean_visual_motion"),
                metrics.get("caption_band_activity"), metrics.get("bottom_overlay_collision_risk"),
                metrics.get("right_rail_collision_risk"),
                eval_res["edit_score_0_100"], eval_res["edit_status"],
                json.dumps(eval_res["edit_actions"], ensure_ascii=False),
                json.dumps(vision, ensure_ascii=False) if vision else None,
                json.dumps(metrics.get("prosody"), ensure_ascii=False) if metrics.get("prosody") else None,
            ),
        )
    conn.close()


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 8:
        return None
    rx = np.argsort(np.argsort(xs)).astype(np.float64)
    ry = np.argsort(np.argsort(ys)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return round(float((rx * ry).sum() / denom), 4) if denom > 0 else 0.0


def learn_edit_policy(db_path: Path = DB_PATH, policy_path: Path = POLICY_PATH, min_n: int = 30) -> dict[str, Any]:
    """Updates models/edit_policy.json from real observed 1d/1w views & comments in SQLite once N >= min_n."""
    conn = connect_db(db_path)
    rows = conn.execute(
        """
        SELECT e.*, MAX(d.views) AS max_views, MAX(d.comments) AS max_comments, MAX(d.age_hours) AS max_age
        FROM edit_metrics e
        JOIN clips c ON (c.clip_id = e.clip_id OR c.folder = e.clip_id)
        JOIN daily_metrics d ON d.clip_id = c.clip_id
        WHERE d.views IS NOT NULL AND COALESCE(d.age_hours, 24) >= 24
        GROUP BY e.clip_id
        """
    ).fetchall()
    conn.close()

    policy = load_policy(policy_path)
    policy["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    policy["learned_from_n_clips"] = len(rows)

    if len(rows) < min_n:
        policy_path.parent.mkdir(parents=True, exist_ok=True)
        policy_path.write_text(json.dumps(policy, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"status": "insufficient_samples_kept_baseline", "n_mature_edit_clips": len(rows), "min_required": min_n}

    feat_cols = [
        "first_speech_delay_sec", "opening_3s_silence_ratio", "overall_rms_db",
        "opening_energy_boost_db", "energy_dynamic_range_db", "longest_mid_silence_sec",
        "visual_changes_per_min", "longest_static_shot_sec", "opening_3s_visual_motion",
        "caption_band_activity", "bottom_overlay_collision_risk",
    ]
    views = [float(r["max_views"]) for r in rows]
    comments = [float(r["max_comments"] or 0) for r in rows]
    corrs = {}
    for col in feat_cols:
        vals = [float(r[col]) for r in rows if r[col] is not None]
        if len(vals) == len(rows):
            corrs[col] = {"rho_views": _spearman(vals, views), "rho_comments": _spearman(vals, comments)}

    # Compute top-quartile winning medians separately for <60s and >=60s
    for label, subset in (
        ("lt60", [r for r in rows if float(r["duration_sec"] or 0) < 60.0]),
        ("ge60", [r for r in rows if float(r["duration_sec"] or 0) >= 60.0]),
    ):
        if len(subset) >= 16:
            p75 = float(np.percentile([float(r["max_views"]) for r in subset], 75))
            winners = [r for r in subset if float(r["max_views"]) >= p75]
            med_static = float(np.median([float(r["longest_static_shot_sec"] or 10.0) for r in winners]))
            med_vpm = float(np.median([float(r["visual_changes_per_min"] or 5.0) for r in winners]))
            policy["rules"][f"max_longest_static_shot_sec_{label}"] = round(max(4.0, min(18.0, med_static * 1.25)), 1)
            policy["rules"][f"min_visual_changes_per_min_{label}"] = round(max(2.0, min(15.0, med_vpm * 0.75)), 1)

    policy["policy_version"] = f"lume-talhe-1.1-n{len(rows)}"
    policy["empirical_correlations"] = corrs
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    policy_path.write_text(json.dumps(policy, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"status": "policy_updated", "n_mature_edit_clips": len(rows), "policy_version": policy["policy_version"], "empirical_correlations": corrs}


def main() -> int:
    parser = argparse.ArgumentParser(description="Post-edit video/audio QA critic & adaptive edit policy learner.")
    parser.add_argument("video", type=Path, nargs="?", default=None, help="Rendered video path (.mp4/.mov/.mkv/.webm).")
    parser.add_argument("--clip-id", type=str, default="", help="Archive clip_id/folder for SQLite logging.")
    parser.add_argument("--log-db", action="store_true", help="Persist edit_metrics to data/clip_telemetry.db.")
    parser.add_argument("--vision", action="store_true", help="Also run optional local multimodal Qwen3.5-4B frame critique.")
    parser.add_argument("--vision-model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--learn-policy", action="store_true", help="Recompute models/edit_policy.json from SQLite telemetry.")
    parser.add_argument("--policy", type=Path, default=POLICY_PATH)
    parser.add_argument("--transcript", type=str, default="", help="Optional spoken transcript for Talhe 2.0 prosodic dissonance.")
    args = parser.parse_args()

    if args.learn_policy:
        out = learn_edit_policy(policy_path=args.policy)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if not args.video or not args.video.exists():
        raise SystemExit("Provide an existing video file path, or pass --learn-policy.")

    meta = probe_video_meta(args.video)
    audio = analyze_audio_stream(args.video)
    visual = analyze_visual_stream(args.video)
    metrics = {**meta, **audio, **visual}
    talhe_v2 = compute_talhe_v2_signals(metrics, transcript=args.transcript)
    metrics.pop("_pause_transition_times_sec", None)
    metrics.pop("_cut_timestamps_sec", None)
    metrics.update(talhe_v2)
    if isinstance(metrics.get("prosody"), dict):
        metrics["prosody"] = {**metrics["prosody"], "talhe_v2": talhe_v2}

    policy = load_policy(args.policy)
    eval_res = evaluate_edit(metrics, policy)
    vision_res = run_optional_vision_critique(args.video, model_id=args.vision_model) if args.vision else None

    if args.log_db:
        cid = args.clip_id or args.video.stem
        save_edit_metrics_to_db(cid, metrics, eval_res, vision=vision_res)

    out = {
        "clip_id": args.clip_id or args.video.stem,
        "policy_version": policy.get("policy_version"),
        **eval_res,
        "metrics": metrics,
    }
    if vision_res is not None:
        out["vision_critique"] = vision_res
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
