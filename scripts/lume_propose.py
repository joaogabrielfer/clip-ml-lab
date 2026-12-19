#!/usr/bin/env python3
"""Lume Propose 1.0 — 100% Local Clip Proposal Engine, Farol-Ranked Video Backlog & Weekly Sonnet Low Audit.

Replaces daily proprietary LLM scouts (e.g. Claude Sonnet Low) with a zero-token local pipeline:
  1. Exhaustive Multi-Scale Scanning: scans 100% of every episode transcript across 4 duration scales
     (34s, 48s for <60s; 66s, 80s for >=60s Creator Rewards) using Lume Bateia 1.3 (<0.4s/episode),
     eliminating LLM "lost-in-the-middle" blind spots on 1-3h debates/interviews.
  2. Algorithmic PT-BR Sentence & Pause Boundary Snapping: refines candidate start/end edges (+/-10s)
     onto complete rhetorical units (punctuation, silence gaps, speaker shifts, discourse openers)
     and penalizes mid-sentence orphan cuts, computing a transparent `boundary_score_0_100`.
  3. Domain-Calibrated Lume Farol 3.1 Reranking: scores full snapped transcripts via the warm
     Qwen3-4B GPU worker (channel-conditioned `primary` vs `cross_creator`, TikTok Studio FYP Gate
     `saves+completion+watch`, 4-Beat Arc, 5-Dim Rubric, calibrated `P(>=3k)`).
  4. Grounded Lume Lapida 1.2 Titles + Factual Gate: drafts natural PT-BR titles on the SAME warm
     GPU worker (zero extra VRAM), enforces factual anchoring, and re-scores with Farol 3.1.
  5. Permanent Farol-Ranked Video Backlog (`clip_backlog` in SQLite + staging JSON): persists every
     unused Tier A/B clip idea (from local runs AND weekly audits) so zero compute is wasted.
  6. Weekly Contender (Sonnet Low) Miss-Audit & Head-to-Head Benchmark (`--mode audit`):
     Compares local Veio + Propose against a weekly Sonnet Low run on identical episodes, logs
     every missed episode & missed clip moment into `scout_miss_log` for self-improvement, records
     win rates in `scout_audit_runs`, and saves all winning Tier A/B ideas into `clip_backlog`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from channels_config import DEFAULT_CHANNEL_ID, get_channel_config, normalize_channel_id
from hook_studio import DEFAULT_WORKER_URL, call_worker_json, run_rewrite_best_of_n
from lume_veio import (
    BATEIA_MODEL_PATH,
    TRANSCRIPT_CACHE_DIR,
    fetch_ephemeral_captions_and_mine,
    run_discovery,
    upsert_seed_source,
)
from scan_transcript import (
    load_transcript_cues,
    load_used_windows,
    overlaps_any,
    sec_to_hms,
)
from score_candidates import load_model, score_record
from storage_guard import PROJECT_ROOT
from stylometry import NUM_RE, duration_bucket, extract_stylometry
from telemetry_db import DB_PATH, connect_db

LOCAL_PROPOSE_VERSION = "lume-propose-1.0"
STAGING_DIR = PROJECT_ROOT / "data" / "staging"

# PT-BR linguistic cues for sentence/clause boundary snapping
ORPHAN_START_WORDS = {
    "e", "mas", "porém", "porem", "contudo", "todavia", "que", "de", "do", "da", "dos", "das",
    "no", "na", "nos", "nas", "em", "com", "para", "pra", "pro", "pelo", "pela", "pelos", "pelas",
    "ou", "nem", "como", "porque", "pois", "então", "entao", "aí", "ai", "né", "ne", "tá", "ta",
    "assim", "também", "tambem", "inclusive", "além", "alem", "fora", "sobre", "entre", "até", "ate",
    "sem", "num", "numa", "desse", "dessa", "disso", "nisso", "nesse", "nessa", "por", "ao", "aos",
    "à", "às", "deles", "delas", "dele", "dela", "tipo", "eh", "é", "uh", "ah", "hm",
}
ORPHAN_END_WORDS = {
    "a", "o", "as", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das",
    "em", "no", "na", "nos", "nas", "por", "pelo", "pela", "para", "pra", "pro", "com", "sem",
    "e", "ou", "mas", "que", "se", "como", "porque", "quando", "onde", "enquanto", "embora",
    "é", "são", "era", "foi", "vai", "vão", "tem", "têm", "está", "estão", "tá", "tão",
    "meu", "minha", "seu", "sua", "nosso", "nossa", "esse", "essa", "este", "esta", "aquele", "aquela",
    "muito", "mais", "menos", "não", "nao", "perde", "falta", "tipo", "ali", "aqui", "então", "entao",
}
STRONG_OPENERS = (
    "veja", "olha", "sabe", "o problema", "a verdade", "primeiro", "gente", "você", "voce",
    "eu ", "nós ", "nos ", "quando ", "se você", "se voce", "tem uma coisa", "vale lembrar",
    "o brasil", "os bancos", "o governo", "a direita", "a esquerda", "a mídia", "o trabalhador",
    "escuta", "presta atenção", "basta", "todo mundo", "ninguém", "ninguem", "por que",
)
STRONG_CLOSERS = (
    "ou seja", "por isso", "não existe", "nao existe", "nunca", "bilhões", "bilhoes",
    "milhões", "milhoes", "ponto final", "acabou", "entendeu", "concorda", "é simples",
    "e simples", "tá claro", "ta claro", "faz sentido", "a realidade", "do povo",
    "do trabalhador", "na prática", "na pratica",
)
STRAY_TAG_RE = re.compile(r"\[[^\]]{1,24}\]")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ>\"“‘])|(?=\s*>>\s*)")
TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9]+")


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def resolve_used_windows_path(channel_id: str = DEFAULT_CHANNEL_ID) -> Path | None:
    cfg = get_channel_config(normalize_channel_id(channel_id))
    raw = str(cfg.get("used_windows_file") or "").strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    return p if p.exists() else None


def find_local_transcript(video_id: str, extra_dirs: list[Path] | None = None) -> Path | None:
    """Finds an already-cached VTT/SRT/clean.txt transcript (strictly read-only) before calling YouTube."""
    vid = video_id.strip()
    if not vid:
        return None
    candidates = [
        TRANSCRIPT_CACHE_DIR / f"{vid}.vtt",
        TRANSCRIPT_CACHE_DIR / f"{vid}.pt-orig.vtt",
        TRANSCRIPT_CACHE_DIR / f"{vid}.pt.vtt",
        TRANSCRIPT_CACHE_DIR / f"{vid}.clean.txt",
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > 80:
            return p
    for d in extra_dirs or []:
        if not d.exists():
            continue
        for pat in (f"{vid}.pt-orig.vtt", f"{vid}.pt.vtt", f"{vid}.vtt", f"{vid}.clean.txt", f"{vid}.srt"):
            direct = d / pat
            if direct.exists() and direct.stat().st_size > 80:
                return direct
            # One-level recursive fallback for scouting-DDMM/subs/ layout
            for hit in d.rglob(pat):
                if hit.is_file() and hit.stat().st_size > 80:
                    return hit
    return None


def _make_backlog_id(channel_id: str, video_id: str, start_sec: float, end_sec: float) -> str:
    bucket_s = int(round(start_sec / 8.0)) * 8
    bucket_e = int(round(end_sec / 8.0)) * 8
    raw = f"{normalize_channel_id(channel_id)}:{video_id}:{bucket_s}:{bucket_e}"
    return "bl_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _clean_caption_text(text: str) -> str:
    txt = STRAY_TAG_RE.sub(" ", text or "")
    txt = re.sub(r"\s*>>\s*", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def build_utterance_units(cues: list[tuple[float, float, str]]) -> list[dict[str, Any]]:
    """Splits raw VTT/SRT/clean.txt cues into sentence/speaker-turn units with interpolated timestamps."""
    units: list[dict[str, Any]] = []
    prev_end = cues[0][0] if cues else 0.0

    for st, en, raw_txt in cues:
        txt = (raw_txt or "").strip()
        if not txt:
            continue
        dur = max(0.3, en - st)
        gap_before = max(0.0, st - prev_end)
        parts = [p.strip() for p in SENT_SPLIT_RE.split(txt) if p.strip()]
        if not parts:
            continue

        total_chars = max(1, sum(len(p) for p in parts))
        cur_t = st
        for p_idx, part in enumerate(parts):
            frac = len(part) / total_chars
            p_end = en if p_idx == len(parts) - 1 else min(en, cur_t + dur * frac)
            has_speaker_shift = part.startswith(">>")
            clean_p = _clean_caption_text(part)
            if not clean_p:
                cur_t = p_end
                continue
            prev_ended_sent = bool(units and units[-1]["ends_sentence"])
            is_sent_start = (
                p_idx > 0
                or has_speaker_shift
                or prev_ended_sent
                or (p_idx == 0 and gap_before >= 0.45)
                or len(units) == 0
            )
            ends_sent = bool(re.search(r"[.!?][\"”'’\)\]]*$", clean_p))
            units.append({
                "start": round(cur_t, 2),
                "end": round(max(p_end, cur_t + 0.25), 2),
                "text": clean_p,
                "raw": part,
                "gap_before": round(gap_before if p_idx == 0 else 0.0, 2),
                "speaker_shift": has_speaker_shift,
                "starts_sentence": is_sent_start,
                "ends_sentence": ends_sent,
                "word_count": len(clean_p.split()),
            })
            cur_t = p_end
        prev_end = max(prev_end, en)

    # Backfill gap_after for each unit
    for i in range(len(units)):
        if i + 1 < len(units):
            units[i]["gap_after"] = round(max(0.0, units[i + 1]["start"] - units[i]["end"]), 2)
            units[i]["next_speaker_shift"] = bool(units[i + 1]["speaker_shift"])
        else:
            units[i]["gap_after"] = 1.0
            units[i]["next_speaker_shift"] = False
    return units


def score_boundary_quality(
    transcript: str,
    *,
    starts_sentence: bool | None = None,
    ends_sentence: bool | None = None,
    gap_before: float = 0.0,
    gap_after: float = 0.0,
    next_speaker_shift: bool = False,
) -> dict[str, Any]:
    """Scores how cleanly a clip opens and closes (0-100) — no mid-sentence starts or dangling endings."""
    raw = (transcript or "").strip()
    if not raw:
        return {"boundary_score_0_100": 0.0, "clean_start": False, "clean_end": False, "issues": ["empty"]}

    stray_tags = len(STRAY_TAG_RE.findall(raw))
    clean = _clean_caption_text(raw)
    words = clean.split()
    tokens = TOKEN_RE.findall(clean.lower())
    if len(tokens) < 5:
        return {"boundary_score_0_100": 15.0, "clean_start": False, "clean_end": False, "issues": ["too_short"]}

    issues: list[str] = []
    first_word_raw = words[0]
    first_tok = tokens[0]
    first_two = " ".join(tokens[:2])
    first_5_txt = " ".join(words[:14]).lower()
    last_tok = tokens[-1]
    last_two = " ".join(tokens[-2:])
    last_20_txt = " ".join(words[-24:]).lower()

    # Infer sentence cleanliness from text if cue metadata was not supplied (e.g. external contender JSON)
    inferred_clean_start = bool(
        first_word_raw[:1].isupper()
        and first_tok not in ORPHAN_START_WORDS
        and not first_word_raw.startswith((",", ";", ":", ")"))
    )
    inferred_clean_end = bool(
        re.search(r"[.!?][\"”'’\)\]]*$", clean)
        and last_tok not in ORPHAN_END_WORDS
    )

    s_score = 18.0
    if starts_sentence is True or (starts_sentence is None and inferred_clean_start):
        s_score += 18.0
    elif gap_before >= 0.45:
        s_score += 11.0
    else:
        issues.append("mid_sentence_start")

    if first_word_raw[:1].islower():
        s_score -= 14.0
        if "mid_sentence_start" not in issues:
            issues.append("lowercase_start")

    if first_tok in ORPHAN_START_WORDS and not any(first_5_txt.startswith(op) for op in STRONG_OPENERS):
        s_score -= 14.0
        issues.append(f"orphan_opener:{first_tok}")

    if any(first_5_txt.startswith(op) for op in STRONG_OPENERS):
        s_score += 10.0

    # Hook tension in opening 14 words (question, number, contrast)
    if "?" in " ".join(words[:18]) or NUM_RE.search(" ".join(words[:18])):
        s_score += 6.0

    # Ending score (0-50)
    e_score = 18.0
    if ends_sentence is True or (ends_sentence is None and inferred_clean_end):
        e_score += 20.0
    elif gap_after >= 0.50 or next_speaker_shift:
        e_score += 10.0
    else:
        issues.append("mid_sentence_end")

    if last_tok in ORPHAN_END_WORDS or last_two in ("falta de", "perde a", "é o", "é a", "que o", "que a"):
        e_score -= 24.0
        issues.append(f"dangling_ending:{last_two}")

    if any(cl in last_20_txt for cl in STRONG_CLOSERS) or clean.endswith(("?", "!")):
        e_score += 12.0

    # Penalty for stray auto-caption noise tags ([roncando], [música], etc.)
    tag_pen = min(10.0, stray_tags * 4.0)
    if stray_tags > 0:
        issues.append(f"caption_tags:{stray_tags}")

    total = max(0.0, min(100.0, s_score + e_score - tag_pen))
    clean_start = (s_score >= 28.0) and ("mid_sentence_start" not in issues) and ("lowercase_start" not in issues)
    clean_end = (e_score >= 28.0) and ("mid_sentence_end" not in issues) and not any(
        x.startswith("dangling_ending") for x in issues
    )
    return {
        "boundary_score_0_100": round(total, 1),
        "start_score": round(max(0.0, min(50.0, s_score)), 1),
        "end_score": round(max(0.0, min(50.0, e_score)), 1),
        "clean_start": clean_start,
        "clean_end": clean_end,
        "issues": issues,
    }


def _score_bateia_window(
    text: str,
    f3_text: str,
    f5_text: str,
    dur_sec: float,
    model: dict[str, Any],
    clip_id: str,
) -> dict[str, Any]:
    pseudo_title = " ".join(f5_text.split()[:10]) or " ".join(text.split()[:10])
    styl = extract_stylometry(
        title=pseudo_title,
        caption="",
        transcript=text,
        duration_sec=dur_sec,
        first_3s_text=f3_text,
        first_5s_text=f5_text,
        first_cue_start_sec=0.0,
        speech_duration_sec=dur_sec * 0.92,
    )
    rec = {
        "clip_id": clip_id,
        "production": {"duration_sec": dur_sec, "duration_bucket": duration_bucket(dur_sec)},
        "text": {
            "title": pseudo_title,
            "caption": "",
            "transcript": text,
            "first_3s_text": f3_text,
            "first_5s_text": f5_text,
        },
        "stylometry": styl,
    }
    sc = score_record(rec, model)
    sc["comment_spark_proxy"] = float(styl.get("comment_spark_proxy") or 0.0)
    sc["pseudo_title"] = pseudo_title
    return sc


def _assemble_span(units: list[dict[str, Any]], i_start: int, i_end: int) -> dict[str, Any]:
    sub = units[i_start : i_end + 1]
    t0 = sub[0]["start"]
    t1 = sub[-1]["end"]
    dur = max(1.0, t1 - t0)
    full_text = " ".join(u["text"] for u in sub).strip()
    f3 = " ".join(u["text"] for u in sub if (u["start"] - t0) <= 3.2).strip()
    f5 = " ".join(u["text"] for u in sub if (u["start"] - t0) <= 5.2).strip()
    bq = score_boundary_quality(
        full_text,
        starts_sentence=bool(sub[0]["starts_sentence"]),
        ends_sentence=bool(sub[-1]["ends_sentence"]),
        gap_before=float(sub[0]["gap_before"]),
        gap_after=float(sub[-1]["gap_after"]),
        next_speaker_shift=bool(sub[-1]["next_speaker_shift"]),
    )
    return {
        "start_idx": i_start,
        "end_idx": i_end,
        "start_sec": round(t0, 1),
        "end_sec": round(t1, 1),
        "duration_sec": round(dur, 1),
        "duration_bucket": duration_bucket(dur),
        "transcript": full_text,
        "first_3s_text": f3,
        "first_5s_text": f5,
        "boundary": bq,
    }


def propose_windows_for_episode(
    transcript_path: Path,
    *,
    video_id: str,
    bateia_model: dict[str, Any],
    used_windows: list[tuple[float, float]] | None = None,
    skip_intro_sec: float = 35.0,
    top_lt60: int = 8,
    top_ge60: int = 8,
) -> list[dict[str, Any]]:
    """Exhaustively scans 100% of an episode across 4 scales and snaps edges to clean PT-BR boundaries."""
    cues = load_transcript_cues(transcript_path)
    if not cues:
        return []
    units = build_utterance_units(cues)
    if len(units) < 4:
        return []

    used = used_windows or []
    total_end = units[-1]["end"]
    n_u = len(units)

    # 1. Exhaustive multi-scale coarse scan (zero lost-in-the-middle)
    scales = [
        ("lt60", 34.0, 24.0, 55.0, 10.0, 42),
        ("lt60", 48.0, 26.0, 57.0, 12.0, 55),
        ("ge60", 68.0, 61.0, 88.0, 14.0, 95),
        ("ge60", 80.0, 62.0, 94.0, 16.0, 110),
    ]

    coarse_by_bucket: dict[str, list[dict[str, Any]]] = {"lt60": [], "ge60": []}
    for bname, win_sec, min_d, max_d, step_sec, min_words in scales:
        t = max(skip_intro_sec, units[0]["start"])
        u_idx = 0
        while t + min_d <= total_end:
            w_end = t + win_sec
            if overlaps_any(t, w_end, used, min_overlap_sec=8.0):
                t += step_sec
                continue
            while u_idx < n_u and units[u_idx]["end"] < t:
                u_idx += 1
            if u_idx >= n_u:
                break
            j = u_idx
            while j + 1 < n_u and units[j + 1]["start"] < w_end:
                j += 1
            if j <= u_idx:
                t += step_sec
                continue

            span = _assemble_span(units, u_idx, j)
            wc = len(span["transcript"].split())
            if wc < min_words or span["duration_sec"] < min_d * 0.85:
                t += step_sec
                continue

            cid = f"{video_id}_{int(span['start_sec'])}_{int(span['end_sec'])}"
            bsc = _score_bateia_window(
                span["transcript"],
                span["first_3s_text"],
                span["first_5s_text"],
                span["duration_sec"],
                bateia_model,
                cid,
            )
            coarse_score = float(bsc["viral_score_0_100"]) + 0.12 * float(span["boundary"]["boundary_score_0_100"])
            coarse_by_bucket[bname].append({
                "u_start": u_idx,
                "u_end": j,
                "min_d": min_d,
                "max_d": max_d,
                "start_sec": span["start_sec"],
                "end_sec": span["end_sec"],
                "coarse_score": coarse_score,
                "bateia_score": float(bsc["viral_score_0_100"]),
            })
            t += step_sec

    # 2. Pick top non-overlapping coarse peaks per bucket, then snap boundaries (+/-10s)
    snapped_candidates: list[dict[str, Any]] = []
    for bname, limit in (("lt60", top_lt60), ("ge60", top_ge60)):
        pool = sorted(coarse_by_bucket[bname], key=lambda x: x["coarse_score"], reverse=True)
        picked_seeds: list[dict[str, Any]] = []
        seed_spans: list[tuple[float, float]] = []
        for item in pool:
            if len(picked_seeds) >= limit:
                break
            if overlaps_any(item["start_sec"], item["end_sec"], seed_spans, min_overlap_sec=8.0):
                continue
            picked_seeds.append(item)
            seed_spans.append((item["start_sec"], item["end_sec"]))

        for seed in picked_seeds:
            s0, e0 = seed["u_start"], seed["u_end"]
            min_d, max_d = seed["min_d"], seed["max_d"]

            # Candidate start indices within +/-10s around s0
            cand_starts: list[int] = []
            for ds in range(-4, 5):
                si = s0 + ds
                if 0 <= si < n_u and abs(units[si]["start"] - units[s0]["start"]) <= 10.5:
                    cand_starts.append(si)
            if s0 not in cand_starts:
                cand_starts.append(s0)

            # Candidate end indices within +/-10s around e0
            cand_ends: list[int] = []
            for de in range(-4, 5):
                ei = e0 + de
                if 0 <= ei < n_u and abs(units[ei]["end"] - units[e0]["end"]) <= 10.5:
                    cand_ends.append(ei)
            if e0 not in cand_ends:
                cand_ends.append(e0)

            best_obj = -1e9
            best_pack: dict[str, Any] | None = None
            for si in cand_starts:
                # Prioritize clean starts when many exist
                for ei in cand_ends:
                    if ei <= si + 1:
                        continue
                    dur = units[ei]["end"] - units[si]["start"]
                    if dur < min_d or dur > max_d:
                        continue
                    if overlaps_any(units[si]["start"], units[ei]["end"], used, min_overlap_sec=8.0):
                        continue
                    span = _assemble_span(units, si, ei)
                    if len(span["transcript"].split()) < 38:
                        continue
                    cid = f"{video_id}_{int(span['start_sec'])}_{int(span['end_sec'])}"
                    bsc = _score_bateia_window(
                        span["transcript"],
                        span["first_3s_text"],
                        span["first_5s_text"],
                        span["duration_sec"],
                        bateia_model,
                        cid,
                    )
                    b_score = float(span["boundary"]["boundary_score_0_100"])
                    bateia_s = float(bsc["viral_score_0_100"])
                    # Strongly prefer clean rhetorical edges without losing Bateia viral punch
                    obj = 0.58 * bateia_s + 0.42 * b_score
                    if span["boundary"]["clean_start"]:
                        obj += 4.0
                    if span["boundary"]["clean_end"]:
                        obj += 4.5
                    if obj > best_obj:
                        best_obj = obj
                        best_pack = {
                            "video_id": video_id,
                            "clip_id": cid,
                            "bucket_group": bname,
                            "window": f"{sec_to_hms(span['start_sec'])}-{sec_to_hms(span['end_sec'])}",
                            "start_sec": span["start_sec"],
                            "end_sec": span["end_sec"],
                            "duration_sec": span["duration_sec"],
                            "duration_bucket": span["duration_bucket"],
                            "transcript": span["transcript"],
                            "opening_5s": span["first_5s_text"][:220],
                            "proposed_title": bsc["pseudo_title"],
                            "bateia_score_0_100": round(bateia_s, 1),
                            "comment_spark_proxy": round(float(bsc["comment_spark_proxy"]), 3),
                            "boundary_score_0_100": b_score,
                            "clean_start": bool(span["boundary"]["clean_start"]),
                            "clean_end": bool(span["boundary"]["clean_end"]),
                            "boundary_issues": span["boundary"]["issues"],
                            "snap_objective": round(obj, 2),
                        }
            if best_pack:
                snapped_candidates.append(best_pack)

    # Final episode-level dedup keeping highest objective per overlap cluster
    snapped_candidates.sort(key=lambda x: x["snap_objective"], reverse=True)
    final: list[dict[str, Any]] = []
    final_spans: list[tuple[float, float]] = []
    for c in snapped_candidates:
        if overlaps_any(c["start_sec"], c["end_sec"], final_spans, min_overlap_sec=6.0):
            continue
        final.append(c)
        final_spans.append((c["start_sec"], c["end_sec"]))
    return final


def score_with_farol_worker(
    *,
    clip_id: str,
    title: str,
    transcript: str,
    duration_sec: float,
    channel_id: str = DEFAULT_CHANNEL_ID,
    worker_url: str = DEFAULT_WORKER_URL,
    timeout: int = 30,
) -> dict[str, Any] | None:
    """Scores a candidate clip with warm Champion Lume Farol 3.1 via HTTP GPU worker."""
    payload = json.dumps({
        "clip_id": clip_id,
        "channel_id": normalize_channel_id(channel_id),
        "title": title,
        "transcript": transcript,
        "duration_sec": float(duration_sec),
        "lang": "pt",
        "log_prediction": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{worker_url.rstrip('/')}/score",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None
    return None


def worker_is_online(worker_url: str = DEFAULT_WORKER_URL) -> bool:
    try:
        with urllib.request.urlopen(f"{worker_url.rstrip('/')}/health", timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


HOUSEKEEPING_PATTERNS = (
    "super chat", "superchat", "vamos fazer mais duas rodadas", "deixa o like",
    "se inscreve no canal", "ativa o sininho", "manda o pix", "apoia-se", "apoiase",
    "link na descrição", "link na descricao", "patrocinador", "cupom de desconto",
    "intervalo comercial", "voltamos já", "voltamos ja", "boa noite galera",
)


def triage_candidate_local(
    cand: dict[str, Any],
    *,
    channel_id: str,
    use_gpu_worker: bool = True,
    worker_url: str = DEFAULT_WORKER_URL,
) -> dict[str, Any]:
    """Anti-Goodhart Stage-1.5 editorial gate: rejects host housekeeping, superchat banter, and incoherent fragments."""
    tr = str(cand.get("transcript") or "").strip()
    low = tr.lower()
    hits = [p for p in HOUSEKEEPING_PATTERNS if p in low]
    if hits:
        return {
            "triage_passed": False,
            "editorial_score_1_5": 1,
            "is_housekeeping": True,
            "reason": f"housekeeping_phrase:{hits[0]}",
        }
    if not use_gpu_worker:
        return {"triage_passed": True, "editorial_score_1_5": 4, "is_housekeeping": False, "reason": "heuristic_ok"}

    ch_cfg = get_channel_config(normalize_channel_id(channel_id))
    speaker_hint = str(ch_cfg.get("speaker_query") or "").strip()
    speaker_rule = (
        f"- Verifique se o trecho tem fala substancial alinhada ao foco do canal ({speaker_hint}), e NÃO é apenas monólogo de um adversário ou conversa de bastidor/superchat.\n"
        if speaker_hint and normalize_channel_id(channel_id) == "primary"
        else "- Verifique se o trecho é uma fala substancial com argumento/história/humor claro, e NÃO conversa de bastidor/superchat/recado de live.\n"
    )
    prompt = (
        "Você é editor-chefe rigoroso de cortes curtos virais no Brasil (TikTok / Reels).\n"
        "Avalie se a transcrição abaixo serve como um corte INDEPENDENTE e BOM (não é recado de live, superchat, bastidor técnico nem fala solta sem contexto).\n"
        f"{speaker_rule}"
        "Responda ESTRITAMENTE em JSON válido com as chaves:\n"
        '{"pass": true/false, "editorial_score": 1-5, "is_housekeeping": true/false, "reason": "frase curta"}\n\n'
        f"VÍDEO: {str(cand.get('video_title') or '')[:120]}\n"
        f"TRANSCRIÇÃO ({cand.get('duration_sec')}s):\n{tr[:1200]}"
    )
    parsed, _dt, err, _model = call_worker_json(prompt, worker_url=worker_url, temperature=0.1, max_new_tokens=160, timeout=45)
    if isinstance(parsed, dict) and not err:
        ed_sc = int(parsed.get("editorial_score") or 3)
        hk = bool(parsed.get("is_housekeeping", False))
        passed = bool(parsed.get("pass", True)) and (not hk) and ed_sc >= 3
        return {
            "triage_passed": passed,
            "editorial_score_1_5": max(1, min(5, ed_sc)),
            "is_housekeeping": hk,
            "reason": str(parsed.get("reason") or "ok")[:140],
        }
    return {"triage_passed": True, "editorial_score_1_5": 3, "is_housekeeping": False, "reason": "worker_skip"}


def _attach_farol_and_titles(
    candidates: list[dict[str, Any]],
    *,
    channel_id: str,
    use_gpu_worker: bool = True,
    rewrite_titles: bool = True,
    rewrite_top_n: int = 12,
    worker_url: str = DEFAULT_WORKER_URL,
) -> list[dict[str, Any]]:
    """Scores full transcripts with Farol 3.1, generates Lapida 1.2 grounded titles for top-N, and re-scores."""
    gpu_live = use_gpu_worker and worker_is_online(worker_url)
    for c in candidates:
        if gpu_live:
            fs = score_with_farol_worker(
                clip_id=c["clip_id"],
                title=c["proposed_title"],
                transcript=c["transcript"],
                duration_sec=c["duration_sec"],
                channel_id=channel_id,
                worker_url=worker_url,
            )
            if fs:
                c["farol_score_0_100"] = round(float(fs.get("viral_score_0_100") or 0.0), 1)
                c["farol_tier"] = str(fs.get("tier") or "B")
                c["farol_model_version"] = str(fs.get("model_version") or "lume-farol-3.1")
                c["scoring_profile"] = str(fs.get("scoring_profile") or "primary")
                c["p_breakout_3k"] = fs.get("p_breakout_3k")
                c["studio_fyp_z"] = fs.get("studio_fyp_z")
                c["predicted_save_z"] = fs.get("predicted_save_z")
                c["predicted_retention_z"] = fs.get("predicted_retention_z")
                c["br_generalist_z"] = fs.get("br_generalist_z")
                continue
        # Graceful CPU fallback when GPU worker is intentionally off (e.g. unit tests)
        c.setdefault("farol_score_0_100", round(float(c.get("bateia_score_0_100") or 50.0), 1))
        sc_val = float(c["farol_score_0_100"])
        c.setdefault("farol_tier", "A" if sc_val >= 65.0 else ("B" if sc_val >= 40.0 else "C"))
        c.setdefault("farol_model_version", "lume-bateia-1.3-fallback")
        c.setdefault("scoring_profile", "cpu_fallback")
        c.setdefault("p_breakout_3k", None)
        c.setdefault("studio_fyp_z", None)

    # Sort before title generation so Lapida 1.2 only spends ~3-4s/clip on genuine top contenders
    def _rank_key(x: dict[str, Any]) -> tuple[float, float]:
        f_sc = float(x.get("farol_score_0_100") or 0.0)
        b_sc = float(x.get("boundary_score_0_100") or 50.0)
        # Small boundary tie-breaker (+0..4 pts) so clean rhetorical edges win close ties
        return (f_sc + 0.06 * (b_sc - 50.0), b_sc)

    candidates.sort(key=_rank_key, reverse=True)

    if rewrite_titles and gpu_live:
        bateia_model = load_model(BATEIA_MODEL_PATH)
        passed_so_far = 0
        max_inspect = min(len(candidates), max(rewrite_top_n * 3, 24))
        for c in candidates[:max_inspect]:
            if passed_so_far >= rewrite_top_n:
                break
            # Stage-1.5 anti-Goodhart triage gate (rejects superchat/host chatter/opponent-only clips)
            tri = triage_candidate_local(c, channel_id=channel_id, use_gpu_worker=True, worker_url=worker_url)
            c["triage_passed"] = tri["triage_passed"]
            c["editorial_score_1_5"] = tri["editorial_score_1_5"]
            c["triage_reason"] = tri["reason"]
            if not tri["triage_passed"]:
                # Penalize failed triage clips so coherent editorial clips always outrank chatter
                c["farol_score_0_100"] = round(min(float(c.get("farol_score_0_100") or 0.0), 34.0), 1)
                c["farol_tier"] = "C"
                c["lapida_title_applied"] = False
                continue
            passed_so_far += 1
            try:
                rw = run_rewrite_best_of_n(
                    transcript=c["transcript"],
                    duration_sec=float(c["duration_sec"]),
                    ranker_model=bateia_model,
                    current_title=c["proposed_title"],
                    n_variants=5,
                    lang="pt",
                )
                passing = rw.get("best_candidates") or []
                if passing:
                    best_title = str(passing[0]["title"]).strip()
                    c["title_variants"] = [str(v["title"]).strip() for v in passing[:3]]
                    # Re-score winning grounded title with channel-conditioned Farol 3.1
                    fs2 = score_with_farol_worker(
                        clip_id=c["clip_id"],
                        title=best_title,
                        transcript=c["transcript"],
                        duration_sec=c["duration_sec"],
                        channel_id=channel_id,
                        worker_url=worker_url,
                    )
                    c["proposed_title"] = best_title
                    c["lapida_title_applied"] = True
                    if fs2:
                        c["farol_score_0_100"] = round(float(fs2.get("viral_score_0_100") or 0.0), 1)
                        c["farol_tier"] = str(fs2.get("tier") or c["farol_tier"])
                        c["p_breakout_3k"] = fs2.get("p_breakout_3k")
                        c["studio_fyp_z"] = fs2.get("studio_fyp_z")
            except Exception:
                c["lapida_title_applied"] = False

    else:
        for c in candidates:
            tri = triage_candidate_local(c, channel_id=channel_id, use_gpu_worker=False, worker_url=worker_url)
            c["triage_passed"] = tri["triage_passed"]
            c["editorial_score_1_5"] = tri["editorial_score_1_5"]
            c["triage_reason"] = tri["reason"]
            if not tri["triage_passed"]:
                c["farol_score_0_100"] = round(min(float(c.get("farol_score_0_100") or 0.0), 34.0), 1)
                c["farol_tier"] = "C"

    candidates.sort(key=_rank_key, reverse=True)
    return candidates


_PT_STOPWORDS = {
    "de", "da", "do", "das", "dos", "que", "em", "no", "na", "nos", "nas", "um", "uma",
    "por", "para", "pra", "com", "sem", "mas", "mais", "como", "isso", "esse", "essa",
    "este", "esta", "aqui", "ali", "entao", "então", "voce", "você", "eles", "elas",
    "nosso", "nossa", "muito", "muita", "tambem", "também", "quando", "onde", "porque",
    "pelo", "pela", "sobre", "entre", "agora", "hoje", "ainda", "tudo", "todo", "toda",
    "nao", "não", "sim", "ser", "ter", "vai", "foi", "sao", "são", "esta", "está",
    "tem", "tinha", "fazer", "gente", "coisa", "cara", "tipo", "aqui", "la", "lá",
}


def _topic_bag(text: str) -> dict[str, float]:
    counts: dict[str, float] = {}
    for tok in TOKEN_RE.findall((text or "").lower()):
        if len(tok) < 4 or tok in _PT_STOPWORDS:
            continue
        counts[tok] = counts.get(tok, 0.0) + 1.0
    if not counts:
        return {}
    norm = math.sqrt(sum(v * v for v in counts.values()))
    return {k: v / norm for k, v in counts.items()} if norm > 0 else {}


def _cosine_bag(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b[k] for k, v in a.items() if k in b)


def apply_7d_topic_saturation_penalty(
    candidates: list[dict[str, Any]],
    *,
    channel_id: str = DEFAULT_CHANNEL_ID,
    db_path: Path = DB_PATH,
    days: int = 7,
    sim_threshold: float = 0.42,
    max_penalty: float = 5.0,
) -> list[dict[str, Any]]:
    """Applies a light diversity penalty (max -5 pts above 0.42 cosine) against clips published in the last 7d.

    Preserves raw `farol_score_0_100` for calibration integrity and records `saturation_sim_7d`,
    `saturation_penalty`, and `slate_rank_score` transparently on every candidate.
    """
    ch = normalize_channel_id(channel_id)
    recent_bags: list[dict[str, float]] = []
    if db_path.exists():
        conn = connect_db(db_path)
        try:
            cutoff = (datetime.now(timezone.utc) - __import__("datetime").timedelta(days=days)).strftime("%Y-%m-%d")
            rows = conn.execute(
                """
                SELECT title FROM clips
                WHERE COALESCE(channel_id, 'primary') = ?
                  AND published_at IS NOT NULL AND substr(published_at, 1, 10) >= ?
                """,
                (ch, cutoff),
            ).fetchall()
            for r in rows:
                b = _topic_bag(str(r["title"] or ""))
                if b:
                    recent_bags.append(b)
            bl_rows = conn.execute(
                """
                SELECT proposed_title, opening_5s FROM clip_backlog
                WHERE channel_id = ? AND status IN ('claimed', 'published')
                  AND substr(updated_at_utc, 1, 10) >= ?
                """,
                (ch, cutoff),
            ).fetchall()
            for r in bl_rows:
                b = _topic_bag(f"{r['proposed_title'] or ''} {r['opening_5s'] or ''}")
                if b:
                    recent_bags.append(b)
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    for c in candidates:
        c_bag = _topic_bag(f"{c.get('proposed_title') or ''} {c.get('opening_5s') or ''} {str(c.get('transcript') or '')[:320]}")
        max_sim = max((_cosine_bag(c_bag, rb) for rb in recent_bags), default=0.0)
        pen = min(max_penalty, max(0.0, (max_sim - sim_threshold) * 10.0))
        f_sc = float(c.get("farol_score_0_100") or 0.0)
        b_sc = float(c.get("boundary_score_0_100") or 50.0)
        c["saturation_sim_7d"] = round(max_sim, 3)
        c["saturation_penalty"] = round(pen, 2)
        c["slate_rank_score"] = round(f_sc - pen + 0.05 * (b_sc - 50.0), 2)

    candidates.sort(key=lambda x: float(x.get("slate_rank_score") or x.get("farol_score_0_100") or 0.0), reverse=True)
    return candidates


def log_propose_discards(
    all_scored: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    *,
    channel_id: str = DEFAULT_CHANNEL_ID,
    db_path: Path = DB_PATH,
) -> int:
    """Logs non-selected / rejected candidates to SQLite `propose_discard_log` for selection-bias debiasing."""
    sel_ids = {str(c.get("clip_id") or "") for c in selected}
    now = _now_utc_iso()
    ch = normalize_channel_id(channel_id)
    logged = 0
    conn = connect_db(db_path)
    try:
        for c in all_scored:
            cid = str(c.get("clip_id") or "")
            if cid in sel_ids:
                continue
            vid = str(c.get("video_id") or "")
            if not vid:
                continue
            triage_ok = c.get("triage_passed")
            tier = str(c.get("farol_tier") or "B").upper()
            sat_pen = float(c.get("saturation_penalty") or 0.0)
            if triage_ok is False:
                reason = f"triage_rejected:{c.get('triage_reason') or 'editorial'}"
            elif tier == "C":
                reason = "tier_c_blocked"
            elif sat_pen >= 2.0:
                reason = "topic_saturation_7d"
            else:
                reason = "below_slate_cutoff"
            did = "dsc_" + hashlib.sha1(f"{ch}:{vid}:{c.get('start_sec')}:{now[:13]}".encode("utf-8")).hexdigest()[:12]
            conn.execute(
                """
                INSERT OR REPLACE INTO propose_discard_log (
                    discard_id, run_at_utc, channel_id, video_id, start_sec, end_sec,
                    duration_sec, proposed_title, farol_score_0_100, farol_tier,
                    bateia_score_0_100, boundary_score_0_100, triage_passed, triage_reason,
                    saturation_sim_7d, saturation_penalty, discard_reason, opening_5s
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    did, now, ch, vid, c.get("start_sec"), c.get("end_sec"),
                    c.get("duration_sec"), str(c.get("proposed_title") or "")[:160],
                    c.get("farol_score_0_100"), tier, c.get("bateia_score_0_100"),
                    c.get("boundary_score_0_100"),
                    None if triage_ok is None else (1 if triage_ok else 0),
                    str(c.get("triage_reason") or "")[:120],
                    c.get("saturation_sim_7d"), sat_pen, reason,
                    str(c.get("opening_5s") or "")[:220],
                ),
            )
            logged += 1
        conn.commit()
    except sqlite3.Error:
        pass
    finally:
        conn.close()
    return logged


def select_balanced_slate(
    candidates: list[dict[str, Any]],
    *,
    count: int = 9,
    min_ge60_ratio: float = 0.45,
    max_per_video: int = 4,
    allow_tier_c: bool = False,
) -> list[dict[str, Any]]:
    """Selects top non-overlapping candidates meeting >=60s Creator Rewards balance and per-video cap."""
    eligible = [c for c in candidates if allow_tier_c or str(c.get("farol_tier") or "B").upper() != "C"]
    target_ge60 = max(1, int(math.ceil(count * min_ge60_ratio))) if count >= 2 else 0

    picked: list[dict[str, Any]] = []
    per_vid: dict[str, int] = {}
    spans_by_vid: dict[str, list[tuple[float, float]]] = {}

    def _try_add(c: dict[str, Any]) -> bool:
        vid = str(c["video_id"])
        if per_vid.get(vid, 0) >= max_per_video:
            return False
        if overlaps_any(float(c["start_sec"]), float(c["end_sec"]), spans_by_vid.get(vid, []), min_overlap_sec=6.0):
            return False
        picked.append(c)
        per_vid[vid] = per_vid.get(vid, 0) + 1
        spans_by_vid.setdefault(vid, []).append((float(c["start_sec"]), float(c["end_sec"])))
        return True

    # Pass 1: secure >=60s Creator Rewards quota
    for c in eligible:
        if len(picked) >= target_ge60:
            break
        if float(c.get("duration_sec") or 0.0) >= 60.0:
            _try_add(c)

    # Pass 2: fill remaining slots with overall highest Farol-ranked clips
    for c in eligible:
        if len(picked) >= count:
            break
        if c in picked:
            continue
        _try_add(c)

    picked.sort(key=lambda x: float(x.get("farol_score_0_100") or 0.0), reverse=True)
    return picked


# ---------------------------------------------------------------------------
# Permanent Farol-Ranked Video Backlog (SQLite + staging JSON)
# ---------------------------------------------------------------------------

def upsert_backlog_items(
    items: list[dict[str, Any]],
    *,
    channel_id: str = DEFAULT_CHANNEL_ID,
    proposer_source: str = LOCAL_PROPOSE_VERSION,
    min_tier: str = "B",
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Persists unused Tier A/B clip proposals into SQLite `clip_backlog` with overlap deduplication."""
    ch = normalize_channel_id(channel_id)
    allowed_tiers = {"A"} if min_tier.upper() == "A" else {"A", "B"}
    now = _now_utc_iso()
    conn = connect_db(db_path)
    inserted = 0
    updated = 0
    skipped = 0
    saved_ids: list[str] = []

    try:
        for item in items:
            tier = str(item.get("farol_tier") or "C").upper()
            if tier not in allowed_tiers:
                skipped += 1
                continue
            vid = str(item.get("video_id") or "").strip()
            if not vid:
                skipped += 1
                continue
            st = float(item.get("start_sec") or 0.0)
            en = float(item.get("end_sec") or 0.0)
            dur = float(item.get("duration_sec") or max(0.0, en - st))
            if dur < 15.0:
                skipped += 1
                continue

            # Check existing rows for same channel + video to avoid duplicate overlapping ideas
            existing = conn.execute(
                """
                SELECT backlog_id, start_sec, end_sec, farol_score_0_100, status
                FROM clip_backlog
                WHERE channel_id = ? AND video_id = ?
                """,
                (ch, vid),
            ).fetchall()

            overlap_row = None
            for row in existing:
                ov = min(en, float(row["end_sec"])) - max(st, float(row["start_sec"]))
                if ov >= 8.0:
                    overlap_row = row
                    break

            new_score = float(item.get("farol_score_0_100") or 0.0)
            if overlap_row is not None:
                # Never overwrite already claimed/published items; update available item only if higher score
                if overlap_row["status"] in ("claimed", "published"):
                    skipped += 1
                    continue
                if new_score > float(overlap_row["farol_score_0_100"] or -1.0) + 0.5:
                    conn.execute(
                        """
                        UPDATE clip_backlog
                        SET start_sec=?, end_sec=?, duration_sec=?, duration_bucket=?,
                            proposed_title=?, title_variants_json=?, transcript=?, opening_5s=?,
                            farol_score_0_100=?, farol_tier=?, farol_model_version=?,
                            studio_fyp_z=?, p_breakout_3k=?, bateia_score_0_100=?,
                            boundary_score_0_100=?, proposer_source=?, updated_at_utc=?
                        WHERE backlog_id=?
                        """,
                        (
                            st, en, dur, duration_bucket(dur),
                            str(item.get("proposed_title") or ""),
                            json.dumps(item.get("title_variants") or [], ensure_ascii=False),
                            str(item.get("transcript") or ""),
                            str(item.get("opening_5s") or ""),
                            new_score, tier,
                            str(item.get("farol_model_version") or "lume-farol-3.1"),
                            item.get("studio_fyp_z"),
                            item.get("p_breakout_3k"),
                            item.get("bateia_score_0_100"),
                            item.get("boundary_score_0_100"),
                            proposer_source, now,
                            overlap_row["backlog_id"],
                        ),
                    )
                    updated += 1
                    saved_ids.append(str(overlap_row["backlog_id"]))
                else:
                    skipped += 1
                continue

            bid = _make_backlog_id(ch, vid, st, en)
            conn.execute(
                """
                INSERT OR REPLACE INTO clip_backlog (
                    backlog_id, channel_id, video_id, video_url, video_title,
                    source_channel, source_lane, start_sec, end_sec, duration_sec,
                    duration_bucket, proposed_title, title_variants_json, transcript,
                    opening_5s, farol_score_0_100, farol_tier, farol_model_version,
                    studio_fyp_z, p_breakout_3k, bateia_score_0_100, boundary_score_0_100,
                    proposer_source, status, claimed_clip_id, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'available', NULL, ?, ?)
                """,
                (
                    bid, ch, vid,
                    str(item.get("video_url") or f"https://www.youtube.com/watch?v={vid}"),
                    str(item.get("video_title") or ""),
                    str(item.get("source_channel") or item.get("channel") or ""),
                    str(item.get("source_lane") or ""),
                    st, en, dur, duration_bucket(dur),
                    str(item.get("proposed_title") or ""),
                    json.dumps(item.get("title_variants") or [], ensure_ascii=False),
                    str(item.get("transcript") or ""),
                    str(item.get("opening_5s") or ""),
                    new_score, tier,
                    str(item.get("farol_model_version") or "lume-farol-3.1"),
                    item.get("studio_fyp_z"),
                    item.get("p_breakout_3k"),
                    item.get("bateia_score_0_100"),
                    item.get("boundary_score_0_100"),
                    proposer_source, now, now,
                ),
            )
            inserted += 1
            saved_ids.append(bid)
        conn.commit()
    finally:
        conn.close()

    return {"inserted": inserted, "updated": updated, "skipped": skipped, "saved_ids": saved_ids}


def list_backlog(
    *,
    channel_id: str = DEFAULT_CHANNEL_ID,
    status: str = "available",
    bucket: str | None = None,
    limit: int = 25,
    db_path: Path = DB_PATH,
    sync_used_windows: bool = True,
) -> list[dict[str, Any]]:
    ch = normalize_channel_id(channel_id)
    conn = connect_db(db_path)
    try:
        rows = conn.execute(
            """
            SELECT * FROM clip_backlog
            WHERE channel_id = ? AND status = ?
            ORDER BY farol_score_0_100 DESC, boundary_score_0_100 DESC, created_at_utc DESC
            LIMIT ?
            """,
            (ch, status, max(limit * 2, 50)),
        ).fetchall()
    finally:
        conn.close()

    used_path = resolve_used_windows_path(ch) if sync_used_windows else None
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        if bucket == "ge60" and float(d["duration_sec"]) < 60.0:
            continue
        if bucket == "lt60" and float(d["duration_sec"]) >= 60.0:
            continue
        if used_path and used_path.exists():
            used = load_used_windows(used_path, d["video_id"])
            if overlaps_any(float(d["start_sec"]), float(d["end_sec"]), used, min_overlap_sec=8.0):
                continue
        d["window"] = f"{sec_to_hms(float(d['start_sec']))}-{sec_to_hms(float(d['end_sec']))}"
        try:
            d["title_variants"] = json.loads(d.get("title_variants_json") or "[]")
        except json.JSONDecodeError:
            d["title_variants"] = []
        out.append(d)
        if len(out) >= limit:
            break
    return out


def update_backlog_status(
    backlog_id: str,
    *,
    status: str,
    claimed_clip_id: str | None = None,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    now = _now_utc_iso()
    conn = connect_db(db_path)
    try:
        cur = conn.execute(
            "UPDATE clip_backlog SET status=?, claimed_clip_id=COALESCE(?, claimed_clip_id), updated_at_utc=? WHERE backlog_id=?",
            (status, claimed_clip_id, now, backlog_id),
        )
        conn.commit()
        return {"ok": cur.rowcount > 0, "backlog_id": backlog_id, "status": status, "claimed_clip_id": claimed_clip_id}
    finally:
        conn.close()


def export_backlog_json(channel_id: str = DEFAULT_CHANNEL_ID, db_path: Path = DB_PATH) -> Path:
    ch = normalize_channel_id(channel_id)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    items = list_backlog(channel_id=ch, status="available", limit=60, db_path=db_path)
    out_path = STAGING_DIR / f"backlog_{ch}.json"
    out_path.write_text(
        json.dumps(
            {
                "channel_id": ch,
                "generated_at_utc": _now_utc_iso(),
                "available_count": len(items),
                "items": items,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return out_path


# ---------------------------------------------------------------------------
# End-to-End Local Propose Pipeline (`./lume propose`)
# ---------------------------------------------------------------------------

def run_local_propose(
    *,
    channel_id: str = DEFAULT_CHANNEL_ID,
    count: int = 9,
    mine_top: int = 4,
    video_ids: list[str] | None = None,
    scout_json: Path | None = None,
    transcript_dirs: list[Path] | None = None,
    use_gpu_worker: bool = True,
    rewrite_titles: bool = True,
    save_backlog: bool = True,
    no_buzz: bool = False,
    whisper_fallback: bool = True,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Runs the complete 100% local scout + clip proposal pipeline and populates `clip_backlog`."""
    t0 = time.perf_counter()
    ch = normalize_channel_id(channel_id)
    bateia_model = load_model(BATEIA_MODEL_PATH)
    used_path = resolve_used_windows_path(ch)

    episodes: list[dict[str, Any]] = []
    veio_summary: dict[str, Any] | None = None

    if video_ids:
        for vid in video_ids:
            v = vid.strip()
            if not v:
                continue
            episodes.append({
                "video_id": v,
                "url": f"https://www.youtube.com/watch?v={v}",
                "title": v,
                "channel": "",
                "source_lane": "manual_video",
            })
    elif scout_json and scout_json.exists():
        raw = json.loads(scout_json.read_text(encoding="utf-8"))
        ranked = raw.get("top_episodes") or raw.get("ranked_videos") or raw.get("discovered_episodes") or []
        episodes = [e for e in ranked if e.get("ready_to_cut", True)][:mine_top]
    else:
        ch_cfg = get_channel_config(ch)
        q_raw = str(ch_cfg.get("speaker_query") or "").strip()
        queries = list(ch_cfg.get("search_queries") or []) or [q.strip() for q in q_raw.split(",") if q.strip()]
        veio_out = run_discovery(
            channels=list(ch_cfg.get("source_channels") or []),
            search_queries=queries,
            mine_top=mine_top,
            use_buzz=not no_buzz,
            db_path=db_path,
            used_windows_path=used_path,
            channel_id=ch,
            whisper_fallback=whisper_fallback,
        )
        ranked_eps = list(veio_out.get("top_episodes") or veio_out.get("ranked_videos") or [])
        deferred_eps = list(veio_out.get("deferred_queue") or veio_out.get("deferred_videos") or [])
        veio_summary = {
            "total_discovered": len(ranked_eps),
            "ready_count": sum(1 for v in ranked_eps if v.get("ready_to_cut", True)),
            "deferred_count": len(deferred_eps),
        }
        # Prefer episodes that aren't already saturated in clip_backlog (>=3 unused clips waiting)
        ready_eps = [v for v in ranked_eps if v.get("ready_to_cut", True)]
        fresh_eps = [v for v in ready_eps if int(v.get("available_backlog_clips") or 0) < 3]
        episodes = (fresh_eps + [v for v in ready_eps if v not in fresh_eps])[:mine_top]

    # Collect already-claimed/published backlog windows so we never re-propose them
    conn = connect_db(db_path)
    try:
        claimed_rows = conn.execute(
            "SELECT video_id, start_sec, end_sec FROM clip_backlog WHERE channel_id=? AND status IN ('claimed','published')",
            (ch,),
        ).fetchall()
    finally:
        conn.close()
    claimed_by_vid: dict[str, list[tuple[float, float]]] = {}
    for r in claimed_rows:
        claimed_by_vid.setdefault(str(r["video_id"]), []).append((float(r["start_sec"]), float(r["end_sec"])))

    all_candidates: list[dict[str, Any]] = []
    episode_reports: list[dict[str, Any]] = []

    for ep in episodes:
        vid = str(ep.get("video_id") or "").strip()
        if not vid:
            continue
        url = str(ep.get("url") or f"https://www.youtube.com/watch?v={vid}")
        vtt_path = find_local_transcript(vid, transcript_dirs)
        transcript_source = "cached_vtt"
        if vtt_path is None:
            mined = fetch_ephemeral_captions_and_mine(
                video_url=url,
                top_k=2,
                video_id=vid,
                duration_sec=ep.get("duration_sec"),
                whisper_fallback=whisper_fallback,
            )
            transcript_source = str(mined.get("transcript_source") or "none")
            p_str = mined.get("transcript_vtt_path")
            vtt_path = Path(p_str) if p_str else find_local_transcript(vid, transcript_dirs)

        if vtt_path is None or not (vtt_path.exists() and vtt_path.stat().st_size > 80):
            episode_reports.append({"video_id": vid, "ok": False, "reason": "no_transcript"})
            continue

        used = load_used_windows(used_path, vid) if used_path else []
        used.extend(claimed_by_vid.get(vid, []))

        ep_cands = propose_windows_for_episode(
            vtt_path,
            video_id=vid,
            bateia_model=bateia_model,
            used_windows=used,
            top_lt60=8,
            top_ge60=8,
        )
        for c in ep_cands:
            c["video_url"] = url
            c["video_title"] = str(ep.get("title") or vid)
            c["source_channel"] = str(ep.get("channel") or "")
            c["source_lane"] = str(ep.get("source_lane") or ep.get("surface") or "veio_local")
        all_candidates.extend(ep_cands)
        episode_reports.append({
            "video_id": vid,
            "title": str(ep.get("title") or vid),
            "ok": True,
            "transcript_source": transcript_source,
            "snapped_candidates": len(ep_cands),
            "used_windows_skipped": len(used),
        })

    scored = _attach_farol_and_titles(
        all_candidates,
        channel_id=ch,
        use_gpu_worker=use_gpu_worker,
        rewrite_titles=rewrite_titles,
        rewrite_top_n=max(count + 4, 12),
    )
    scored = apply_7d_topic_saturation_penalty(scored, channel_id=ch, db_path=db_path)
    selected = select_balanced_slate(scored, count=count, min_ge60_ratio=0.45, max_per_video=4)
    discards_logged = log_propose_discards(scored, selected, channel_id=ch, db_path=db_path) if save_backlog else 0

    backlog_stats = {"inserted": 0, "updated": 0, "skipped": 0, "saved_ids": []}
    backlog_file: str | None = None
    if save_backlog and scored:
        # Save ALL Tier A/B candidates (not just top-9) so overflow gems build a rich reusable backlog!
        backlog_stats = upsert_backlog_items(
            scored[: max(count * 3, 24)],
            channel_id=ch,
            proposer_source=LOCAL_PROPOSE_VERSION,
            min_tier="B",
            db_path=db_path,
        )
        backlog_file = str(export_backlog_json(channel_id=ch, db_path=db_path))

    ge60_cnt = sum(1 for c in selected if float(c["duration_sec"]) >= 60.0)
    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "engine": LOCAL_PROPOSE_VERSION,
        "channel_id": ch,
        "generated_at_utc": _now_utc_iso(),
        "elapsed_sec": elapsed,
        "veio_summary": veio_summary,
        "episodes_processed": episode_reports,
        "total_candidates_scored": len(scored),
        "selected_count": len(selected),
        "ge60_count": ge60_cnt,
        "ge60_share": round(ge60_cnt / len(selected), 3) if selected else 0.0,
        "mean_farol_score": round(sum(float(c["farol_score_0_100"]) for c in selected) / len(selected), 2) if selected else 0.0,
        "mean_boundary_score": round(sum(float(c["boundary_score_0_100"]) for c in selected) / len(selected), 1) if selected else 0.0,
        "backlog_stats": backlog_stats,
        "backlog_json_path": backlog_file,
        "discards_logged": discards_logged,
        "proposed_clips": selected,
    }
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    out_file = STAGING_DIR / f"propose_{ch}_latest.json"
    out_file.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    out["output_json_path"] = str(out_file)
    return out


# ---------------------------------------------------------------------------
# Weekly Sonnet Low Miss-Audit & Head-to-Head Benchmark (`./lume scout-audit`)
# ---------------------------------------------------------------------------

def run_scout_audit(
    *,
    sonnet_json_path: Path,
    veio_json_path: Path | None = None,
    transcript_dirs: list[Path] | None = None,
    channel_id: str = DEFAULT_CHANNEL_ID,
    use_gpu_worker: bool = True,
    rewrite_titles: bool = True,
    save_backlog: bool = True,
    whisper_fallback: bool = True,
    ignore_used_windows: bool = False,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Benchmarks local Lume Veio + Lume Propose head-to-head against a weekly Sonnet Low run.

    1. Audits episode discovery recall & logs missed videos to `scout_miss_log`.
    2. Runs Local Propose on the exact same episodes Sonnet clipped, scoring BOTH sets with Champion
       Lume Farol 3.1 + boundary quality + P(>=3k) + TikTok Studio FYP Gate.
    3. Logs any Sonnet clip that beat Local as a `missed_clip_moment` for next-iteration improvement.
    4. Saves all unused Tier A/B ideas from BOTH Local and Sonnet into `clip_backlog` (zero wasted runs).
    """
    t0 = time.perf_counter()
    ch = normalize_channel_id(channel_id)
    contender_raw = json.loads(sonnet_json_path.read_text(encoding="utf-8"))
    contender_name = str(contender_raw.get("contender") or "claude-sonnet-low")
    contender_eps = list(contender_raw.get("discovered_episodes") or [])
    contender_clips_in = list(contender_raw.get("proposed_clips") or [])

    audit_id = f"audit-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{ch}"
    now = _now_utc_iso()
    misses: list[dict[str, Any]] = []

    # --- Part A: Episode Discovery Miss-Audit (Veio vs Contender) ---
    veio_found_ids: set[str] = set()
    veio_deferred_ids: set[str] = set()
    veio_top_ids: set[str] = set()
    if veio_json_path and veio_json_path.exists():
        vraw = json.loads(veio_json_path.read_text(encoding="utf-8"))
        ranked_v = list(vraw.get("top_episodes") or vraw.get("ranked_videos") or [])
        deferred_v = list(vraw.get("deferred_queue") or vraw.get("deferred_videos") or [])
        veio_found_ids = {str(v.get("video_id") or "") for v in ranked_v if v.get("video_id")}
        veio_top_ids = {str(v.get("video_id") or "") for v in ranked_v[:10] if v.get("video_id")}
        veio_deferred_ids = {str(v.get("video_id") or "") for v in deferred_v if v.get("video_id")}

    ch_cfg = get_channel_config(ch)
    tracked_channels = {str(c).lower() for c in (ch_cfg.get("source_channels") or [])}
    speaker_q = str(ch_cfg.get("speaker_query") or "").split(",")[0].strip()
    veio_missed_eps = 0
    seeds_absorbed = 0
    for ep in contender_eps:
        vid = str(ep.get("video_id") or "").strip()
        if not vid or not veio_found_ids:
            continue
        if vid in veio_found_ids:
            continue
        veio_missed_eps += 1
        src_ch = str(ep.get("channel") or "").strip()
        src_ch_url = str(ep.get("channel_url") or "").strip()
        v_title = str(ep.get("title") or "").strip()
        if vid in veio_deferred_ids:
            cause = "embargo_deferred"
            action = "expected_24h_deferral_auto_released_tomorrow"
        elif src_ch and src_ch.lower() not in " ".join(tracked_channels):
            cause = "external_guest_channel_query_gap"
            action = f"auto_absorbed_seed_query: {src_ch}"
            # Permanently absorb missed guest channel / query into Veio's local seed table!
            if src_ch_url:
                if upsert_seed_source(channel_id=ch, seed_type="guest_channel", value=src_ch_url, label=src_ch, added_by=f"audit:{contender_name}", db_path=db_path).get("ok"):
                    seeds_absorbed += 1
            elif src_ch:
                q_val = f"{speaker_q} {src_ch}".strip() if (speaker_q and ch == "primary" and speaker_q.lower() not in src_ch.lower()) else src_ch
                if upsert_seed_source(channel_id=ch, seed_type="search_query", value=q_val, label=src_ch, added_by=f"audit:{contender_name}", db_path=db_path).get("ok"):
                    seeds_absorbed += 1
            # Also seed the missed video itself so Veio can inspect/mine it on future runs if unused
            upsert_seed_source(channel_id=ch, seed_type="seed_video", value=vid, label=v_title[:90], added_by=f"audit:{contender_name}", db_path=db_path)
        else:
            cause = "query_gap_or_ranking_cutoff"
            action = f"expand_veio_queries_for: {v_title[:55]}"
            upsert_seed_source(channel_id=ch, seed_type="seed_video", value=vid, label=v_title[:90], added_by=f"audit:{contender_name}", db_path=db_path)
        misses.append({
            "miss_id": f"{audit_id}_ep_{vid}",
            "miss_type": "missed_episode",
            "video_id": vid,
            "video_title": v_title,
            "source_channel": src_ch,
            "start_sec": None,
            "end_sec": None,
            "duration_sec": None,
            "contender_farol_score": None,
            "local_best_farol_score": None,
            "farol_gap": None,
            "root_cause": cause,
            "suggested_action": action,
            "backlog_id": None,
        })

    veio_recall = (
        round((len(contender_eps) - veio_missed_eps) / len(contender_eps), 4)
        if (contender_eps and veio_found_ids)
        else None
    )

    # --- Part B: Head-to-Head Clip Proposal Bake-Off on Identical Episodes ---
    bateia_model = load_model(BATEIA_MODEL_PATH)
    used_path = None if ignore_used_windows else resolve_used_windows_path(ch)

    # Group contender clips by video_id
    contender_by_vid: dict[str, list[dict[str, Any]]] = {}
    for c in contender_clips_in:
        vid = str(c.get("video_id") or "").strip()
        if vid:
            contender_by_vid.setdefault(vid, []).append(c)

    # Score contender clips with Champion Lume Farol 3.1 + Boundary Scorer
    contender_scored: list[dict[str, Any]] = []
    gpu_live = use_gpu_worker and worker_is_online()
    for idx, c in enumerate(contender_clips_in):
        vid = str(c.get("video_id") or "").strip()
        tr = str(c.get("transcript") or "").strip()
        title = str(c.get("proposed_title") or c.get("title") or "").strip()
        st = float(c.get("start_sec") or 0.0)
        en = float(c.get("end_sec") or 0.0)
        dur = float(c.get("duration_sec") or max(1.0, en - st))
        bq = score_boundary_quality(tr)
        bsc = _score_bateia_window(tr, " ".join(tr.split()[:10]), " ".join(tr.split()[:18]), dur, bateia_model, f"cont_{idx}")
        item: dict[str, Any] = {
            "clip_id": str(c.get("clip_id") or f"contender_{idx+1}"),
            "video_id": vid,
            "video_url": f"https://www.youtube.com/watch?v={vid}",
            "video_title": str(c.get("video_title") or ""),
            "source_channel": str(c.get("channel") or ""),
            "source_lane": "sonnet_audit",
            "proposed_title": title,
            "start_sec": st,
            "end_sec": en,
            "duration_sec": dur,
            "duration_bucket": duration_bucket(dur),
            "transcript": tr,
            "opening_5s": " ".join(tr.split()[:18]),
            "bateia_score_0_100": round(float(bsc["viral_score_0_100"]), 1),
            "boundary_score_0_100": bq["boundary_score_0_100"],
            "clean_start": bq["clean_start"],
            "clean_end": bq["clean_end"],
            "boundary_issues": bq["issues"],
        }
        if gpu_live:
            fs = score_with_farol_worker(
                clip_id=item["clip_id"],
                title=title,
                transcript=tr,
                duration_sec=dur,
                channel_id=ch,
            )
            if fs:
                item["farol_score_0_100"] = round(float(fs.get("viral_score_0_100") or 0.0), 1)
                item["farol_tier"] = str(fs.get("tier") or "B")
                item["farol_model_version"] = str(fs.get("model_version") or "lume-farol-3.1")
                item["p_breakout_3k"] = fs.get("p_breakout_3k")
                item["studio_fyp_z"] = fs.get("studio_fyp_z")
        item.setdefault("farol_score_0_100", item["bateia_score_0_100"])
        item.setdefault("farol_tier", "A" if item["farol_score_0_100"] >= 65.0 else ("B" if item["farol_score_0_100"] >= 40.0 else "C"))
        item.setdefault("farol_model_version", "lume-bateia-1.3-fallback")
        contender_scored.append(item)

    # Run Local Propose on the EXACT same videos (matching quota per video for a fair 1-to-1 comparison!)
    local_matched_clips: list[dict[str, Any]] = []
    local_all_pool: list[dict[str, Any]] = []
    episode_comparisons: list[dict[str, Any]] = []

    for vid, c_list in contender_by_vid.items():
        vtt_path = find_local_transcript(vid, transcript_dirs)
        if vtt_path is None:
            mined = fetch_ephemeral_captions_and_mine(
                video_url=f"https://www.youtube.com/watch?v={vid}",
                top_k=2,
                video_id=vid,
                whisper_fallback=whisper_fallback,
            )
            p_str = mined.get("transcript_vtt_path")
            if p_str:
                vtt_path = Path(p_str)
        if vtt_path is None or not (vtt_path.exists() and vtt_path.stat().st_size > 80):
            episode_comparisons.append({"video_id": vid, "ok": False, "reason": "no_transcript"})
            continue

        used = load_used_windows(used_path, vid) if used_path else []
        ep_cands = propose_windows_for_episode(
            vtt_path,
            video_id=vid,
            bateia_model=bateia_model,
            used_windows=used,
            top_lt60=8,
            top_ge60=8,
        )
        ep_meta = c_list[0]
        for lc in ep_cands:
            lc["video_url"] = f"https://www.youtube.com/watch?v={vid}"
            lc["video_title"] = str(ep_meta.get("video_title") or vid)
            lc["source_channel"] = str(ep_meta.get("channel") or "")
            lc["source_lane"] = "local_audit_match"

        k_ep = len(c_list)
        want_ge60 = sum(1 for x in c_list if float(x.get("duration_sec") or 0.0) >= 60.0)
        scored_ep = _attach_farol_and_titles(
            ep_cands,
            channel_id=ch,
            use_gpu_worker=use_gpu_worker,
            rewrite_titles=rewrite_titles,
            rewrite_top_n=max(k_ep + 3, 5),
        )
        local_all_pool.extend(scored_ep)
        picked_ep = select_balanced_slate(
            scored_ep,
            count=k_ep,
            min_ge60_ratio=(want_ge60 / k_ep) if k_ep else 0.5,
            max_per_video=k_ep,
            allow_tier_c=True,
        )
        local_matched_clips.extend(picked_ep)

        cont_ep_scored = [x for x in contender_scored if x["video_id"] == vid]
        l_mean = sum(float(x["farol_score_0_100"]) for x in picked_ep) / max(1, len(picked_ep))
        c_mean = sum(float(x["farol_score_0_100"]) for x in cont_ep_scored) / max(1, len(cont_ep_scored))
        l_top = max((float(x["farol_score_0_100"]) for x in picked_ep), default=0.0)
        c_top = max((float(x["farol_score_0_100"]) for x in cont_ep_scored), default=0.0)
        episode_comparisons.append({
            "video_id": vid,
            "video_title": str(ep_meta.get("video_title") or vid),
            "ok": True,
            "k_clips": k_ep,
            "local_farol_mean": round(l_mean, 2),
            "contender_farol_mean": round(c_mean, 2),
            "local_top_farol": round(l_top, 1),
            "contender_top_farol": round(c_top, 1),
            "local_wins_episode": l_mean >= c_mean,
        })

        # Log any contender clip that beat Local's best on this video as a structured miss
        for cc in cont_ep_scored:
            c_sc = float(cc["farol_score_0_100"])
            if c_sc > l_top + 1.5:
                overlapped_local = [
                    lx for lx in scored_ep
                    if overlaps_any(cc["start_sec"], cc["end_sec"], [(lx["start_sec"], lx["end_sec"])], min_overlap_sec=10.0)
                ]
                if not overlapped_local:
                    cause = "coarse_sieve_missed"
                    action = "raise_bateia_top_k_or_distill_missed_window"
                elif float(overlapped_local[0]["farol_score_0_100"]) < c_sc:
                    cause = "title_or_boundary_lift_gap"
                    action = "refine_lapida_title_or_boundary_window"
                else:
                    cause = "slate_selection_dropped"
                    action = "check_ge60_or_per_video_cap"
                misses.append({
                    "miss_id": f"{audit_id}_clip_{vid}_{int(cc['start_sec'])}",
                    "miss_type": "missed_clip_moment",
                    "video_id": vid,
                    "video_title": cc["video_title"],
                    "source_channel": cc["source_channel"],
                    "start_sec": cc["start_sec"],
                    "end_sec": cc["end_sec"],
                    "duration_sec": cc["duration_sec"],
                    "contender_farol_score": c_sc,
                    "local_best_farol_score": l_top,
                    "farol_gap": round(c_sc - l_top, 2),
                    "root_cause": cause,
                    "suggested_action": action,
                    "backlog_id": _make_backlog_id(ch, vid, cc["start_sec"], cc["end_sec"]),
                })

    # Save ALL unused Tier A/B clips from BOTH Local and Contender into the real Video Backlog!
    backlog_saved = 0
    backlog_file: str | None = None
    if save_backlog:
        bl_local = upsert_backlog_items(
            local_all_pool,
            channel_id=ch,
            proposer_source=LOCAL_PROPOSE_VERSION,
            min_tier="B",
            db_path=db_path,
        )
        bl_cont = upsert_backlog_items(
            contender_scored,
            channel_id=ch,
            proposer_source=f"audit:{contender_name}",
            min_tier="B",
            db_path=db_path,
        )
        backlog_saved = bl_local["inserted"] + bl_local["updated"] + bl_cont["inserted"] + bl_cont["updated"]
        backlog_file = str(export_backlog_json(channel_id=ch, db_path=db_path))

    def _mean(vals: list[float | None]) -> float | None:
        clean_v = [float(v) for v in vals if v is not None]
        return round(sum(clean_v) / len(clean_v), 4) if clean_v else None

    shared_ok = [e for e in episode_comparisons if e.get("ok")]
    shared_vids = {e["video_id"] for e in shared_ok}
    cont_shared = [c for c in contender_scored if c["video_id"] in shared_vids]

    l_f_mean = _mean([c["farol_score_0_100"] for c in local_matched_clips]) or 0.0
    c_f_mean = _mean([c["farol_score_0_100"] for c in cont_shared]) or 0.0
    f_delta = round(l_f_mean - c_f_mean, 2)

    l_b_mean = _mean([c["boundary_score_0_100"] for c in local_matched_clips]) or 0.0
    c_b_mean = _mean([c["boundary_score_0_100"] for c in cont_shared]) or 0.0
    b_delta = round(l_b_mean - c_b_mean, 1)

    l_p3k = _mean([c.get("p_breakout_3k") for c in local_matched_clips])
    c_p3k = _mean([c.get("p_breakout_3k") for c in cont_shared])
    l_fyp = _mean([c.get("studio_fyp_z") for c in local_matched_clips])
    c_fyp = _mean([c.get("studio_fyp_z") for c in cont_shared])
    l_ge60 = round(sum(1 for c in local_matched_clips if float(c["duration_sec"]) >= 60.0) / max(1, len(local_matched_clips)), 3)
    c_ge60 = round(sum(1 for c in cont_shared if float(c["duration_sec"]) >= 60.0) / max(1, len(cont_shared)), 3)
    ep_win_rate = round(sum(1 for e in shared_ok if e["local_wins_episode"]) / max(1, len(shared_ok)), 3) if shared_ok else 0.0

    if f_delta >= 1.0:
        verdict = "LOCAL_WINS"
    elif f_delta <= -1.0:
        verdict = "CONTENDER_WINS"
    else:
        verdict = "LOCAL_WINS" if b_delta >= 5.0 else "TIE"

    result = {
        "audit_id": audit_id,
        "channel_id": ch,
        "audited_at_utc": now,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "local_version": LOCAL_PROPOSE_VERSION,
        "contender_name": contender_name,
        "verdict": verdict,
        "discovery_audit": {
            "veio_episodes_found": len(veio_found_ids),
            "contender_episodes_found": len(contender_eps),
            "veio_missed_episodes_count": veio_missed_eps,
            "veio_recall_vs_contender": veio_recall,
            "seeds_auto_absorbed": seeds_absorbed,
        },
        "clip_bakeoff": {
            "n_shared_episodes": len(shared_ok),
            "n_local_clips": len(local_matched_clips),
            "n_contender_clips": len(cont_shared),
            "local_farol_mean": round(l_f_mean, 2),
            "contender_farol_mean": round(c_f_mean, 2),
            "farol_delta": f_delta,
            "local_p3k_mean": l_p3k,
            "contender_p3k_mean": c_p3k,
            "local_studio_fyp_mean": l_fyp,
            "contender_studio_fyp_mean": c_fyp,
            "local_boundary_mean": round(l_b_mean, 1),
            "contender_boundary_mean": round(c_b_mean, 1),
            "boundary_delta": b_delta,
            "local_ge60_share": l_ge60,
            "contender_ge60_share": c_ge60,
            "episode_win_rate": ep_win_rate,
        },
        "backlog_saved_count": backlog_saved,
        "backlog_json_path": backlog_file,
        "episode_comparisons": episode_comparisons,
        "misses_logged": misses,
        "local_clips": local_matched_clips,
        "contender_clips": cont_shared,
    }

    # Persist audit run + misses to SQLite
    conn = connect_db(db_path)
    try:
        conn.execute(
            """
            INSERT OR REPLACE INTO scout_audit_runs (
                audit_id, channel_id, audited_at_utc, contender_name, local_version,
                n_shared_episodes, n_local_clips, n_contender_clips,
                veio_episodes_found, contender_episodes_found, veio_missed_episodes_count,
                veio_recall_vs_contender, local_farol_mean, contender_farol_mean, farol_delta,
                local_p3k_mean, contender_p3k_mean, local_studio_fyp_mean, contender_studio_fyp_mean,
                local_boundary_mean, contender_boundary_mean, boundary_delta,
                local_ge60_share, contender_ge60_share, episode_win_rate,
                backlog_saved_count, verdict, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                audit_id, ch, now, contender_name, LOCAL_PROPOSE_VERSION,
                len(shared_ok), len(local_matched_clips), len(cont_shared),
                len(veio_found_ids), len(contender_eps), veio_missed_eps,
                veio_recall, round(l_f_mean, 2), round(c_f_mean, 2), f_delta,
                l_p3k, c_p3k, l_fyp, c_fyp,
                round(l_b_mean, 1), round(c_b_mean, 1), b_delta,
                l_ge60, c_ge60, ep_win_rate,
                backlog_saved, verdict,
                json.dumps({"episode_comparisons": episode_comparisons}, ensure_ascii=False),
            ),
        )
        for m in misses:
            conn.execute(
                """
                INSERT OR REPLACE INTO scout_miss_log (
                    miss_id, audit_id, channel_id, miss_type, video_id, video_title,
                    source_channel, start_sec, end_sec, duration_sec,
                    contender_farol_score, local_best_farol_score, farol_gap,
                    root_cause, suggested_action, backlog_id, resolved, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    m["miss_id"], audit_id, ch, m["miss_type"], m["video_id"], m["video_title"],
                    m["source_channel"], m["start_sec"], m["end_sec"], m["duration_sec"],
                    m["contender_farol_score"], m["local_best_farol_score"], m["farol_gap"],
                    m["root_cause"], m["suggested_action"], m["backlog_id"], now,
                ),
            )
        conn.commit()
    finally:
        conn.close()

    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    out_file = STAGING_DIR / f"scout_audit_{ch}_latest.json"
    out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    result["output_json_path"] = str(out_file)
    return result


def get_audit_history(channel_id: str | None = None, limit: int = 10, db_path: Path = DB_PATH) -> dict[str, Any]:
    conn = connect_db(db_path)
    try:
        if channel_id and channel_id.lower() != "all":
            ch = normalize_channel_id(channel_id)
            runs = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM scout_audit_runs WHERE channel_id=? ORDER BY audited_at_utc DESC LIMIT ?",
                    (ch, limit),
                ).fetchall()
            ]
            open_misses = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM scout_miss_log WHERE channel_id=? AND resolved=0 ORDER BY created_at_utc DESC LIMIT 30",
                    (ch,),
                ).fetchall()
            ]
        else:
            runs = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM scout_audit_runs ORDER BY audited_at_utc DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            ]
            open_misses = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM scout_miss_log WHERE resolved=0 ORDER BY created_at_utc DESC LIMIT 30"
                ).fetchall()
            ]
        return {"audit_runs": runs, "open_misses": open_misses}
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lume Propose 1.0: Local Clip Proposer, Farol-Ranked Video Backlog & Weekly Sonnet Low Audit."
    )
    parser.add_argument("--mode", choices=["propose", "backlog", "audit", "audit-history"], default="propose")
    parser.add_argument("--channel", default=DEFAULT_CHANNEL_ID, help="Channel ID (default: primary)")
    parser.add_argument("--count", type=int, default=9, help="Target clip proposals (default: 9)")
    parser.add_argument("--mine-top", type=int, default=4, help="Top Veio episodes to mine (default: 4)")
    parser.add_argument("--video-id", action="append", default=[], help="Explicit YouTube video ID(s) to mine")
    parser.add_argument("--scout-json", type=Path, help="Existing Veio scout JSON to propose from")
    parser.add_argument("--transcript-dir", action="append", type=Path, default=[], help="Optional read-only dir(s) to reuse cached VTT/SRT transcripts")
    parser.add_argument("--no-gpu", action="store_true", help="Skip warm GPU worker (CPU Bateia fallback)")
    parser.add_argument("--no-titles", action="store_true", help="Skip Lapida 1.2 grounded title rewriting")
    parser.add_argument("--no-backlog", action="store_true", help="Do not upsert proposals into clip_backlog")
    parser.add_argument("--no-buzz", action="store_true", help="Disable Veio social buzz radar")
    parser.add_argument("--no-whisper", action="store_true", help="Disable local Whisper fallback")
    # Backlog flags
    parser.add_argument("--status", default="available", help="Backlog status filter/target")
    parser.add_argument("--bucket", choices=["lt60", "ge60"], help="Optional duration bucket filter")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--claim", help="Backlog ID to claim")
    parser.add_argument("--clip-id", help="Canonical clip_id when claiming a backlog item")
    parser.add_argument("--set-status", help="Backlog ID whose status to update")
    # Weekly Sonnet audit flags
    parser.add_argument("--sonnet-json", type=Path, help="Contender (Sonnet Low) JSON for head-to-head audit")
    parser.add_argument("--veio-json", type=Path, help="Optional Veio discovery JSON for recall miss-audit")
    parser.add_argument("--ignore-used-windows", action="store_true", help="Benchmark mode: allow historical windows already in USED-WINDOWS.txt")
    args = parser.parse_args()

    if args.mode == "propose":
        res = run_local_propose(
            channel_id=args.channel,
            count=args.count,
            mine_top=args.mine_top,
            video_ids=args.video_id or None,
            scout_json=args.scout_json,
            transcript_dirs=args.transcript_dir or None,
            use_gpu_worker=not args.no_gpu,
            rewrite_titles=not args.no_titles,
            save_backlog=not args.no_backlog,
            no_buzz=args.no_buzz,
            whisper_fallback=not args.no_whisper,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.mode == "backlog":
        if args.claim:
            res = update_backlog_status(args.claim, status="claimed", claimed_clip_id=args.clip_id)
            export_backlog_json(args.channel)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return
        if args.set_status:
            res = update_backlog_status(args.set_status, status=args.status, claimed_clip_id=args.clip_id)
            export_backlog_json(args.channel)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return
        items = list_backlog(channel_id=args.channel, status=args.status, bucket=args.bucket, limit=args.limit)
        print(json.dumps({"channel_id": normalize_channel_id(args.channel), "status": args.status, "count": len(items), "items": items}, indent=2, ensure_ascii=False))
        return

    if args.mode == "audit":
        if not args.sonnet_json or not args.sonnet_json.exists():
            print(json.dumps({"ok": False, "error": "Missing --sonnet-json file"}), file=sys.stderr)
            sys.exit(2)
        res = run_scout_audit(
            sonnet_json_path=args.sonnet_json,
            veio_json_path=args.veio_json,
            transcript_dirs=args.transcript_dir or None,
            channel_id=args.channel,
            use_gpu_worker=not args.no_gpu,
            rewrite_titles=not args.no_titles,
            save_backlog=not args.no_backlog,
            whisper_fallback=not args.no_whisper,
            ignore_used_windows=args.ignore_used_windows,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.mode == "audit-history":
        print(json.dumps(get_audit_history(channel_id=args.channel, limit=args.limit), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
