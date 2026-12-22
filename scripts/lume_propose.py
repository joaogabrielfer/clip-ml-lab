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

from channels_config import DEFAULT_CHANNEL_ID, channel_rules, ge60_share, get_channel_config, is_own_source, normalize_channel_id
from hook_studio import DEFAULT_WORKER_URL, call_worker_json, run_rewrite_best_of_n
from lume_veio import (
    channel_base_url,
    BATEIA_MODEL_PATH,
    TRANSCRIPT_CACHE_DIR,
    fetch_ephemeral_captions_and_mine,
    fetch_public_comment_clusters,
    load_video_signals,
    run_discovery,
    save_video_signals,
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

LOCAL_PROPOSE_VERSION = "lume-propose-2.0"
STAGING_DIR = PROJECT_ROOT / "data" / "staging"

RHETORICAL_TURN_MARKERS = (
    "mas ", "porém", "porem", "só que", "so que", "na verdade", "o problema é",
    "o problema e", "enquanto isso", "por outro lado", "agora pensa", "imagina",
    "olha só", "olha so", "escuta", "você acha", "voce acha", "sabe por quê",
    "sabe por que", "não faz sentido", "nao faz sentido", "a questão é", "a questao e",
    "bilhões", "bilhoes", "milhões", "milhoes", "salário", "salario", "trabalhador",
)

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


def _compute_episode_idf(units: list[dict[str, Any]]) -> dict[str, float]:
    """Computes episode-local IDF weights over non-stopword tokens for lexical novelty scoring."""
    df: dict[str, int] = {}
    n_docs = max(len(units), 1)
    for u in units:
        seen = {t for t in TOKEN_RE.findall((u.get("text") or "").lower()) if len(t) >= 4 and t not in _PT_STOPWORDS}
        for tok in seen:
            df[tok] = df.get(tok, 0) + 1
    return {tok: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0 for tok, cnt in df.items()}


def _score_novelty_and_rhetoric(
    span: dict[str, Any],
    idf_map: dict[str, float],
    units: list[dict[str, Any]],
) -> float:
    """Scores semantic/lexical novelty + rhetorical turn strength (catches debate/story peaks Bateia underrates)."""
    txt = str(span.get("transcript") or "")
    low = txt.lower()
    toks = [t for t in TOKEN_RE.findall(low) if len(t) >= 4 and t not in _PT_STOPWORDS]
    uniq = set(toks)
    if not uniq:
        return 0.0
    # Mean IDF of unique content words + lexical richness
    mean_idf = sum(idf_map.get(t, 1.5) for t in uniq) / len(uniq)
    ttr = len(uniq) / max(len(toks), 1)
    # Rhetorical turn & emotional markers
    q_cnt = min(3, txt.count("?"))
    exc_cnt = min(3, txt.count("!"))
    num_cnt = min(3, len(NUM_RE.findall(txt)))
    turn_hits = sum(1 for m in RHETORICAL_TURN_MARKERS if m in low)
    # Speaker shifts inside window (debate back-and-forth!)
    s_i, e_i = int(span["start_idx"]), int(span["end_idx"])
    shifts = sum(1 for u in units[s_i : e_i + 1] if u.get("speaker_shift"))
    # Opening tension bonus
    open_low = str(span.get("first_5s_text") or "").lower()
    open_bonus = 6.0 if ("?" in open_low or any(open_low.startswith(op) for op in STRONG_OPENERS)) else 0.0
    score = (
        16.0 * mean_idf
        + 18.0 * ttr
        + 5.5 * q_cnt
        + 3.0 * exc_cnt
        + 4.5 * num_cnt
        + 3.5 * min(turn_hits, 5)
        + 4.0 * min(shifts, 3)
        + open_bonus
    )
    return round(min(100.0, score), 2)


def _crowd_signal_score(
    start_sec: float,
    end_sec: float,
    video_signals: dict[str, list[dict[str, Any]]] | None,
) -> tuple[float, list[str]]:
    """Computes crowd & acoustic peak overlap score (`0..100`) from heatmap, chapters, comments, and RMS peaks."""
    if not video_signals:
        return 0.0, []
    score = 0.0
    sources: list[str] = []
    margin = 10.0

    for pk in video_signals.get("heatmap") or []:
        c = float(pk.get("center_sec") or pk.get("start_sec") or 0.0)
        if (start_sec - margin) <= c <= (end_sec + margin):
            val = float(pk.get("value") or 0.5)
            score = max(score, 40.0 + 55.0 * min(1.0, val))
            if "heatmap" not in sources:
                sources.append("heatmap")

    for cl in video_signals.get("comment_clusters") or []:
        c = float(cl.get("center_sec") or 0.0)
        if (start_sec - 12.0) <= c <= (end_sec + 12.0):
            w = float(cl.get("weighted_score") or 1.0)
            score += min(38.0, 14.0 + 10.0 * math.log1p(w))
            if "comment_cluster" not in sources:
                sources.append("comment_cluster")

    for ch in video_signals.get("chapters") or []:
        st = float(ch.get("start_sec") or 0.0)
        # Window opens cleanly near a chapter transition (-6s..+14s)
        if -6.0 <= (start_sec - st) <= 14.0:
            score += 18.0
            if "chapter" not in sources:
                sources.append("chapter")
            break

    for rp in video_signals.get("rms_peaks") or []:
        sec = float(rp.get("sec") or 0.0)
        if (start_sec - 4.0) <= sec <= (end_sec + 4.0):
            zs = float(rp.get("z_score") or 1.0)
            score += min(24.0, 8.0 + 7.0 * zs)
            if "rms_peak" not in sources:
                sources.append("rms_peak")
            break

    return round(min(100.0, score), 2), sources


def detect_cold_open_question(
    units: list[dict[str, Any]],
    start_idx: int,
    end_idx: int,
) -> dict[str, Any] | None:
    """Detects a punchy cold-open question right before `start_idx` or inside the opening 15s."""
    t0 = float(units[start_idx]["start"])
    # 1. Check 1-2 units immediately preceding start_idx (within 12s) for an interviewer/host question
    for k in range(max(0, start_idx - 2), start_idx):
        u = units[k]
        if (t0 - float(u["start"])) <= 12.0 and "?" in str(u.get("text") or ""):
            q_txt = str(u["text"]).strip()
            if len(q_txt.split()) >= 4:
                return {
                    "found": True,
                    "mode": "preceding_question",
                    "start_sec": round(float(u["start"]), 1),
                    "end_sec": round(float(u["end"]), 1),
                    "text": q_txt[:180],
                }
    # 2. Check opening 15s inside the clip for a self-contained hook question
    for k in range(start_idx, min(end_idx + 1, start_idx + 4)):
        u = units[k]
        if (float(u["start"]) - t0) <= 15.0 and "?" in str(u.get("text") or ""):
            q_txt = str(u["text"]).strip()
            if len(q_txt.split()) >= 4:
                return {
                    "found": True,
                    "mode": "opening_hook_question",
                    "start_sec": round(float(u["start"]), 1),
                    "end_sec": round(float(u["end"]), 1),
                    "text": q_txt[:180],
                }
    return None


def compute_unit_saliency(
    units: list[dict[str, Any]],
    idf_map: dict[str, float],
    video_signals: dict[str, list[dict[str, Any]]] | None = None,
) -> list[float]:
    """Computes per-utterance saliency scores for 1D DP interval segmentation."""
    scores: list[float] = []
    for u in units:
        txt = str(u.get("text") or "").strip()
        low = txt.lower()
        toks = [t for t in TOKEN_RE.findall(low) if len(t) >= 4 and t not in _PT_STOPWORDS]
        uniq = set(toks)
        mean_idf = (sum(idf_map.get(t, 1.5) for t in uniq) / len(uniq)) if uniq else 0.5
        s = 0.65 * mean_idf
        if "?" in txt:
            s += 1.35
        if "!" in txt:
            s += 0.55
        if NUM_RE.search(txt):
            s += 0.85
        if u.get("speaker_shift"):
            s += 0.75
        if any(m in low for m in RHETORICAL_TURN_MARKERS):
            s += 0.90
        if any(low.startswith(op) for op in STRONG_OPENERS):
            s += 0.45
        if any(p in low for p in HOUSEKEEPING_PATTERNS):
            s -= 3.0
        if int(u.get("word_count") or 0) <= 2:
            s -= 0.40
        if video_signals:
            c_sc, _ = _crowd_signal_score(float(u["start"]), float(u["end"]), video_signals)
            if c_sc > 0.0:
                s += 0.025 * c_sc
        scores.append(round(s, 4))
    return scores


def dp_select_saliency_spans(
    units: list[dict[str, Any]],
    idf_map: dict[str, float],
    video_signals: dict[str, list[dict[str, Any]]] | None = None,
    *,
    min_d: float = 26.0,
    max_d: float = 56.0,
    target_d: float = 42.0,
    used_windows: list[tuple[float, float]] | None = None,
    skip_intro_sec: float = 35.0,
    max_spans: int = 8,
    min_gap_sec: float = 8.0,
) -> list[dict[str, Any]]:
    """Exact 1D Dynamic Programming weighted-interval saliency segmentation."""
    n_u = len(units)
    if n_u < 4:
        return []
    used = used_windows or []
    sal = compute_unit_saliency(units, idf_map, video_signals)
    prefix = [0.0] * (n_u + 1)
    for i, s in enumerate(sal):
        prefix[i + 1] = prefix[i] + s

    intervals_by_end: dict[int, list[tuple[int, float]]] = {}
    for j in range(1, n_u):
        t_end = float(units[j]["end"])
        if t_end < skip_intro_sec + min_d:
            continue
        end_bonus = 0.0
        if units[j].get("ends_sentence"):
            end_bonus += 1.4
        elif float(units[j].get("gap_after") or 0.0) >= 0.45 or units[j].get("next_speaker_shift"):
            end_bonus += 0.8
        else:
            end_bonus -= 0.7

        i = j - 1
        while i >= 0:
            t_start = float(units[i]["start"])
            if t_start < skip_intro_sec:
                break
            dur = t_end - t_start
            if dur > max_d:
                break
            if dur >= min_d:
                if not overlaps_any(t_start, t_end, used, min_overlap_sec=8.0):
                    n_span = j - i + 1
                    mean_sal = (prefix[j + 1] - prefix[i]) / max(1, n_span)
                    peak_sal = max(sal[i : j + 1])
                    start_bonus = 1.3 if units[i].get("starts_sentence") else (
                        0.7 if float(units[i].get("gap_before") or 0.0) >= 0.45 else -0.8
                    )
                    dur_pen = 0.025 * abs(dur - target_d)
                    open_sal = sum(sal[i : min(j + 1, i + 2)]) / min(2, n_span)
                    weight = 1.6 * mean_sal + 0.55 * open_sal + 0.35 * peak_sal + start_bonus + end_bonus - dur_pen
                    if weight > 0.5:
                        intervals_by_end.setdefault(j, []).append((i, weight))
            i -= 1

    if not intervals_by_end:
        return []

    dp = [0.0] * (n_u + 1)
    choice: list[tuple[int, int, float] | None] = [None] * (n_u + 1)
    prev_ok = [0] * n_u
    p = 0
    for i in range(n_u):
        t_req = float(units[i]["start"]) - min_gap_sec
        while p < i and float(units[p]["end"]) <= t_req:
            p += 1
        prev_ok[i] = p

    for j in range(n_u):
        best_val = dp[j]
        best_ch: tuple[int, int, float] | None = None
        for i, w in intervals_by_end.get(j, ()):
            cand_val = dp[prev_ok[i]] + w
            if cand_val > best_val:
                best_val = cand_val
                best_ch = (i, j, w)
        dp[j + 1] = best_val
        choice[j + 1] = best_ch

    chosen: list[tuple[int, int, float]] = []
    cur = n_u
    while cur > 0:
        ch = choice[cur]
        if ch is not None:
            i, j, w = ch
            chosen.append((i, j, w))
            cur = prev_ok[i]
        else:
            cur -= 1

    chosen.sort(key=lambda x: x[2], reverse=True)
    return [
        {
            "u_start": i,
            "u_end": j,
            "min_d": min_d,
            "max_d": max_d,
            "start_sec": round(float(units[i]["start"]), 1),
            "end_sec": round(float(units[j]["end"]), 1),
            "dp_saliency_weight": round(w, 3),
        }
        for i, j, w in chosen[:max_spans]
    ]


def loco_hook_trim(
    units: list[dict[str, Any]],
    start_idx: int,
    end_idx: int,
    *,
    video_id: str,
    bateia_model: dict[str, Any],
    min_d: float,
    max_drop_units: int = 2,
    recommend_threshold: float = 5.0,
    auto_apply_threshold: float = 8.0,
    scorer_fn: Any | None = None,
) -> dict[str, Any]:
    """Counterfactual Leave-One-Clause-Out (LOCO) hook surgery."""
    base_span = _assemble_span(units, start_idx, end_idx)

    def _eval_span(sp: dict[str, Any]) -> float:
        if scorer_fn is not None:
            return float(scorer_fn(sp))
        cid = f"{video_id}_{int(sp['start_sec'])}_{int(sp['end_sec'])}"
        bsc = _score_bateia_window(
            sp["transcript"],
            sp["first_3s_text"],
            sp["first_5s_text"],
            sp["duration_sec"],
            bateia_model,
            cid,
        )
        open_low = str(sp.get("first_5s_text") or "").lower()
        open_toks = TOKEN_RE.findall(open_low)
        hook_adj = 0.0
        if open_toks and open_toks[0] in ORPHAN_START_WORDS:
            hook_adj -= 7.5
        if "?" in open_low or NUM_RE.search(open_low):
            hook_adj += 5.5
        if any(open_low.startswith(op) for op in STRONG_OPENERS):
            hook_adj += 4.5
        if any(p in open_low for p in HOUSEKEEPING_PATTERNS):
            hook_adj -= 12.0
        return (
            0.55 * float(bsc["viral_score_0_100"])
            + 0.45 * float(sp["boundary"]["boundary_score_0_100"])
            + hook_adj
        )

    base_score = _eval_span(base_span)
    best_delta = 0.0
    best_drop = 0
    best_span = base_span

    for drop_k in range(1, max_drop_units + 1):
        new_si = start_idx + drop_k
        if new_si >= end_idx - 1:
            break
        dur = float(units[end_idx]["end"]) - float(units[new_si]["start"])
        if dur < min_d:
            break
        cand_span = _assemble_span(units, new_si, end_idx)
        if len(cand_span["transcript"].split()) < 30:
            break
        delta = _eval_span(cand_span) - base_score
        if delta > best_delta:
            best_delta = delta
            best_drop = drop_k
            best_span = cand_span

    recommended = best_drop > 0 and best_delta >= recommend_threshold
    auto_applied = best_drop > 0 and best_delta >= auto_apply_threshold
    return {
        "loco_trim_delta": round(best_delta, 2),
        "loco_trim_drop_units": best_drop if recommended else 0,
        "loco_trim_recommended": recommended,
        "loco_trim_auto_applied": auto_applied,
        "loco_trim_start_sec": best_span["start_sec"] if recommended else base_span["start_sec"],
        "loco_trimmed_opening_5s": best_span["first_5s_text"][:220] if recommended else base_span["first_5s_text"][:220],
        "trimmed_start_idx": (start_idx + best_drop) if auto_applied else start_idx,
        "trimmed_span": best_span if auto_applied else base_span,
    }


def propose_windows_for_episode(
    transcript_path: Path,
    *,
    video_id: str,
    bateia_model: dict[str, Any],
    used_windows: list[tuple[float, float]] | None = None,
    skip_intro_sec: float = 35.0,
    top_lt60: int = 20,
    top_ge60: int = 20,
    video_signals: dict[str, list[dict[str, Any]]] | None = None,
    enable_propose_v2: bool = True,
) -> list[dict[str, Any]]:
    """Exhaustively scans 100% of an episode across 4 scales with multi-signal pools & rhetorical-turn snapping."""
    cues = load_transcript_cues(transcript_path)
    if not cues:
        return []
    units = build_utterance_units(cues)
    if len(units) < 4:
        return []

    used = used_windows or []
    total_end = units[-1]["end"]
    n_u = len(units)
    idf_map = _compute_episode_idf(units) if enable_propose_v2 else {}

    # 1. Exhaustive multi-scale coarse scan (zero lost-in-the-middle)
    scales = [
        ("lt60", 34.0, 24.0, 56.0, 10.0, 40),
        ("lt60", 48.0, 26.0, 58.0, 12.0, 52),
        ("ge60", 68.0, 61.0, 88.0, 14.0, 90),
        ("ge60", 80.0, 62.0, 96.0, 16.0, 105),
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
            bateia_s = float(bsc["viral_score_0_100"])
            b_sc = float(span["boundary"]["boundary_score_0_100"])
            coarse_score = bateia_s + 0.12 * b_sc
            nov_score = _score_novelty_and_rhetoric(span, idf_map, units) if enable_propose_v2 else 0.0
            crowd_sc, crowd_srcs = _crowd_signal_score(span["start_sec"], span["end_sec"], video_signals) if enable_propose_v2 else (0.0, [])
            coarse_by_bucket[bname].append({
                "u_start": u_idx,
                "u_end": j,
                "min_d": min_d,
                "max_d": max_d,
                "start_sec": span["start_sec"],
                "end_sec": span["end_sec"],
                "coarse_score": coarse_score,
                "bateia_score": bateia_s,
                "novelty_score": nov_score,
                "crowd_score": crowd_sc,
                "crowd_sources": crowd_srcs,
            })
            t += step_sec

    # 2. Multi-Signal Seed Selection (Bateia + Crowd + Semantic/Rhetorical Novelty) & Rhetorical-Turn Snapping
    snapped_candidates: list[dict[str, Any]] = []
    snap_radius = 12.5 if enable_propose_v2 else 10.5
    idx_delta = 6 if enable_propose_v2 else 4

    for bname, limit in (("lt60", top_lt60), ("ge60", top_ge60)):
        raw_pool = coarse_by_bucket[bname]
        picked_seeds: list[dict[str, Any]] = []
        seed_spans: list[tuple[float, float]] = []

        def _take_from(sorted_items: list[dict[str, Any]], quota: int, pool_tag: str) -> None:
            taken = 0
            for item in sorted_items:
                if len(picked_seeds) >= limit or taken >= quota:
                    break
                if overlaps_any(item["start_sec"], item["end_sec"], seed_spans, min_overlap_sec=8.0):
                    continue
                tagged = dict(item)
                tagged["proposal_pool"] = pool_tag
                picked_seeds.append(tagged)
                seed_spans.append((item["start_sec"], item["end_sec"]))
                taken += 1

        if enable_propose_v2 and limit >= 6:
            q_dp = max(2, int(round(limit * 0.20)))
            q_crowd = max(2, int(round(limit * 0.20)))
            q_nov = max(3, int(round(limit * 0.25)))
            q_bat = max(3, limit - q_dp - q_crowd - q_nov)
            # Pool D: Exact 1D DP Saliency Segmentation
            dp_min_d, dp_max_d, dp_tgt_d = (26.0, 56.0, 42.0) if bname == "lt60" else (61.0, 92.0, 74.0)
            dp_spans = dp_select_saliency_spans(
                units,
                idf_map,
                video_signals,
                min_d=dp_min_d,
                max_d=dp_max_d,
                target_d=dp_tgt_d,
                used_windows=used,
                skip_intro_sec=skip_intro_sec,
                max_spans=max(q_dp + 2, 6),
            )
            _take_from(dp_spans, q_dp, "dp_saliency")
            # Pool B: Crowd & Acoustic peaks (heatmap + comment clusters + chapters + RMS)
            crowd_pool = sorted(
                [x for x in raw_pool if x["crowd_score"] > 0.0],
                key=lambda x: (x["crowd_score"] + 0.35 * x["bateia_score"]),
                reverse=True,
            )
            _take_from(crowd_pool, q_crowd, "crowd")
            # Pool A: Classic Bateia Core
            bat_pool = sorted(raw_pool, key=lambda x: x["coarse_score"], reverse=True)
            _take_from(bat_pool, q_bat, "bateia")
            # Pool C: Semantic / Rhetorical Novelty (catches narrative/debate moments Bateia misses)
            nov_pool = sorted(
                raw_pool,
                key=lambda x: (0.65 * x["novelty_score"] + 0.35 * x["bateia_score"]),
                reverse=True,
            )
            _take_from(nov_pool, q_nov, "novelty")
            # Fill any remaining slots (e.g., if episode had no YouTube heatmap/comments) alternating novelty & Bateia
            if len(picked_seeds) < limit:
                _take_from(bat_pool, limit - len(picked_seeds), "bateia")
            if len(picked_seeds) < limit:
                _take_from(nov_pool, limit - len(picked_seeds), "novelty")
        else:
            bat_pool = sorted(raw_pool, key=lambda x: x["coarse_score"], reverse=True)
            _take_from(bat_pool, limit, "bateia")

        for seed in picked_seeds:
            s0, e0 = seed["u_start"], seed["u_end"]
            min_d, max_d = seed["min_d"], seed["max_d"]

            cand_starts: list[int] = []
            for ds in range(-idx_delta, idx_delta + 1):
                si = s0 + ds
                if 0 <= si < n_u and abs(units[si]["start"] - units[s0]["start"]) <= snap_radius:
                    cand_starts.append(si)
            if s0 not in cand_starts:
                cand_starts.append(s0)

            cand_ends: list[int] = []
            for de in range(-idx_delta, idx_delta + 1):
                ei = e0 + de
                if 0 <= ei < n_u and abs(units[ei]["end"] - units[e0]["end"]) <= snap_radius:
                    cand_ends.append(ei)
            if e0 not in cand_ends:
                cand_ends.append(e0)

            best_obj = -1e9
            best_pack: dict[str, Any] | None = None
            for si in cand_starts:
                for ei in cand_ends:
                    if ei <= si + 1:
                        continue
                    dur = units[ei]["end"] - units[si]["start"]
                    if dur < min_d or dur > max_d:
                        continue
                    if overlaps_any(units[si]["start"], units[ei]["end"], used, min_overlap_sec=8.0):
                        continue
                    span = _assemble_span(units, si, ei)
                    if len(span["transcript"].split()) < 36:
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
                    # Rhetorical-turn expansion bonus: speaker-shift / question opener / closer payoff
                    rhet_bonus = 0.0
                    if enable_propose_v2:
                        if units[si].get("speaker_shift") or "?" in str(units[si].get("text") or ""):
                            rhet_bonus += 3.5
                        if units[ei].get("next_speaker_shift") or units[ei].get("ends_sentence"):
                            rhet_bonus += 3.0
                        if si > 0 and "?" in str(units[si - 1].get("text") or ""):
                            rhet_bonus += 2.5
                    obj = 0.56 * bateia_s + 0.44 * b_score + rhet_bonus
                    if span["boundary"]["clean_start"]:
                        obj += 4.0
                    if span["boundary"]["clean_end"]:
                        obj += 4.5
                    if obj > best_obj:
                        best_obj = obj
                        coq = detect_cold_open_question(units, si, ei) if enable_propose_v2 else None
                        nov_s = _score_novelty_and_rhetoric(span, idf_map, units) if enable_propose_v2 else 0.0
                        c_sc, c_srcs = _crowd_signal_score(span["start_sec"], span["end_sec"], video_signals) if enable_propose_v2 else (0.0, [])
                        best_pack = {
                            "video_id": video_id,
                            "clip_id": cid,
                            "bucket_group": bname,
                            "proposal_pool": seed.get("proposal_pool", "bateia"),
                            "window": f"{sec_to_hms(span['start_sec'])}-{sec_to_hms(span['end_sec'])}",
                            "start_sec": span["start_sec"],
                            "end_sec": span["end_sec"],
                            "duration_sec": span["duration_sec"],
                            "duration_bucket": span["duration_bucket"],
                            "transcript": span["transcript"],
                            "opening_5s": span["first_5s_text"][:220],
                            "proposed_title": bsc["pseudo_title"],
                            "bateia_score_0_100": round(bateia_s, 1),
                            "novelty_score_0_100": round(nov_s, 1),
                            "crowd_signal_score": round(c_sc, 1),
                            "crowd_sources": c_srcs,
                            "rhetorical_turn_bonus": round(rhet_bonus, 2),
                            "cold_open_question": coq,
                            "comment_spark_proxy": round(float(bsc["comment_spark_proxy"]), 3),
                            "boundary_score_0_100": b_score,
                            "clean_start": bool(span["boundary"]["clean_start"]),
                            "clean_end": bool(span["boundary"]["clean_end"]),
                            "boundary_issues": span["boundary"]["issues"],
                            "snap_objective": round(obj, 2),
                            "_best_si": si,
                            "_best_ei": ei,
                        }
            if best_pack:
                if enable_propose_v2:
                    loco = loco_hook_trim(
                        units,
                        int(best_pack["_best_si"]),
                        int(best_pack["_best_ei"]),
                        video_id=video_id,
                        bateia_model=bateia_model,
                        min_d=min_d,
                    )
                    best_pack["loco_trim_delta"] = loco["loco_trim_delta"]
                    best_pack["loco_trim_recommended"] = loco["loco_trim_recommended"]
                    best_pack["loco_trim_drop_units"] = loco["loco_trim_drop_units"]
                    best_pack["loco_trim_start_sec"] = loco["loco_trim_start_sec"]
                    best_pack["loco_trim_auto_applied"] = loco["loco_trim_auto_applied"]
                    if loco["loco_trim_auto_applied"]:
                        sp_t = loco["trimmed_span"]
                        new_cid = f"{video_id}_{int(sp_t['start_sec'])}_{int(sp_t['end_sec'])}"
                        bsc_t = _score_bateia_window(
                            sp_t["transcript"],
                            sp_t["first_3s_text"],
                            sp_t["first_5s_text"],
                            sp_t["duration_sec"],
                            bateia_model,
                            new_cid,
                        )
                        best_pack.update({
                            "clip_id": new_cid,
                            "window": f"{sec_to_hms(sp_t['start_sec'])}-{sec_to_hms(sp_t['end_sec'])}",
                            "start_sec": sp_t["start_sec"],
                            "end_sec": sp_t["end_sec"],
                            "duration_sec": sp_t["duration_sec"],
                            "duration_bucket": sp_t["duration_bucket"],
                            "transcript": sp_t["transcript"],
                            "opening_5s": sp_t["first_5s_text"][:220],
                            "proposed_title": bsc_t["pseudo_title"],
                            "bateia_score_0_100": round(float(bsc_t["viral_score_0_100"]), 1),
                            "boundary_score_0_100": float(sp_t["boundary"]["boundary_score_0_100"]),
                            "clean_start": bool(sp_t["boundary"]["clean_start"]),
                            "clean_end": bool(sp_t["boundary"]["clean_end"]),
                            "boundary_issues": sp_t["boundary"]["issues"],
                        })
                best_pack.pop("_best_si", None)
                best_pack.pop("_best_ei", None)
                snapped_candidates.append(best_pack)

    # Final episode-level dedup keeping highest combined priority per overlap cluster
    snapped_candidates.sort(
        key=lambda x: float(x["snap_objective"]) + 0.15 * float(x.get("crowd_signal_score") or 0.0) + 0.12 * float(x.get("novelty_score_0_100") or 0.0),
        reverse=True,
    )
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
    scoring_profile: str | None = None,
    worker_url: str = DEFAULT_WORKER_URL,
    timeout: int = 30,
) -> dict[str, Any] | None:
    """Scores a candidate clip with warm Lume Farol via HTTP GPU worker (supports `scoring_profile='content_only'`)."""
    body: dict[str, Any] = {
        "clip_id": clip_id,
        "channel_id": normalize_channel_id(channel_id),
        "title": "" if scoring_profile == "content_only" else title,
        "transcript": transcript,
        "duration_sec": float(duration_sec),
        "lang": "pt",
        "log_prediction": False,
    }
    if scoring_profile:
        body["scoring_profile"] = scoring_profile
    payload = json.dumps(body).encode("utf-8")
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
        if c.get("pre_lapida_profile") == "content_only" and c.get("farol_score_0_100") is not None:
            continue
        if gpu_live:
            # Stage-2 pre-Lapida: use `content_only` profile to avoid pseudo_title depression!
            fs = score_with_farol_worker(
                clip_id=c["clip_id"],
                title="",
                transcript=c["transcript"],
                duration_sec=c["duration_sec"],
                channel_id=channel_id,
                scoring_profile="content_only",
                worker_url=worker_url,
            )
            if fs:
                c["farol_score_0_100"] = round(float(fs.get("viral_score_0_100") or 0.0), 1)
                c["farol_tier"] = str(fs.get("tier") or "B")
                c["farol_model_version"] = str(fs.get("model_version") or "lume-farol-3.1")
                c["scoring_profile"] = str(fs.get("scoring_profile") or "content_only")
                c["pre_lapida_profile"] = "content_only"
                c["p_breakout_3k"] = fs.get("p_breakout_3k") or fs.get("breakout_prob_3k")
                c["studio_fyp_z"] = fs.get("studio_fyp_z")
                c["predicted_save_z"] = fs.get("predicted_save_z")
                c["predicted_retention_z"] = fs.get("predicted_retention_z")
                c["br_generalist_z"] = fs.get("br_generalist_z")
                continue
        # Graceful CPU fallback when GPU worker is intentionally off (e.g. unit tests)
        base_cpu = float(c.get("bateia_score_0_100") or 50.0)
        crowd_b = 0.08 * float(c.get("crowd_signal_score") or 0.0)
        nov_b = 0.06 * max(0.0, float(c.get("novelty_score_0_100") or 50.0) - 50.0)
        c.setdefault("farol_score_0_100", round(min(99.0, base_cpu + crowd_b + nov_b), 1))
        sc_val = float(c["farol_score_0_100"])
        c.setdefault("farol_tier", "A" if sc_val >= 65.0 else ("B" if sc_val >= 40.0 else "C"))
        c.setdefault("farol_model_version", "lume-bateia-1.3-fallback")
        c.setdefault("scoring_profile", "content_only_cpu_fallback")
        c.setdefault("pre_lapida_profile", "content_only")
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


def select_dpp_slate(
    candidates: list[dict[str, Any]],
    *,
    count: int = 9,
    min_ge60_ratio: float = 0.45,
    max_per_video: int = 4,
    allow_tier_c: bool = False,
    quality_beta: float = 0.045,
    same_video_coupling: float = 0.22,
) -> list[dict[str, Any]]:
    """Fast Cholesky Greedy MAP Determinantal Point Process (DPP) slate selector."""
    eligible = [c for c in candidates if allow_tier_c or str(c.get("farol_tier") or "B").upper() != "C"]
    n = len(eligible)
    if n == 0 or count <= 0:
        return []

    target_ge60 = max(1, int(math.ceil(count * min_ge60_ratio))) if count >= 2 and min_ge60_ratio > 0 else 0
    scores = [
        float(c.get("slate_rank_score") if c.get("slate_rank_score") is not None else (c.get("farol_score_0_100") or 50.0))
        for c in eligible
    ]
    med_s = sorted(scores)[n // 2]
    q = [math.exp(max(-4.0, min(4.0, quality_beta * (s - med_s)))) for s in scores]
    bags = [
        _topic_bag(f"{c.get('proposed_title') or ''} {c.get('opening_5s') or ''} {str(c.get('transcript') or '')[:360]}")
        for c in eligible
    ]
    vids = [str(c.get("video_id") or "") for c in eligible]
    eps = 0.05
    gamma = max(0.0, min(0.5, same_video_coupling))

    def _kernel(i: int, j: int) -> float:
        if i == j:
            return q[i] * q[i]
        cos_sim = _cosine_bag(bags[i], bags[j])
        same_v = 1.0 if (vids[i] and vids[i] == vids[j]) else 0.0
        s_ij = (1.0 - eps) * ((1.0 - gamma) * cos_sim + gamma * same_v)
        return q[i] * q[j] * s_ij

    d2 = [_kernel(i, i) for i in range(n)]
    cis: list[list[float]] = [[] for _ in range(n)]
    picked_idxs: list[int] = []
    picked_set: set[int] = set()
    per_vid: dict[str, int] = {}
    spans_by_vid: dict[str, list[tuple[float, float]]] = {}

    def _is_feasible(idx: int) -> bool:
        if idx in picked_set:
            return False
        c = eligible[idx]
        vid = vids[idx]
        if per_vid.get(vid, 0) >= max_per_video:
            return False
        if overlaps_any(float(c.get("start_sec") or 0.0), float(c.get("end_sec") or 0.0), spans_by_vid.get(vid, []), min_overlap_sec=6.0):
            return False
        return True

    def _step_select(require_ge60: bool) -> bool:
        best_idx = -1
        best_gain = -1.0
        for idx in range(n):
            if not _is_feasible(idx):
                continue
            if require_ge60 and float(eligible[idx].get("duration_sec") or 0.0) < 60.0:
                continue
            if d2[idx] > best_gain:
                best_gain = d2[idx]
                best_idx = idx
        if best_idx < 0:
            return False

        picked_idxs.append(best_idx)
        picked_set.add(best_idx)
        vid = vids[best_idx]
        per_vid[vid] = per_vid.get(vid, 0) + 1
        spans_by_vid.setdefault(vid, []).append(
            (float(eligible[best_idx].get("start_sec") or 0.0), float(eligible[best_idx].get("end_sec") or 0.0))
        )
        eligible[best_idx]["dpp_marginal_gain"] = round(max(0.0, best_gain), 4)

        d_sel = math.sqrt(max(best_gain, 1e-12))
        c_sel = cis[best_idx]
        for idx in range(n):
            if idx in picked_set:
                continue
            dot_c = sum(a * b for a, b in zip(cis[idx], c_sel))
            e_i = (_kernel(best_idx, idx) - dot_c) / d_sel
            cis[idx].append(e_i)
            d2[idx] = max(1e-9, d2[idx] - e_i * e_i)
        return True

    ge60_picked = 0
    while ge60_picked < target_ge60 and len(picked_idxs) < count:
        if not _step_select(require_ge60=True):
            break
        ge60_picked += 1

    while len(picked_idxs) < count:
        if not _step_select(require_ge60=False):
            break

    picked = [eligible[i] for i in picked_idxs]
    picked.sort(key=lambda x: float(x.get("farol_score_0_100") or 0.0), reverse=True)
    return picked


def select_balanced_slate(
    candidates: list[dict[str, Any]],
    *,
    count: int = 9,
    min_ge60_ratio: float = 0.45,
    max_per_video: int = 4,
    allow_tier_c: bool = False,
    use_dpp: bool = True,
) -> list[dict[str, Any]]:
    """Selects top non-overlapping candidates within the per-video cap and any >=60s share the policy asks for."""
    if use_dpp:
        return select_dpp_slate(
            candidates,
            count=count,
            min_ge60_ratio=min_ge60_ratio,
            max_per_video=max_per_video,
            allow_tier_c=allow_tier_c,
        )
    eligible = [c for c in candidates if allow_tier_c or str(c.get("farol_tier") or "B").upper() != "C"]
    target_ge60 = max(1, int(math.ceil(count * min_ge60_ratio))) if count >= 2 and min_ge60_ratio > 0 else 0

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


def max_own_clips(channel_id: str, count: int) -> int | None:
    """Most clips a slate may take from the speaker's own channels, or None when the channel has no such rule."""
    share = channel_rules(channel_id).get("own_channel_max_share")
    return max(1, int(count * share)) if share else None


def mark_own_source(clips: list[dict[str, Any]], channel_id: str, db_path: Path = DB_PATH) -> None:
    """Sets `own_source` on each clip. Older backlog rows have no source channel, so look it up by video."""
    tracked = list(get_channel_config(channel_id).get("source_channels") or [])
    names: dict[str, str] = {}
    conn = connect_db(db_path)
    try:
        for table in ("veio_discoveries", "veio_video_meta"):
            try:
                names.update((vid, name) for vid, name in conn.execute(f"SELECT video_id, channel FROM {table} WHERE channel != ''"))
            except sqlite3.Error:
                pass  # the scout has not run on this database yet
    finally:
        conn.close()
    for c in clips:
        c["own_source"] = is_own_source(c.get("source_channel") or names.get(str(c.get("video_id") or "")), tracked)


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

def _backfill_tier_a_from_backlog(
    selected: list[dict[str, Any]],
    *,
    channel_id: str,
    count: int,
    target_tier_a: int,
    max_per_video: int = 4,
    db_path: Path = DB_PATH,
) -> tuple[list[dict[str, Any]], int]:
    """Backfills unused Tier-A gems from `clip_backlog` when fresh episodes yield fewer than `target_tier_a`."""
    cur_tier_a = sum(1 for c in selected if str(c.get("farol_tier") or "").upper() == "A")
    need_a = max(0, int(target_tier_a) - cur_tier_a)
    need_total = max(0, int(count) - len(selected))
    if need_a == 0 and need_total == 0:
        return selected, 0

    avail = list_backlog(channel_id=channel_id, status="available", limit=60, db_path=db_path, sync_used_windows=True)
    tier_a_avail = [b for b in avail if str(b.get("farol_tier") or "").upper() == "A"]
    if not tier_a_avail:
        return selected, 0

    # Apply the same 7d topic-saturation penalty so backlog backfill stays fresh & diverse
    tier_a_avail = apply_7d_topic_saturation_penalty(tier_a_avail, channel_id=channel_id, db_path=db_path)

    out = list(selected)
    per_vid: dict[str, int] = {}
    spans_by_vid: dict[str, list[tuple[float, float]]] = {}
    for c in out:
        vid = str(c.get("video_id") or "")
        per_vid[vid] = per_vid.get(vid, 0) + 1
        spans_by_vid.setdefault(vid, []).append((float(c["start_sec"]), float(c["end_sec"])))

    own_max = max_own_clips(channel_id, count)
    if own_max is not None:
        mark_own_source(tier_a_avail, channel_id, db_path)

    added = 0
    for b in tier_a_avail:
        if cur_tier_a >= target_tier_a and len(out) >= count:
            break
        vid = str(b.get("video_id") or "")
        if not vid or per_vid.get(vid, 0) >= max_per_video:
            continue
        if own_max is not None and b["own_source"] and sum(bool(c.get("own_source")) for c in out) >= own_max:
            continue
        st, en = float(b["start_sec"]), float(b["end_sec"])
        if overlaps_any(st, en, spans_by_vid.get(vid, []), min_overlap_sec=6.0):
            continue
        item = dict(b)
        item["clip_id"] = str(b.get("backlog_id") or f"{vid}_{int(st)}_{int(en)}")
        item["from_backlog_backfill"] = True
        if len(out) < count:
            out.append(item)
        else:
            # Replace lowest-ranked non-Tier-A item while preserving >=60s quota
            non_a = [
                (idx, c) for idx, c in enumerate(out)
                if str(c.get("farol_tier") or "").upper() != "A"
            ]
            if not non_a:
                break
            # Prefer replacing same duration bucket first so >=60s balance never drops
            is_ge60 = float(item["duration_sec"]) >= 60.0
            same_bkt = [(idx, c) for idx, c in non_a if (float(c["duration_sec"]) >= 60.0) == is_ge60]
            pool_rep = same_bkt if same_bkt else non_a
            rep_idx = min(pool_rep, key=lambda pair: float(pair[1].get("slate_rank_score") or pair[1].get("farol_score_0_100") or 0.0))[0]
            old = out[rep_idx]
            old_vid = str(old.get("video_id") or "")
            per_vid[old_vid] = max(0, per_vid.get(old_vid, 1) - 1)
            out[rep_idx] = item
        per_vid[vid] = per_vid.get(vid, 0) + 1
        spans_by_vid.setdefault(vid, []).append((st, en))
        cur_tier_a += 1
        added += 1

    out.sort(key=lambda x: float(x.get("slate_rank_score") or x.get("farol_score_0_100") or 0.0), reverse=True)
    return out, added


def run_local_propose(
    *,
    channel_id: str = DEFAULT_CHANNEL_ID,
    count: int = 9,
    mine_top: int = 4,
    target_tier_a: int = 5,
    max_episodes: int = 10,
    video_ids: list[str] | None = None,
    scout_json: Path | None = None,
    transcript_dirs: list[Path] | None = None,
    use_gpu_worker: bool = True,
    rewrite_titles: bool = True,
    save_backlog: bool = True,
    backfill_from_backlog: bool = True,
    fetch_comments: bool = False,
    no_buzz: bool = False,
    whisper_fallback: bool = True,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Runs Propose 2.0: adaptive multi-signal mining until `target_tier_a` (up to `max_episodes`) + Tier-A backfill."""
    t0 = time.perf_counter()
    ch = normalize_channel_id(channel_id)
    bateia_model = load_model(BATEIA_MODEL_PATH)
    used_path = resolve_used_windows_path(ch)
    eff_max_eps = max(mine_top, max_episodes)

    episodes: list[dict[str, Any]] = []
    veio_summary: dict[str, Any] | None = None
    explicit_source = bool(video_ids or (scout_json and scout_json.exists()))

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
        episodes = [e for e in ranked if e.get("ready_to_cut", True)][:eff_max_eps]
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
        ready_eps = [v for v in ranked_eps if v.get("ready_to_cut", True)]
        fresh_eps = [v for v in ready_eps if int(v.get("available_backlog_clips") or 0) < 3]
        episodes = (fresh_eps + [v for v in ready_eps if v not in fresh_eps])[:eff_max_eps]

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

    def _mine_episode(ep: dict[str, Any]) -> list[dict[str, Any]]:
        vid = str(ep.get("video_id") or "").strip()
        if not vid:
            return []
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
            return []

        sigs = load_video_signals(vid, db_path=db_path)
        if fetch_comments and not sigs.get("comment_clusters"):
            ccl = fetch_public_comment_clusters(url, duration_sec=ep.get("duration_sec"))
            if ccl:
                save_video_signals(vid, comment_clusters=ccl, db_path=db_path)
                sigs["comment_clusters"] = ccl

        used = load_used_windows(used_path, vid) if used_path else []
        used.extend(claimed_by_vid.get(vid, []))

        ep_cands = propose_windows_for_episode(
            vtt_path,
            video_id=vid,
            bateia_model=bateia_model,
            used_windows=used,
            top_lt60=20,
            top_ge60=20,
            video_signals=sigs,
            enable_propose_v2=True,
        )
        for c in ep_cands:
            c["video_url"] = url
            c["video_title"] = str(ep.get("title") or vid)
            c["source_channel"] = str(ep.get("channel") or "")
            c["source_lane"] = str(ep.get("source_lane") or ep.get("surface") or "veio_local")
        episode_reports.append({
            "video_id": vid,
            "title": str(ep.get("title") or vid),
            "ok": True,
            "transcript_source": transcript_source,
            "snapped_candidates": len(ep_cands),
            "used_windows_skipped": len(used),
            "signals_available": {k: len(v) for k, v in sigs.items()},
        })
        return ep_cands

    # Adaptive Tier-A mining loop: mine initial `mine_top` episodes, then expand up to `max_episodes` if Tier-A < target
    initial_n = len(episodes) if (explicit_source and video_ids) else min(len(episodes), max(1, mine_top))
    for ep in episodes[:initial_n]:
        all_candidates.extend(_mine_episode(ep))

    scored = _attach_farol_and_titles(
        all_candidates,
        channel_id=ch,
        use_gpu_worker=use_gpu_worker,
        rewrite_titles=False,  # Defer Lapida title rewrites until adaptive mining completes
        rewrite_top_n=0,
    )
    adaptive_expansions = 0
    if not (explicit_source and video_ids):
        next_idx = initial_n
        while next_idx < len(episodes):
            fresh_tier_a = sum(
                1 for c in scored
                if str(c.get("farol_tier") or "").upper() == "A" and c.get("triage_passed") is not False
            )
            if fresh_tier_a >= target_tier_a:
                break
            extra_cands = _mine_episode(episodes[next_idx])
            next_idx += 1
            adaptive_expansions += 1
            if extra_cands:
                extra_scored = _attach_farol_and_titles(
                    extra_cands,
                    channel_id=ch,
                    use_gpu_worker=use_gpu_worker,
                    rewrite_titles=False,
                    rewrite_top_n=0,
                )
                scored.extend(extra_scored)

    # Now run Stage-1.5 triage + Lapida 1.2 grounded title rewrites + post-Lapida channel-profile Farol rescore on top pool
    if rewrite_titles:
        scored = _attach_farol_and_titles(
            scored,
            channel_id=ch,
            use_gpu_worker=use_gpu_worker,
            rewrite_titles=True,
            rewrite_top_n=max(count + 4, 12),
        )
    scored = apply_7d_topic_saturation_penalty(scored, channel_id=ch, db_path=db_path)
    slate_pool = scored
    if (own_max := max_own_clips(ch, count)) is not None:
        mark_own_source(scored, ch, db_path)
        ranked_own = sorted((c for c in scored if c["own_source"]), key=lambda c: float(c.get("slate_rank_score") or c.get("farol_score_0_100") or 0.0), reverse=True)
        keep_own = {id(c) for c in ranked_own[:own_max]}
        slate_pool = [c for c in scored if not c["own_source"] or id(c) in keep_own]
    selected = select_balanced_slate(slate_pool, count=count, min_ge60_ratio=ge60_share(), max_per_video=4)

    backfill_added = 0
    if backfill_from_backlog:
        selected, backfill_added = _backfill_tier_a_from_backlog(
            selected,
            channel_id=ch,
            count=count,
            target_tier_a=target_tier_a,
            max_per_video=4,
            db_path=db_path,
        )

    discards_logged = log_propose_discards(scored, selected, channel_id=ch, db_path=db_path) if save_backlog else 0

    backlog_stats = {"inserted": 0, "updated": 0, "skipped": 0, "saved_ids": []}
    backlog_file: str | None = None
    if save_backlog and scored:
        backlog_stats = upsert_backlog_items(
            scored[: max(count * 3, 24)],
            channel_id=ch,
            proposer_source=LOCAL_PROPOSE_VERSION,
            min_tier="B",
            db_path=db_path,
        )
        backlog_file = str(export_backlog_json(channel_id=ch, db_path=db_path))

    ge60_cnt = sum(1 for c in selected if float(c["duration_sec"]) >= 60.0)
    tier_a_cnt = sum(1 for c in selected if str(c.get("farol_tier") or "").upper() == "A")
    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "engine": LOCAL_PROPOSE_VERSION,
        "channel_id": ch,
        "generated_at_utc": _now_utc_iso(),
        "elapsed_sec": elapsed,
        "veio_summary": veio_summary,
        "episodes_processed": episode_reports,
        "adaptive_expansions": adaptive_expansions,
        "target_tier_a": target_tier_a,
        "tier_a_count": tier_a_cnt,
        "backfill_added": backfill_added,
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
    if veio_json_path and veio_json_path.exists():
        vraw = json.loads(veio_json_path.read_text(encoding="utf-8"))
        ranked_v = list(vraw.get("top_episodes") or vraw.get("ranked_videos") or [])
        deferred_v = list(vraw.get("deferred_queue") or vraw.get("deferred_videos") or [])
        veio_found_ids = {str(v.get("video_id") or "") for v in ranked_v if v.get("video_id")}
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
        elif src_ch and re.sub(r"\W", "", src_ch.lower()) not in re.sub(r"\W", "", " ".join(tracked_channels)):
            cause = "external_guest_channel_query_gap"
            action = f"auto_absorbed_seed_query: {src_ch}"
            # Permanently absorb missed guest channel / query into Veio's local seed table!
            # The contender often puts the episode link in channel_url: only a real channel link is a channel seed.
            if channel_base_url(src_ch_url):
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
    parser.add_argument("--mine-top", type=int, default=4, help="Initial Veio episodes to mine (default: 4)")
    parser.add_argument("--target-tier-a", type=int, default=5, help="Adaptive target count of Tier-A clips (default: 5)")
    parser.add_argument("--max-episodes", type=int, default=10, help="Max episodes to mine adaptively until target Tier-A reached (default: 10)")
    parser.add_argument("--no-backfill", action="store_true", help="Disable automatic Tier-A backfill from clip_backlog")
    parser.add_argument("--fetch-comments", action="store_true", help="Fetch public YouTube comment timestamp clusters (±12s) when missing")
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
            target_tier_a=args.target_tier_a,
            max_episodes=args.max_episodes,
            video_ids=args.video_id or None,
            scout_json=args.scout_json,
            transcript_dirs=args.transcript_dir or None,
            use_gpu_worker=not args.no_gpu,
            rewrite_titles=not args.no_titles,
            save_backlog=not args.no_backlog,
            backfill_from_backlog=not args.no_backfill,
            fetch_comments=args.fetch_comments,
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
