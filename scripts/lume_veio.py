#!/usr/bin/env python3
"""Lume Veio 1.1 — Adaptive Multi-Surface Video Discovery, Deferral Queue & Moment Miner.

Replaces static/manual video searching with an adaptive, zero-cookie discovery engine:
  1. Main Channel Focus (recent uploads + deep catalog sampling from channel config / `.env`).
  2. Adaptive Multi-Angle YouTube Search (recent date-sorted `ytsearchdate`, podcasts/interviews/debates,
     and buzz-triggered queries with `--extractor-args youtube:lang=pt` for original PT-BR titles).
  3. Public Social & News Buzz Radar (Google News PT-BR RSS + Bluesky public search API — zero cookies,
     zero auth) extracts trending topics/quotes being discussed right now and hunts the original clip.
  4. Real Publish / Live-End Timestamp Hydration & 24h Embargo Gate:
     Hydrates exact per-video metadata (`timestamp`, `release_timestamp`, `live_status`, `upload_date`)
     in parallel with SQLite caching (`veio_video_meta`), computing true `published_at_utc`, `age_hours`,
     `age_days`, `release_at_utc` (`+24h` post-publish/live-end), and `ready_to_cut` instead of a static fallback.
  5. Automatic Next-Day Deferral Queue (`veio_defer_queue` in SQLite):
     High-ranked episodes `<24h` old (or ongoing livestreams) are automatically queued with their exact
     release timestamp and auto-promoted into the next day's discovery pool once the embargo lifts.
  6. Peak Mining (`--mine-top K`) with Ephemeral Local Whisper Fallback:
     Tries zero-download YouTube captions first; when top episodes/recent lives lack auto-captions,
     downloads lowest-bitrate audio into an auto-deleted `/tmp` directory, transcribes locally with
     `faster-whisper` (VRAM-safe auto CUDA/CPU int8), deletes the audio immediately, and mines `<60s`
     & `>=60s` peaks with Lume Bateia 1.3 + warm Lume Farol 3.0 silver labels.

Privacy & safety invariants:
  - Zero cookies, zero anti-bot bypasses, zero retained video/audio files (strictly ephemeral `/tmp`).
  - All channel URLs & speaker queries live exclusively in local gitignored `data/channels.json` / `.env`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from channels_config import DEFAULT_CHANNEL_ID, channel_rules, get_channel_config, is_own_source, normalize_channel_id
from scan_transcript import scan_episode
from score_candidates import load_model
from storage_guard import PROJECT_ROOT, managed_tmp_dir
from stylometry import extract_stylometry
from telemetry_db import DB_PATH
from transcribe_ephemeral import ORIGINAL_AUDIO_ARGS

ENV_PATH = PROJECT_ROOT / ".env"
BATEIA_MODEL_PATH = PROJECT_ROOT / "models" / "ranker_v2.json"
VEIO_V2_MODEL_PATH = PROJECT_ROOT / "models" / "lume_veio_2_0.json"
VEIO_V3_MODEL_PATH = PROJECT_ROOT / "models" / "lume_veio_3_0.json"
# Portuguese only, best first. English captions of these episodes are machine translations, so a missing Portuguese
# track goes to Whisper instead.
CAPTION_LANGS = ("pt-BR", "pt-orig", "pt")
TRANSCRIPT_CACHE_DIR = PROJECT_ROOT / "data" / "staging" / "veio_transcripts"
BRT_TZ = timezone(timedelta(hours=-3))
DEFAULT_EMBARGO_HOURS = 24.0
DEFAULT_WHISPER_MODEL = "small"
DEFAULT_WHISPER_MAX_SEC = 2700  # 45 min cap for long captionless lives
DEFAULT_WHISPER_MAX_EPISODES = 2
YT_LANG_ARGS = ["--extractor-args", "youtube:lang=pt"]
YT_ID_RE = re.compile(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})")
YT_CHANNEL_RE = re.compile(r"youtube\.com/(@[^/?#\s]+|(?:channel|c|user)/[^/?#\s]+)", re.IGNORECASE)
# Seeds used per run. The least-used seeds go first, so every seed gets its turn.
MAX_SEED_CHANNELS, MAX_SEED_QUERIES, MAX_SEED_VIDEOS = 10, 6, 12
WORD_RE = re.compile(r"[a-zà-ÿ0-9]{4,}", re.I)

PT_STOPWORDS = {
    "para", "como", "mais", "sobre", "isso", "esse", "essa", "este", "esta", "aqui", "onde",
    "quando", "porque", "pelo", "pela", "pelos", "pelas", "numa", "neste", "nesta", "muito",
    "muita", "muitos", "tudo", "todo", "toda", "todos", "todas", "pode", "podem", "fazer",
    "feito", "fala", "falou", "disse", "dizer", "hoje", "ontem", "agora", "ainda", "depois",
    "antes", "contra", "entre", "desde", "sempre", "nunca", "mesmo", "mesma", "outro", "outra",
    "outros", "outras", "video", "vídeo", "canal", "youtube", "cortes", "corte", "live",
    "podcast", "entrevista", "brasil", "brasileiro", "brasileira", "gente", "coisa", "parte",
    "quem", "qual", "quais", "esse", "está", "estão", "estava", "foram", "seria", "temos",
    "tenho", "tinha", "eles", "elas", "você", "vocês", "nosso", "nossa", "dele", "dela",
    "https", "http", "com", "www", "globo", "folha", "estadao", "poder360", "metropoles",
}


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


def _iso_brt(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=BRT_TZ).isoformat(timespec="seconds")


def _parse_iso_ts(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _sec_to_hms(sec: int) -> str:
    s = max(0, int(sec))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def _venv_python() -> str:
    vp = PROJECT_ROOT / ".venv" / "bin" / "python"
    return str(vp) if vp.exists() else sys.executable


def load_dotenv_vars(path: Path = ENV_PATH) -> dict[str, str]:
    out: dict[str, str] = {}
    if path.exists():
        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    for k in (
        "CLIP_ML_SOURCE_CHANNELS",
        "CLIP_ML_SPEAKER_QUERY",
        "CLIP_ML_USED_WINDOWS_FILE",
        "CLIP_ML_ARCHIVE_DIR",
    ):
        if os.environ.get(k):
            out[k] = os.environ[k]
    return out


def _http_get_text(url: str, timeout: int = 12) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "LumeVeio/1.1 (+local-research; public-feeds-only)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def fetch_social_buzz(speaker_query: str, max_keywords: int = 5) -> dict[str, Any]:
    """Queries public Google News RSS + Bluesky public API to detect trending topics around the speaker."""
    q = speaker_query.strip()
    if not q:
        return {"sources_checked": [], "items": [], "top_keywords": []}

    speaker_tokens = {w.lower() for w in WORD_RE.findall(q)}
    items: list[dict[str, Any]] = []
    sources_checked: list[str] = []

    # 1. Google News PT-BR RSS (public, zero auth)
    try:
        rss_url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=pt-BR&gl=BR&ceid=BR:pt-419"
        xml_text = _http_get_text(rss_url, timeout=10)
        root = ET.fromstring(xml_text)
        sources_checked.append("google_news_rss")
        for item in root.findall(".//item")[:15]:
            title = (item.findtext("title") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            if title:
                clean = title.rsplit(" - ", 1)[0].strip()
                items.append({"source": "google_news", "text": clean, "published": pub, "weight": 2.0})
    except Exception:
        pass

    # 2. Bluesky Public Search API (public, zero auth)
    try:
        bsky_url = (
            "https://public.api.bsky.app/xrpc/app.bsky.feed.searchPosts?"
            + urllib.parse.urlencode({"q": q, "limit": 25, "sort": "top"})
        )
        raw = json.loads(_http_get_text(bsky_url, timeout=10))
        sources_checked.append("bluesky_public")
        for post in (raw.get("posts") or [])[:25]:
            txt = ((post.get("record") or {}).get("text") or "").strip()
            likes = int(post.get("likeCount") or 0)
            reposts = int(post.get("repostCount") or 0)
            replies = int(post.get("replyCount") or 0)
            if txt:
                w = 1.0 + math.log1p(likes + 2 * reposts + replies)
                items.append({
                    "source": "bluesky",
                    "text": txt[:240],
                    "engagement": likes + reposts + replies,
                    "weight": round(w, 2),
                })
    except Exception:
        pass

    kw_scores: Counter[str] = Counter()
    for it in items:
        toks = set(w.lower() for w in WORD_RE.findall(it["text"]))
        for tok in toks:
            if tok in PT_STOPWORDS or tok in speaker_tokens or tok.isdigit():
                continue
            kw_scores[tok] += float(it.get("weight", 1.0))

    top_keywords = [
        {"keyword": kw, "buzz_score": round(sc, 2)}
        for kw, sc in kw_scores.most_common(max_keywords)
        if sc >= 2.0
    ]
    return {
        "sources_checked": sources_checked,
        "n_mentions": len(items),
        "top_keywords": top_keywords,
        "sample_headlines": [it["text"][:140] for it in items[:6]],
    }


def compute_lane_bandit_priors(db_path: Path = DB_PATH) -> dict[str, dict[str, Any]]:
    """Computes UCB1 source-lane rewards from real mature views in SQLite telemetry."""
    defaults = {
        "timely_news": {"n": 0, "mean_log_views": 5.2, "ucb_bonus": 0.25},
        "personal_catalog": {"n": 0, "mean_log_views": 5.2, "ucb_bonus": 0.25},
        "debate_podcast": {"n": 0, "mean_log_views": 5.2, "ucb_bonus": 0.25},
        "social_buzz": {"n": 0, "mean_log_views": 5.2, "ucb_bonus": 0.35},
    }
    if not db_path.exists():
        return defaults
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT c.source_lane, MAX(d.views) as max_views
            FROM clips c
            JOIN daily_metrics d ON d.clip_id = c.clip_id
            WHERE c.source_lane IS NOT NULL AND c.source_lane != '' AND d.views > 0
            GROUP BY c.clip_id
            """
        ).fetchall()
    except sqlite3.Error:
        return defaults
    finally:
        conn.close()

    by_lane: dict[str, list[float]] = {k: [] for k in defaults}
    for lane, views in rows:
        lkey = str(lane).strip()
        if lkey in by_lane:
            by_lane[lkey].append(math.log1p(float(views)))

    total_n = sum(len(v) for v in by_lane.values())
    if total_n == 0:
        return defaults

    global_mean = sum(sum(v) for v in by_lane.values()) / total_n
    out: dict[str, dict[str, Any]] = {}
    for lane, vals in by_lane.items():
        n = len(vals)
        mean_lv = (sum(vals) / n) if n else global_mean
        explore = math.sqrt(2.0 * math.log(total_n + 2.0) / (n + 1.0))
        ucb_bonus = round((mean_lv - global_mean) * 0.35 + min(0.40, explore * 0.15), 4)
        out[lane] = {"n": n, "mean_log_views": round(mean_lv, 3), "ucb_bonus": ucb_bonus}
    return out


def ensure_veio_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS veio_discoveries (
            discovered_at_utc TEXT NOT NULL,
            video_id TEXT NOT NULL,
            channel TEXT,
            title TEXT,
            source_lane TEXT,
            discovery_surface TEXT,
            veio_score REAL,
            views INTEGER,
            buzz_matched TEXT,
            features_json TEXT,
            editor_decision TEXT,
            reject_reason TEXT,
            n_clips_published INTEGER DEFAULT 0,
            best_clip_views_1w INTEGER,
            PRIMARY KEY (discovered_at_utc, video_id)
        )
        """
    )
    existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(veio_discoveries)").fetchall()}
    for col, col_def in (
        ("channel_id", "TEXT NOT NULL DEFAULT 'primary'"),
        ("features_json", "TEXT"),
        ("editor_decision", "TEXT"),
        ("reject_reason", "TEXT"),
        ("n_clips_published", "INTEGER DEFAULT 0"),
        ("best_clip_views_1w", "INTEGER"),
    ):
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE veio_discoveries ADD COLUMN {col} {col_def}")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS veio_video_meta (
            video_id TEXT PRIMARY KEY,
            fetched_at_utc TEXT NOT NULL,
            title TEXT,
            channel TEXT,
            duration_sec INTEGER,
            views INTEGER,
            live_status TEXT,
            was_live INTEGER DEFAULT 0,
            published_at_ts REAL,
            published_at_utc TEXT,
            published_at_source TEXT,
            raw_release_ts REAL,
            raw_upload_date TEXT,
            heatmap_json TEXT,
            chapters_json TEXT,
            comment_clusters_json TEXT,
            rms_peaks_json TEXT
        )
        """
    )
    meta_cols = {r[1] for r in conn.execute("PRAGMA table_info(veio_video_meta)").fetchall()}
    for col, col_def in (
        ("heatmap_json", "TEXT"),
        ("chapters_json", "TEXT"),
        ("comment_clusters_json", "TEXT"),
        ("rms_peaks_json", "TEXT"),
    ):
        if col not in meta_cols:
            conn.execute(f"ALTER TABLE veio_video_meta ADD COLUMN {col} {col_def}")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS veio_defer_queue (
            channel_id TEXT NOT NULL,
            video_id TEXT NOT NULL,
            url TEXT,
            channel TEXT,
            title TEXT,
            source_lane TEXT,
            discovery_surface TEXT,
            veio_score REAL,
            views INTEGER,
            duration_sec INTEGER,
            live_status TEXT,
            published_at_utc TEXT,
            release_at_utc TEXT NOT NULL,
            queued_at_utc TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            promoted_at_utc TEXT,
            notes TEXT,
            PRIMARY KEY (channel_id, video_id)
        )
        """
    )


def resolve_publish_timestamp(entry: dict[str, Any]) -> tuple[float | None, str, str]:
    """Extracts the exact publish or livestream-end UNIX timestamp from yt-dlp metadata.

    Never fabricates a synthetic age; returns `(None, 'unknown', live_status)` if unavailable.
    """
    live_status = str(entry.get("live_status") or "").strip().lower()
    is_live = bool(entry.get("is_live")) or live_status in ("is_live", "is_upcoming")
    was_live = bool(entry.get("was_live")) or live_status in ("was_live", "post_live")

    if is_live:
        return None, "live_ongoing", (live_status or "is_live")

    ts = _to_float(entry.get("timestamp"))
    rel_ts = _to_float(entry.get("release_timestamp"))
    dur = _to_float(entry.get("duration")) or _to_float(entry.get("duration_sec"))
    ud = str(entry.get("upload_date") or "").strip()

    if was_live:
        # For completed YouTube lives, `timestamp` records VOD publish / stream-end epoch
        # while `release_timestamp` records when the stream started.
        if ts is not None and (rel_ts is None or ts >= rel_ts):
            return ts, "live_end_timestamp", (live_status or "was_live")
        if rel_ts is not None and dur is not None and dur > 0:
            return rel_ts + dur, "live_start_plus_duration", (live_status or "was_live")
        if rel_ts is not None:
            return rel_ts, "live_release_timestamp", (live_status or "was_live")
        if ts is not None:
            return ts, "live_end_timestamp", (live_status or "was_live")

    if ts is not None:
        return ts, "yt_timestamp", (live_status or "not_live")
    if rel_ts is not None:
        return rel_ts, "release_timestamp", (live_status or "not_live")
    if len(ud) == 8 and ud.isdigit():
        try:
            dt = datetime.strptime(ud, "%Y%m%d").replace(tzinfo=timezone.utc)
            return dt.timestamp(), "upload_date", (live_status or ("was_live" if was_live else "not_live"))
        except ValueError:
            pass
    return None, "unknown", (live_status or ("was_live" if was_live else "not_live"))


def compute_embargo_fields(
    pub_ts: float | None,
    pub_source: str,
    live_status: str,
    now_ts: float,
    embargo_hours: float = DEFAULT_EMBARGO_HOURS,
) -> dict[str, Any]:
    """Computes real publish date, age, 24h embargo release time (UTC + BRT), and cut readiness."""
    eh = max(0.0, float(embargo_hours))
    if pub_source == "live_ongoing":
        est_release = now_ts + eh * 3600.0
        return {
            "live_status": live_status,
            "published_at_ts": None,
            "published_at_utc": None,
            "published_at_local": None,
            "published_at_source": "live_ongoing",
            "age_hours": 0.0,
            "age_days": 0.0,
            "age_is_estimated": False,
            "embargo_hours": eh,
            "embargo_status": "live_ongoing",
            "ready_to_cut": False,
            "release_at_utc": _iso_utc(est_release),
            "release_at_local": _iso_brt(est_release),
            "hours_until_release": round(eh, 2),
        }

    if pub_ts is not None:
        age_hours = max(0.0, (now_ts - pub_ts) / 3600.0)
        age_days = age_hours / 24.0
        rel_ts = pub_ts + eh * 3600.0
        hours_left = max(0.0, (rel_ts - now_ts) / 3600.0)
        ready = age_hours >= eh
        return {
            "live_status": live_status,
            "published_at_ts": round(pub_ts, 1),
            "published_at_utc": _iso_utc(pub_ts),
            "published_at_local": _iso_brt(pub_ts),
            "published_at_source": pub_source,
            "age_hours": round(age_hours, 2),
            "age_days": round(age_days, 2),
            "age_is_estimated": False,
            "embargo_hours": eh,
            "embargo_status": "ready" if ready else "embargoed_lt24h",
            "ready_to_cut": ready,
            "release_at_utc": _iso_utc(rel_ts),
            "release_at_local": _iso_brt(rel_ts),
            "hours_until_release": round(hours_left, 2),
        }

    return {
        "live_status": live_status,
        "published_at_ts": None,
        "published_at_utc": None,
        "published_at_local": None,
        "published_at_source": "unknown",
        "age_hours": None,
        "age_days": None,
        "age_is_estimated": True,
        "embargo_hours": eh,
        "embargo_status": "unknown_date",
        "ready_to_cut": True,
        "release_at_utc": None,
        "release_at_local": None,
        "hours_until_release": None,
    }


def _load_cached_video_meta(
    video_ids: list[str],
    db_path: Path,
    now_ts: float,
) -> dict[str, dict[str, Any]]:
    if not video_ids or not db_path.exists():
        return {}
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    out: dict[str, dict[str, Any]] = {}
    try:
        ensure_veio_table(conn)
        placeholders = ",".join("?" for _ in video_ids)
        rows = conn.execute(
            f"SELECT * FROM veio_video_meta WHERE video_id IN ({placeholders})",
            video_ids,
        ).fetchall()
        for r in rows:
            fetched_ts = _parse_iso_ts(r["fetched_at_utc"]) or 0.0
            cache_age = now_ts - fetched_ts
            pub_ts = _to_float(r["published_at_ts"])
            live_st = str(r["live_status"] or "")
            is_fresh_or_live = (
                live_st in ("is_live", "is_upcoming")
                or pub_ts is None
                or (now_ts - pub_ts) < 48 * 3600.0
            )
            ttl = 3600.0 if is_fresh_or_live else 86400.0
            if cache_age <= ttl:
                out[str(r["video_id"])] = {
                    "id": str(r["video_id"]),
                    "title": r["title"],
                    "channel": r["channel"],
                    "duration": r["duration_sec"],
                    "view_count": r["views"],
                    "live_status": live_st,
                    "was_live": bool(r["was_live"]),
                    "timestamp": pub_ts,
                    "release_timestamp": _to_float(r["raw_release_ts"]),
                    "upload_date": r["raw_upload_date"],
                    "_cached_pub_ts": pub_ts,
                    "_cached_pub_source": r["published_at_source"],
                }
    except sqlite3.Error:
        return {}
    finally:
        conn.close()
    return out


COMMENT_TS_RE = re.compile(r"\b(?:(\d{1,2}):)?([0-5]?\d):([0-5]\d)\b")


def extract_heatmap_peaks(heatmap_raw: Any, *, min_value: float = 0.42, top_k: int = 16) -> list[dict[str, float]]:
    """Extracts compact local maxima from yt-dlp YouTube `heatmap` (`[{start_time, end_time, value}]`)."""
    if not isinstance(heatmap_raw, list) or not heatmap_raw:
        return []
    pts: list[tuple[float, float, float]] = []
    for item in heatmap_raw:
        if not isinstance(item, dict):
            continue
        st = _to_float(item.get("start_time"))
        en = _to_float(item.get("end_time"))
        val = _to_float(item.get("value"))
        if st is None or val is None:
            continue
        pts.append((st, en if en is not None else st + 5.0, val))
    if not pts:
        return []
    pts.sort(key=lambda x: x[0])
    peaks: list[dict[str, float]] = []
    for i, (st, en, val) in enumerate(pts):
        if val < min_value:
            continue
        left_v = pts[i - 1][2] if i > 0 else -1.0
        right_v = pts[i + 1][2] if i + 1 < len(pts) else -1.0
        if val >= left_v and val >= right_v:
            peaks.append({
                "start_sec": round(st, 1),
                "end_sec": round(en, 1),
                "center_sec": round(0.5 * (st + en), 1),
                "value": round(val, 4),
            })
    peaks.sort(key=lambda x: x["value"], reverse=True)
    # Non-maximum suppression within 15s so adjacent heatmap buckets don't duplicate
    kept: list[dict[str, float]] = []
    for pk in peaks:
        if any(abs(pk["center_sec"] - o["center_sec"]) < 15.0 for o in kept):
            continue
        kept.append(pk)
        if len(kept) >= top_k:
            break
    return kept


def extract_chapters(chapters_raw: Any) -> list[dict[str, Any]]:
    """Normalizes yt-dlp `chapters` (`[{start_time, end_time, title}]`) into compact JSON list."""
    if not isinstance(chapters_raw, list) or not chapters_raw:
        return []
    out: list[dict[str, Any]] = []
    for ch in chapters_raw:
        if not isinstance(ch, dict):
            continue
        st = _to_float(ch.get("start_time"))
        en = _to_float(ch.get("end_time"))
        title = str(ch.get("title") or "").strip()
        if st is None:
            continue
        out.append({
            "start_sec": round(st, 1),
            "end_sec": round(en, 1) if en is not None else None,
            "title": title[:120],
        })
    return out


def extract_comment_timestamp_clusters(
    comments: list[dict[str, Any]] | None,
    *,
    cluster_radius_sec: float = 12.0,
    duration_sec: float | None = None,
    top_k: int = 12,
) -> list[dict[str, Any]]:
    """Parses `MM:SS` / `H:MM:SS` timestamps from public YouTube comments and clusters them within `±12s`."""
    if not comments:
        return []
    mentions: list[tuple[float, float, str]] = []
    max_t = float(duration_sec) if (duration_sec is not None and duration_sec > 0) else 28800.0
    for c in comments:
        if not isinstance(c, dict):
            continue
        txt = str(c.get("text") or "").strip()
        if not txt:
            continue
        likes = max(0.0, float(_to_float(c.get("like_count")) or 0.0))
        weight = 1.0 + math.log1p(likes)
        seen_in_comment: set[int] = set()
        for m in COMMENT_TS_RE.finditer(txt):
            h = int(m.group(1)) if m.group(1) else 0
            mn = int(m.group(2))
            sc = int(m.group(3))
            sec = float(h * 3600 + mn * 60 + sc)
            if sec < 5.0 or sec > max_t:
                continue
            bkt = int(sec // 5)
            if bkt in seen_in_comment:
                continue
            seen_in_comment.add(bkt)
            mentions.append((sec, weight, txt[:140]))
    if not mentions:
        return []
    mentions.sort(key=lambda x: x[0])
    clusters: list[list[tuple[float, float, str]]] = []
    for item in mentions:
        if clusters and (item[0] - clusters[-1][-1][0]) <= cluster_radius_sec:
            clusters[-1].append(item)
        else:
            clusters.append([item])
    out: list[dict[str, Any]] = []
    for cl in clusters:
        w_sum = sum(x[1] for x in cl)
        center = sum(x[0] * x[1] for x in cl) / max(w_sum, 1e-6)
        out.append({
            "center_sec": round(center, 1),
            "start_sec": round(max(0.0, cl[0][0] - cluster_radius_sec), 1),
            "end_sec": round(cl[-1][0] + cluster_radius_sec, 1),
            "count": len(cl),
            "weighted_score": round(w_sum, 3),
            "sample_quote": cl[0][2],
        })
    out.sort(key=lambda x: (x["weighted_score"], x["count"]), reverse=True)
    return out[:top_k]


def extract_ephemeral_rms_peaks(
    audio_path: Path,
    *,
    offset_sec: float = 0.0,
    window_sec: float = 4.0,
    top_k: int = 12,
    timeout_sec: int = 45,
) -> list[dict[str, float]]:
    """Extracts top acoustic RMS arousal peaks from an ephemeral `/tmp` audio file before deletion."""
    if not audio_path.exists():
        return []
    sr = 8000
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(audio_path),
        "-ac", "1", "-ar", str(sr), "-f", "s16le", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_sec)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0 or len(proc.stdout) < sr * 2 * 4:
        return []
    import numpy as np

    pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    win = max(1, int(sr * window_sec))
    n_wins = pcm.size // win
    if n_wins < 3:
        return []
    frames = pcm[: n_wins * win].reshape(n_wins, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    db = 20.0 * np.log10(rms)
    mu = float(np.mean(db))
    sd = max(float(np.std(db)), 1e-4)
    z = (db - mu) / sd
    peaks: list[dict[str, float]] = []
    for i in range(n_wins):
        if z[i] < 0.85:
            continue
        left = z[i - 1] if i > 0 else -9.0
        right = z[i + 1] if i + 1 < n_wins else -9.0
        if z[i] >= left and z[i] >= right:
            sec = offset_sec + (i + 0.5) * window_sec
            peaks.append({
                "sec": round(float(sec), 1),
                "rms_db": round(float(db[i]), 2),
                "z_score": round(float(z[i]), 3),
            })
    peaks.sort(key=lambda x: x["z_score"], reverse=True)
    kept: list[dict[str, float]] = []
    for pk in peaks:
        if any(abs(pk["sec"] - o["sec"]) < 15.0 for o in kept):
            continue
        kept.append(pk)
        if len(kept) >= top_k:
            break
    return kept


def fetch_public_comment_clusters(
    video_url: str,
    *,
    duration_sec: float | None = None,
    max_comments: int = 60,
    timeout_sec: int = 25,
) -> list[dict[str, Any]]:
    """Fetches public top comments via zero-cookie yt-dlp and clusters `MM:SS` viewer timestamps (±12s)."""
    cmd = [
        "yt-dlp",
        "--skip-download",
        "--no-warnings",
        "--no-playlist",
        "--write-comments",
        "--extractor-args", f"youtube:lang=pt;max_comments={max_comments},all,0,0",
        "-J",
        video_url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []
    return extract_comment_timestamp_clusters(
        data.get("comments") if isinstance(data.get("comments"), list) else [],
        duration_sec=duration_sec or _to_float(data.get("duration")),
    )


def save_video_signals(
    video_id: str,
    *,
    heatmap: list[dict[str, Any]] | None = None,
    chapters: list[dict[str, Any]] | None = None,
    comment_clusters: list[dict[str, Any]] | None = None,
    rms_peaks: list[dict[str, Any]] | None = None,
    db_path: Path = DB_PATH,
) -> None:
    """Persists/updates crowd & acoustic signal JSON fields on `veio_video_meta`."""
    vid = (video_id or "").strip()
    if not vid or not db_path.exists():
        return
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.execute("PRAGMA busy_timeout = 30000")
    try:
        ensure_veio_table(conn)
        now_iso = _iso_utc(time.time())
        conn.execute(
            """
            INSERT INTO veio_video_meta (video_id, fetched_at_utc, heatmap_json, chapters_json, comment_clusters_json, rms_peaks_json)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(video_id) DO UPDATE SET
                heatmap_json = COALESCE(excluded.heatmap_json, veio_video_meta.heatmap_json),
                chapters_json = COALESCE(excluded.chapters_json, veio_video_meta.chapters_json),
                comment_clusters_json = COALESCE(excluded.comment_clusters_json, veio_video_meta.comment_clusters_json),
                rms_peaks_json = COALESCE(excluded.rms_peaks_json, veio_video_meta.rms_peaks_json)
            """,
            (
                vid,
                now_iso,
                json.dumps(heatmap, ensure_ascii=False) if heatmap is not None else None,
                json.dumps(chapters, ensure_ascii=False) if chapters is not None else None,
                json.dumps(comment_clusters, ensure_ascii=False) if comment_clusters is not None else None,
                json.dumps(rms_peaks, ensure_ascii=False) if rms_peaks is not None else None,
            ),
        )
        conn.commit()
    except sqlite3.Error:
        pass
    finally:
        conn.close()


def load_video_signals(video_id: str, db_path: Path = DB_PATH) -> dict[str, list[dict[str, Any]]]:
    """Loads persisted heatmap peaks, chapters, comment timestamp clusters, and RMS peaks for a video."""
    empty: dict[str, list[dict[str, Any]]] = {
        "heatmap": [],
        "chapters": [],
        "comment_clusters": [],
        "rms_peaks": [],
    }
    vid = (video_id or "").strip()
    if not vid or not db_path.exists():
        return empty
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.row_factory = sqlite3.Row
    try:
        ensure_veio_table(conn)
        row = conn.execute(
            "SELECT heatmap_json, chapters_json, comment_clusters_json, rms_peaks_json FROM veio_video_meta WHERE video_id = ?",
            (vid,),
        ).fetchone()
        if not row:
            return empty
        out = dict(empty)
        for key, col in (
            ("heatmap", "heatmap_json"),
            ("chapters", "chapters_json"),
            ("comment_clusters", "comment_clusters_json"),
            ("rms_peaks", "rms_peaks_json"),
        ):
            raw = row[col]
            if raw:
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        out[key] = parsed
                except json.JSONDecodeError:
                    pass
        return out
    except sqlite3.Error:
        return empty
    finally:
        conn.close()


def _save_video_meta_cache(metas: list[dict[str, Any]], db_path: Path, now_ts: float) -> None:
    if not metas or not db_path.exists():
        return
    now_iso = _iso_utc(now_ts)
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.execute("PRAGMA busy_timeout = 30000")
    try:
        ensure_veio_table(conn)
        for m in metas:
            vid = str(m.get("id") or "").strip()
            if not vid:
                continue
            pub_ts, pub_src, live_st = resolve_publish_timestamp(m)
            hm = extract_heatmap_peaks(m.get("heatmap"))
            chs = extract_chapters(m.get("chapters"))
            ccl = extract_comment_timestamp_clusters(
                m.get("comments") if isinstance(m.get("comments"), list) else None,
                duration_sec=_to_float(m.get("duration")),
            )
            conn.execute(
                """
                INSERT INTO veio_video_meta
                (video_id, fetched_at_utc, title, channel, duration_sec, views, live_status, was_live,
                 published_at_ts, published_at_utc, published_at_source, raw_release_ts, raw_upload_date,
                 heatmap_json, chapters_json, comment_clusters_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    fetched_at_utc = excluded.fetched_at_utc,
                    title = COALESCE(excluded.title, veio_video_meta.title),
                    channel = COALESCE(excluded.channel, veio_video_meta.channel),
                    duration_sec = COALESCE(excluded.duration_sec, veio_video_meta.duration_sec),
                    views = COALESCE(excluded.views, veio_video_meta.views),
                    live_status = excluded.live_status,
                    was_live = excluded.was_live,
                    published_at_ts = excluded.published_at_ts,
                    published_at_utc = excluded.published_at_utc,
                    published_at_source = excluded.published_at_source,
                    raw_release_ts = excluded.raw_release_ts,
                    raw_upload_date = excluded.raw_upload_date,
                    heatmap_json = COALESCE(excluded.heatmap_json, veio_video_meta.heatmap_json),
                    chapters_json = COALESCE(excluded.chapters_json, veio_video_meta.chapters_json),
                    comment_clusters_json = COALESCE(excluded.comment_clusters_json, veio_video_meta.comment_clusters_json)
                """,
                (
                    vid,
                    now_iso,
                    m.get("title"),
                    m.get("channel") or m.get("uploader"),
                    int(m["duration"]) if _to_float(m.get("duration")) else None,
                    int(m["view_count"]) if _to_float(m.get("view_count")) is not None else None,
                    live_st,
                    1 if (m.get("was_live") or live_st in ("was_live", "post_live")) else 0,
                    pub_ts,
                    _iso_utc(pub_ts) if pub_ts is not None else None,
                    pub_src,
                    _to_float(m.get("release_timestamp")),
                    str(m.get("upload_date") or "") or None,
                    json.dumps(hm, ensure_ascii=False) if hm else None,
                    json.dumps(chs, ensure_ascii=False) if chs else None,
                    json.dumps(ccl, ensure_ascii=False) if ccl else None,
                ),
            )
        conn.commit()
    except sqlite3.Error:
        pass
    finally:
        conn.close()


def fetch_video_metadata(video_url: str, timeout_sec: int = 20) -> dict[str, Any] | None:
    """Fetches exact single-video metadata (zero download, PT-BR titles, real timestamps)."""
    cmd = [
        "yt-dlp",
        "--skip-download",
        "--no-warnings",
        "--no-playlist",
        *YT_LANG_ARGS,
        "-J",
        video_url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    return data


def hydrate_entries_metadata(
    raw_entries: dict[str, dict[str, Any]],
    video_ids: list[str],
    db_path: Path,
    now_ts: float,
    max_workers: int = 6,
    force_refresh_ids: set[str] | None = None,
    meta_fetcher: Any | None = None,
) -> int:
    """Hydrates real publish dates, live status, and PT-BR titles for selected candidate IDs."""
    if not video_ids:
        return 0
    force = force_refresh_ids or set()
    cached = _load_cached_video_meta([v for v in video_ids if v not in force], db_path, now_ts)
    to_fetch: list[tuple[str, str]] = []
    hydrated = 0

    for vid in video_ids:
        base = raw_entries.get(vid)
        if not base:
            continue
        if vid in cached:
            base.update({k: v for k, v in cached[vid].items() if v is not None})
            hydrated += 1
            continue
        # Already has exact timestamp? Skip redundant network call unless forced.
        if vid not in force and (_to_float(base.get("timestamp")) is not None or _to_float(base.get("release_timestamp")) is not None):
            hydrated += 1
            continue
        url = base.get("webpage_url") or base.get("url") or f"https://www.youtube.com/watch?v={vid}"
        to_fetch.append((vid, str(url)))

    if not to_fetch:
        return hydrated

    fetcher = meta_fetcher or fetch_video_metadata
    fresh_metas: list[dict[str, Any]] = []
    workers = max(1, min(max_workers, len(to_fetch)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        fut_map = {pool.submit(fetcher, url): vid for vid, url in to_fetch}
        for fut in concurrent.futures.as_completed(fut_map):
            vid = fut_map[fut]
            try:
                meta = fut.result()
            except Exception:
                meta = None
            if not meta:
                continue
            meta.setdefault("id", vid)
            fresh_metas.append(meta)
            base = raw_entries.get(vid)
            if base is not None:
                for k in (
                    "title", "channel", "uploader", "duration", "view_count",
                    "timestamp", "release_timestamp", "upload_date",
                    "live_status", "was_live", "is_live", "webpage_url",
                ):
                    if meta.get(k) is not None:
                        base[k] = meta[k]
                hydrated += 1

    if fresh_metas:
        _save_video_meta_cache(fresh_metas, db_path, now_ts)
    return hydrated


def load_and_advance_defer_queue(
    db_path: Path,
    channel_id: str,
    used_ids: set[str],
    now_ts: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Loads pending deferred episodes for this channel and identifies those now due for promotion."""
    if not db_path.exists():
        return [], []
    cid = normalize_channel_id(channel_id)
    expire_cutoff_ts = now_ts - 14.0 * 86400.0
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    due: list[dict[str, Any]] = []
    still_pending: list[dict[str, Any]] = []
    try:
        ensure_veio_table(conn)
        rows = conn.execute(
            "SELECT * FROM veio_defer_queue WHERE channel_id = ? AND status = 'pending' ORDER BY release_at_utc ASC",
            (cid,),
        ).fetchall()
        changed = False
        for r in rows:
            vid = str(r["video_id"])
            if vid in used_ids:
                conn.execute(
                    "UPDATE veio_defer_queue SET status = 'consumed', notes = 'already_used' WHERE channel_id = ? AND video_id = ?",
                    (cid, vid),
                )
                changed = True
                continue
            q_ts = _parse_iso_ts(r["queued_at_utc"]) or now_ts
            if q_ts < expire_cutoff_ts:
                conn.execute(
                    "UPDATE veio_defer_queue SET status = 'expired' WHERE channel_id = ? AND video_id = ?",
                    (cid, vid),
                )
                changed = True
                continue
            item = dict(r)
            rel_ts = _parse_iso_ts(r["release_at_utc"])
            is_live_recheck = (
                str(r["live_status"] or "") in ("is_live", "is_upcoming")
                and (now_ts - q_ts) >= 7200.0
            )
            if (rel_ts is not None and rel_ts <= now_ts) or is_live_recheck:
                due.append(item)
            else:
                if rel_ts is not None:
                    item["hours_until_release"] = round(max(0.0, (rel_ts - now_ts) / 3600.0), 2)
                    item["release_at_local"] = _iso_brt(rel_ts)
                still_pending.append(item)
        if changed:
            conn.commit()
    except sqlite3.Error:
        return [], []
    finally:
        conn.close()
    return due, still_pending


def upsert_defer_queue_items(
    episodes: list[dict[str, Any]],
    db_path: Path,
    channel_id: str,
    now_ts: float,
) -> None:
    if not episodes or not db_path.exists():
        return
    cid = normalize_channel_id(channel_id)
    now_iso = _iso_utc(now_ts)
    conn = sqlite3.connect(str(db_path))
    try:
        ensure_veio_table(conn)
        for ep in episodes:
            vid = str(ep.get("video_id") or "").strip()
            rel_utc = str(ep.get("release_at_utc") or "").strip()
            if not vid or not rel_utc:
                continue
            conn.execute(
                """
                INSERT INTO veio_defer_queue
                (channel_id, video_id, url, channel, title, source_lane, discovery_surface,
                 veio_score, views, duration_sec, live_status, published_at_utc, release_at_utc,
                 queued_at_utc, status, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                ON CONFLICT(channel_id, video_id) DO UPDATE SET
                    title = excluded.title,
                    veio_score = MAX(COALESCE(veio_defer_queue.veio_score, 0), excluded.veio_score),
                    views = COALESCE(excluded.views, veio_defer_queue.views),
                    duration_sec = COALESCE(excluded.duration_sec, veio_defer_queue.duration_sec),
                    live_status = excluded.live_status,
                    published_at_utc = COALESCE(excluded.published_at_utc, veio_defer_queue.published_at_utc),
                    release_at_utc = excluded.release_at_utc,
                    status = CASE WHEN veio_defer_queue.status = 'consumed' THEN 'consumed' ELSE 'pending' END,
                    notes = excluded.notes
                """,
                (
                    cid,
                    vid,
                    ep.get("url"),
                    ep.get("channel"),
                    ep.get("title"),
                    ep.get("source_lane"),
                    ep.get("discovery_surface"),
                    float(ep.get("veio_score") or 0.0),
                    ep.get("views"),
                    ep.get("duration_sec"),
                    ep.get("live_status"),
                    ep.get("published_at_utc"),
                    rel_utc,
                    now_iso,
                    ep.get("embargo_status"),
                ),
            )
        conn.commit()
    except sqlite3.Error:
        pass
    finally:
        conn.close()


def mark_defer_queue_promoted(
    video_ids: list[str],
    db_path: Path,
    channel_id: str,
    now_ts: float,
) -> None:
    if not video_ids or not db_path.exists():
        return
    cid = normalize_channel_id(channel_id)
    now_iso = _iso_utc(now_ts)
    conn = sqlite3.connect(str(db_path))
    try:
        ensure_veio_table(conn)
        for vid in video_ids:
            conn.execute(
                """
                UPDATE veio_defer_queue
                SET status = 'promoted', promoted_at_utc = ?
                WHERE channel_id = ? AND video_id = ? AND status = 'pending'
                """,
                (now_iso, cid, vid),
            )
        conn.commit()
    except sqlite3.Error:
        pass
    finally:
        conn.close()


def get_defer_queue_snapshot(db_path: Path, channel_id: str, now_ts: float | None = None) -> dict[str, Any]:
    now = now_ts if now_ts is not None else time.time()
    cid = normalize_channel_id(channel_id)
    if not db_path.exists():
        return {"channel_id": cid, "pending": [], "recently_promoted": []}
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        ensure_veio_table(conn)
        pend_rows = conn.execute(
            "SELECT * FROM veio_defer_queue WHERE channel_id = ? AND status = 'pending' ORDER BY release_at_utc ASC",
            (cid,),
        ).fetchall()
        prom_rows = conn.execute(
            "SELECT * FROM veio_defer_queue WHERE channel_id = ? AND status = 'promoted' ORDER BY promoted_at_utc DESC LIMIT 10",
            (cid,),
        ).fetchall()
    finally:
        conn.close()

    pending = []
    for r in pend_rows:
        d = dict(r)
        rel_ts = _parse_iso_ts(d.get("release_at_utc"))
        if rel_ts is not None:
            d["release_at_local"] = _iso_brt(rel_ts)
            d["hours_until_release"] = round(max(0.0, (rel_ts - now) / 3600.0), 2)
            d["ready_now"] = rel_ts <= now
        pending.append(d)
    return {
        "channel_id": cid,
        "generated_at_utc": _iso_utc(now),
        "n_pending": len(pending),
        "pending": pending,
        "recently_promoted": [dict(r) for r in prom_rows],
    }


def log_discoveries_to_db(
    episodes: list[dict[str, Any]],
    db_path: Path = DB_PATH,
    channel_id: str = DEFAULT_CHANNEL_ID,
) -> None:
    if not episodes or not db_path.exists():
        return
    cid = normalize_channel_id(channel_id)
    now_iso = datetime.now(timezone.utc).isoformat()
    conn = sqlite3.connect(str(db_path))
    try:
        ensure_veio_table(conn)
        for ep in episodes[:20]:
            mp = ep.get("mined_peaks") or {}
            all_wins = list(mp.get("windows_lt60") or []) + list(mp.get("windows_ge60") or [])
            best_bateia = max((float(w.get("viral_score_0_100") or 0.0) for w in all_wins), default=None)
            farol_vals = [
                float(w.get("farol_score") if w.get("farol_score") is not None else w["farol_2_3_score"])
                for w in all_wins
                if (w.get("farol_score") is not None or w.get("farol_2_3_score") is not None)
            ]
            p3k_vals = [float(w["p_breakout_3k"]) for w in all_wins if w.get("p_breakout_3k") is not None]
            features = {
                "channel_id": cid,
                "published_at_utc": ep.get("published_at_utc"),
                "published_at_source": ep.get("published_at_source"),
                "release_at_utc": ep.get("release_at_utc"),
                "embargo_status": ep.get("embargo_status"),
                "live_status": ep.get("live_status"),
                "age_hours": ep.get("age_hours"),
                "age_days": ep.get("age_days"),
                "age_is_estimated": bool(ep.get("age_is_estimated")),
                "from_defer_queue": bool(ep.get("from_defer_queue")),
                "views_per_day": ep.get("views_per_day"),
                "duration_sec": ep.get("duration_sec"),
                "title_spark": ep.get("title_spark"),
                "is_new_channel": bool(ep.get("is_new_channel")),
                "buzz_match_count": len(ep.get("buzz_matches") or []),
                "lane_ucb_bonus": ep.get("lane_ucb_bonus"),
                "captions_available": mp.get("captions_available") if isinstance(mp, dict) else None,
                "transcript_available": mp.get("transcript_available") if isinstance(mp, dict) else None,
                "transcript_source": mp.get("transcript_source") if isinstance(mp, dict) else None,
                "whisper_fallback_used": mp.get("whisper_fallback_used") if isinstance(mp, dict) else None,
                "best_peak_bateia": round(best_bateia, 1) if best_bateia is not None else None,
                "best_peak_farol": round(max(farol_vals), 1) if farol_vals else None,
                "best_p_breakout_3k": round(max(p3k_vals), 4) if p3k_vals else None,
            }
            conn.execute(
                """
                INSERT OR IGNORE INTO veio_discoveries
                (discovered_at_utc, channel_id, video_id, channel, title, source_lane, discovery_surface, veio_score, views, buzz_matched, features_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    cid,
                    ep.get("video_id", ""),
                    ep.get("channel", ""),
                    ep.get("title", ""),
                    ep.get("source_lane", ""),
                    ep.get("discovery_surface", ""),
                    float(ep.get("veio_score") or 0.0),
                    ep.get("views"),
                    ",".join(ep.get("buzz_matches") or []),
                    json.dumps(features, ensure_ascii=False),
                ),
            )
        conn.commit()
    except sqlite3.Error:
        pass
    finally:
        conn.close()


def record_discovery_feedback(
    video_id: str,
    decision: str,
    reason: str | None = None,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Logs editor/scout accept or reject feedback for training Lume Veio 2.0."""
    dec = decision.strip().lower()
    if dec not in ("selected", "rejected"):
        raise ValueError("decision must be 'selected' or 'rejected'")
    conn = sqlite3.connect(str(db_path))
    try:
        ensure_veio_table(conn)
        cur = conn.execute(
            """
            UPDATE veio_discoveries
            SET editor_decision = ?, reject_reason = COALESCE(?, reject_reason)
            WHERE video_id = ?
            """,
            (dec, reason, video_id.strip()),
        )
        if dec == "selected":
            conn.execute(
                "UPDATE veio_defer_queue SET status = 'consumed' WHERE video_id = ?",
                (video_id.strip(),),
            )
        conn.commit()
        return {"ok": True, "video_id": video_id.strip(), "editor_decision": dec, "reject_reason": reason, "rows_updated": cur.rowcount}
    finally:
        conn.close()


def grade_veio_outcomes(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Backfills real downstream clip counts and max views into veio_discoveries for Lume Veio 2.0 training."""
    if not db_path.exists():
        return {"ok": False, "error": "db_missing"}
    conn = sqlite3.connect(str(db_path))
    try:
        ensure_veio_table(conn)
        rows = conn.execute(
            """
            SELECT c.source_group, COUNT(DISTINCT c.clip_id), MAX(dm.views)
            FROM clips c
            LEFT JOIN daily_metrics dm ON dm.clip_id = c.clip_id
            WHERE c.source_group IS NOT NULL AND c.source_group != ''
            GROUP BY c.source_group
            """
        ).fetchall()
        by_vid: dict[str, tuple[int, int | None]] = {}
        for sg, n_clips, max_v in rows:
            s = str(sg).strip()
            m = YT_ID_RE.search(s)
            vid = m.group(1) if m else s
            prev_n, prev_v = by_vid.get(vid, (0, None))
            best_v = max(v for v in (prev_v, max_v) if v is not None) if (prev_v is not None or max_v is not None) else None
            by_vid[vid] = (prev_n + int(n_clips or 0), best_v)

        updated = 0
        for vid, (n_clips, best_v) in by_vid.items():
            cur = conn.execute(
                """
                UPDATE veio_discoveries
                SET n_clips_published = ?,
                    best_clip_views_1w = ?,
                    editor_decision = COALESCE(editor_decision, 'selected')
                WHERE video_id = ?
                """,
                (n_clips, best_v, vid),
            )
            updated += cur.rowcount
        conn.commit()
        totals = conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN editor_decision IS NOT NULL THEN 1 ELSE 0 END), SUM(CASE WHEN best_clip_views_1w IS NOT NULL THEN 1 ELSE 0 END) FROM veio_discoveries"
        ).fetchone()
        return {
            "ok": True,
            "rows_updated": updated,
            "total_discoveries": int(totals[0] or 0),
            "with_editor_decision": int(totals[1] or 0),
            "with_real_views_yield": int(totals[2] or 0),
        }
    finally:
        conn.close()


def _ensure_veio_seed_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS veio_seed_sources (
            seed_id TEXT PRIMARY KEY,
            channel_id TEXT NOT NULL DEFAULT 'primary',
            seed_type TEXT NOT NULL,
            value TEXT NOT NULL,
            label TEXT,
            added_by TEXT NOT NULL DEFAULT 'sonnet-audit',
            active INTEGER NOT NULL DEFAULT 1,
            times_used INTEGER NOT NULL DEFAULT 0,
            created_at_utc TEXT NOT NULL,
            updated_at_utc TEXT NOT NULL
        )
        """
    )


def channel_base_url(value: str) -> str | None:
    """Canonical channel URL, or None when the value is not a channel (e.g. a single-video link)."""
    val = value.strip()
    if val.startswith("@") and "/" not in val:
        return f"https://www.youtube.com/{val}"
    m = YT_CHANNEL_RE.search(val)
    return f"https://www.youtube.com/{m.group(1)}" if m else None


def _title_names_speaker(title: str, speaker: str) -> bool:
    def fold(text: str) -> str:
        return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()

    return all(tok in fold(title) for tok in fold(speaker).split())


def mark_seeds_used(seed_ids: list[str], db_path: Path = DB_PATH) -> None:
    """Counts one use per seed, which moves it behind the seeds that have not run yet."""
    if not seed_ids:
        return
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executemany("UPDATE veio_seed_sources SET times_used = times_used + 1 WHERE seed_id = ?", [(s,) for s in seed_ids])
        conn.commit()
    finally:
        conn.close()


def upsert_seed_source(
    *,
    channel_id: str,
    seed_type: str,
    value: str,
    label: str = "",
    added_by: str = "sonnet-audit",
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Persists a Sonnet-discovered (or manual) guest channel, search query, or seed video for Veio."""
    cid = normalize_channel_id(channel_id)
    st = seed_type.strip().lower()
    val = value.strip()
    if st not in ("guest_channel", "search_query", "seed_video") or not val:
        return {"ok": False, "error": "invalid_seed_type_or_value"}
    if st == "guest_channel":
        base_url = channel_base_url(val)
        if base_url is None:
            return {"ok": False, "error": "guest_channel_needs_a_channel_url"}
        val = base_url
    sid = "seed_" + hashlib.sha1(f"{cid}:{st}:{val.lower()}".encode("utf-8")).hexdigest()[:12]
    now = _iso_utc(time.time())
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        _ensure_veio_seed_table(conn)
        conn.execute(
            """
            INSERT INTO veio_seed_sources (seed_id, channel_id, seed_type, value, label, added_by, active, times_used, created_at_utc, updated_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, 1, 0, ?, ?)
            ON CONFLICT(seed_id) DO UPDATE SET
                label = CASE WHEN excluded.label != '' THEN excluded.label ELSE veio_seed_sources.label END,
                active = 1,
                updated_at_utc = excluded.updated_at_utc
            """,
            (sid, cid, st, val, label.strip(), added_by, now, now),
        )
        conn.commit()
    finally:
        conn.close()
    return {"ok": True, "seed_id": sid, "channel_id": cid, "seed_type": st, "value": val, "label": label.strip()}


def list_seed_sources(
    channel_id: str = DEFAULT_CHANNEL_ID,
    *,
    active_only: bool = True,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    cid = normalize_channel_id(channel_id)
    if not db_path.exists():
        return []
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        _ensure_veio_seed_table(conn)
        q = "SELECT * FROM veio_seed_sources WHERE channel_id = ?"
        params: list[Any] = [cid]
        if active_only:
            q += " AND active = 1"
        q += " ORDER BY times_used ASC, updated_at_utc DESC"
        return [dict(r) for r in conn.execute(q, params).fetchall()]
    except sqlite3.Error:
        return []
    finally:
        conn.close()


def load_episode_usage_stats(
    db_path: Path = DB_PATH,
    channel_id: str = DEFAULT_CHANNEL_ID,
    used_windows_path: Path | None = None,
    now_ts: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Counts cuts taken, available backlog clips, and recent discovery age per video_id for smart rotation."""
    now = now_ts if now_ts is not None else time.time()
    cid = normalize_channel_id(channel_id)
    stats: dict[str, dict[str, Any]] = {}

    def _entry(vid: str) -> dict[str, Any]:
        return stats.setdefault(vid, {"cuts_taken": 0, "available_backlog": 0, "last_shown_hours": None})

    # 1. Count exact timestamp-window lines in USED-WINDOWS.txt (allows multi-clip yield on long videos!)
    if used_windows_path and used_windows_path.exists():
        for ln in used_windows_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.match(r"^\s*([A-Za-z0-9_-]{11})\b", ln)
            if m:
                _entry(m.group(1))["cuts_taken"] += 1
            else:
                for m2 in YT_ID_RE.finditer(ln):
                    _entry(m2.group(1))["cuts_taken"] += 1

    # 2. Check SQLite clips, clip_backlog saturation, and recent veio_discoveries rotation
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        try:
            # Clips table counts (take max with USED-WINDOWS so we don't double-count same clip)
            db_cuts: Counter[str] = Counter()
            for (sg,) in conn.execute("SELECT source_group FROM clips WHERE source_group IS NOT NULL"):
                if not sg:
                    continue
                m = YT_ID_RE.search(str(sg))
                vid = m.group(1) if m else (str(sg).strip() if len(str(sg).strip()) == 11 else "")
                if vid:
                    db_cuts[vid] += 1
            for vid, cnt in db_cuts.items():
                _entry(vid)["cuts_taken"] = max(_entry(vid)["cuts_taken"], int(cnt))

            # Episodes that already produced a hit keep earning: they skip fatigue and get a higher clip cap
            if rules := channel_rules(cid) if "proven_episode_clip_cap" in channel_rules(cid) else None:
                try:
                    for (sg,) in conn.execute(
                        "SELECT DISTINCT c.source_group FROM clips c JOIN daily_metrics d ON d.clip_id = c.clip_id WHERE c.channel_id = ? AND d.views >= ?",
                        (cid, rules["proven_episode_min_views"]),
                    ):
                        if len(str(sg or "").strip()) == 11:
                            _entry(str(sg).strip())["proven_clip_cap"] = int(rules["proven_episode_clip_cap"])
                except sqlite3.Error:
                    pass

            # Available unused ideas already sitting in clip_backlog (prevents re-mining same video daily!)
            try:
                for vid, cnt in conn.execute(
                    "SELECT video_id, COUNT(*) FROM clip_backlog WHERE channel_id = ? AND status = 'available' GROUP BY video_id",
                    (cid,),
                ):
                    if vid:
                        _entry(str(vid))["available_backlog"] = int(cnt)
            except sqlite3.Error:
                pass

            # Recent veio_discoveries rotation (gentle cooldown if shown recently without being picked)
            try:
                for vid, disc_at, dec in conn.execute(
                    "SELECT video_id, MAX(discovered_at_utc), MAX(COALESCE(editor_decision, '')) FROM veio_discoveries GROUP BY video_id"
                ):
                    if not vid or not disc_at:
                        continue
                    ts = _parse_iso_ts(str(disc_at))
                    if ts is not None and not dec:
                        hrs = max(0.0, (now - ts) / 3600.0)
                        _entry(str(vid))["last_shown_hours"] = round(hrs, 2)
            except sqlite3.Error:
                pass
        except sqlite3.Error:
            pass
        finally:
            conn.close()
    return stats


def _episode_clip_cap(duration_sec: float | None) -> int:
    """Looser multi-clip lifetime yield cap scaled by episode length (never kill 3h debates after 1 clip)."""
    if duration_sec is not None and duration_sec >= 3600:
        return 8
    if duration_sec is not None and duration_sec >= 1200:
        return 5
    return 3


def load_used_video_ids(db_path: Path = DB_PATH, used_windows_path: Path | None = None) -> set[str]:
    used: set[str] = set()
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        try:
            for (sg,) in conn.execute("SELECT DISTINCT source_group FROM clips WHERE source_group IS NOT NULL"):
                if sg:
                    used.add(str(sg).strip())
                    m = YT_ID_RE.search(str(sg))
                    if m:
                        used.add(m.group(1))
        except sqlite3.Error:
            pass
        finally:
            conn.close()
    if used_windows_path and used_windows_path.exists():
        txt = used_windows_path.read_text(encoding="utf-8", errors="ignore")
        for m in YT_ID_RE.finditer(txt):
            used.add(m.group(1))
        for tok in re.findall(r"\b[A-Za-z0-9_-]{11}\b", txt):
            used.add(tok)
    return used


def infer_lane(entry: dict[str, Any], discovery_source: str) -> str:
    title_l = str(entry.get("title") or "").lower()
    if discovery_source == "buzz_search":
        return "social_buzz"
    if discovery_source in ("search", "search_recent") or any(
        k in title_l for k in ("podcast", "debate", "entrevista", "cortes", "flow", "inteligência", "desce a letra")
    ):
        return "debate_podcast"
    if discovery_source == "catalog":
        return "personal_catalog"
    return "timely_news"


def _load_veio_v2_model(model_path: Path = VEIO_V2_MODEL_PATH) -> dict[str, Any] | None:
    # Prefer promoted Veio 3.0 if present, else fall back cleanly to Veio 2.0
    if model_path == VEIO_V2_MODEL_PATH and VEIO_V3_MODEL_PATH.exists():
        try:
            return json.loads(VEIO_V3_MODEL_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    if not model_path.exists():
        return None
    try:
        return json.loads(model_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _load_live_channel_eb_priors(db_path: Path = DB_PATH) -> tuple[dict[str, float], dict[str, float]]:
    if not db_path.exists():
        return {}, {}
    try:
        from train_lume_veio_2_0 import _compute_eb_channel_priors, load_labeled_episodes
        rows = load_labeled_episodes(db_path)
        return _compute_eb_channel_priors(rows)
    except Exception:
        return {}, {}


def score_veio_v3_rerank(
    ep: dict[str, Any],
    *,
    model: dict[str, Any] | None,
    speaker_tokens: list[str] | None = None,
    known_channels: set[str] | None = None,
    eb_sel: dict[str, float] | None = None,
    eb_yld: dict[str, float] | None = None,
    video_signals: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Applies Lume Veio 3.0 (Elkan-Noto PU + Ridge Yield + Contextual LinUCB + YT TS-Comment Density)."""
    if not model or str(model.get("model_id") or "") != "lume-veio-3.0":
        return score_veio_v2_rerank(
            ep,
            model=model,
            speaker_tokens=speaker_tokens,
            known_channels=known_channels,
            eb_sel=eb_sel,
            eb_yld=eb_yld,
        )
    try:
        from train_lume_veio_3_0 import (
            ContextualLinUCBBandit,
            extract_linucb_context,
            extract_veio3_features,
        )
    except Exception:
        return ep

    ch_l = str(ep.get("channel") or "").strip().lower()
    sigs = video_signals or {}
    feats = extract_veio3_features(
        title=str(ep.get("title") or ""),
        channel=str(ep.get("channel") or ""),
        source_lane=str(ep.get("source_lane") or ""),
        discovery_surface=str(ep.get("discovery_surface") or ""),
        views=ep.get("views"),
        veio_v1_score=float(ep.get("veio_score") or 0.0),
        buzz_matched=bool(ep.get("buzz_matches")),
        speaker_tokens=speaker_tokens,
        known_owned_channels=known_channels,
        channel_eb_prior=(eb_sel or {}).get(ch_l, 0.0),
        channel_eb_yield_prior=(eb_yld or {}).get(ch_l, 0.0),
        comment_clusters=sigs.get("comment_clusters"),
        heatmap_peaks=sigs.get("heatmap"),
        duration_sec=ep.get("duration_sec"),
    )
    mu = model.get("scaler_mean") or []
    sd = model.get("scaler_std") or []
    w = model.get("weights") or []
    wy = model.get("yield_weights") or []
    if len(feats) != len(w) or len(feats) != len(mu):
        return ep
    z = [(feats[i] - float(mu[i])) / (float(sd[i]) if abs(float(sd[i])) > 1e-6 else 1.0) for i in range(len(feats))]
    c_hat = max(0.35, float(model.get("elkan_noto_c_hat") or 0.70))
    logit_pu = sum(z[i] * float(w[i]) for i in range(len(z))) + float(model.get("bias") or 0.0)
    p_pu = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit_pu - math.log(c_hat)))))

    alpha_y = float(model.get("alpha_yield_head") or 0.20)
    alpha_u = float(model.get("alpha_linucb_head") or 0.08)
    if len(wy) == len(z):
        y_raw = sum(z[i] * float(wy[i]) for i in range(len(z))) + float(model.get("yield_bias") or 5.0)
        y_med = float(model.get("yield_norm_median") or 5.0)
        y_sd = max(0.3, float(model.get("yield_norm_std") or 1.0))
        y_norm = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (y_raw - y_med) / y_sd))))
    else:
        y_norm = p_pu

    ucb_raw = 0.5
    ucb_bonus = 0.0
    if isinstance(model.get("linucb_bandit"), dict):
        bandit = ContextualLinUCBBandit.from_dict(model["linucb_bandit"])
        lane = str(ep.get("source_lane") or "timely_news")
        ucb_raw, _, ucb_bonus = bandit.score(lane, extract_linucb_context(feats))
    u_med = float(model.get("linucb_norm_median") or 0.5)
    u_sd = max(0.2, float(model.get("linucb_norm_std") or 0.25))
    u_norm = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (ucb_raw - u_med) / u_sd))))

    v3_prob = (1.0 - alpha_y - alpha_u) * p_pu + alpha_y * y_norm + alpha_u * u_norm
    v1_base = float(ep.get("veio_score") or 0.0)
    fatigue_adj = -0.35 * int(ep.get("fatigue_cuts", ep.get("cuts_taken")) or 0) - (1.40 if int(ep.get("available_backlog_clips") or 0) >= 3 else 0.0)
    blended = round(6.0 * v3_prob + 0.25 * v1_base + fatigue_adj, 4)

    out = dict(ep)
    out["veio_v1_score"] = v1_base
    out["veio_v3_pu_prob"] = round(p_pu, 4)
    out["veio_v2_select_prob"] = round(p_pu, 4)
    out["veio_v2_yield_prob"] = round(y_norm, 4)
    out["veio_v3_linucb_bonus"] = round(ucb_bonus, 4)
    out["comment_ts_density"] = round(float(feats[-2]), 4)
    out["veio_score"] = blended
    out["veio_model_version"] = "lume-veio-3.0"
    return out


def score_veio_v2_rerank(
    ep: dict[str, Any],
    *,
    model: dict[str, Any] | None,
    speaker_tokens: list[str] | None = None,
    known_channels: set[str] | None = None,
    eb_sel: dict[str, float] | None = None,
    eb_yld: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Applies trained Lume Veio 2.0 dual-head (P(select) + E[1w yield]) score on top of Veio 1.1 base."""
    if not model:
        return ep
    try:
        from train_lume_veio_2_0 import extract_veio2_features
    except Exception:
        return ep

    ch_l = str(ep.get("channel") or "").strip().lower()
    feats = extract_veio2_features(
        title=str(ep.get("title") or ""),
        channel=str(ep.get("channel") or ""),
        source_lane=str(ep.get("source_lane") or ""),
        discovery_surface=str(ep.get("discovery_surface") or ""),
        views=ep.get("views"),
        veio_v1_score=float(ep.get("veio_score") or 0.0),
        buzz_matched=bool(ep.get("buzz_matches")),
        speaker_tokens=speaker_tokens,
        known_owned_channels=known_channels,
        channel_eb_prior=(eb_sel or {}).get(ch_l, 0.0),
        channel_eb_yield_prior=(eb_yld or {}).get(ch_l, 0.0),
    )
    mu = model.get("scaler_mean") or []
    sd = model.get("scaler_std") or []
    w = model.get("weights") or []
    wy = model.get("yield_weights") or []
    if len(feats) != len(w) or len(feats) != len(mu):
        return ep
    z = [(feats[i] - float(mu[i])) / (float(sd[i]) if abs(float(sd[i])) > 1e-6 else 1.0) for i in range(len(feats))]
    logit_sel = sum(z[i] * float(w[i]) for i in range(len(z))) + float(model.get("bias") or 0.0)
    p_sel = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit_sel))))

    alpha_y = float(model.get("alpha_yield_head") or 0.25)
    if len(wy) == len(z):
        y_raw = sum(z[i] * float(wy[i]) for i in range(len(z))) + float(model.get("yield_bias") or 5.0)
        y_med = float(model.get("yield_norm_median") or 5.0)
        y_sd = max(0.3, float(model.get("yield_norm_std") or 1.0))
        y_norm = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (y_raw - y_med) / y_sd))))
    else:
        y_norm = p_sel

    v2_prob = (1.0 - alpha_y) * p_sel + alpha_y * y_norm
    v1_base = float(ep.get("veio_score") or 0.0)
    # Preserve graduated anti-repetition cooldowns while ranking primarily by learned Veio 2.0 yield!
    fatigue_adj = -0.35 * int(ep.get("fatigue_cuts", ep.get("cuts_taken")) or 0) - (1.40 if int(ep.get("available_backlog_clips") or 0) >= 3 else 0.0)
    blended = round(6.0 * v2_prob + 0.25 * v1_base + fatigue_adj, 4)

    out = dict(ep)
    out["veio_v1_score"] = v1_base
    out["veio_v2_select_prob"] = round(p_sel, 4)
    out["veio_v2_yield_prob"] = round(y_norm, 4)
    out["veio_score"] = blended
    out["veio_model_version"] = str(model.get("model_id") or "lume-veio-2.0")
    return out


def score_episode_candidate(
    entry: dict[str, Any],
    lane: str,
    bandit: dict[str, dict[str, Any]],
    now_ts: float | None = None,
    buzz_keywords: list[str] | None = None,
    discovery_surface: str = "recent",
    known_channels: set[str] | None = None,
    embargo_hours: float = DEFAULT_EMBARGO_HOURS,
    from_defer_queue: bool = False,
    usage_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic pre-watch episode quality score combining real age/velocity, spark, buzz & lane bandit."""
    now = now_ts if now_ts is not None else time.time()
    title = str(entry.get("title") or "").strip()
    title_l = title.lower()
    views = float(entry.get("view_count") or 0.0)
    duration = float(entry.get("duration") or entry.get("duration_sec") or 0.0)

    pub_ts = _to_float(entry.get("_cached_pub_ts"))
    pub_src = str(entry.get("_cached_pub_source") or "")
    if pub_ts is None and not pub_src:
        pub_ts, pub_src, live_status = resolve_publish_timestamp(entry)
    else:
        live_status = str(entry.get("live_status") or ("was_live" if entry.get("was_live") else "not_live"))

    emb = compute_embargo_fields(pub_ts, pub_src, live_status, now, embargo_hours=embargo_hours)
    real_age_days = emb["age_days"]
    # Internal scoring age: never grant freshness bonus to unhydrated/unknown dates
    scoring_age = max(0.25, float(real_age_days)) if real_age_days is not None else 7.0

    views_per_day = views / scoring_age
    vel_score = math.log1p(views_per_day) if views > 0 else 2.0
    dur_bonus = 0.35 if 300 <= duration <= 14400 else (-0.45 if 0 < duration < 120 else 0.0)
    if real_age_days is None:
        fresh_bonus = 0.0
    else:
        fresh_bonus = 0.50 if real_age_days <= 3.0 else (0.25 if real_age_days <= 14.0 else 0.0)

    sty = extract_stylometry(title=title, caption="", transcript=title, duration_sec=60.0)
    spark = float(sty.get("comment_spark_proxy") or 0.0)
    lane_bonus = float((bandit.get(lane) or {}).get("ucb_bonus") or 0.0)

    buzz_matches = [kw for kw in (buzz_keywords or []) if kw and kw in title_l]
    if real_age_days is None:
        buzz_decay = 0.60
    else:
        buzz_decay = 1.0 if real_age_days <= 45.0 else (0.55 if real_age_days <= 180.0 else 0.15)
    buzz_bonus = min(1.20, 0.45 * len(buzz_matches)) * buzz_decay

    ch_name = str(entry.get("channel") or entry.get("uploader") or "").strip()
    is_new_channel = bool(known_channels and ch_name and ch_name.lower() not in known_channels)
    novelty_bonus = 0.20 if is_new_channel and discovery_surface != "recent" else 0.0
    defer_promote_bonus = 0.35 if (from_defer_queue and emb["ready_to_cut"]) else 0.0

    third_party_penalty = 0.0
    is_primary_ch = bool(known_channels and ch_name and ch_name.lower() in known_channels)
    attack_markers = (
        "destroys", "destrói", "destroi", "humilha", "refuta", "refutado", "detona",
        "exposto", "desmascar", "react", "reagindo", "defending", "defendendo", "loses his patience",
    )
    interview_markers = (
        "podcast", "entrevista", "debate", "ft.", "feat.", "zona de fogo",
        "20 minutos", "flow", "irmãos", "broxada", "inteligência",
    )
    if not is_primary_ch and any(m in title_l for m in attack_markers) and not any(m in title_l for m in interview_markers):
        third_party_penalty = -2.20

    # Graduated anti-repetition: gentle per-cut fatigue + backlog-saturation cooldown + 36h rotation
    u_st = usage_stats or {}
    cuts_taken = int(u_st.get("cuts_taken") or 0)
    avail_bl = int(u_st.get("available_backlog") or 0)
    last_shown_h = u_st.get("last_shown_hours")
    proven_cap = int(u_st.get("proven_clip_cap") or 0)
    clip_cap = max(proven_cap, _episode_clip_cap(duration if duration > 0 else None))
    fatigue_cuts = 0 if proven_cap else cuts_taken
    exhausted = cuts_taken >= clip_cap

    fatigue_penalty = -0.35 * fatigue_cuts
    backlog_cooldown = -1.40 if avail_bl >= 3 else (-0.50 if avail_bl >= 1 else 0.0)
    rotation_cooldown = -0.55 if (last_shown_h is not None and float(last_shown_h) <= 36.0 and not from_defer_queue) else 0.0

    total = round(
        0.50 * vel_score
        + 0.30 * spark
        + dur_bonus
        + fresh_bonus
        + lane_bonus
        + buzz_bonus
        + novelty_bonus
        + defer_promote_bonus
        + third_party_penalty
        + fatigue_penalty
        + backlog_cooldown
        + rotation_cooldown,
        4,
    )
    vid = str(entry.get("id") or "")
    return {
        "video_id": vid,
        "url": entry.get("webpage_url") or entry.get("url") or (f"https://www.youtube.com/watch?v={vid}" if vid else ""),
        "title": title,
        "channel": ch_name,
        "is_new_channel": is_new_channel,
        "duration_sec": int(duration) if duration else None,
        "views": int(views) if views else None,
        "views_per_day": round(views_per_day, 1) if views else None,
        "source_lane": lane,
        "discovery_surface": discovery_surface,
        "from_defer_queue": from_defer_queue,
        "cuts_taken": cuts_taken,
        "clip_cap": clip_cap,
        "fatigue_cuts": fatigue_cuts,
        "exhausted": exhausted,
        "available_backlog_clips": avail_bl,
        "title_spark": round(spark, 3),
        "buzz_matches": buzz_matches,
        "lane_ucb_bonus": lane_bonus,
        "veio_score": total,
        **emb,
    }


def fetch_flat_playlist(target: str, start: int = 1, end: int = 20, timeout_sec: int = 45) -> list[dict[str, Any]]:
    cmd = [
        "yt-dlp",
        "--flat-playlist",
        "--skip-download",
        "--no-warnings",
        *YT_LANG_ARGS,
        "--playlist-start", str(start),
        "--playlist-end", str(end),
        "-J",
        target,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    entries = [e for e in data.get("entries") or [] if e]
    # A channel page names the channel once, at the top level. Search pages have no single channel.
    owner = data.get("channel") or data.get("uploader")
    if owner and not target.startswith("ytsearch"):
        for ent in entries:
            if not (ent.get("channel") or ent.get("uploader")):
                ent["channel"] = owner
    return entries


def _attach_farol_silver_labels(windows: list[dict[str, Any]], channel_id: str = DEFAULT_CHANNEL_ID) -> None:
    """Opportunistically attaches Champion Lume Farol 3.1 silver labels if warm GPU worker is running."""
    worker_up = True
    for win in windows:
        if not worker_up:
            break
        tr = str(win.get("full_transcript") or win.get("excerpt_preview") or win.get("opening_5s") or "").strip()
        if not tr:
            continue
        try:
            payload = json.dumps({
                "clip_id": str(win.get("clip_id") or "veio_peak"),
                "channel_id": normalize_channel_id(channel_id),
                "title": str(win.get("title") or ""),
                "transcript": tr,
                "duration_sec": float(win.get("duration_sec") or 60.0),
                "lang": "pt",
                "log_prediction": False,
            }).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:8766/score",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    fs = json.loads(resp.read().decode("utf-8"))
                    win["farol_score"] = fs.get("viral_score_0_100")
                    win["farol_tier"] = fs.get("tier")
                    if fs.get("model_version"):
                        win["farol_model_version"] = fs.get("model_version")
                    if fs.get("p_breakout_3k") is not None:
                        win["p_breakout_3k"] = fs.get("p_breakout_3k")
        except Exception:
            worker_up = False


def _pick_caption_file(work_dir: Path) -> Path | None:
    """Best downloaded caption file by `CAPTION_LANGS` order (files are named `<video_id>.<lang>.<ext>`)."""
    for lang in CAPTION_LANGS:
        for ext in ("vtt", "srt"):
            found = sorted(work_dir.glob(f"*.{lang}.{ext}"))
            if found:
                return found[0]
    return None


def _download_ephemeral_audio_and_whisper(
    video_url: str,
    work_dir: Path,
    duration_sec: float | None = None,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    whisper_max_sec: int = DEFAULT_WHISPER_MAX_SEC,
    lang: str = "pt",
    timeout_sec: int = 420,
) -> tuple[Path | None, dict[str, Any]]:
    """Downloads lowest-bitrate audio inside ephemeral /tmp, runs faster-whisper -> VTT, deletes audio immediately."""
    audio_dir = work_dir / "asr_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    out_vtt = work_dir / "whisper_fallback.vtt"

    offset_sec = 0.0
    dl_cmd = [
        "yt-dlp",
        *ORIGINAL_AUDIO_ARGS,
        "--no-playlist",
        "--no-warnings",
        "-o", str(audio_dir / "audio.%(ext)s"),
    ]
    if whisper_max_sec > 0 and duration_sec is not None and duration_sec > whisper_max_sec + 60:
        # Skip intro countdown/music on long livestreams and cap transcription budget cleanly
        start_s = 60
        end_s = min(int(duration_sec), start_s + int(whisper_max_sec))
        offset_sec = float(start_s)
        dl_cmd.extend(["--download-sections", f"*{_sec_to_hms(start_s)}-{_sec_to_hms(end_s)}"])
    dl_cmd.append(video_url)

    try:
        proc = subprocess.run(dl_cmd, capture_output=True, text=True, timeout=min(180, timeout_sec))
    except (OSError, subprocess.TimeoutExpired) as exc:
        shutil.rmtree(audio_dir, ignore_errors=True)
        return None, {"ok": False, "error": f"audio_download_failed: {exc}"}

    audio_files = sorted(p for p in audio_dir.glob("audio.*") if not p.name.endswith((".part", ".ytdl")))
    if not audio_files and offset_sec > 0:
        # Retry without --download-sections if stream refused range requests
        offset_sec = 0.0
        retry_cmd = [
            "yt-dlp",
            *ORIGINAL_AUDIO_ARGS,
            "--no-playlist",
            "--no-warnings",
            "-o", str(audio_dir / "audio.%(ext)s"),
            video_url,
        ]
        try:
            subprocess.run(retry_cmd, capture_output=True, text=True, timeout=180)
        except (OSError, subprocess.TimeoutExpired):
            pass
        audio_files = sorted(p for p in audio_dir.glob("audio.*") if not p.name.endswith((".part", ".ytdl")))

    if not audio_files:
        shutil.rmtree(audio_dir, ignore_errors=True)
        return None, {"ok": False, "error": "no_audio_downloaded", "stderr": (proc.stderr or "")[-200:]}

    audio_path = audio_files[0]
    # If full audio was downloaded on a very long video, trim via ffmpeg before Whisper
    if whisper_max_sec > 0 and offset_sec == 0.0 and duration_sec is not None and duration_sec > whisper_max_sec + 60:
        trimmed = audio_dir / "trimmed.m4a"
        try:
            tr_proc = subprocess.run(
                ["ffmpeg", "-y", "-ss", "60", "-t", str(whisper_max_sec), "-i", str(audio_path), "-vn", "-c:a", "copy", str(trimmed)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if tr_proc.returncode == 0 and trimmed.exists() and trimmed.stat().st_size > 1024:
                audio_path.unlink(missing_ok=True)
                audio_path = trimmed
                offset_sec = 60.0
        except (OSError, subprocess.TimeoutExpired):
            pass

    # Extract ephemeral RMS acoustic peaks from /tmp audio BEFORE Whisper/cleanup (zero retained media!)
    rms_peaks: list[dict[str, float]] = []
    try:
        rms_peaks = extract_ephemeral_rms_peaks(audio_path, offset_sec=offset_sec)
    except Exception:
        rms_peaks = []

    transcriber = PROJECT_ROOT / "scripts" / "whisper_transcribe.py"
    w_cmd = [
        _venv_python(),
        str(transcriber),
        "--audio", str(audio_path),
        "--out-vtt", str(out_vtt),
        "--model", whisper_model,
        "--lang", lang,
        "--device", "auto",
        "--offset-sec", str(offset_sec),
    ]
    meta: dict[str, Any] = {"ok": False}
    try:
        w_proc = subprocess.run(w_cmd, capture_output=True, text=True, timeout=timeout_sec)
        if w_proc.stdout.strip():
            last_line = w_proc.stdout.strip().splitlines()[-1]
            meta = json.loads(last_line)
        else:
            meta = {"ok": False, "error": (w_proc.stderr or "whisper_empty_output")[-240:]}
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        meta = {"ok": False, "error": f"whisper_failed: {exc}"}
    finally:
        # Strictly delete temporary audio immediately after transcription
        shutil.rmtree(audio_dir, ignore_errors=True)

    if rms_peaks:
        meta["rms_peaks"] = rms_peaks
    if meta.get("ok") and out_vtt.exists() and int(meta.get("segments") or 0) > 0:
        return out_vtt, meta
    return None, meta


def fetch_ephemeral_captions_and_mine(
    video_url: str,
    top_k: int = 3,
    timeout_sec: int = 45,
    video_id: str = "",
    duration_sec: float | None = None,
    whisper_fallback: bool = True,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    whisper_max_sec: int = DEFAULT_WHISPER_MAX_SEC,
    cache_transcripts: bool = True,
    transcript_cache_dir: Path = TRANSCRIPT_CACHE_DIR,
    whisper_runner: Any | None = None,
) -> dict[str, Any]:
    """Mines <60s & >=60s peaks from YouTube captions, falling back to ephemeral local Whisper ASR when missing."""
    vid = video_id.strip()
    if not vid:
        m = YT_ID_RE.search(video_url)
        vid = m.group(1) if m else ""

    cached_vtt = (transcript_cache_dir / f"{vid}.vtt") if (cache_transcripts and vid) else None
    if cached_vtt and cached_vtt.exists() and cached_vtt.stat().st_size > 80:
        model = load_model(BATEIA_MODEL_PATH)
        lt60 = scan_episode(cached_vtt, model, window_sec=40.0, step_sec=15.0, top_k=top_k, skip_intro_sec=20.0)
        ge60 = scan_episode(cached_vtt, model, window_sec=70.0, step_sec=20.0, top_k=top_k, skip_intro_sec=20.0)
        _attach_farol_silver_labels(lt60 + ge60)
        return {
            "captions_available": True,
            "transcript_available": True,
            "transcript_source": "cached_vtt",
            "transcript_vtt_path": str(cached_vtt),
            "whisper_fallback_used": False,
            "windows_lt60": lt60,
            "windows_ge60": ge60,
        }

    with managed_tmp_dir(prefix="veio_sub") as work:
        cmd = [
            "yt-dlp",
            "--skip-download",
            "--write-sub",
            "--write-auto-sub",
            "--sub-lang", ",".join(CAPTION_LANGS),
            "--sub-format", "vtt/srt/best",
            "--no-warnings",
            "-o", str(work / "%(id)s.%(ext)s"),
            video_url,
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        except (OSError, subprocess.TimeoutExpired):
            pass

        transcript_path: Path | None = _pick_caption_file(work)
        captions_ok = transcript_path is not None
        transcript_source = "youtube_captions" if captions_ok else "none"
        whisper_used = False
        whisper_meta: dict[str, Any] | None = None

        if transcript_path is None and whisper_fallback:
            runner = whisper_runner or _download_ephemeral_audio_and_whisper
            w_vtt, w_meta = runner(
                video_url=video_url,
                work_dir=work,
                duration_sec=duration_sec,
                whisper_model=whisper_model,
                whisper_max_sec=whisper_max_sec,
            )
            whisper_meta = w_meta
            if w_vtt is not None and w_vtt.exists():
                transcript_path = w_vtt
                transcript_source = "whisper_asr_fallback"
                whisper_used = True

        if transcript_path is None:
            out: dict[str, Any] = {
                "captions_available": False,
                "transcript_available": False,
                "transcript_source": "none",
                "whisper_fallback_used": False,
                "windows_lt60": [],
                "windows_ge60": [],
            }
            if whisper_meta is not None:
                out["whisper_error"] = whisper_meta.get("error")
            return out

        saved_vtt_path: str | None = None
        if cached_vtt is not None and transcript_path.suffix.lower() == ".vtt":
            try:
                cached_vtt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(transcript_path, cached_vtt)
                saved_vtt_path = str(cached_vtt)
            except OSError:
                saved_vtt_path = None

        model = load_model(BATEIA_MODEL_PATH)
        lt60 = scan_episode(transcript_path, model, window_sec=40.0, step_sec=15.0, top_k=top_k, skip_intro_sec=20.0)
        ge60 = scan_episode(transcript_path, model, window_sec=70.0, step_sec=20.0, top_k=top_k, skip_intro_sec=20.0)
        _attach_farol_silver_labels(lt60 + ge60)

        res: dict[str, Any] = {
            "captions_available": captions_ok,
            "transcript_available": True,
            "transcript_source": transcript_source,
            "whisper_fallback_used": whisper_used,
            "windows_lt60": lt60,
            "windows_ge60": ge60,
        }
        if saved_vtt_path:
            res["transcript_vtt_path"] = saved_vtt_path
        if whisper_meta and whisper_used:
            if vid and whisper_meta.get("rms_peaks"):
                save_video_signals(vid, rms_peaks=whisper_meta["rms_peaks"])
            res["whisper_meta"] = {
                "model": whisper_meta.get("model"),
                "device": whisper_meta.get("device"),
                "segments": whisper_meta.get("segments"),
                "audio_duration_sec": whisper_meta.get("audio_duration_sec"),
                "rms_peaks_count": len(whisper_meta.get("rms_peaks") or []),
                "offset_sec": whisper_meta.get("offset_sec"),
                "elapsed_sec": whisper_meta.get("elapsed_sec"),
            }
        return res


def run_discovery(
    channels: list[str],
    search_queries: list[str],
    recent_per_channel: int = 10,
    catalog_sample: int = 10,
    search_limit: int = 12,
    mine_top: int = 0,
    top_episodes: int = 12,
    use_buzz: bool = True,
    db_path: Path = DB_PATH,
    used_windows_path: Path | None = None,
    log_db: bool = True,
    channel_id: str = DEFAULT_CHANNEL_ID,
    embargo_hours: float = DEFAULT_EMBARGO_HOURS,
    hydrate_top: int = 24,
    include_embargoed: bool = False,
    whisper_fallback: bool = True,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    whisper_max_sec: int = DEFAULT_WHISPER_MAX_SEC,
    whisper_max_episodes: int = DEFAULT_WHISPER_MAX_EPISODES,
    now_ts: float | None = None,
    playlist_fetcher: Any | None = None,
    meta_fetcher: Any | None = None,
    mine_runner: Any | None = None,
) -> dict[str, Any]:
    now = now_ts if now_ts is not None else time.time()
    cid = normalize_channel_id(channel_id)
    bandit = compute_lane_bandit_priors(db_path)
    usage_stats = load_episode_usage_stats(db_path, cid, used_windows_path, now_ts=now)
    # Only hard-exclude videos that are clearly exhausted even at max 8-clip cap before hydration;
    # exact duration-aware caps (3 / 5 / 8) are enforced right after scoring!
    hard_exhausted_ids = {vid for vid, st in usage_stats.items() if int(st.get("cuts_taken") or 0) >= max(8, int(st.get("proven_clip_cap") or 0))}
    p_fetch = playlist_fetcher or fetch_flat_playlist

    # Load Sonnet-discovered / manually seeded guest channels, search queries & seed videos
    seeds = list_seed_sources(cid, active_only=True, db_path=db_path)
    seed_channels = [s for s in seeds if s["seed_type"] == "guest_channel" and channel_base_url(s["value"])][:MAX_SEED_CHANNELS]
    seed_queries = [s for s in seeds if s["seed_type"] == "search_query"][:MAX_SEED_QUERIES]
    seed_videos = [s for s in seeds if s["seed_type"] == "seed_video"][:MAX_SEED_VIDEOS]

    raw_entries: dict[str, dict[str, Any]] = {}
    entry_meta_ctx: dict[str, tuple[str, str, bool]] = {}  # vid -> (lane, surface, from_defer_queue)
    known_channels: set[str] = set()

    # 0. Automatically advance & inject ready items from the next-day deferral queue
    due_queue, still_pending_queue = load_and_advance_defer_queue(db_path, cid, hard_exhausted_ids, now)
    due_ids: set[str] = set()
    for qitem in due_queue:
        vid = str(qitem.get("video_id") or "").strip()
        if not vid or vid in hard_exhausted_ids:
            continue
        due_ids.add(vid)
        raw_entries[vid] = {
            "id": vid,
            "webpage_url": qitem.get("url") or f"https://www.youtube.com/watch?v={vid}",
            "title": qitem.get("title") or "",
            "channel": qitem.get("channel") or "",
            "duration": qitem.get("duration_sec"),
            "view_count": qitem.get("views"),
            "live_status": qitem.get("live_status"),
        }
        entry_meta_ctx[vid] = (
            str(qitem.get("source_lane") or "timely_news"),
            "deferred_queue_ready",
            True,
        )

    # 0b. Inject active Sonnet-seeded / manually-seeded videos directly into the candidate pool
    for sv in seed_videos:
        vid = str(sv.get("value") or "").strip()
        if not vid or len(vid) != 11 or vid in hard_exhausted_ids or vid in raw_entries:
            continue
        raw_entries[vid] = {
            "id": vid,
            "webpage_url": f"https://www.youtube.com/watch?v={vid}",
            "title": str(sv.get("label") or vid),
            "channel": "",
        }
        entry_meta_ctx[vid] = ("debate_podcast", "sonnet_seed_video", False)

    # 1. Social & Web Buzz Radar
    primary_query = search_queries[0] if search_queries else ""
    buzz = fetch_social_buzz(primary_query) if (use_buzz and primary_query) else {"sources_checked": [], "n_mentions": 0, "top_keywords": []}
    buzz_kws = [x["keyword"] for x in buzz.get("top_keywords") or []]

    # 2. Main channel focus (recent uploads + deep catalog)
    for ch in channels:
        if not ch.strip():
            continue
        for ent in p_fetch(ch.strip(), start=1, end=recent_per_channel):
            vid = str(ent.get("id") or "")
            if ent.get("channel") or ent.get("uploader"):
                known_channels.add(str(ent.get("channel") or ent.get("uploader")).lower())
            if not vid or vid in hard_exhausted_ids or vid in raw_entries:
                continue
            raw_entries[vid] = dict(ent)
            entry_meta_ctx[vid] = (infer_lane(ent, "recent"), "channel_recent", False)
        if catalog_sample > 0:
            for ent in p_fetch(ch.strip(), start=recent_per_channel + 15, end=recent_per_channel + 15 + catalog_sample):
                vid = str(ent.get("id") or "")
                if not vid or vid in hard_exhausted_ids or vid in raw_entries:
                    continue
                raw_entries[vid] = dict(ent)
                entry_meta_ctx[vid] = (infer_lane(ent, "catalog"), "channel_catalog", False)

    # 2b. Guest channels: search inside the channel for the speaker, since most of its uploads feature other
    # people. They stay out of known_channels, which marks the speaker's own channels for the ranker.
    for sc in seed_channels:
        base_url = channel_base_url(sc["value"])
        target = f"{base_url}/search?query={urllib.parse.quote_plus(primary_query)}" if primary_query else f"{base_url}/videos"
        for ent in p_fetch(target, start=1, end=8):
            vid = str(ent.get("id") or "")
            if len(vid) != 11 or vid in hard_exhausted_ids or vid in raw_entries:
                continue
            if primary_query and not _title_names_speaker(str(ent.get("title") or ""), primary_query):
                continue
            raw_entries[vid] = {**ent, "channel": ent.get("channel") or ent.get("uploader") or sc.get("label") or ""}
            entry_meta_ctx[vid] = (infer_lane(ent, "search"), "sonnet_seed_channel", False)

    # 3. Adaptive Multi-Angle YouTube Search (+ Sonnet-absorbed guest search queries)
    adaptive_targets: list[tuple[str, str]] = []
    for q in search_queries:
        qs = q.strip()
        if not qs:
            continue
        adaptive_targets.append((f"ytsearch{search_limit}:{qs}", "search"))
        adaptive_targets.append((f"ytsearchdate{max(8, search_limit // 2)}:{qs} entrevista podcast debate", "search_recent"))
    for sq in seed_queries:
        sqs = str(sq["value"]).strip()
        if sqs:
            adaptive_targets.append((f"ytsearch{min(8, search_limit)}:{sqs}", "sonnet_seed_query"))
    for kw in buzz_kws[:2]:
        if primary_query:
            adaptive_targets.append((f"ytsearchdate8:{primary_query} {kw}", "buzz_search"))

    for target, surface in adaptive_targets:
        for ent in p_fetch(target, start=1, end=search_limit):
            vid = str(ent.get("id") or "")
            if not vid or vid in hard_exhausted_ids or vid in raw_entries:
                continue
            raw_entries[vid] = dict(ent)
            entry_meta_ctx[vid] = (infer_lane(ent, surface), surface, False)

    # 4. Preliminary score -> Hydrate real publish/live-end dates & PT-BR titles on top candidates + due queue
    prelim = []
    for vid, ent in raw_entries.items():
        lane, surface, from_q = entry_meta_ctx[vid]
        sc_ep = score_episode_candidate(
            ent,
            lane,
            bandit,
            now_ts=now,
            buzz_keywords=buzz_kws,
            discovery_surface=surface,
            known_channels=known_channels,
            embargo_hours=embargo_hours,
            from_defer_queue=from_q,
            usage_stats=usage_stats.get(vid),
        )
        if not sc_ep.get("exhausted"):
            prelim.append(sc_ep)
    prelim.sort(key=lambda r: -r["veio_score"])

    # Always hydrate due queue items + recent channel uploads + top preliminary candidates
    hydrate_ids: list[str] = []
    for vid in due_ids:
        if vid not in hydrate_ids:
            hydrate_ids.append(vid)
    for rec in prelim:
        if len(hydrate_ids) >= max(hydrate_top, top_episodes * 2):
            break
        if rec["video_id"] not in hydrate_ids:
            hydrate_ids.append(rec["video_id"])
    # Also ensure top 5 channel_recent uploads are hydrated so fresh <24h lives are always caught & queued!
    recent_added = 0
    for vid, (_, surface, _) in entry_meta_ctx.items():
        if surface == "channel_recent" and vid not in hydrate_ids and recent_added < 5:
            hydrate_ids.append(vid)
            recent_added += 1

    n_hydrated = hydrate_entries_metadata(
        raw_entries,
        hydrate_ids,
        db_path=db_path,
        now_ts=now,
        force_refresh_ids=due_ids,
        meta_fetcher=meta_fetcher,
    )

    # 5. Final scoring with real publish dates, true velocity, buzz decay, 24h embargo, fatigue & Lume Veio 2.0 ranker
    veio_v2_model = _load_veio_v2_model()
    eb_sel_live, eb_yld_live = _load_live_channel_eb_priors(db_path) if veio_v2_model else ({}, {})
    speaker_toks = [t.strip().lower() for q in search_queries for t in re.split(r"[,\s]+", q) if len(t.strip()) >= 3]

    scored_all: list[dict[str, Any]] = []
    for vid, ent in raw_entries.items():
        lane, surface, from_q = entry_meta_ctx[vid]
        sc_ep = score_episode_candidate(
            ent,
            lane,
            bandit,
            now_ts=now,
            buzz_keywords=buzz_kws,
            discovery_surface=surface,
            known_channels=known_channels,
            embargo_hours=embargo_hours,
            from_defer_queue=from_q,
            usage_stats=usage_stats.get(vid),
        )
        if not sc_ep.get("exhausted"):
            if veio_v2_model is not None:
                if str(veio_v2_model.get("model_id") or "") == "lume-veio-3.0":
                    sigs = load_video_signals(vid, db_path=db_path) if db_path.exists() else None
                    sc_ep = score_veio_v3_rerank(
                        sc_ep,
                        model=veio_v2_model,
                        speaker_tokens=speaker_toks,
                        known_channels=known_channels,
                        eb_sel=eb_sel_live,
                        eb_yld=eb_yld_live,
                        video_signals=sigs,
                    )
                else:
                    sc_ep = score_veio_v2_rerank(
                        sc_ep,
                        model=veio_v2_model,
                        speaker_tokens=speaker_toks,
                        known_channels=known_channels,
                        eb_sel=eb_sel_live,
                        eb_yld=eb_yld_live,
                    )
            scored_all.append(sc_ep)
    scored_all.sort(key=lambda r: -r["veio_score"])

    # Partition ready episodes vs <24h / ongoing-live episodes for the automatic next-day queue
    newly_deferred = [
        ep
        for ep in scored_all
        if ep.get("embargo_status") in ("embargoed_lt24h", "live_ongoing")
        and (ep.get("duration_sec") is None or ep["duration_sec"] >= 120 or ep.get("embargo_status") == "live_ongoing")
    ][:12]
    promoted_ids = [ep["video_id"] for ep in scored_all if ep.get("from_defer_queue") and ep.get("ready_to_cut")]

    if log_db:
        if promoted_ids:
            mark_defer_queue_promoted(promoted_ids, db_path, cid, now)
        if newly_deferred:
            upsert_defer_queue_items(newly_deferred, db_path, cid, now)

    if include_embargoed:
        ranked = scored_all[:top_episodes]
    else:
        ranked = [ep for ep in scored_all if ep.get("ready_to_cut")]
        if own_share := channel_rules(cid).get("own_channel_max_share"):
            own = [ep for ep in ranked if is_own_source(ep.get("channel"), channels)][: max(1, int(top_episodes * own_share))]
            ranked = [ep for ep in ranked if ep in own or not is_own_source(ep.get("channel"), channels)]
        ranked = ranked[:top_episodes]

    # Combine newly deferred + still-waiting items from SQLite (deduped by video_id, earliest release first)
    deferred_map: dict[str, dict[str, Any]] = {}
    for item in still_pending_queue:
        vid = str(item.get("video_id") or "")
        if vid and vid not in promoted_ids:
            deferred_map[vid] = {
                "video_id": vid,
                "url": item.get("url"),
                "title": item.get("title"),
                "channel": item.get("channel"),
                "source_lane": item.get("source_lane"),
                "veio_score": item.get("veio_score"),
                "live_status": item.get("live_status"),
                "published_at_utc": item.get("published_at_utc"),
                "release_at_utc": item.get("release_at_utc"),
                "release_at_local": item.get("release_at_local"),
                "hours_until_release": item.get("hours_until_release"),
                "queued_status": "waiting_from_prior_run",
            }
    for ep in newly_deferred:
        deferred_map[ep["video_id"]] = {
            "video_id": ep["video_id"],
            "url": ep.get("url"),
            "title": ep.get("title"),
            "channel": ep.get("channel"),
            "source_lane": ep.get("source_lane"),
            "veio_score": ep.get("veio_score"),
            "live_status": ep.get("live_status"),
            "embargo_status": ep.get("embargo_status"),
            "published_at_utc": ep.get("published_at_utc"),
            "published_at_local": ep.get("published_at_local"),
            "release_at_utc": ep.get("release_at_utc"),
            "release_at_local": ep.get("release_at_local"),
            "hours_until_release": ep.get("hours_until_release"),
            "queued_status": "queued_today",
        }
    deferred_list = sorted(deferred_map.values(), key=lambda x: str(x.get("release_at_utc") or "9999"))

    # 6. Peak mining on top ready episodes (captions first, ephemeral Whisper fallback when missing)
    whisper_used_count = 0
    if mine_top > 0:
        mined_ok = 0
        miner = mine_runner or fetch_ephemeral_captions_and_mine
        for ep in ranked[: max(mine_top * 3, mine_top)]:
            if mined_ok >= mine_top:
                break
            if not ep.get("url"):
                continue
            allow_whisper = bool(whisper_fallback and whisper_used_count < whisper_max_episodes)
            peaks = miner(
                ep["url"],
                top_k=3,
                video_id=ep.get("video_id", ""),
                duration_sec=ep.get("duration_sec"),
                whisper_fallback=allow_whisper,
                whisper_model=whisper_model,
                whisper_max_sec=whisper_max_sec,
            )
            ep["mined_peaks"] = peaks
            if peaks.get("whisper_fallback_used"):
                whisper_used_count += 1
            if peaks.get("transcript_available") or peaks.get("captions_available"):
                mined_ok += 1

    if log_db:
        log_discoveries_to_db(ranked, db_path=db_path, channel_id=cid)
        mark_seeds_used([s["seed_id"] for s in (*seed_channels, *seed_queries, *seed_videos)], db_path)

    return {
        "model_version": "lume-veio-2.0" if veio_v2_model is not None else "lume-veio-1.1",
        "channel_id": cid,
        "generated_at_utc": _iso_utc(now),
        "generated_at_local": _iso_brt(now),
        "embargo_hours": embargo_hours,
        "social_buzz": buzz,
        "lane_bandit": bandit,
        "n_used_filtered": len(hard_exhausted_ids),
        "n_seed_sources_active": len(seeds),
        "n_candidates_found": len(raw_entries),
        "n_metadata_hydrated": n_hydrated,
        "n_new_channels_found": sum(1 for r in ranked if r.get("is_new_channel")),
        "n_whisper_fallbacks_used": whisper_used_count,
        "promoted_from_queue": promoted_ids,
        "n_deferred_lt24h": len(deferred_list),
        "deferred_queue": deferred_list,
        "top_episodes": ranked,
    }


def main() -> int:
    load_dotenv_vars()
    p = argparse.ArgumentParser(
        description="Lume Veio 1.1 — Adaptive Video Discovery, Real Timestamps, Next-Day Deferral Queue & Whisper Fallback."
    )
    p.add_argument("--channel", type=str, default=DEFAULT_CHANNEL_ID, help="Target Lume channel_id (default: primary)")
    p.add_argument("--channels", type=str, default=None, help="Comma-separated source YouTube channel URLs (overrides channel config)")
    p.add_argument("--query", type=str, default=None, help="Comma-separated YouTube search queries (overrides channel config)")
    p.add_argument("--recent", type=int, default=10, help="Recent videos per channel")
    p.add_argument("--catalog", type=int, default=10, help="Older catalog videos per channel")
    p.add_argument("--search-limit", type=int, default=12, help="Results per YouTube search query")
    p.add_argument("--mine-top", type=int, default=0, help="Mine peak timestamps on top K ready episodes (captions + Whisper fallback)")
    p.add_argument("--top", type=int, default=12, help="Number of ranked ready episodes to return")
    p.add_argument("--hydrate-top", type=int, default=24, help="Max top candidates to hydrate exact publish/live timestamps for")
    p.add_argument("--embargo-hours", type=float, default=DEFAULT_EMBARGO_HOURS, help="Minimum hours after publish/live-end before cutting (default: 24)")
    p.add_argument("--include-embargoed", action="store_true", help="Include <24h embargoed episodes inside top_episodes instead of deferring only")
    p.add_argument("--no-whisper-fallback", action="store_true", help="Disable ephemeral local Whisper ASR fallback when auto-captions are missing")
    p.add_argument("--whisper-model", type=str, default=DEFAULT_WHISPER_MODEL, help="faster-whisper model for captionless fallback (default: small)")
    p.add_argument("--whisper-max-sec", type=int, default=DEFAULT_WHISPER_MAX_SEC, help="Max audio seconds to transcribe per captionless live (default: 2700)")
    p.add_argument("--whisper-max-episodes", type=int, default=DEFAULT_WHISPER_MAX_EPISODES, help="Max captionless episodes to transcribe with Whisper per run (default: 2)")
    p.add_argument("--queue", action="store_true", help="Print pending next-day deferred episodes for this channel and exit")
    p.add_argument("--no-buzz", action="store_true", help="Disable public Google News / Bluesky buzz radar")
    p.add_argument("--no-log-db", action="store_true", help="Skip logging discoveries and deferral queue updates to SQLite")
    p.add_argument("--out", type=Path, default=None, help="Optional JSON output file (gitignored data/staging/...)")
    p.add_argument("--feedback", action="store_true", help="Log editor selected/rejected feedback for Lume Veio 2.0 training")
    p.add_argument("--video-id", type=str, default="", help="YouTube video_id for --feedback")
    p.add_argument("--decision", type=str, default="", help="selected or rejected (with --feedback)")
    p.add_argument("--reason", type=str, default=None, help="Optional reject reason (not_speaker, attack_channel, stale, low_energy)")
    p.add_argument("--grade-outcomes", action="store_true", help="Backfill real downstream clip yields into veio_discoveries")
    p.add_argument("--add-seed", type=str, default=None, help="Add a Sonnet-discovered guest channel URL, search query, or video_id to veio_seed_sources")
    p.add_argument("--seed-type", type=str, default="search_query", choices=["guest_channel", "search_query", "seed_video"], help="Seed type for --add-seed")
    p.add_argument("--seed-label", type=str, default="", help="Optional human label for --add-seed")
    p.add_argument("--list-seeds", action="store_true", help="List active hybrid seed sources for this channel and exit")
    args = p.parse_args()

    if args.feedback:
        if not args.video_id or not args.decision:
            p.error("--feedback requires --video-id <id> and --decision selected|rejected")
        print(json.dumps(record_discovery_feedback(args.video_id, args.decision, args.reason), indent=2, ensure_ascii=False))
        return 0
    if args.grade_outcomes:
        print(json.dumps(grade_veio_outcomes(), indent=2, ensure_ascii=False))
        return 0

    cid = normalize_channel_id(args.channel)
    if args.add_seed:
        print(json.dumps(
            upsert_seed_source(
                channel_id=cid,
                seed_type=args.seed_type,
                value=args.add_seed,
                label=args.seed_label,
                added_by="cli",
            ),
            indent=2,
            ensure_ascii=False,
        ))
        return 0
    if args.list_seeds:
        seeds_out = list_seed_sources(cid, active_only=True)
        print(json.dumps({"channel_id": cid, "count": len(seeds_out), "seeds": seeds_out}, indent=2, ensure_ascii=False))
        return 0
    if args.queue:
        print(json.dumps(get_defer_queue_snapshot(DB_PATH, cid), indent=2, ensure_ascii=False))
        return 0

    ch_cfg = get_channel_config(cid)
    if args.channels is not None:
        channels = [c.strip() for c in args.channels.split(",") if c.strip()]
    else:
        channels = list(ch_cfg.get("source_channels") or [])
    if args.query is not None:
        queries = [q.strip() for q in args.query.split(",") if q.strip()]
    else:
        q_raw = str(ch_cfg.get("speaker_query") or "")
        queries = [q.strip() for q in q_raw.split(",") if q.strip()]
    uw_raw = str(ch_cfg.get("used_windows_file") or "").strip()
    used_path = Path(uw_raw) if uw_raw else None

    if not channels and not queries:
        print(json.dumps({
            "status": "unconfigured",
            "channel_id": cid,
            "hint": "Configure source_channels / speaker_query in data/channels.json or .env, or pass --channels / --query",
            "lane_bandit": compute_lane_bandit_priors(),
        }, indent=2, ensure_ascii=False))
        return 0

    res = run_discovery(
        channels=channels,
        search_queries=queries,
        recent_per_channel=args.recent,
        catalog_sample=args.catalog,
        search_limit=args.search_limit,
        mine_top=args.mine_top,
        top_episodes=args.top,
        use_buzz=not args.no_buzz,
        used_windows_path=used_path,
        log_db=not args.no_log_db,
        channel_id=cid,
        embargo_hours=args.embargo_hours,
        hydrate_top=args.hydrate_top,
        include_embargoed=args.include_embargoed,
        whisper_fallback=not args.no_whisper_fallback,
        whisper_model=args.whisper_model,
        whisper_max_sec=args.whisper_max_sec,
        whisper_max_episodes=args.whisper_max_episodes,
    )
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
