#!/usr/bin/env python3
"""Lume Veio 1.0 — Adaptive Multi-Surface Video Discovery, Social Buzz Radar & Moment Miner.

Replaces static/manual video searching with an adaptive, zero-cookie discovery engine:
  1. Main Channel Focus (recent uploads + deep catalog sampling from `.env` CLIP_ML_SOURCE_CHANNELS).
  2. Adaptive Multi-Angle YouTube Search (recent date-sorted `ytsearchdate`, podcasts/interviews/debates,
     and buzz-triggered queries so breaking interviews on NEW channels are never missed).
  3. Public Social & News Buzz Radar (Google News PT-BR RSS + Bluesky public search API — zero cookies,
     zero auth) extracts trending topics/quotes being discussed right now and automatically hunts the
     original YouTube clip behind each viral talking point.
  4. Empirical UCB1 Source-Lane Bandit + Channel Novelty Tracking in SQLite (`veio_discoveries`).
  5. Optional Zero-Download Auto-Caption Mining (`--mine-top K`) using Lume Bateia sliding windows
     (`<60s` & `>=60s`) inside an auto-deleted `/tmp` directory.

Privacy & safety invariants:
  - Zero cookies, zero anti-bot bypasses, zero video/audio downloads.
  - All channel URLs & speaker queries live exclusively in local gitignored `.env` (or CLI flags).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import subprocess
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scan_transcript import scan_episode
from score_candidates import load_model
from channels_config import DEFAULT_CHANNEL_ID, get_channel_config, normalize_channel_id
from storage_guard import PROJECT_ROOT, managed_tmp_dir
from stylometry import extract_stylometry
from telemetry_db import DB_PATH

ENV_PATH = PROJECT_ROOT / ".env"
BATEIA_MODEL_PATH = PROJECT_ROOT / "models" / "ranker_v2.json"
YT_ID_RE = re.compile(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})")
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
        headers={"User-Agent": "LumeVeio/1.0 (+local-research; public-feeds-only)"},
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
                # Strip trailing " - Publisher"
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

    # Extract weighted trending topic keywords (excluding stopwords & speaker tokens)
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
        (
            "channel_id",
            "TEXT NOT NULL DEFAULT 'primary'",
        ),
        ("features_json", "TEXT"),
        ("editor_decision", "TEXT"),
        ("reject_reason", "TEXT"),
        ("n_clips_published", "INTEGER DEFAULT 0"),
        ("best_clip_views_1w", "INTEGER"),
    ):
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE veio_discoveries ADD COLUMN {col} {col_def}")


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
                "age_days": ep.get("age_days"),
                "views_per_day": ep.get("views_per_day"),
                "duration_sec": ep.get("duration_sec"),
                "title_spark": ep.get("title_spark"),
                "is_new_channel": bool(ep.get("is_new_channel")),
                "buzz_match_count": len(ep.get("buzz_matches") or []),
                "lane_ucb_bonus": ep.get("lane_ucb_bonus"),
                "captions_available": mp.get("captions_available") if isinstance(mp, dict) else None,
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


def score_episode_candidate(
    entry: dict[str, Any],
    lane: str,
    bandit: dict[str, dict[str, Any]],
    now_ts: float | None = None,
    buzz_keywords: list[str] | None = None,
    discovery_surface: str = "recent",
    known_channels: set[str] | None = None,
) -> dict[str, Any]:
    """Deterministic pre-watch episode quality score combining velocity, comment-spark, social buzz & lane bandit."""
    now = now_ts if now_ts is not None else time.time()
    title = str(entry.get("title") or "").strip()
    title_l = title.lower()
    views = float(entry.get("view_count") or 0.0)
    duration = float(entry.get("duration") or 0.0)

    age_days = 7.0
    ud = str(entry.get("upload_date") or "").strip()
    if len(ud) == 8 and ud.isdigit():
        try:
            dt = datetime.strptime(ud, "%Y%m%d").replace(tzinfo=timezone.utc)
            age_days = max(0.25, (now - dt.timestamp()) / 86400.0)
        except ValueError:
            pass
    elif entry.get("timestamp"):
        age_days = max(0.25, (now - float(entry["timestamp"])) / 86400.0)

    views_per_day = views / max(age_days, 0.25)
    vel_score = math.log1p(views_per_day) if views > 0 else 2.0
    dur_bonus = 0.35 if 300 <= duration <= 14400 else (-0.45 if 0 < duration < 120 else 0.0)
    fresh_bonus = 0.50 if age_days <= 3.0 else (0.25 if age_days <= 14.0 else 0.0)

    sty = extract_stylometry(title=title, caption="", transcript=title, duration_sec=60.0)
    spark = float(sty.get("comment_spark_proxy") or 0.0)
    lane_bonus = float((bandit.get(lane) or {}).get("ucb_bonus") or 0.0)

    buzz_matches = [kw for kw in (buzz_keywords or []) if kw and kw in title_l]
    # Apply recency decay to buzz bonus so fresh 2026 clips beat multi-year-old keyword matches
    buzz_decay = 1.0 if age_days <= 45.0 else (0.55 if age_days <= 180.0 else 0.15)
    buzz_bonus = min(1.20, 0.45 * len(buzz_matches)) * buzz_decay

    ch_name = str(entry.get("channel") or entry.get("uploader") or "").strip()
    is_new_channel = bool(known_channels and ch_name and ch_name.lower() not in known_channels)
    novelty_bonus = 0.20 if is_new_channel and discovery_surface != "recent" else 0.0

    # Downrank third-party commentary/attack/react videos where the target speaker is only talked about
    third_party_penalty = 0.0
    is_primary_ch = bool(known_channels and ch_name and ch_name.lower() in known_channels)
    attack_markers = (
        "destroys", "destrói", "destroi", "humilha", "refuta", "refutado", "detona",
        "exposto", "desmascar", "react", "reagindo", "defending", "defendendo", "loses his patience",
    )
    interview_markers = ("podcast", "entrevista", "debate", "ft.", "feat.", "zona de fogo", "20 minutos", "flow", "irmãos", "broxada", "inteligência")
    if not is_primary_ch and any(m in title_l for m in attack_markers) and not any(m in title_l for m in interview_markers):
        third_party_penalty = -2.20

    total = round(
        0.50 * vel_score + 0.30 * spark + dur_bonus + fresh_bonus + lane_bonus + buzz_bonus + novelty_bonus + third_party_penalty,
        4,
    )
    return {
        "video_id": str(entry.get("id") or ""),
        "url": entry.get("webpage_url") or entry.get("url") or (f"https://www.youtube.com/watch?v={entry.get('id')}" if entry.get("id") else ""),
        "title": title,
        "channel": ch_name,
        "is_new_channel": is_new_channel,
        "duration_sec": int(duration) if duration else None,
        "views": int(views) if views else None,
        "age_days": round(age_days, 2),
        "views_per_day": round(views_per_day, 1) if views else None,
        "source_lane": lane,
        "discovery_surface": discovery_surface,
        "title_spark": round(spark, 3),
        "buzz_matches": buzz_matches,
        "lane_ucb_bonus": lane_bonus,
        "veio_score": total,
    }


def fetch_flat_playlist(target: str, start: int = 1, end: int = 20, timeout_sec: int = 45) -> list[dict[str, Any]]:
    cmd = [
        "yt-dlp",
        "--flat-playlist",
        "--skip-download",
        "--no-warnings",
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
    return list(data.get("entries") or [])


def fetch_ephemeral_captions_and_mine(video_url: str, top_k: int = 3, timeout_sec: int = 45) -> dict[str, Any]:
    """Downloads ONLY public auto-captions into an ephemeral /tmp dir, mines <60s & >=60s peaks, then deletes."""
    with managed_tmp_dir(prefix="veio_sub") as work:
        cmd = [
            "yt-dlp",
            "--skip-download",
            "--write-sub",
            "--write-auto-sub",
            "--sub-lang", "pt,pt-BR,en",
            "--sub-format", "vtt/srt/best",
            "--no-warnings",
            "-o", str(work / "%(id)s.%(ext)s"),
            video_url,
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        except (OSError, subprocess.TimeoutExpired):
            return {"captions_available": False, "windows_lt60": [], "windows_ge60": []}
        sub_files = sorted(list(work.glob("*.vtt")) + list(work.glob("*.srt")))
        if not sub_files:
            return {"captions_available": False, "windows_lt60": [], "windows_ge60": []}
        model = load_model(BATEIA_MODEL_PATH)
        lt60 = scan_episode(sub_files[0], model, window_sec=40.0, step_sec=15.0, top_k=top_k, skip_intro_sec=20.0)
        ge60 = scan_episode(sub_files[0], model, window_sec=70.0, step_sec=20.0, top_k=top_k, skip_intro_sec=20.0)
        # Opportunistically attach Champion Lume Farol 3.0 silver labels if warm GPU worker is running
        worker_up = True
        for win in lt60 + ge60:
            if not worker_up:
                break
            tr = str(win.get("excerpt_preview") or win.get("opening_5s") or "").strip()
            if not tr:
                continue
            try:
                payload = json.dumps({
                    "clip_id": str(win.get("clip_id") or "veio_peak"),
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
        return {
            "captions_available": True,
            "windows_lt60": lt60,
            "windows_ge60": ge60,
        }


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
) -> dict[str, Any]:
    bandit = compute_lane_bandit_priors(db_path)
    used_ids = load_used_video_ids(db_path, used_windows_path)
    seen: dict[str, dict[str, Any]] = {}
    known_channels: set[str] = set()

    # 1. Social & Web Buzz Radar (discovers trending topics around the speaker TODAY)
    primary_query = search_queries[0] if search_queries else ""
    buzz = fetch_social_buzz(primary_query) if (use_buzz and primary_query) else {"sources_checked": [], "n_mentions": 0, "top_keywords": []}
    buzz_kws = [x["keyword"] for x in buzz.get("top_keywords") or []]

    # 2. Main channel focus (recent uploads + deep catalog)
    for ch in channels:
        if not ch.strip():
            continue
        for ent in fetch_flat_playlist(ch.strip(), start=1, end=recent_per_channel):
            vid = str(ent.get("id") or "")
            if ent.get("channel") or ent.get("uploader"):
                known_channels.add(str(ent.get("channel") or ent.get("uploader")).lower())
            if not vid or vid in used_ids or vid in seen:
                continue
            lane = infer_lane(ent, "recent")
            seen[vid] = score_episode_candidate(
                ent, lane, bandit, buzz_keywords=buzz_kws, discovery_surface="channel_recent", known_channels=known_channels
            )
        if catalog_sample > 0:
            for ent in fetch_flat_playlist(ch.strip(), start=recent_per_channel + 15, end=recent_per_channel + 15 + catalog_sample):
                vid = str(ent.get("id") or "")
                if not vid or vid in used_ids or vid in seen:
                    continue
                lane = infer_lane(ent, "catalog")
                seen[vid] = score_episode_candidate(
                    ent, lane, bandit, buzz_keywords=buzz_kws, discovery_surface="channel_catalog", known_channels=known_channels
                )

    # 3. Adaptive Multi-Angle YouTube Search (relevance + date-sorted breaking interviews + buzz queries)
    adaptive_targets: list[tuple[str, str]] = []
    for q in search_queries:
        qs = q.strip()
        if not qs:
            continue
        adaptive_targets.append((f"ytsearch{search_limit}:{qs}", "search"))
        adaptive_targets.append((f"ytsearchdate{max(8, search_limit // 2)}:{qs} entrevista podcast debate", "search_recent"))
    for kw in buzz_kws[:2]:
        if primary_query:
            adaptive_targets.append((f"ytsearchdate8:{primary_query} {kw}", "buzz_search"))

    for target, surface in adaptive_targets:
        for ent in fetch_flat_playlist(target, start=1, end=search_limit):
            vid = str(ent.get("id") or "")
            if not vid or vid in used_ids or vid in seen:
                continue
            lane = infer_lane(ent, surface)
            seen[vid] = score_episode_candidate(
                ent, lane, bandit, buzz_keywords=buzz_kws, discovery_surface=surface, known_channels=known_channels
            )

    ranked = sorted(seen.values(), key=lambda r: -r["veio_score"])[:top_episodes]

    if mine_top > 0:
        mined_ok = 0
        for ep in ranked[: max(mine_top * 3, mine_top)]:
            if mined_ok >= mine_top:
                break
            if ep.get("url"):
                peaks = fetch_ephemeral_captions_and_mine(ep["url"], top_k=3)
                ep["mined_peaks"] = peaks
                if peaks.get("captions_available"):
                    mined_ok += 1

    if log_db:
        log_discoveries_to_db(ranked, db_path=db_path, channel_id=channel_id)

    return {
        "model_version": "lume-veio-1.0",
        "channel_id": normalize_channel_id(channel_id),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "social_buzz": buzz,
        "lane_bandit": bandit,
        "n_used_filtered": len(used_ids),
        "n_candidates_found": len(seen),
        "n_new_channels_found": sum(1 for r in ranked if r.get("is_new_channel")),
        "top_episodes": ranked,
    }


def main() -> int:
    env = load_dotenv_vars()
    p = argparse.ArgumentParser(description="Lume Veio 1.0 — Adaptive Multi-Surface Video Discovery & Moment Miner.")
    p.add_argument("--channel", type=str, default=DEFAULT_CHANNEL_ID, help="Target Lume channel_id (default: primary)")
    p.add_argument("--channels", type=str, default=None, help="Comma-separated source YouTube channel URLs (overrides channel config)")
    p.add_argument("--query", type=str, default=None, help="Comma-separated YouTube search queries (overrides channel config)")
    p.add_argument("--recent", type=int, default=10, help="Recent videos per channel")
    p.add_argument("--catalog", type=int, default=10, help="Older catalog videos per channel")
    p.add_argument("--search-limit", type=int, default=12, help="Results per YouTube search query")
    p.add_argument("--mine-top", type=int, default=0, help="Pull ephemeral auto-captions and mine peak timestamps on top K episodes")
    p.add_argument("--top", type=int, default=12, help="Number of ranked episodes to return")
    p.add_argument("--no-buzz", action="store_true", help="Disable public Google News / Bluesky buzz radar")
    p.add_argument("--no-log-db", action="store_true", help="Skip logging discoveries to SQLite")
    p.add_argument("--out", type=Path, default=None, help="Optional JSON output file (gitignored data/staging/...)")
    p.add_argument("--feedback", action="store_true", help="Log editor selected/rejected feedback for Lume Veio 2.0 training")
    p.add_argument("--video-id", type=str, default="", help="YouTube video_id for --feedback")
    p.add_argument("--decision", type=str, default="", help="selected or rejected (with --feedback)")
    p.add_argument("--reason", type=str, default=None, help="Optional reject reason (not_speaker, attack_channel, stale, low_energy)")
    p.add_argument("--grade-outcomes", action="store_true", help="Backfill real downstream clip yields into veio_discoveries")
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
    )
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
