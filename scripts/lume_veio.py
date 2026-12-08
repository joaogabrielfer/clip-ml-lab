#!/usr/bin/env python3
"""Lume Veio 1.0 — Automated Video Discovery, Bandit Lane Allocator & Zero-Download Moment Miner.

Replaces manual ad-hoc video searching by generic agents with a deterministic, ML-driven pipeline:
  1. Polls configured channels (new uploads + deep catalog sampling) via `yt-dlp --flat-playlist --skip-download`.
  2. Runs independent YouTube search queries (`ytsearchN:...`) to catch guest podcasts, debates & interviews.
  3. Deduplicates against SQLite `clips` and optional `USED-WINDOWS.txt`.
  4. Scores candidate episodes using view velocity, title comment-spark stylometry, freshness, and an
     empirical UCB1 source-lane bandit computed from real SQLite `1d`/`1w` performance.
  5. Optionally pulls public auto-captions (`--write-auto-sub --skip-download` into ephemeral `/tmp` dir,
     deleted immediately in `finally:`) and runs Lume Bateia sliding-window mining (`<60s` & `>=60s`)
     to emit exact peak timestamps for the top episodes.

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
import shutil
import sqlite3
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scan_transcript import scan_episode
from score_candidates import load_model
from storage_guard import PROJECT_ROOT, managed_tmp_dir
from stylometry import extract_stylometry
from telemetry_db import DB_PATH

ENV_PATH = PROJECT_ROOT / ".env"
BATEIA_MODEL_PATH = PROJECT_ROOT / "models" / "ranker_v2.json"
YT_ID_RE = re.compile(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})")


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


def compute_lane_bandit_priors(db_path: Path = DB_PATH) -> dict[str, dict[str, Any]]:
    """Computes UCB1 source-lane rewards from real mature views in SQLite telemetry."""
    defaults = {
        "timely_news": {"n": 0, "mean_log_views": 5.2, "ucb_bonus": 0.25},
        "personal_catalog": {"n": 0, "mean_log_views": 5.2, "ucb_bonus": 0.25},
        "debate_podcast": {"n": 0, "mean_log_views": 5.2, "ucb_bonus": 0.25},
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
        # Normalized bonus centered around 0
        ucb_bonus = round((mean_lv - global_mean) * 0.35 + min(0.40, explore * 0.15), 4)
        out[lane] = {"n": n, "mean_log_views": round(mean_lv, 3), "ucb_bonus": ucb_bonus}
    return out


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
    if discovery_source == "search" or any(k in title_l for k in ("podcast", "debate", "entrevista", "cortes", "flow", "inteligência", "desce a letra")):
        return "debate_podcast"
    if discovery_source == "catalog":
        return "personal_catalog"
    return "timely_news"


def score_episode_candidate(
    entry: dict[str, Any],
    lane: str,
    bandit: dict[str, dict[str, Any]],
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Deterministic pre-watch episode quality score combining velocity, comment-spark title & lane bandit."""
    now = now_ts if now_ts is not None else time.time()
    title = str(entry.get("title") or "").strip()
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
    # Prefer long-form source videos (5 min - 3.5h) rich in extractable clips; down-rank tiny <2m shorts
    dur_bonus = 0.35 if 300 <= duration <= 12600 else (-0.40 if 0 < duration < 120 else 0.0)
    fresh_bonus = 0.45 if age_days <= 3.0 else (0.20 if age_days <= 14.0 else 0.0)

    sty = extract_stylometry(title=title, caption="", transcript=title, duration_sec=60.0)
    spark = float(sty.get("comment_spark_proxy") or 0.0)
    lane_bonus = float((bandit.get(lane) or {}).get("ucb_bonus") or 0.0)

    total = round(0.55 * vel_score + 0.30 * spark + dur_bonus + fresh_bonus + lane_bonus, 4)
    return {
        "video_id": str(entry.get("id") or ""),
        "url": entry.get("webpage_url") or entry.get("url") or (f"https://www.youtube.com/watch?v={entry.get('id')}" if entry.get("id") else ""),
        "title": title,
        "channel": str(entry.get("channel") or entry.get("uploader") or ""),
        "duration_sec": int(duration) if duration else None,
        "views": int(views) if views else None,
        "age_days": round(age_days, 2),
        "views_per_day": round(views_per_day, 1) if views else None,
        "source_lane": lane,
        "title_spark": round(spark, 3),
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
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    return list(data.get("entries") or [])


def fetch_ephemeral_captions_and_mine(video_url: str, top_k: int = 4, timeout_sec: int = 45) -> dict[str, Any]:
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
        subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        sub_files = sorted(list(work.glob("*.vtt")) + list(work.glob("*.srt")))
        if not sub_files:
            return {"captions_available": False, "windows_lt60": [], "windows_ge60": []}
        model = load_model(BATEIA_MODEL_PATH)
        lt60 = scan_episode(sub_files[0], model, window_sec=40.0, step_sec=15.0, top_k=top_k, skip_intro_sec=20.0)
        ge60 = scan_episode(sub_files[0], model, window_sec=70.0, step_sec=20.0, top_k=top_k, skip_intro_sec=20.0)
        return {
            "captions_available": True,
            "windows_lt60": lt60,
            "windows_ge60": ge60,
        }


def run_discovery(
    channels: list[str],
    search_queries: list[str],
    recent_per_channel: int = 12,
    catalog_sample: int = 12,
    search_limit: int = 20,
    mine_top: int = 0,
    top_episodes: int = 12,
    db_path: Path = DB_PATH,
    used_windows_path: Path | None = None,
) -> dict[str, Any]:
    bandit = compute_lane_bandit_priors(db_path)
    used_ids = load_used_video_ids(db_path, used_windows_path)
    seen: dict[str, dict[str, Any]] = {}

    for ch in channels:
        if not ch.strip():
            continue
        for ent in fetch_flat_playlist(ch.strip(), start=1, end=recent_per_channel):
            vid = str(ent.get("id") or "")
            if not vid or vid in used_ids or vid in seen:
                continue
            lane = infer_lane(ent, "recent")
            seen[vid] = score_episode_candidate(ent, lane, bandit)
        if catalog_sample > 0:
            for ent in fetch_flat_playlist(ch.strip(), start=recent_per_channel + 15, end=recent_per_channel + 15 + catalog_sample):
                vid = str(ent.get("id") or "")
                if not vid or vid in used_ids or vid in seen:
                    continue
                lane = infer_lane(ent, "catalog")
                seen[vid] = score_episode_candidate(ent, lane, bandit)

    for q in search_queries:
        if not q.strip():
            continue
        for ent in fetch_flat_playlist(f"ytsearch{search_limit}:{q.strip()}", start=1, end=search_limit):
            vid = str(ent.get("id") or "")
            if not vid or vid in used_ids or vid in seen:
                continue
            lane = infer_lane(ent, "search")
            seen[vid] = score_episode_candidate(ent, lane, bandit)

    ranked = sorted(seen.values(), key=lambda r: -r["veio_score"])[:top_episodes]

    if mine_top > 0:
        for ep in ranked[:mine_top]:
            if ep.get("url"):
                ep["mined_peaks"] = fetch_ephemeral_captions_and_mine(ep["url"], top_k=3)

    return {
        "model_version": "lume-veio-1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "lane_bandit": bandit,
        "n_used_filtered": len(used_ids),
        "n_candidates_found": len(seen),
        "top_episodes": ranked,
    }


def main() -> int:
    env = load_dotenv_vars()
    p = argparse.ArgumentParser(description="Lume Veio 1.0 — Automated Video Discovery & Moment Miner.")
    p.add_argument("--channels", type=str, default=env.get("CLIP_ML_SOURCE_CHANNELS", ""), help="Comma-separated channel URLs")
    p.add_argument("--query", type=str, default=env.get("CLIP_ML_SPEAKER_QUERY", ""), help="Comma-separated YouTube search queries")
    p.add_argument("--recent", type=int, default=12, help="Recent videos per channel")
    p.add_argument("--catalog", type=int, default=12, help="Older catalog videos per channel")
    p.add_argument("--search-limit", type=int, default=20, help="Results per YouTube search query")
    p.add_argument("--mine-top", type=int, default=0, help="Pull ephemeral auto-captions and mine peak timestamps on top K episodes")
    p.add_argument("--top", type=int, default=12, help="Number of ranked episodes to return")
    p.add_argument("--out", type=Path, default=None, help="Optional JSON output file (gitignored data/staging/...)")
    args = p.parse_args()

    channels = [c.strip() for c in args.channels.split(",") if c.strip()]
    queries = [q.strip() for q in args.query.split(",") if q.strip()]
    used_path = Path(env["CLIP_ML_USED_WINDOWS_FILE"]) if env.get("CLIP_ML_USED_WINDOWS_FILE") else None

    if not channels and not queries:
        print(json.dumps({
            "status": "unconfigured",
            "hint": "Set CLIP_ML_SOURCE_CHANNELS and/or CLIP_ML_SPEAKER_QUERY in .env or pass --channels / --query",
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
        used_windows_path=used_path,
    )
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
