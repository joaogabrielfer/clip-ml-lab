#!/usr/bin/env python3
"""Headless, dependency-light public metadata fetchers (stdlib + `yt-dlp` binary only).

Shared by the intraday snapshot collector (`telemetry_db.py --intraday-snapshot`), the T0
pre-reply snapshot (`comments_db.py --log-reply`), and the external Shorts comment harvester.

Safety policy (same as the rest of the lab):
- Zero cookies, zero anti-bot bypasses, zero paid APIs: plain `yt-dlp --skip-download`.
- Zero media: never downloads audio/video, never writes files (JSON goes to stdout only).
- No NumPy / GPU / browser, so it runs on a small always-on host (cheap VPS, old laptop).
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from typing import Any

YTDLP_BIN = os.environ.get("CLIP_ML_YTDLP_BIN", "yt-dlp")


def _run_ytdlp(args: list[str], timeout: int) -> tuple[str, str, int]:
    cmd = [YTDLP_BIN, "--skip-download", "--no-warnings", "--socket-timeout", "20", *args]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "", f"timeout after {timeout}s", 124
    except FileNotFoundError:
        return "", f"{YTDLP_BIN} not found on PATH", 127
    return proc.stdout or "", proc.stderr or "", proc.returncode


def _metrics_from_item(item: dict[str, Any]) -> dict[str, Any]:
    ts = item.get("timestamp")
    published = (
        datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        if isinstance(ts, (int, float)) and ts > 0
        else None
    )
    def _int(key: str) -> int | None:
        val = item.get(key)
        return int(val) if isinstance(val, (int, float)) else None
    return {
        "remote_id": str(item.get("id") or "").strip(),
        "published_at_utc": published,
        "views": _int("view_count"),
        "likes": _int("like_count"),
        "comments": _int("comment_count"),
        "shares": _int("repost_count"),
        "title": item.get("title") or item.get("description"),
    }


def fetch_profile_metrics(profile_url: str, timeout: int = 120) -> dict[str, dict[str, Any]]:
    """One flat-playlist call over a public profile -> {remote_id: metrics}."""
    if not profile_url:
        raise ValueError("profile_url is empty (set CLIP_ML_TIKTOK_PROFILE_URL in .env)")
    out, _err, _rc = _run_ytdlp(["--flat-playlist", "--dump-json", profile_url], timeout)
    by_id: dict[str, dict[str, Any]] = {}
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        m = _metrics_from_item(item)
        if m["remote_id"] and m["views"] is not None:
            by_id[m["remote_id"]] = m
    return by_id


def fetch_video_metrics(video_url: str, timeout: int = 60) -> dict[str, Any] | None:
    """Single-video public metrics (used for the exact T0 snapshot right before a reply)."""
    out, _err, rc = _run_ytdlp(["-J", video_url], timeout)
    if rc != 0 or not out.strip():
        return None
    try:
        item = json.loads(out)
    except json.JSONDecodeError:
        return None
    m = _metrics_from_item(item)
    return m if m["views"] is not None else None


def fetch_youtube_comments(
    video_url: str,
    max_comments: int = 150,
    max_parents: int = 40,
    max_replies_per_thread: int = 10,
    timeout: int = 180,
) -> dict[str, Any] | None:
    """Public YouTube (Shorts) comments + replies via `--write-comments` (printed with -J, no files).

    Returns the yt-dlp info dict (with a `comments` list carrying `parent`, `author_is_uploader`,
    `like_count`, `timestamp`) or None on failure.
    """
    extractor = (
        f"youtube:max_comments={max_comments},{max_parents},all,{max_replies_per_thread};"
        "comment_sort=top"
    )
    out, _err, rc = _run_ytdlp(["--write-comments", "-J", "--extractor-args", extractor, video_url], timeout)
    if rc != 0 or not out.strip():
        return None
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return None
