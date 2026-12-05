#!/usr/bin/env python3
"""Prism Reply — weekly external YouTube Shorts comment harvest (zero cookies, public metadata only).

Picks recent Shorts from the lab's external corpus (`data/viral_public.jsonl`, PT-BR clip/commentary
channels) plus optional extra channel URLs, fetches top comments + reply threads with
`yt-dlp --write-comments --skip-download -J` (nothing written to disk), and stores them in
`data/comments_telemetry.db` with `source_type = 'external'`. `author_is_uploader` flags creator replies.

Channel prioritization (explore/exploit): channels with a known creator-reply rate > 0 first, then
never-harvested channels, then the rest; videos already harvested in the last `--reharvest-days`
are skipped. Per-channel creator-reply rates are kept in `external_channels`.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable

from comments_db import COMMENTS_DB_PATH, DATA_DIR, connect, import_ytdlp_info, iso, parse_ts, utc_now
from public_metrics import fetch_youtube_comments

CORPUS = DATA_DIR / "viral_public.jsonl"


def candidate_videos(
    corpus_path: Path = CORPUS,
    max_age_days: float = 120.0,
    min_comments: int = 8,
) -> list[dict[str, Any]]:
    if not corpus_path.exists():
        return []
    now = utc_now()
    out = []
    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("platform") != "youtube_shorts" or not r.get("video_id"):
            continue
        pub = parse_ts(r.get("published_at"))
        if pub is None or (now - pub) > timedelta(days=max_age_days):
            continue
        n_comments = (r.get("metrics") or {}).get("comments") or 0
        if n_comments < min_comments:
            continue
        out.append({"video_id": r["video_id"], "url": r.get("url") or f"https://www.youtube.com/shorts/{r['video_id']}",
                    "channel_id": r.get("channel_id") or r.get("channel"), "channel": r.get("channel"),
                    "published_at": r.get("published_at"), "comments": n_comments})
    return out


def plan_harvest(conn, candidates: list[dict[str, Any]], max_videos: int, per_channel: int,
                 reharvest_days: float) -> list[dict[str, Any]]:
    cutoff = iso(utc_now() - timedelta(days=reharvest_days))
    recent = {r[0] for r in conn.execute("SELECT remote_id FROM harvested_videos WHERE harvested_at_utc >= ?", (cutoff,))}
    ch_stats = {r["channel_id"]: dict(r) for r in conn.execute("SELECT * FROM external_channels")}

    def channel_priority(cid: str) -> tuple[int, float]:
        st = ch_stats.get(cid)
        if st is None:
            return (1, 0.0)  # explore unseen channels second
        rate = st.get("creator_reply_rate") or 0.0
        return (0, -rate) if rate > 0 else (2, 0.0)

    by_channel: dict[str, list[dict[str, Any]]] = {}
    for v in candidates:
        if v["video_id"] in recent:
            continue
        by_channel.setdefault(v["channel_id"], []).append(v)
    plan: list[dict[str, Any]] = []
    for cid in sorted(by_channel, key=channel_priority):
        vids = sorted(by_channel[cid], key=lambda v: v["published_at"] or "", reverse=True)[:per_channel]
        plan.extend(vids)
        if len(plan) >= max_videos:
            break
    return plan[:max_videos]


def _update_channel_stats(conn, res: dict[str, Any]) -> None:
    cid = res.get("channel_id")
    if not cid:
        return
    conn.execute(
        """
        INSERT INTO external_channels (channel_id, platform, channel_name, channel_handle, videos_harvested,
            top_level_comments, creator_replies, creator_reply_rate, last_harvested_at_utc)
        VALUES (?, 'youtube_shorts', ?, ?, 1, ?, ?, NULL, ?)
        ON CONFLICT(channel_id) DO UPDATE SET
            channel_name = COALESCE(excluded.channel_name, external_channels.channel_name),
            channel_handle = COALESCE(excluded.channel_handle, external_channels.channel_handle),
            videos_harvested = external_channels.videos_harvested + 1,
            top_level_comments = external_channels.top_level_comments + excluded.top_level_comments,
            creator_replies = external_channels.creator_replies + excluded.creator_replies,
            last_harvested_at_utc = excluded.last_harvested_at_utc
        """,
        (cid, res.get("channel_name"), res.get("channel_handle"), res["top_level"], res["creator_replies"],
         iso(utc_now())),
    )
    conn.execute(
        "UPDATE external_channels SET creator_reply_rate = ROUND(1.0 * creator_replies / MAX(1, top_level_comments), 4) "
        "WHERE channel_id = ?", (cid,)
    )


def harvest(
    db_path: Path = COMMENTS_DB_PATH,
    corpus_path: Path = CORPUS,
    extra_urls: list[str] | None = None,
    max_videos: int = 24,
    per_channel: int = 2,
    reharvest_days: float = 21.0,
    max_comments: int = 150,
    sleep_sec: float = 2.0,
    fetcher: Callable[[str], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    fetcher = fetcher or (lambda url: fetch_youtube_comments(url, max_comments=max_comments))
    conn = connect(db_path)
    plan = plan_harvest(conn, candidate_videos(corpus_path), max_videos, per_channel, reharvest_days)
    for url in extra_urls or []:
        plan.insert(0, {"video_id": url.rstrip("/").split("/")[-1], "url": url, "channel_id": None})
    ok = failed = n_comments = n_creator = 0
    for i, v in enumerate(plan):
        info = fetcher(v["url"])
        if not info or not isinstance(info.get("comments"), list):
            failed += 1
            continue
        with conn:
            res = import_ytdlp_info(info, conn, source_type="external", platform="youtube_shorts")
            _update_channel_stats(conn, res)
            conn.execute(
                """
                INSERT INTO harvested_videos (remote_id, platform, channel_id, title, views, comment_count,
                    comments_fetched, creator_replies, harvested_at_utc)
                VALUES (?, 'youtube_shorts', ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(remote_id) DO UPDATE SET views = excluded.views, comment_count = excluded.comment_count,
                    comments_fetched = excluded.comments_fetched, creator_replies = excluded.creator_replies,
                    harvested_at_utc = excluded.harvested_at_utc
                """,
                (res["remote_id"], res["channel_id"], res["title"], res["views"], res["comment_count"],
                 res["comments_fetched"], res["creator_replies"], iso(utc_now())),
            )
        ok += 1
        n_comments += res["comments_fetched"]
        n_creator += res["creator_replies"]
        if sleep_sec and i < len(plan) - 1:
            time.sleep(sleep_sec)
    top = [dict(r) for r in conn.execute(
        "SELECT channel_name, videos_harvested, top_level_comments, creator_replies, creator_reply_rate "
        "FROM external_channels WHERE creator_replies > 0 ORDER BY creator_reply_rate DESC LIMIT 10")]
    total_ext = conn.execute("SELECT COUNT(*) FROM comments WHERE source_type = 'external'").fetchone()[0]
    conn.close()
    return {"planned_videos": len(plan), "harvested_ok": ok, "failed": failed, "comments_fetched": n_comments,
            "creator_replies_found": n_creator, "external_comments_total": total_ext,
            "top_replying_channels": top}


def main() -> int:
    p = argparse.ArgumentParser(description="Weekly external YouTube Shorts comment harvest (zero cookies).")
    p.add_argument("--max-videos", type=int, default=24)
    p.add_argument("--per-channel", type=int, default=2)
    p.add_argument("--reharvest-days", type=float, default=21.0)
    p.add_argument("--max-comments", type=int, default=150)
    p.add_argument("--sleep", type=float, default=2.0, help="Polite delay between videos (seconds).")
    p.add_argument("--url", action="append", default=[], help="Extra public Shorts URL(s) to harvest first.")
    p.add_argument("--corpus", type=Path, default=CORPUS)
    p.add_argument("--db", type=Path, default=COMMENTS_DB_PATH)
    args = p.parse_args()
    res = harvest(args.db, args.corpus, args.url, args.max_videos, args.per_channel, args.reharvest_days,
                  args.max_comments, args.sleep)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
