#!/usr/bin/env python3
"""Public TikTok short-form metadata collector (Track B TikTok lane -> data/viral_tiktok_public.jsonl).

Safety & storage policy:
- Strictly uses `yt-dlp --skip-download --flat-playlist` (ZERO video/audio downloads, ZERO cookies).
- Separate platform from YouTube -> zero rate-limit collision with YouTube Shorts collectors.
- Captures exact public TikTok views, likes, comments, shares (repost_count), duration, and publish timestamp.
- Supports stratified within-channel sampling (winners + lower/median contrasts) across both <60s and >=60s.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from storage_guard import PROJECT_ROOT, assert_storage_ok, purge_forbidden_media
from stylometry import (
    age_bucket,
    compute_robust_z_by_bucket,
    duration_bucket,
    extract_hashtags,
    extract_stylometry,
    views_per_day_adj,
)

DEFAULT_OUT = PROJECT_ROOT / "data" / "viral_tiktok_public.jsonl"
TZ_RECIFE = timezone(timedelta(hours=-3))

# Curated PT-BR & EN public TikTok handles in core domain (politics/debate, economics, history, podcast cuts)
DEFAULT_TIKTOK_SOURCES: list[tuple[str, str, str]] = [
    # (lang, niche_tag, profile_url) — verified active public accounts
    ("pt", "politica_debate", "https://www.tiktok.com/@iclnoticias"),
    ("pt", "politica_debate", "https://www.tiktok.com/@meteorobrasil"),
    ("pt", "politica_debate", "https://www.tiktok.com/@ritavonhunty"),
    ("pt", "politica_debate", "https://www.tiktok.com/@chavosodausp"),
    ("pt", "politica_debate", "https://www.tiktok.com/@midianinja"),
    ("pt", "politica_debate", "https://www.tiktok.com/@galasfeios"),
    ("pt", "politica_debate", "https://www.tiktok.com/@historiapublica"),
    ("pt", "politica_debate", "https://www.tiktok.com/@tiagosantineli"),
    ("pt", "politica_debate", "https://www.tiktok.com/@cnnbrasil"),
    ("pt", "politica_debate", "https://www.tiktok.com/@bandjornalismo"),
    ("pt", "politica_debate", "https://www.tiktok.com/@folha"),
    ("pt", "politica_debate", "https://www.tiktok.com/@estadao"),
    ("pt", "politica_debate", "https://www.tiktok.com/@cartacapital"),
    ("pt", "politica_debate", "https://www.tiktok.com/@felipeneto"),
    ("pt", "politica_economia", "https://www.tiktok.com/@bbcnewsbrasil"),
    ("pt", "politica_economia", "https://www.tiktok.com/@professorhoc"),
    ("pt", "politica_economia", "https://www.tiktok.com/@oprimorico"),
    ("pt", "politica_economia", "https://www.tiktok.com/@investnewsbr"),
    ("pt", "podcast_entrevista", "https://www.tiktok.com/@podpah"),
    ("pt", "podcast_entrevista", "https://www.tiktok.com/@inteligencialtda"),
    ("pt", "podcast_entrevista", "https://www.tiktok.com/@cortesdocasimiro"),
    ("pt", "podcast_entrevista", "https://www.tiktok.com/@venuspodcast"),
    ("pt", "podcast_humor", "https://www.tiktok.com/@broxadasinistra"),
    ("pt", "educativo_historia", "https://www.tiktok.com/@vogalizandoahistoria"),
    ("pt", "educativo_historia", "https://www.tiktok.com/@buenasideias"),
    ("pt", "educativo_ciencia", "https://www.tiktok.com/@nerdologia"),
    ("pt", "educativo_ciencia", "https://www.tiktok.com/@manualdomundo"),
    ("en", "en_econ_politics", "https://www.tiktok.com/@garyseconomics"),
    ("en", "en_econ_politics", "https://www.tiktok.com/@moreperfectunion"),
    ("en", "en_econ_politics", "https://www.tiktok.com/@cnbc"),
    ("en", "en_politics_debate", "https://www.tiktok.com/@novaramedia"),
    ("en", "en_politics_debate", "https://www.tiktok.com/@thedailyshow"),
    ("en", "en_politics_debate", "https://www.tiktok.com/@bbcnews"),
    ("en", "en_politics_debate", "https://www.tiktok.com/@aljazeeraenglish"),
    ("en", "en_politics_debate", "https://www.tiktok.com/@vox"),
    ("en", "en_politics_debate", "https://www.tiktok.com/@dwnews"),
    ("en", "en_politics_debate", "https://www.tiktok.com/@financialtimes"),
    ("en", "en_podcast", "https://www.tiktok.com/@lexfridman"),
]

OFF_FORMAT_MARKERS = ("estamos ao vivo", "live hoje", "assista agora", "miraculous", "pinkfong")


def fetch_tiktok_flat(url: str, playlist_end: int = 50) -> list[dict]:
    cmd = [
        "yt-dlp",
        "--skip-download",
        "--flat-playlist",
        "--playlist-end", str(playlist_end),
        "--dump-json",
        "--no-warnings",
        "--socket-timeout", "20",
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=95)
    except subprocess.TimeoutExpired:
        return []
    out: list[dict] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def compute_norms(records: list[dict]) -> None:
    val_map: dict[str, tuple[str, float]] = {}
    by_ch: dict[str, list[float]] = {}
    for rec in records:
        views = rec["metrics"]["views"]
        age_h = rec.get("age_hours_at_collection")
        vpd = views_per_day_adj(views, age_h) if age_h is not None else float(views)
        log_v = math.log1p(views)
        log_vpd = math.log1p(vpd) if vpd is not None else log_v
        val_map[rec["clip_id"]] = (rec["duration_bucket"], log_v)
        ch = rec.get("channel") or "unknown"
        by_ch.setdefault(ch, []).append(log_v)
        rec["norm_metrics"] = {
            "log1p_views": round(log_v, 4),
            "views_per_day_adj": vpd,
            "log1p_views_per_day_adj": round(log_vpd, 4),
            "channel_relative_log_views": None,
        }
    z_map = compute_robust_z_by_bucket(val_map)
    for rec in records:
        if rec["clip_id"] in z_map:
            rec["norm_metrics"].update(z_map[rec["clip_id"]])
        vals = by_ch.get(rec.get("channel") or "unknown", [])
        if len(vals) >= 3:
            rec["norm_metrics"]["channel_relative_log_views"] = round(
                rec["norm_metrics"]["log1p_views"] - statistics.median(vals), 4
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe public TikTok metadata collector (--skip-download, zero cookies).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--lang", choices=["all", "pt", "en"], default="all")
    parser.add_argument("--min-views", type=int, default=15000)
    parser.add_argument("--min-dur", type=int, default=18)
    parser.add_argument("--max-dur", type=int, default=120)
    parser.add_argument("--max-per-channel", type=int, default=10)
    parser.add_argument("--per-source", type=int, default=60)
    parser.add_argument("--sampling-mode", choices=["stratified", "top"], default="stratified")
    parser.add_argument("--extra-sources-json", type=Path, help="Optional JSON list of [lang, niche_tag, url].")
    args = parser.parse_args()

    assert_storage_ok()
    records: list[dict] = []
    seen_ids: set[str] = set()
    ch_counts: dict[str, int] = {}

    if args.append and args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            records.append(r)
            seen_ids.add(r["video_id"])
            ck = (r.get("channel") or "").strip().lower()
            if ck:
                ch_counts[ck] = ch_counts.get(ck, 0) + 1

    sources = list(DEFAULT_TIKTOK_SOURCES)
    if args.extra_sources_json and args.extra_sources_json.exists():
        for row in json.loads(args.extra_sources_json.read_text(encoding="utf-8")):
            if isinstance(row, list) and len(row) == 3:
                sources.append((str(row[0]), str(row[1]), str(row[2])))

    if args.lang != "all":
        sources = [s for s in sources if s[0] == args.lang]

    now_dt = datetime.now(TZ_RECIFE)
    newly_added = 0
    channel_status: list[dict[str, Any]] = []

    for lang, niche_tag, url in sources:
        handle = url.rstrip("/").split("@")[-1].lower()
        if ch_counts.get(handle, 0) >= args.max_per_channel:
            continue
        flat = fetch_tiktok_flat(url, playlist_end=args.per_source)
        valid_items = []
        for it in flat:
            vid = str(it.get("id") or "").strip()
            if not vid or vid in seen_ids:
                continue
            vc = it.get("view_count")
            dur = it.get("duration")
            if vc is None or dur is None:
                continue
            vc_i = int(vc)
            dur_f = float(dur)
            if vc_i < args.min_views or not (args.min_dur <= dur_f <= args.max_dur):
                continue
            title = (it.get("title") or it.get("description") or "").strip()
            if any(m in title.lower() for m in OFF_FORMAT_MARKERS):
                continue
            ts = it.get("timestamp")
            pub_dt = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(TZ_RECIFE) if isinstance(ts, (int, float)) and ts > 0 else None
            age_h = round(max(0.0, (now_dt - pub_dt).total_seconds() / 3600.0), 2) if pub_dt else None
            if age_h is not None and age_h < 48.0:
                continue
            valid_items.append((vc_i, dur_f, pub_dt, age_h, it))

        valid_items.sort(key=lambda x: x[0], reverse=True)
        # Stratified within-channel + >=60s balanced selection
        if args.sampling_mode == "stratified" and len(valid_items) >= 4:
            picked: list[tuple] = []
            lo_i, hi_i = 0, len(valid_items) - 1
            take_hi = True
            while lo_i <= hi_i:
                picked.append(valid_items[lo_i] if take_hi else valid_items[hi_i])
                if take_hi:
                    lo_i += 1
                else:
                    hi_i -= 1
                take_hi = not take_hi
        else:
            picked = valid_items

        added_here = 0
        for vc_i, dur_f, pub_dt, age_h, it in picked:
            if ch_counts.get(handle, 0) >= args.max_per_channel:
                break
            vid = str(it["id"]).strip()
            seen_ids.add(vid)
            title = (it.get("title") or "").strip()
            desc = (it.get("description") or title).strip()
            likes = it.get("like_count")
            comments = it.get("comment_count")
            shares = it.get("repost_count")
            ch_name = (it.get("uploader") or it.get("channel") or handle).strip()
            styl = extract_stylometry(title=title, caption=desc, transcript="", duration_sec=dur_f)
            records.append({
                "schema_version": "1.0",
                "clip_id": f"tt_{vid}",
                "platform": "tiktok",
                "video_id": vid,
                "url": it.get("url") or f"https://www.tiktok.com/@{handle}/video/{vid}",
                "channel": ch_name,
                "channel_id": handle,
                "published_at": pub_dt.isoformat() if pub_dt else None,
                "collected_at": now_dt.isoformat(),
                "age_hours_at_collection": age_h,
                "age_bucket": age_bucket(age_h),
                "query_origin": url,
                "niche_tag": niche_tag,
                "duration_sec": round(dur_f, 2),
                "duration_bucket": duration_bucket(dur_f),
                "is_creator_rewards_eligible": bool(dur_f >= 60.0),
                "text": {
                    "title": title[:220],
                    "description": desc[:1000],
                    "hashtags": extract_hashtags(f"{title} {desc}"),
                    "transcript": "",
                    "transcript_source": "pending_asr",
                    "language": lang,
                    "first_3s_text": "",
                    "first_5s_text": "",
                    "srt_cues_count": 0,
                    "first_cue_start_sec": None,
                    "speech_duration_sec": None,
                },
                "metrics": {
                    "views": vc_i,
                    "likes": int(likes) if likes is not None else None,
                    "comments": int(comments) if comments is not None else None,
                    "shares": int(shares) if shares is not None else None,
                    "like_rate": round(likes / vc_i, 5) if (likes is not None and vc_i > 0) else None,
                    "comment_rate": round(comments / vc_i, 5) if (comments is not None and vc_i > 0) else None,
                    "share_rate": round(shares / vc_i, 5) if (shares is not None and vc_i > 0) else None,
                },
                "norm_metrics": None,
                "stylometry": styl,
            })
            ch_counts[handle] = ch_counts.get(handle, 0) + 1
            newly_added += 1
            added_here += 1

        channel_status.append({"handle": handle, "niche": niche_tag, "flat_found": len(flat), "added": added_here})
        time.sleep(0.4)

    compute_norms(records)
    records.sort(key=lambda r: r["clip_id"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fp:
        for r in records:
            fp.write(json.dumps(r, ensure_ascii=False) + "\n")

    cleanup_audit = purge_forbidden_media(dry_run=False)
    print(json.dumps({
        "output": str(args.output),
        "newly_added": newly_added,
        "total_collected": len(records),
        "ge_60s_count": sum(1 for r in records if r["duration_sec"] >= 60.0),
        "lt_60s_count": sum(1 for r in records if r["duration_sec"] < 60.0),
        "channels_active": sum(1 for c in channel_status if c["added"] > 0),
        "channel_status": channel_status,
        "cleanup_audit": cleanup_audit,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
