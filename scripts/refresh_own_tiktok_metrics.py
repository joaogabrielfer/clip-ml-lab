#!/usr/bin/env python3
"""Refreshes public TikTok metrics in data/own_channel.jsonl via --skip-download (zero cookies).

Safety policy:
- Strictly read-only relative to the production archive (never modifies external clip directories).
- Uses `yt-dlp --skip-download --flat-playlist` without cookies/bypass and without downloading media.
- Preserves studio-only metrics (retention, completion_pct, saves, new_followers) when adding fresh public counts.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from storage_guard import PROJECT_ROOT, assert_storage_ok, purge_forbidden_media
from stylometry import age_bucket, compute_robust_z_by_bucket, views_per_day_adj

OWN_PATH = PROJECT_ROOT / "data" / "own_channel.jsonl"
TIKTOK_PROFILE_URL = os.environ.get("CLIP_ML_TIKTOK_PROFILE_URL", "").strip()
TZ_RECIFE = timezone(timedelta(hours=-3))


def fetch_public_tiktok_profile(url: str = TIKTOK_PROFILE_URL) -> dict[str, dict]:
    if not url:
        raise ValueError("Set CLIP_ML_TIKTOK_PROFILE_URL in .env before refreshing public TikTok metrics.")
    cmd = [
        "yt-dlp",
        "--skip-download",
        "--flat-playlist",
        "--dump-json",
        "--no-warnings",
        "--socket-timeout", "20",
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    by_id: dict[str, dict] = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        vid = str(item.get("id") or "").strip()
        if vid:
            by_id[vid] = item
    return by_id


def parse_iso_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=TZ_RECIFE)
        return dt.astimezone(TZ_RECIFE)
    except ValueError:
        return None


def attach_normalized_metrics(records: list[dict]) -> None:
    val_map: dict[str, tuple[str, float]] = {}
    for rec in records:
        lm = rec.get("latest_metrics")
        if not lm or lm.get("views") is None:
            continue
        views = lm["views"]
        age_h = lm.get("age_hours_at_obs")
        vpd = views_per_day_adj(views, age_h) if age_h is not None else float(views)
        log_v = math.log1p(views)
        log_vpd = math.log1p(vpd) if vpd is not None else log_v
        bkt = rec["production"]["duration_bucket"]
        val_map[rec["clip_id"]] = (bkt, log_vpd)

        like_rate = round(lm["likes"] / views, 4) if (lm.get("likes") is not None and views > 0) else None
        comment_rate = round(lm["comments"] / views, 5) if (lm.get("comments") is not None and views > 0) else None
        share_rate = round(lm["shares"] / views, 5) if (lm.get("shares") is not None and views > 0) else None
        save_rate = round(lm["saves"] / views, 5) if (lm.get("saves") is not None and views > 0) else None
        follow_per_1k = round((lm["new_followers"] / views) * 1000.0, 2) if (lm.get("new_followers") is not None and views > 0) else None

        rec["norm_metrics"] = {
            "log1p_views": round(log_v, 4),
            "views_per_day_adj": vpd,
            "log1p_views_per_day_adj": round(log_vpd, 4),
            "like_rate": like_rate,
            "comment_rate": comment_rate,
            "share_rate": share_rate,
            "save_rate": save_rate,
            "follow_per_1k": follow_per_1k,
        }

    z_map = compute_robust_z_by_bucket(val_map)
    for rec in records:
        cid = rec["clip_id"]
        if cid in z_map and rec.get("norm_metrics"):
            rec["norm_metrics"].update(z_map[cid])


def main() -> None:
    assert_storage_ok()
    if not OWN_PATH.exists():
        raise FileNotFoundError(f"{OWN_PATH} não encontrado; rode scripts/ingest_own_channel.py primeiro.")

    records = [json.loads(l) for l in OWN_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    before_obs = sum(1 for r in records if r.get("metrics_status") == "observed")
    before_mature = sum(
        1 for r in records
        if r.get("metrics_status") == "observed" and (r.get("latest_metrics") or {}).get("is_mature")
    )

    public_by_id = fetch_public_tiktok_profile()
    now_dt = datetime.now(TZ_RECIFE)
    now_iso = now_dt.isoformat()
    today_tag = now_dt.strftime("%Y-%m-%d")

    matched = 0
    unlocked_from_pending = 0
    for rec in records:
        if rec.get("metrics_status") == "unpublished":
            continue
        rid = str(rec.get("remote_id") or "").strip()
        if not rid or rid not in public_by_id:
            continue
        item = public_by_id[rid]
        views = item.get("view_count")
        if views is None:
            continue
        matched += 1
        was_pending = rec.get("metrics_status") == "pending"

        # Preenche published_at se ausente usando timestamp público
        pub_dt = parse_iso_dt(rec.get("published_at"))
        ts = item.get("timestamp")
        if pub_dt is None and isinstance(ts, (int, float)) and ts > 0:
            pub_dt = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(TZ_RECIFE)
            rec["published_at"] = pub_dt.isoformat()
            rec["published_hour_local"] = pub_dt.hour

        age_h = round(max(0.0, (now_dt - pub_dt).total_seconds() / 3600.0), 2) if pub_dt else None
        is_mature = bool(age_h is not None and age_h >= 24.0)

        prev_lm = rec.get("latest_metrics") or {}
        new_obs = {
            "observed_at": now_iso,
            "age_hours_at_obs": age_h,
            "age_bucket": age_bucket(age_h),
            "is_mature": is_mature,
            "is_rounded_k": False,
            "views": int(views),
            "likes": int(item["like_count"]) if item.get("like_count") is not None else prev_lm.get("likes"),
            "comments": int(item["comment_count"]) if item.get("comment_count") is not None else prev_lm.get("comments"),
            "shares": int(item["repost_count"]) if item.get("repost_count") is not None else prev_lm.get("shares"),
            # Preserva campos exclusivos do TikTok Studio quando disponíveis
            "saves": prev_lm.get("saves"),
            "avg_watch_sec": prev_lm.get("avg_watch_sec"),
            "completion_pct": prev_lm.get("completion_pct"),
            "new_followers": prev_lm.get("new_followers"),
            "source": "tiktok_public_ytdlp_flat",
        }

        hist = list(rec.get("metrics_history") or [])
        hist = [
            h for h in hist
            if not (h.get("source") == "tiktok_public_ytdlp_flat" and str(h.get("observed_at", "")).startswith(today_tag))
        ]
        hist.append({
            "observed_at": now_iso,
            "views": new_obs["views"],
            "likes": new_obs["likes"],
            "comments": new_obs["comments"],
            "shares": new_obs["shares"],
            "is_rounded_k": False,
            "source": "tiktok_public_ytdlp_flat",
        })
        rec["metrics_history"] = hist
        rec["latest_metrics"] = new_obs
        rec["metrics_status"] = "observed"
        if was_pending:
            unlocked_from_pending += 1

    attach_normalized_metrics(records)

    with open(OWN_PATH, "w", encoding="utf-8") as fp:
        for rec in records:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

    after_obs = sum(1 for r in records if r.get("metrics_status") == "observed")
    after_mature = sum(
        1 for r in records
        if r.get("metrics_status") == "observed" and (r.get("latest_metrics") or {}).get("is_mature")
    )
    after_pending = sum(1 for r in records if r.get("metrics_status") == "pending")
    cleanup_audit = purge_forbidden_media(dry_run=False)

    print(json.dumps({
        "profile_items_fetched": len(public_by_id),
        "matched_by_remote_id": matched,
        "unlocked_from_pending": unlocked_from_pending,
        "before_observed": before_obs,
        "after_observed": after_obs,
        "before_mature_ge_24h": before_mature,
        "after_mature_ge_24h": after_mature,
        "remaining_pending": after_pending,
        "cleanup_audit": cleanup_audit,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
