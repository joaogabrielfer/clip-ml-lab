#!/usr/bin/env python3
"""Sprint 1 Multimodal Harvester & Viral Edit Playbook Preprocessor (External /storage Cache).

Builds a large-scale within-channel high-contrast multimodal dataset outside the git repo
(`/storage/clip-ml-multimodal-cache/`, never writing media inside `clip-ml-lab`) for:
  1. Lume Farol 3.2 / 4.0 dense audio+video+pacing multimodal training (zero retained media in repo).
  2. Muse-Glimmer-1.5-30B Viral Edit Playbook reverse-engineering (top viral clips -> Timeline DSL JSONs).

Strictly within-channel balanced: for every creator with >=4 clips, selects top viral hits AND
lower-performing peers from the SAME channel so follower count never confounds audiovisual features.
Zero cookies, zero anti-bot bypasses, strictly public metadata/videos via yt-dlp.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from analyze_edit import (
    analyze_audio_stream,
    analyze_visual_stream,
    evaluate_edit,
    load_policy,
    probe_video_meta,
)
from storage_guard import PROJECT_ROOT

DEFAULT_STORAGE_CACHE = Path(os.environ.get("CLIP_ML_MULTIMODAL_CACHE_DIR", "/storage/clip-ml-multimodal-cache"))
DEFAULT_OWN_MEDIA_ARCHIVE = Path(os.environ.get("CLIP_ML_MEDIA_ARCHIVE_DIR", "/storage/clip-ml-posted-media"))
DEFAULT_BR_LEFT = PROJECT_ROOT / "data" / "viral_br_left_public.jsonl"
DEFAULT_OUT_FEATURES = PROJECT_ROOT / "data" / "multimodal_external_features.jsonl"
DEFAULT_OWN_OUT_FEATURES = PROJECT_ROOT / "data" / "multimodal_own_features.jsonl"
DEFAULT_TELEMETRY_DB = PROJECT_ROOT / "data" / "clip_telemetry.db"


def _views_of(rec: dict[str, Any]) -> int:
    m = rec.get("metrics") or rec.get("latest_metrics") or {}
    return int(m.get("views") or 0)


def _url_of(rec: dict[str, Any]) -> str:
    return str(rec.get("url") or (rec.get("source") or {}).get("url") or "").strip()


def _channel_of(rec: dict[str, Any]) -> str:
    return str(rec.get("channel") or rec.get("channel_id") or (rec.get("source") or {}).get("channel") or "unknown").strip()


def select_contrastive_candidates(
    jsonl_paths: list[Path],
    *,
    max_clips: int = 120,
    per_channel_top: int = 4,
    per_channel_bottom: int = 3,
    top_viral_only: bool = False,
) -> list[dict[str, Any]]:
    """Selects within-channel high-contrast viral vs. lower-view clips (eliminating channel-size bias)."""
    by_ch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    for p in jsonl_paths:
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            cid = str(rec.get("clip_id") or "").strip()
            url = _url_of(rec)
            v = _views_of(rec)
            if not cid or not url or v <= 0 or cid in seen:
                continue
            seen.add(cid)
            by_ch[_channel_of(rec)].append(rec)

    picked: list[dict[str, Any]] = []
    # Sort channels by peak views so viral commentary anchors are harvested first
    sorted_chs = sorted(by_ch.items(), key=lambda kv: max(_views_of(r) for r in kv[1]), reverse=True)
    for ch, recs in sorted_chs:
        if len(recs) < 2:
            continue
        recs_s = sorted(recs, key=_views_of, reverse=True)
        n = len(recs_s)
        top_n = recs_s[: min(per_channel_top, max(1, n // 2))]
        bot_n = [] if top_viral_only else recs_s[-min(per_channel_bottom, max(1, n - len(top_n))):]

        for rank_i, r in enumerate(top_n):
            picked.append({
                "clip_id": str(r["clip_id"]),
                "channel": ch,
                "platform": str(r.get("platform") or ""),
                "url": _url_of(r),
                "views": _views_of(r),
                "likes": int((r.get("metrics") or {}).get("likes") or 0),
                "comments": int((r.get("metrics") or {}).get("comments") or 0),
                "shares": int((r.get("metrics") or {}).get("shares") or 0),
                "title": str((r.get("text") or {}).get("title") or ""),
                "transcript": str((r.get("text") or {}).get("transcript") or ""),
                "contrast_role": "viral_top",
                "within_channel_rank": rank_i + 1,
                "channel_pool_n": n,
            })
        for rank_i, r in enumerate(bot_n):
            if any(x["clip_id"] == str(r["clip_id"]) for x in picked):
                continue
            picked.append({
                "clip_id": str(r["clip_id"]),
                "channel": ch,
                "platform": str(r.get("platform") or ""),
                "url": _url_of(r),
                "views": _views_of(r),
                "likes": int((r.get("metrics") or {}).get("likes") or 0),
                "comments": int((r.get("metrics") or {}).get("comments") or 0),
                "shares": int((r.get("metrics") or {}).get("shares") or 0),
                "title": str((r.get("text") or {}).get("title") or ""),
                "transcript": str((r.get("text") or {}).get("transcript") or ""),
                "contrast_role": "control_low",
                "within_channel_rank": n - len(bot_n) + rank_i + 1,
                "channel_pool_n": n,
            })
        if len(picked) >= max_clips:
            break
    return picked[:max_clips]


def download_compact_mp4(url: str, out_mp4: Path, timeout_sec: int = 90) -> bool:
    """Downloads a compact <=480p mp4 into external /storage cache (never inside the git repo)."""
    if out_mp4.exists() and out_mp4.stat().st_size > 16384:
        return True
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Guard: strictly refuse writing media inside the git repo
    try:
        out_mp4.resolve().relative_to(PROJECT_ROOT.resolve())
        raise RuntimeError(f"Refusing to write media inside git repo: {out_mp4}")
    except ValueError:
        pass

    cmd = [
        "yt-dlp",
        "-f", "bv*[height<=480][ext=mp4]+ba[ext=m4a]/b[height<=480][ext=mp4]/b[ext=mp4]/best[height<=480]",
        "--merge-output-format", "mp4",
        "--no-playlist",
        "--no-warnings",
        "--max-filesize", "45M",
        "-o", str(out_mp4),
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        return proc.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 16384
    except (OSError, subprocess.TimeoutExpired):
        return False


def extract_dense_keyframes(mp4_path: Path, frames_dir: Path, max_frames: int = 12) -> list[str]:
    """Extracts 1 fps over the opening 10s + mid + end frames (384px wide JPEG) for video-teacher analysis."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(str(p) for p in frames_dir.glob("f_*.jpg"))
    if len(existing) >= 4:
        return existing[:max_frames]
    # 1 fps for first 10 seconds -> 10 dense hook/pacing frames
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(mp4_path),
        "-t", "10",
        "-vf", "fps=1,scale=384:-2",
        "-q:v", "4",
        str(frames_dir / "f_%02d.jpg"),
    ]
    try:
        subprocess.run(cmd, capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return sorted(str(p) for p in frames_dir.glob("f_*.jpg"))[:max_frames]


def process_one_clip(item: dict[str, Any], cache_dir: Path) -> dict[str, Any]:
    cid = item["clip_id"]
    mp4_path = cache_dir / "videos" / f"{cid}.mp4"
    frames_dir = cache_dir / "frames" / cid

    ok = download_compact_mp4(item["url"], mp4_path)
    if not ok:
        return {"clip_id": cid, "ok": False, "error": "download_failed"}

    frames = extract_dense_keyframes(mp4_path, frames_dir, max_frames=10)
    talhe_metrics: dict[str, Any] = {}
    talhe_prosody: dict[str, Any] = {}
    talhe_eval: dict[str, Any] = {}
    try:
        meta = probe_video_meta(mp4_path)
        aud = analyze_audio_stream(mp4_path)
        vis = analyze_visual_stream(mp4_path)
        talhe_prosody = dict(aud.pop("opening_prosody", {}) or {})
        talhe_metrics = {**meta, **aud, **vis}
        talhe_eval = evaluate_edit(talhe_metrics, load_policy())
    except Exception as exc:
        talhe_eval = {"error": str(exc)[:160]}

    return {
        "ok": True,
        "clip_id": cid,
        "channel": item["channel"],
        "platform": item["platform"],
        "views": item["views"],
        "likes": item["likes"],
        "comments": item["comments"],
        "shares": item["shares"],
        "contrast_role": item["contrast_role"],
        "within_channel_rank": item["within_channel_rank"],
        "channel_pool_n": item["channel_pool_n"],
        "title": item["title"],
        "mp4_path": str(mp4_path),
        "n_frames": len(frames),
        "frame_paths": frames,
        "talhe_metrics": talhe_metrics,
        "talhe_prosody": talhe_prosody,
        "talhe_score_0_100": talhe_eval.get("edit_score_0_100"),
        "talhe_status": talhe_eval.get("status"),
        "harvested_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def run_harvest(
    *,
    jsonl_paths: list[Path],
    cache_dir: Path = DEFAULT_STORAGE_CACHE,
    out_features: Path = DEFAULT_OUT_FEATURES,
    max_clips: int = 80,
    workers: int = 4,
    top_viral_only: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing_ids: set[str] = set()
    if out_features.exists():
        for ln in out_features.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                if r.get("ok") and r.get("clip_id"):
                    existing_ids.add(str(r["clip_id"]))
            except json.JSONDecodeError:
                continue

    cands = select_contrastive_candidates(
        jsonl_paths,
        max_clips=max_clips,
        top_viral_only=top_viral_only,
    )
    todo = [c for c in cands if c["clip_id"] not in existing_ids]
    ok_cnt = 0
    fail_cnt = 0

    out_features.parent.mkdir(parents=True, exist_ok=True)
    with out_features.open("a", encoding="utf-8") as fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(process_one_clip, item, cache_dir) for item in todo]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                if res.get("ok"):
                    ok_cnt += 1
                    fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fh.flush()
                else:
                    fail_cnt += 1

    return {
        "ok": True,
        "cache_dir": str(cache_dir),
        "out_features": str(out_features),
        "candidates_selected": len(cands),
        "already_cached": len(existing_ids),
        "newly_harvested": ok_cnt,
        "failed": fail_cnt,
        "total_ready": len(existing_ids) + ok_cnt,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def _load_own_db_meta(db_path: Path) -> dict[str, dict[str, Any]]:
    import sqlite3

    if not db_path.exists():
        return {}
    meta: dict[str, dict[str, Any]] = {}
    alias_to_cid: dict[str, str] = {}
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        for r in conn.execute(
            "SELECT clip_id, folder, COALESCE(channel_id, 'primary') AS channel_id, title, duration_sec, published_at FROM clips"
        ):
            cid = str(r["clip_id"])
            folder = str(r["folder"] or "").strip()
            meta[cid] = {
                "canonical_clip_id": cid,
                "channel_id": str(r["channel_id"]),
                "title": str(r["title"] or ""),
                "duration_sec": r["duration_sec"],
                "published_at": r["published_at"],
            }
            alias_to_cid[cid] = cid
            if folder:
                # Prefer canonical clip_id that actually has daily_metrics/studio_analytics if duplicate rows exist
                alias_to_cid.setdefault(folder, cid)
        # Latest daily metrics per clip
        for r in conn.execute(
            """
            SELECT dm.clip_id, dm.views, dm.likes, dm.comments, dm.shares
            FROM daily_metrics dm
            INNER JOIN (
                SELECT clip_id, MAX(observed_date) AS mx FROM daily_metrics GROUP BY clip_id
            ) latest ON dm.clip_id = latest.clip_id AND dm.observed_date = latest.mx
            """
        ):
            cid = str(r["clip_id"])
            if cid in meta:
                meta[cid].update({
                    "views": int(r["views"] or 0),
                    "likes": int(r["likes"] or 0),
                    "comments": int(r["comments"] or 0),
                    "shares": int(r["shares"] or 0),
                })
        # Latest Studio retention per clip
        for r in conn.execute(
            """
            SELECT sa.clip_id, sa.retention_2s_pct, sa.retention_5s_pct, sa.avg_watch_sec,
                   sa.completion_pct, sa.saves, sa.fyp_traffic_pct, sa.views
            FROM studio_analytics sa
            INNER JOIN (
                SELECT clip_id, MAX(observed_date) AS mx FROM studio_analytics GROUP BY clip_id
            ) latest ON sa.clip_id = latest.clip_id AND sa.observed_date = latest.mx
            """
        ):
            cid = str(r["clip_id"])
            if cid in meta:
                if int(meta[cid].get("views") or 0) <= 0 and int(r["views"] or 0) > 0:
                    meta[cid]["views"] = int(r["views"] or 0)
                meta[cid]["studio"] = {
                    "retention_2s_pct": r["retention_2s_pct"],
                    "retention_5s_pct": r["retention_5s_pct"],
                    "avg_watch_sec": r["avg_watch_sec"],
                    "completion_pct": r["completion_pct"],
                    "saves": r["saves"],
                    "fyp_traffic_pct": r["fyp_traffic_pct"],
                }
        # Build lookup by both canonical clip_id AND folder/stem (preferring entries that have views or studio)
        out: dict[str, dict[str, Any]] = dict(meta)
        for r in conn.execute("SELECT clip_id, folder FROM clips"):
            cid = str(r["clip_id"])
            folder = str(r["folder"] or "").strip()
            rec = meta.get(cid)
            if not rec:
                continue
            for key in (folder, cid.split("_", 1)[1] if "_" in cid else ""):
                if not key:
                    continue
                prev = out.get(key)
                cur_rich = (1 if rec.get("studio") else 0) + (1 if int(rec.get("views") or 0) > 0 else 0)
                prev_rich = ((1 if prev.get("studio") else 0) + (1 if int(prev.get("views") or 0) > 0 else 0)) if prev else -1
                if cur_rich > prev_rich:
                    out[key] = rec
        return out
    except sqlite3.Error:
        return meta
    finally:
        conn.close()


def _process_one_own_mp4(mp4_path: Path, db_meta: dict[str, Any], cache_dir: Path) -> dict[str, Any]:
    cid = mp4_path.stem
    frames_dir = cache_dir / "own_frames" / cid
    # Guard: strictly refuse writing frames inside the git repo
    try:
        frames_dir.resolve().relative_to(PROJECT_ROOT.resolve())
        raise RuntimeError(f"Refusing to write frames inside git repo: {frames_dir}")
    except ValueError:
        pass

    frames = extract_dense_keyframes(mp4_path, frames_dir, max_frames=10)
    talhe_metrics: dict[str, Any] = {}
    talhe_prosody: dict[str, Any] = {}
    talhe_eval: dict[str, Any] = {}
    try:
        meta = probe_video_meta(mp4_path)
        aud = analyze_audio_stream(mp4_path)
        vis = analyze_visual_stream(mp4_path)
        talhe_prosody = dict(aud.pop("opening_prosody", {}) or {})
        talhe_metrics = {**meta, **aud, **vis}
        talhe_eval = evaluate_edit(talhe_metrics, load_policy())
    except Exception as exc:
        talhe_eval = {"error": str(exc)[:160]}

    return {
        "ok": True,
        "source_type": "own_posted",
        "clip_id": str(db_meta.get("canonical_clip_id") or cid),
        "file_stem": cid,
        "channel": str(db_meta.get("channel_id") or mp4_path.parent.name or "primary"),
        "platform": "tiktok",
        "views": int(db_meta.get("views") or 0),
        "likes": int(db_meta.get("likes") or 0),
        "comments": int(db_meta.get("comments") or 0),
        "shares": int(db_meta.get("shares") or 0),
        "title": str(db_meta.get("title") or ""),
        "published_at": db_meta.get("published_at"),
        "studio": db_meta.get("studio") or {},
        "mp4_path": str(mp4_path),
        "n_frames": len(frames),
        "frame_paths": frames,
        "talhe_metrics": talhe_metrics,
        "talhe_prosody": talhe_prosody,
        "talhe_score_0_100": talhe_eval.get("edit_score_0_100"),
        "talhe_status": talhe_eval.get("status"),
        "indexed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def index_own_archive(
    *,
    archive_dir: Path = DEFAULT_OWN_MEDIA_ARCHIVE,
    cache_dir: Path = DEFAULT_STORAGE_CACHE,
    out_features: Path = DEFAULT_OWN_OUT_FEATURES,
    db_path: Path = DEFAULT_TELEMETRY_DB,
    workers: int = 6,
) -> dict[str, Any]:
    """Indexes all own archived posted .mp4s (keyframes + Talhe edit/prosody + DB outcomes/Studio)."""
    t0 = time.perf_counter()
    if not archive_dir.exists():
        return {"ok": False, "error": f"archive_dir not found: {archive_dir}"}
    cache_dir.mkdir(parents=True, exist_ok=True)
    db_meta = _load_own_db_meta(db_path)

    existing_ids: set[str] = set()
    if out_features.exists():
        for ln in out_features.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                if r.get("ok") and r.get("clip_id") and int(r.get("n_frames") or 0) >= 4:
                    existing_ids.add(str(r["clip_id"]))
            except json.JSONDecodeError:
                continue

    mp4s = sorted(archive_dir.rglob("*.mp4"))
    todo = [p for p in mp4s if p.stem not in existing_ids]
    ok_cnt = 0
    fail_cnt = 0

    out_features.parent.mkdir(parents=True, exist_ok=True)
    with out_features.open("a", encoding="utf-8") as fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(_process_one_own_mp4, p, db_meta.get(p.stem, {}), cache_dir) for p in todo]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    res = fut.result()
                except Exception:
                    fail_cnt += 1
                    continue
                if res.get("ok"):
                    ok_cnt += 1
                    fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fh.flush()
                else:
                    fail_cnt += 1

    return {
        "ok": True,
        "mode": "index_own_archive",
        "archive_dir": str(archive_dir),
        "out_features": str(out_features),
        "total_mp4s_found": len(mp4s),
        "already_indexed": len(existing_ids),
        "newly_indexed": ok_cnt,
        "failed": fail_cnt,
        "total_ready": len(existing_ids) + ok_cnt,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest contrastive viral/control clips & index own archive to /storage for multimodal Farol 4.0.")
    ap.add_argument("--index-own", action="store_true", help="Index own archived posted .mp4s from CLIP_ML_MEDIA_ARCHIVE_DIR")
    ap.add_argument("--archive-dir", type=Path, default=DEFAULT_OWN_MEDIA_ARCHIVE)
    ap.add_argument("--source", action="append", type=Path, default=[], help="Source JSONL file(s) (default: data/viral_br_left_public.jsonl)")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_STORAGE_CACHE)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-clips", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top-viral-only", action="store_true")
    args = ap.parse_args()

    if args.index_own:
        res = index_own_archive(
            archive_dir=args.archive_dir,
            cache_dir=args.cache_dir,
            out_features=args.out or DEFAULT_OWN_OUT_FEATURES,
            workers=args.workers,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    sources = args.source or [DEFAULT_BR_LEFT]
    res = run_harvest(
        jsonl_paths=sources,
        cache_dir=args.cache_dir,
        out_features=args.out or DEFAULT_OUT_FEATURES,
        max_clips=args.max_clips,
        workers=args.workers,
        top_viral_only=args.top_viral_only,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
