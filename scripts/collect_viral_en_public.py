#!/usr/bin/env python3
"""Coletor seguro de referência EN (Shorts virais de política, economia, podcast e educação)
para data/viral_en_public.jsonl — mantido estritamente separado do dataset PT-BR.

Política de segurança e armazenamento:
- Verifica disco/RAM via storage_guard antes de executar.
- Usa estritamente yt-dlp --skip-download (ZERO vídeo/áudio, ZERO cookies/bypass).
- Limpa temporários em /tmp/clip-ml-tmp/ em bloco finally + purge_forbidden_media().
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import statistics
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from storage_guard import PROJECT_ROOT, assert_storage_ok, managed_tmp_dir, purge_forbidden_media
from stylometry import (
    age_bucket,
    compute_robust_z_by_bucket,
    duration_bucket,
    extract_hashtags,
    parse_srt_or_vtt,
    views_per_day_adj,
)

OUT_PATH = PROJECT_ROOT / "data" / "viral_en_public.jsonl"
TZ_RECIFE = timezone(timedelta(hours=-3))

EN_CHANNEL_SHORTS_SOURCES: list[tuple[str, str]] = [
    # Core Pillar 1: Political commentary, debate, and policy critique (English)
    ("en_politics_debate", "https://www.youtube.com/@LastWeekTonight/shorts"),
    ("en_politics_debate", "https://www.youtube.com/@TheDailyShow/shorts"),
    ("en_politics_debate", "https://www.youtube.com/@HasanAbi/shorts"),
    ("en_politics_debate", "https://www.youtube.com/@SecularTalk/shorts"),
    ("en_politics_debate", "https://www.youtube.com/@zeteo/shorts"),
    ("en_politics_debate", "https://www.youtube.com/@NovaraMedia/shorts"),
    ("en_politics_debate", "https://www.youtube.com/@BreakingPoints/shorts"),
    # Core Pillar 2: Economics, inequality, labor, and market explainers
    ("en_econ_politics", "https://www.youtube.com/@GoodWorkMB/shorts"),
    ("en_econ_politics", "https://www.youtube.com/@garyseconomics/shorts"),
    ("en_econ_politics", "https://www.youtube.com/@RBReich/shorts"),
    ("en_econ_politics", "https://www.youtube.com/@MorePerfectUnion/shorts"),
    ("en_econ_politics", "https://www.youtube.com/@EconomicsExplained/shorts"),
    ("en_econ_politics", "https://www.youtube.com/@HowMoneyWorks/shorts"),
    ("en_econ_politics", "https://www.youtube.com/@TheEconomist/shorts"),
    ("en_econ_politics", "https://www.youtube.com/@SecondThought/shorts"),
    # Core Pillar 3: History and geopolitics storytelling (>=60s explainers)
    ("en_history_geo", "https://www.youtube.com/@RealLifeLore/shorts"),
    ("en_history_geo", "https://www.youtube.com/@Knowledgia/shorts"),
    # Core Pillar 4: Long-form podcast interview cuts
    ("en_podcast_cuts", "https://www.youtube.com/@TheDiaryOfACEO/shorts"),
    ("en_podcast_cuts", "https://www.youtube.com/@lexfridman/shorts"),
    # Adjacent Pillar (<40% cap): High-retention analytical explainers
    ("en_edu_explainer", "https://www.youtube.com/@veritasium/shorts"),
    ("en_edu_explainer", "https://www.youtube.com/@johnnyharris/shorts"),
    ("en_edu_explainer", "https://www.youtube.com/@Vox/shorts"),
    ("en_edu_explainer", "https://www.youtube.com/@kurzgesagt/shorts"),
    ("en_edu_explainer", "https://www.youtube.com/@CleoAbram/shorts"),
]

EN_OFF_FORMAT_TITLE_MARKERS = (
    "live now",
    "livestream",
    "going live",
    "giveaway",
    "merch drop",
    "unboxing",
    "dog's food",
    "dog’s food",
)


def is_en_off_format(title: str) -> bool:
    tl = (title or "").lower()
    return any(m in tl for m in EN_OFF_FORMAT_TITLE_MARKERS)

EN_FILLER_STARTS = {"so", "well", "um", "uh", "okay", "ok", "look", "basically", "actually", "hey", "guys", "alright"}
EN_CONTRAST_MARKERS = [" vs ", " versus ", " but ", " or ", " not ", " never ", " instead ", " while ", " yet "]
EN_MONEY_RE = re.compile(r"(?:\$|usd|dollars?|millions?|billions?|trillions?|taxes?|wages?|rent|debt)", re.I)
EN_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")


def extract_en_stylometry(title: str, description: str, transcript: str, duration_sec: float, first_5s_text: str) -> dict[str, Any]:
    t_words = WORD_RE.findall(title or "")
    caps = sum(1 for c in (title or "") if c.isupper())
    alpha = sum(1 for c in (title or "") if c.isalpha())
    title_l = f" {(title or '').lower()} "
    has_tr = bool(transcript and len(transcript.split()) >= 15)
    tr_words = WORD_RE.findall(transcript or "")
    f5_words = WORD_RE.findall(first_5s_text or "")
    first_w = f5_words[0].lower() if f5_words else (tr_words[0].lower() if tr_words else "")
    return {
        "has_transcript": has_tr,
        "title_word_count": len(t_words),
        "title_char_len": len((title or "").strip()),
        "title_all_caps_ratio": round(caps / alpha, 3) if alpha > 0 else 0.0,
        "title_has_question": "?" in (title or ""),
        "title_has_contrast_marker": any(m in title_l for m in EN_CONTRAST_MARKERS),
        "title_has_number": bool(EN_NUM_RE.search(title or "")),
        "title_has_money_ref": bool(EN_MONEY_RE.search(title or "")),
        "hashtag_count": len(extract_hashtags(f"{title} {description}")),
        "word_count": len(tr_words) if has_tr else None,
        "words_per_sec": round(len(tr_words) / duration_sec, 3) if (has_tr and duration_sec > 0) else None,
        "first_5s_word_count": len(f5_words) if has_tr else None,
        "starts_with_filler": (first_w in EN_FILLER_STARTS) if has_tr else None,
        "has_question_first_5s": ("?" in (first_5s_text or "")) if has_tr else None,
        "has_number_first_5s": bool(EN_NUM_RE.search(first_5s_text or "")) if has_tr else None,
    }


def run_ytdlp_flat(target_url: str, playlist_end: int = 50) -> list[dict]:
    cmd = [
        "yt-dlp",
        "--flat-playlist",
        "--playlist-end", str(playlist_end),
        "--dump-json",
        "--no-warnings",
        "--socket-timeout", "15",
        target_url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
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


def fetch_en_metadata_and_subs(video_id: str, work_dir: Path, try_subs: bool = True) -> tuple[dict | None, str | None, str | None, bool]:
    url = f"https://www.youtube.com/watch?v={video_id}"
    out_tmpl = str(work_dir / f"{video_id}.%(ext)s")
    cmd = [
        "yt-dlp",
        "--skip-download",
        "--write-info-json",
        "--no-warnings",
        "--no-playlist",
        "--socket-timeout", "15",
        "-o", out_tmpl,
    ]
    if try_subs:
        cmd.extend(["--write-subs", "--write-auto-subs", "--sub-langs", "en", "--sub-format", "vtt/srt/best", "--ignore-errors"])
    cmd.append(url)

    hit_429 = False
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if "HTTP Error 429" in ((proc.stderr or "") + "\n" + (proc.stdout or "")):
            hit_429 = True
    except subprocess.TimeoutExpired:
        return None, None, None, False

    info_path = work_dir / f"{video_id}.info.json"
    if not info_path.exists():
        return None, None, None, hit_429
    try:
        info = json.loads(info_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None, None, None, hit_429

    sub_files = sorted(glob.glob(str(work_dir / f"{video_id}.*.vtt"))) + sorted(glob.glob(str(work_dir / f"{video_id}.*.srt")))
    sub_text = Path(sub_files[0]).read_text(encoding="utf-8", errors="replace") if sub_files else None
    sub_source = "yt_sub_en" if sub_text else ("pending_rate_limit" if (not try_subs or hit_429) else "unavailable")

    for f in glob.glob(str(work_dir / f"{video_id}.*")):
        try:
            Path(f).unlink()
        except OSError:
            pass
    return info, sub_text, sub_source, hit_429


def parse_upload_date(info: dict) -> datetime | None:
    ts = info.get("timestamp") or info.get("release_timestamp")
    if isinstance(ts, (int, float)) and ts > 0:
        return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(TZ_RECIFE)
    ud = str(info.get("upload_date") or "")
    if len(ud) == 8 and ud.isdigit():
        return datetime(int(ud[:4]), int(ud[4:6]), int(ud[6:8]), 12, 0, tzinfo=TZ_RECIFE)
    return None


def compute_norms(records: list[dict]) -> None:
    val_map: dict[str, tuple[str, float]] = {}
    by_ch: dict[str, list[float]] = {}
    for rec in records:
        views = rec["metrics"]["views"]
        age_h = rec.get("age_hours_at_collection")
        vpd = views_per_day_adj(views, age_h) if age_h is not None else float(views)
        log_v = math.log1p(views)
        log_vpd = math.log1p(vpd) if vpd is not None else log_v
        val_map[rec["clip_id"]] = (rec["duration_bucket"], log_vpd)
        ch_id = rec.get("channel_id") or rec.get("channel") or "unknown"
        by_ch.setdefault(ch_id, []).append(log_v)
        subs = rec.get("channel_subscribers")
        v2s = round(views / max(subs, 1000), 4) if (subs is not None and subs > 0) else None
        rec["norm_metrics"] = {
            "log1p_views": round(log_v, 4),
            "views_per_day_adj": vpd,
            "log1p_views_per_day_adj": round(log_vpd, 4),
            "view_to_sub_ratio": v2s,
            "channel_relative_log_views": None,
        }
    z_map = compute_robust_z_by_bucket(val_map)
    for rec in records:
        if rec["clip_id"] in z_map:
            rec["norm_metrics"].update(z_map[rec["clip_id"]])
        ch_id = rec.get("channel_id") or rec.get("channel") or "unknown"
        vals = by_ch.get(ch_id, [])
        if len(vals) >= 3:
            rec["norm_metrics"]["channel_relative_log_views"] = round(
                rec["norm_metrics"]["log1p_views"] - statistics.median(vals), 4
            )


def save_records(records: list[dict]) -> None:
    compute_norms(records)
    records.sort(key=lambda r: r["clip_id"])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fp:
        for r in records:
            fp.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Coletor seguro de Shorts virais em inglês (referência separada).")
    parser.add_argument("--target", type=int, default=48)
    parser.add_argument("--min-views", type=int, default=150000)
    parser.add_argument("--min-dur", type=int, default=15)
    parser.add_argument("--max-dur", type=int, default=120)
    parser.add_argument("--max-per-channel", type=int, default=5)
    parser.add_argument("--per-source", type=int, default=50)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--skip-subs", action="store_true")
    parser.add_argument("--backfill-subs", action="store_true")
    parser.add_argument("--backfill-limit", type=int, default=0)
    parser.add_argument("--max-new", type=int, default=0)
    parser.add_argument("--sleep-subs", type=float, default=2.2)
    parser.add_argument("--niches", type=str, default="",
                        help="Optional comma-separated niche_tag filter for targeted collection passes.")
    args = parser.parse_args()

    assert_storage_ok()
    records: list[dict] = []
    seen_ids: set[str] = set()
    ch_counts: dict[str, int] = {}

    if args.append and OUT_PATH.exists():
        for line in OUT_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            records.append(r)
            seen_ids.add(r["video_id"])
            ck = (r.get("channel") or "").strip().lower()
            if ck:
                ch_counts[ck] = ch_counts.get(ck, 0) + 1

    consecutive_429 = 0
    subs_disabled = args.skip_subs
    backfilled = 0

    if args.backfill_subs and not subs_disabled and records:
        bf_attempts = 0
        with managed_tmp_dir("viral-en-backfill") as work_dir:
            for rec in records:
                if subs_disabled:
                    break
                if args.backfill_limit > 0 and bf_attempts >= args.backfill_limit:
                    break
                if rec["stylometry"].get("has_transcript") or rec["text"].get("transcript_source") == "unavailable":
                    continue
                bf_attempts += 1
                _, sub_text, sub_src, hit_429 = fetch_en_metadata_and_subs(rec["video_id"], work_dir, try_subs=True)
                if hit_429:
                    consecutive_429 += 1
                    time.sleep(5.0 * consecutive_429)
                    if consecutive_429 >= 3:
                        subs_disabled = True
                elif sub_text:
                    consecutive_429 = 0
                    parsed = parse_srt_or_vtt(sub_text)
                    if len(parsed["transcript"].split()) >= 15:
                        rec["text"].update({
                            "transcript": parsed["transcript"],
                            "transcript_source": sub_src,
                            "first_3s_text": parsed["first_3s_text"],
                            "first_5s_text": parsed["first_5s_text"],
                        })
                        rec["stylometry"] = extract_en_stylometry(
                            rec["text"]["title"], rec["text"]["description"],
                            parsed["transcript"], rec["duration_sec"], parsed["first_5s_text"],
                        )
                        backfilled += 1
                else:
                    rec["text"]["transcript_source"] = sub_src or "unavailable"
                time.sleep(args.sleep_subs)
        save_records(records)

    allowed_niches = {n.strip() for n in args.niches.split(",") if n.strip()}
    candidates: list[dict] = []
    for niche_tag, url in EN_CHANNEL_SHORTS_SOURCES:
        if allowed_niches and niche_tag not in allowed_niches:
            continue
        for it in run_ytdlp_flat(url, playlist_end=args.per_source):
            vid = it.get("id")
            if not vid or vid in seen_ids or len(vid) != 11:
                continue
            if is_en_off_format(it.get("title") or ""):
                continue
            vc_raw = it.get("view_count")
            dur = it.get("duration")
            vc_int: int | None = None
            if vc_raw is not None:
                try:
                    vc_int = int(vc_raw)
                except (TypeError, ValueError):
                    vc_int = None
                if vc_int is not None and vc_int < args.min_views:
                    continue
            if dur is not None and not (args.min_dur <= float(dur) <= args.max_dur):
                continue
            seen_ids.add(vid)
            candidates.append({
                "video_id": vid,
                "niche_tag": niche_tag,
                "query_origin": url,
                "flat_views": vc_int,
                "flat_duration": float(dur) if dur is not None else None,
                "flat_channel": it.get("channel") or it.get("uploader") or url.split("@")[-1].split("/")[0],
            })
        time.sleep(0.15)

    by_origin: dict[str, list[dict]] = {}
    for c in candidates:
        by_origin.setdefault(c["query_origin"], []).append(c)
    for lst in by_origin.values():
        lst.sort(key=lambda x: (x["flat_views"] is not None, x["flat_views"] or 0), reverse=True)

    prio = {u: i for i, (_, u) in enumerate(EN_CHANNEL_SHORTS_SOURCES)}
    ordered: list[dict] = []
    keys = sorted(by_origin.keys(), key=lambda k: prio.get(k, 999))
    idx = 0
    while True:
        added = False
        for k in keys:
            if idx < len(by_origin[k]):
                ordered.append(by_origin[k][idx])
                added = True
        if not added:
            break
        idx += 1

    now_dt = datetime.now(TZ_RECIFE)
    newly_added = 0
    with managed_tmp_dir("viral-en-collect") as work_dir:
        for cand in ordered:
            if len(records) >= args.target:
                break
            if args.max_new > 0 and newly_added >= args.max_new:
                break
            ch_pre = (cand.get("flat_channel") or "").strip().lower()
            if ch_pre and ch_counts.get(ch_pre, 0) >= args.max_per_channel:
                continue
            info, sub_text, sub_src, hit_429 = fetch_en_metadata_and_subs(cand["video_id"], work_dir, try_subs=not subs_disabled)
            if hit_429:
                consecutive_429 += 1
                if consecutive_429 >= 3:
                    subs_disabled = True
            if not info:
                continue
            dur_raw = info.get("duration") or cand.get("flat_duration")
            if dur_raw is None or not (args.min_dur <= float(dur_raw) <= args.max_dur):
                continue
            dur = float(dur_raw)
            pub_dt = parse_upload_date(info)
            age_h = round(max(0.0, (now_dt - pub_dt).total_seconds() / 3600.0), 2) if pub_dt else None
            if age_h is not None and age_h < 48.0:
                continue
            ch_name = info.get("channel") or info.get("uploader") or cand["flat_channel"]
            ck = ch_name.strip().lower()
            if ch_counts.get(ck, 0) >= args.max_per_channel:
                continue
            views = int(info.get("view_count") or cand.get("flat_views") or 0)
            if views < args.min_views:
                continue
            parsed = parse_srt_or_vtt(sub_text) if sub_text else {"transcript": "", "first_3s_text": "", "first_5s_text": ""}
            title = (info.get("title") or "").strip()
            desc = (info.get("description") or "").strip()
            likes = info.get("like_count")
            comments = info.get("comment_count")
            subs = info.get("channel_follower_count")

            records.append({
                "schema_version": "1.0",
                "clip_id": f"yt_en_{cand['video_id']}",
                "platform": "youtube_shorts",
                "video_id": cand["video_id"],
                "url": f"https://www.youtube.com/shorts/{cand['video_id']}",
                "channel": ch_name,
                "channel_id": info.get("channel_id"),
                "channel_subscribers": int(subs) if subs is not None else None,
                "published_at": pub_dt.isoformat() if pub_dt else None,
                "collected_at": now_dt.isoformat(),
                "age_hours_at_collection": age_h,
                "age_bucket": age_bucket(age_h),
                "query_origin": cand["query_origin"],
                "niche_tag": cand["niche_tag"],
                "duration_sec": round(dur, 2),
                "duration_bucket": duration_bucket(dur),
                "is_creator_rewards_eligible": bool(dur >= 60.0),
                "text": {
                    "title": title,
                    "description": desc[:800],
                    "hashtags": extract_hashtags(f"{title} {desc}"),
                    "transcript": parsed["transcript"],
                    "transcript_source": sub_src,
                    "language": info.get("language") or "en",
                    "first_3s_text": parsed["first_3s_text"],
                    "first_5s_text": parsed["first_5s_text"],
                },
                "metrics": {
                    "views": views,
                    "likes": int(likes) if likes is not None else None,
                    "comments": int(comments) if comments is not None else None,
                    "like_rate": round(likes / views, 5) if (likes is not None and views > 0) else None,
                    "comment_rate": round(comments / views, 5) if (comments is not None and views > 0) else None,
                },
                "norm_metrics": None,
                "stylometry": extract_en_stylometry(title, desc, parsed["transcript"], dur, parsed["first_5s_text"]),
            })
            ch_counts[ck] = ch_counts.get(ck, 0) + 1
            newly_added += 1
            if newly_added % 5 == 0:
                save_records(records)
                print(f"[en-progress] +{newly_added} (total={len(records)}, ch={ch_name}, views={views:,})", flush=True)
            time.sleep(0.35 if subs_disabled else args.sleep_subs)

    save_records(records)
    cleanup_audit = purge_forbidden_media(dry_run=False)
    print(json.dumps({
        "output": str(OUT_PATH),
        "backfilled_subs": backfilled,
        "newly_added": newly_added,
        "total_collected": len(records),
        "with_transcript": sum(1 for r in records if r["stylometry"].get("has_transcript")),
        "unique_channels": len(ch_counts),
        "views_min_median_max": (
            [
                min(r["metrics"]["views"] for r in records),
                int(statistics.median(r["metrics"]["views"] for r in records)),
                max(r["metrics"]["views"] for r in records),
            ]
            if records else []
        ),
        "cleanup_audit": cleanup_audit,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
