#!/usr/bin/env python3
"""Lightweight SQLite telemetry database (`data/clip_telemetry.db`) for daily view/comment trajectories & 1d/1w calibration.

Built on Python stdlib `sqlite3` (zero external dependencies, gitignored locally under `data/`).
Stores three normalized tables:
  1. `clips`: immutable clip metadata, source lane (`timely_news` | `personal_catalog` | `debate_podcast`),
     duration bucket, and acoustic/stylometric summary fields.
  2. `daily_metrics`: one row per `(clip_id, observed_date)` capturing daily views, likes, comments,
     shares, age_hours, and optional studio retention fields so growth curves (`1d -> 3d -> 7d -> 30d`)
     are preserved cleanly.
  3. `predictions`: pre-publication scores per `(clip_id, model_version)` plus locked `1d` (`>=24h`)
     and `1w` (`>=168h`) actual outcomes and residual errors for `v2.1` / `v2.2` retraining.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from storage_guard import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "clip_telemetry.db"
OWN_JSONL = DATA_DIR / "own_channel.jsonl"
CAL_LOG_JSONL = DATA_DIR / "prediction_calibration_log.jsonl"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS clips (
    clip_id TEXT PRIMARY KEY,
    folder TEXT,
    remote_id TEXT,
    remote_url TEXT,
    platform TEXT DEFAULT 'tiktok',
    source_group TEXT,
    source_lane TEXT,
    title TEXT,
    duration_sec REAL,
    duration_bucket TEXT,
    published_at TEXT,
    has_transcript INTEGER DEFAULT 0,
    comment_spark_proxy REAL,
    opening_3s_silence_ratio REAL,
    opening_energy_boost_db REAL,
    energy_dynamic_range_db REAL,
    updated_at_utc TEXT
);

CREATE TABLE IF NOT EXISTS daily_metrics (
    clip_id TEXT NOT NULL,
    observed_date TEXT NOT NULL,
    observed_at_utc TEXT,
    age_hours REAL,
    views INTEGER,
    likes INTEGER,
    comments INTEGER,
    shares INTEGER,
    saves INTEGER,
    avg_watch_sec REAL,
    completion_pct REAL,
    new_followers INTEGER,
    source TEXT,
    PRIMARY KEY (clip_id, observed_date),
    FOREIGN KEY (clip_id) REFERENCES clips(clip_id)
);

CREATE TABLE IF NOT EXISTS predictions (
    clip_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    predicted_score_0_100 REAL,
    predicted_tier TEXT,
    predicted_comment_spark REAL,
    predicted_at_utc TEXT,
    d1_views INTEGER,
    d1_comments INTEGER,
    d1_actual_pct REAL,
    d1_error_pct REAL,
    w1_views INTEGER,
    w1_comments INTEGER,
    w1_actual_pct REAL,
    w1_error_pct REAL,
    growth_1d_to_1w REAL,
    PRIMARY KEY (clip_id, model_version)
);

CREATE TABLE IF NOT EXISTS edit_metrics (
    clip_id TEXT PRIMARY KEY,
    analyzed_at_utc TEXT,
    duration_sec REAL,
    width INTEGER,
    height INTEGER,
    fps REAL,
    is_vertical_9_16 INTEGER,
    video_bitrate_kbps REAL,
    first_speech_delay_sec REAL,
    opening_3s_silence_ratio REAL,
    overall_rms_db REAL,
    opening_3s_rms_db REAL,
    opening_energy_boost_db REAL,
    energy_dynamic_range_db REAL,
    peak_energy_bursts_per_min REAL,
    clipping_ratio REAL,
    longest_mid_silence_sec REAL,
    mid_silence_count_ge_0_6s INTEGER,
    scene_cuts_count INTEGER,
    visual_changes_per_min REAL,
    longest_static_shot_sec REAL,
    longest_static_shot_start_sec REAL,
    opening_3s_visual_motion REAL,
    mean_visual_motion REAL,
    caption_band_activity REAL,
    bottom_overlay_collision_risk REAL,
    right_rail_collision_risk REAL,
    edit_score_0_100 REAL,
    edit_status TEXT,
    actions_json TEXT,
    vision_feedback_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_daily_metrics_date ON daily_metrics(observed_date);
CREATE INDEX IF NOT EXISTS idx_clips_remote_id ON clips(remote_id);
CREATE INDEX IF NOT EXISTS idx_predictions_model ON predictions(model_version);
CREATE INDEX IF NOT EXISTS idx_edit_metrics_status ON edit_metrics(edit_status);
"""


def connect_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    return conn


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _date_key(ts: str | None) -> str:
    if ts and len(ts) >= 10:
        return ts[:10]
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def sync_from_jsonl(db_path: Path = DB_PATH) -> dict[str, Any]:
    conn = connect_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    own_rows = _load_jsonl(OWN_JSONL)
    cal_rows = _load_jsonl(CAL_LOG_JSONL)

    clips_upserted = 0
    metric_rows_upserted = 0
    preds_upserted = 0

    with conn:
        for r in own_rows:
            cid = str(r.get("clip_id") or r.get("folder") or "")
            if not cid:
                continue
            prod = r.get("production") or {}
            src = r.get("source") or {}
            txt = r.get("text") or {}
            sty = r.get("stylometry") or {}
            aco = r.get("acoustics") or {}
            conn.execute(
                """
                INSERT INTO clips (
                    clip_id, folder, remote_id, remote_url, platform, source_group, source_lane,
                    title, duration_sec, duration_bucket, published_at, has_transcript,
                    comment_spark_proxy, opening_3s_silence_ratio, opening_energy_boost_db,
                    energy_dynamic_range_db, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, COALESCE((SELECT source_lane FROM clips WHERE clip_id = ?), ?),
                          ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(clip_id) DO UPDATE SET
                    folder=excluded.folder,
                    remote_id=COALESCE(excluded.remote_id, clips.remote_id),
                    remote_url=COALESCE(excluded.remote_url, clips.remote_url),
                    source_group=COALESCE(excluded.source_group, clips.source_group),
                    title=COALESCE(excluded.title, clips.title),
                    duration_sec=COALESCE(excluded.duration_sec, clips.duration_sec),
                    duration_bucket=COALESCE(excluded.duration_bucket, clips.duration_bucket),
                    published_at=COALESCE(excluded.published_at, clips.published_at),
                    has_transcript=excluded.has_transcript,
                    comment_spark_proxy=excluded.comment_spark_proxy,
                    opening_3s_silence_ratio=COALESCE(excluded.opening_3s_silence_ratio, clips.opening_3s_silence_ratio),
                    opening_energy_boost_db=COALESCE(excluded.opening_energy_boost_db, clips.opening_energy_boost_db),
                    energy_dynamic_range_db=COALESCE(excluded.energy_dynamic_range_db, clips.energy_dynamic_range_db),
                    updated_at_utc=excluded.updated_at_utc
                """,
                (
                    cid,
                    r.get("folder"),
                    r.get("remote_id"),
                    r.get("remote_url"),
                    r.get("platform") or "tiktok",
                    src.get("source_group") or src.get("source_id"),
                    cid,
                    r.get("source_lane"),
                    txt.get("title"),
                    prod.get("duration_sec"),
                    prod.get("duration_bucket"),
                    r.get("published_at"),
                    1 if (txt.get("transcript") or "").strip() else 0,
                    sty.get("comment_spark_proxy"),
                    aco.get("opening_3s_silence_ratio"),
                    aco.get("opening_energy_boost_db"),
                    aco.get("energy_dynamic_range_db"),
                    now_iso,
                ),
            )
            clips_upserted += 1

            # Import full metrics_history + latest_metrics into daily_metrics
            snaps = list(r.get("metrics_history") or [])
            lm = r.get("latest_metrics")
            if isinstance(lm, dict) and lm.get("views") is not None:
                snaps.append(lm)

            for m in snaps:
                if not isinstance(m, dict) or m.get("views") is None:
                    continue
                obs_at = m.get("observed_at") or now_iso
                obs_date = _date_key(obs_at)
                conn.execute(
                    """
                    INSERT INTO daily_metrics (
                        clip_id, observed_date, observed_at_utc, age_hours,
                        views, likes, comments, shares, saves,
                        avg_watch_sec, completion_pct, new_followers, source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(clip_id, observed_date) DO UPDATE SET
                        observed_at_utc=excluded.observed_at_utc,
                        age_hours=COALESCE(excluded.age_hours, daily_metrics.age_hours),
                        views=MAX(COALESCE(daily_metrics.views, 0), COALESCE(excluded.views, 0)),
                        likes=MAX(COALESCE(daily_metrics.likes, 0), COALESCE(excluded.likes, 0)),
                        comments=MAX(COALESCE(daily_metrics.comments, 0), COALESCE(excluded.comments, 0)),
                        shares=MAX(COALESCE(daily_metrics.shares, 0), COALESCE(excluded.shares, 0)),
                        saves=COALESCE(excluded.saves, daily_metrics.saves),
                        avg_watch_sec=COALESCE(excluded.avg_watch_sec, daily_metrics.avg_watch_sec),
                        completion_pct=COALESCE(excluded.completion_pct, daily_metrics.completion_pct),
                        new_followers=COALESCE(excluded.new_followers, daily_metrics.new_followers),
                        source=COALESCE(excluded.source, daily_metrics.source)
                    """,
                    (
                        cid,
                        obs_date,
                        obs_at,
                        m.get("age_hours_at_obs"),
                        m.get("views"),
                        m.get("likes"),
                        m.get("comments"),
                        m.get("shares"),
                        m.get("saves"),
                        m.get("avg_watch_sec"),
                        m.get("completion_pct"),
                        m.get("new_followers"),
                        m.get("source"),
                    ),
                )
                metric_rows_upserted += 1

        for p in cal_rows:
            cid = str(p.get("clip_id") or "")
            mv = str(p.get("model_version") or "")
            if not cid or not mv:
                continue
            d1 = (p.get("outcomes") or {}).get("d1") or {}
            w1 = (p.get("outcomes") or {}).get("w1") or {}
            conn.execute(
                """
                INSERT INTO predictions (
                    clip_id, model_version, predicted_score_0_100, predicted_tier,
                    predicted_comment_spark, predicted_at_utc,
                    d1_views, d1_comments, d1_actual_pct, d1_error_pct,
                    w1_views, w1_comments, w1_actual_pct, w1_error_pct, growth_1d_to_1w
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(clip_id, model_version) DO UPDATE SET
                    predicted_score_0_100=excluded.predicted_score_0_100,
                    predicted_tier=excluded.predicted_tier,
                    predicted_comment_spark=COALESCE(excluded.predicted_comment_spark, predictions.predicted_comment_spark),
                    d1_views=COALESCE(excluded.d1_views, predictions.d1_views),
                    d1_comments=COALESCE(excluded.d1_comments, predictions.d1_comments),
                    d1_actual_pct=COALESCE(excluded.d1_actual_pct, predictions.d1_actual_pct),
                    d1_error_pct=COALESCE(excluded.d1_error_pct, predictions.d1_error_pct),
                    w1_views=COALESCE(excluded.w1_views, predictions.w1_views),
                    w1_comments=COALESCE(excluded.w1_comments, predictions.w1_comments),
                    w1_actual_pct=COALESCE(excluded.w1_actual_pct, predictions.w1_actual_pct),
                    w1_error_pct=COALESCE(excluded.w1_error_pct, predictions.w1_error_pct),
                    growth_1d_to_1w=COALESCE(excluded.growth_1d_to_1w, predictions.growth_1d_to_1w)
                """,
                (
                    cid,
                    mv,
                    p.get("predicted_score_0_100"),
                    p.get("predicted_tier"),
                    p.get("predicted_comment_spark"),
                    p.get("predicted_at_utc"),
                    d1.get("views"),
                    d1.get("comments"),
                    d1.get("actual_bucket_pct"),
                    d1.get("error_pct"),
                    w1.get("views"),
                    w1.get("comments"),
                    w1.get("actual_bucket_pct"),
                    w1.get("error_pct"),
                    w1.get("growth_1d_to_1w"),
                ),
            )
            preds_upserted += 1

    totals = {
        "db_path": str(db_path),
        "clips_total": conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0],
        "daily_metric_rows_total": conn.execute("SELECT COUNT(*) FROM daily_metrics").fetchone()[0],
        "distinct_dates": conn.execute("SELECT COUNT(DISTINCT observed_date) FROM daily_metrics").fetchone()[0],
        "predictions_total": conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0],
        "synced_clips": clips_upserted,
        "synced_metric_points": metric_rows_upserted,
        "synced_predictions": preds_upserted,
    }
    conn.close()
    return totals


def link_post(
    *,
    clip_id: str,
    remote_id: str = "",
    remote_url: str = "",
    source_lane: str = "",
    source_group: str = "",
    title: str = "",
    duration_sec: float | None = None,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    conn = connect_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    with conn:
        conn.execute(
            """
            INSERT INTO clips (clip_id, folder, remote_id, remote_url, source_lane, source_group, title, duration_sec, updated_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(clip_id) DO UPDATE SET
                remote_id=COALESCE(NULLIF(excluded.remote_id, ''), clips.remote_id),
                remote_url=COALESCE(NULLIF(excluded.remote_url, ''), clips.remote_url),
                source_lane=COALESCE(NULLIF(excluded.source_lane, ''), clips.source_lane),
                source_group=COALESCE(NULLIF(excluded.source_group, ''), clips.source_group),
                title=COALESCE(NULLIF(excluded.title, ''), clips.title),
                duration_sec=COALESCE(excluded.duration_sec, clips.duration_sec),
                updated_at_utc=excluded.updated_at_utc
            """,
            (clip_id, clip_id, remote_id or None, remote_url or None, source_lane or None, source_group or None, title or None, duration_sec, now_iso),
        )
    row = dict(conn.execute("SELECT * FROM clips WHERE clip_id = ?", (clip_id,)).fetchone())
    conn.close()
    return row


def run_daily_snapshot(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Runs read-only archive ingest + public TikTok metric refresh + 1d/1w grading + SQLite sync."""
    py = sys.executable
    steps = {}
    for name, cmd in [
        ("ingest_own", [py, "scripts/ingest_own_channel.py"]),
        ("refresh_tiktok", [py, "scripts/refresh_own_tiktok_metrics.py"]),
        ("grade_predictions", [py, "scripts/prediction_tracker.py", "--grade"]),
    ]:
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=240)
        steps[name] = proc.returncode
    summary = sync_from_jsonl(db_path)
    summary["step_rcs"] = steps
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="SQLite daily telemetry & 1d/1w calibration DB manager.")
    parser.add_argument("--sync", action="store_true", help="Sync data/own_channel.jsonl & prediction logs into SQLite.")
    parser.add_argument("--daily-snapshot", action="store_true", help="Refresh public metrics, grade 1d/1w predictions, and update SQLite.")
    parser.add_argument("--link-post", action="store_true", help="Register/tag a published clip's remote_id and source_lane.")
    parser.add_argument("--clip-id", type=str, default="")
    parser.add_argument("--remote-id", type=str, default="")
    parser.add_argument("--remote-url", type=str, default="")
    parser.add_argument("--source-lane", type=str, default="", help="timely_news | personal_catalog | debate_podcast")
    parser.add_argument("--source-group", type=str, default="")
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()

    if args.link_post:
        if not args.clip_id:
            raise SystemExit("--clip-id is required with --link-post")
        res = link_post(
            clip_id=args.clip_id,
            remote_id=args.remote_id,
            remote_url=args.remote_url,
            source_lane=args.source_lane,
            source_group=args.source_group,
            title=args.title,
            duration_sec=args.duration,
            db_path=args.db,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.daily_snapshot:
        res = run_daily_snapshot(args.db)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    res = sync_from_jsonl(args.db)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
