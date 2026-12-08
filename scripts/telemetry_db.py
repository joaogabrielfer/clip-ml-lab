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
  4. `edit_metrics`: Prism Cutter post-edit QA metrics per clip.
  5. `intraday_metrics`: 3x/day (10:00 / 16:00 / 21:00 America/Recife) public snapshots for clips
     aged <= 7 days (+ ad-hoc `pre_reply` / `assignment` points), keyed by `(clip_id, observed_at_utc)`
     and idempotent per `(clip_id, slot_key)`. Feeds Prism Reply causal lift checkpoints. It lives
     here (not in comments_telemetry.db) because it is video-grain telemetry like `daily_metrics`;
     `daily_metrics` stays untouched as the 1x/day long-term curve.
  6. Prism Judge tables (`judge_items`, `human_judgments`, `judge_weight_versions`): the human-in-the-loop
     judging pool, every judgment (append-only; undo only flags `undone`), and versioned learned weights
     of the owner's judgment per task/confidence level. Managed by `judge_db.py` / `judge_weights.py`.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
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
    vision_feedback_json TEXT,
    prosody_json TEXT
);

CREATE TABLE IF NOT EXISTS intraday_metrics (
    clip_id TEXT NOT NULL,
    observed_at_utc TEXT NOT NULL,
    slot_key TEXT,
    slot_label TEXT,
    remote_id TEXT,
    age_hours REAL,
    views INTEGER,
    likes INTEGER,
    comments INTEGER,
    shares INTEGER,
    source TEXT,
    PRIMARY KEY (clip_id, observed_at_utc)
);

-- Prism Judge (human-in-the-loop judging). Comment text is never copied here: reply/comment items keep
-- pointers (comment_id / draft_id / candidate index) into data/comments_telemetry.db.
CREATE TABLE IF NOT EXISTS judge_items (
    item_id TEXT PRIMARY KEY,
    task_type TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    source TEXT,
    group_key TEXT,
    ref_json TEXT NOT NULL,
    content_json TEXT,
    model_json TEXT,
    uncertainty REAL,
    disagreement REAL,
    outcome_status TEXT DEFAULT 'none',
    outcome_json TEXT,
    status TEXT DEFAULT 'open',
    generator TEXT,
    n_judgments INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS human_judgments (
    judgment_id TEXT PRIMARY KEY,
    item_id TEXT NOT NULL,
    task_type TEXT NOT NULL,
    format TEXT NOT NULL,
    judge TEXT DEFAULT 'owner',
    created_at_utc TEXT NOT NULL,
    served_at_utc TEXT,
    latency_ms INTEGER,
    left_is TEXT,
    shown_side TEXT,
    is_repeat INTEGER DEFAULT 0,
    repeat_of TEXT,
    response TEXT,
    choice TEXT,
    strength TEXT,
    pref_a REAL,
    label REAL,
    action TEXT NOT NULL,
    edited_text TEXT,
    edit_gate_json TEXT,
    device TEXT,
    input_method TEXT,
    session_id TEXT,
    config_version TEXT,
    weight_version TEXT,
    model_p REAL,
    app_version TEXT,
    undone INTEGER DEFAULT 0,
    extra_json TEXT
);

CREATE TABLE IF NOT EXISTS judge_weight_versions (
    version_id TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    method TEXT NOT NULL,
    task_type TEXT NOT NULL,
    level TEXT NOT NULL,
    prior_weight REAL,
    prior_accuracy REAL,
    prior_strength REAL,
    n REAL,
    k REAL,
    raw_accuracy REAL,
    post_mean REAL,
    ci_low REAL,
    ci_high REAL,
    weight REAL,
    evidence_hash TEXT,
    evidence_json TEXT,
    PRIMARY KEY (version_id, task_type, level)
);

CREATE INDEX IF NOT EXISTS idx_judge_items_task ON judge_items(task_type, status);
CREATE INDEX IF NOT EXISTS idx_judgments_item ON human_judgments(item_id);
CREATE INDEX IF NOT EXISTS idx_judgments_task_time ON human_judgments(task_type, created_at_utc);
CREATE UNIQUE INDEX IF NOT EXISTS ux_intraday_slot ON intraday_metrics(clip_id, slot_key) WHERE slot_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_intraday_remote ON intraday_metrics(remote_id);
CREATE INDEX IF NOT EXISTS idx_daily_metrics_date ON daily_metrics(observed_date);
CREATE INDEX IF NOT EXISTS idx_clips_remote_id ON clips(remote_id);
CREATE INDEX IF NOT EXISTS idx_predictions_model ON predictions(model_version);
CREATE INDEX IF NOT EXISTS idx_edit_metrics_status ON edit_metrics(edit_status);
"""


def connect_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.executescript(SCHEMA_SQL)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(edit_metrics)").fetchall()}
    if "prosody_json" not in cols:
        conn.execute("ALTER TABLE edit_metrics ADD COLUMN prosody_json TEXT")
        conn.commit()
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
        if remote_id:
            # Re-key intraday points captured before the clip was linked (`remote:<id>` placeholders).
            conn.execute(
                "UPDATE OR IGNORE intraday_metrics SET clip_id = ? WHERE remote_id = ? AND clip_id = ?",
                (clip_id, remote_id, f"remote:{remote_id}"),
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


SLOT_HOURS_LOCAL = (10, 16, 21)


def current_slot(now: datetime) -> tuple[str, str]:
    """Latest scheduled slot at or before `now` (America/Recife) -> (slot_key, slot_label).

    A late run (machine was off) is attributed to the most recent missed slot; its real
    `observed_at_utc` is always stored, so interpolation stays exact.
    """
    from comments_db import LOCAL_TZ

    local = now.astimezone(LOCAL_TZ)
    past = [h for h in SLOT_HOURS_LOCAL if local.hour >= h]
    if past:
        day, hour = local.date(), past[-1]
    else:
        day, hour = (local - timedelta(days=1)).date(), SLOT_HOURS_LOCAL[-1]
    return f"{day.isoformat()}@{hour:02d}", f"{hour:02d}:00"


def intraday_snapshot(
    db_path: Path = DB_PATH,
    comments_db_path: Path | None = None,
    now: datetime | None = None,
    force: bool = False,
    max_age_days: float = 7.0,
    fetcher: Any = None,
) -> dict[str, Any]:
    """Headless 3x/day public snapshot (stdlib + yt-dlp; no GPU, media, browser or cookies).

    Idempotent per slot: if the current slot is already captured it skips the network call and only
    refreshes due Prism Reply checkpoints. Missed slots are tolerated (catch-up on next run).
    """
    import os

    from comments_db import COMMENTS_DB_PATH, clips_needing_tracking, update_outcomes

    comments_db_path = comments_db_path or COMMENTS_DB_PATH
    now = now or datetime.now(timezone.utc)
    slot_key, slot_label = current_slot(now)
    conn = connect_db(db_path)
    already = conn.execute("SELECT COUNT(*) FROM intraday_metrics WHERE slot_key = ?", (slot_key,)).fetchone()[0]
    out: dict[str, Any] = {"slot_key": slot_key, "slot_label": slot_label, "observed_at_utc": now.isoformat(timespec="seconds")}

    if already and not force:
        out["status"] = "already_captured"
        out["rows_in_slot"] = already
    else:
        if fetcher is None:
            from public_metrics import fetch_profile_metrics

            profile = os.environ.get("CLIP_ML_TIKTOK_PROFILE_URL", "").strip()
            fetcher = lambda: fetch_profile_metrics(profile)  # noqa: E731
        items = fetcher() or {}
        if not items:
            out["status"] = "fetch_failed_or_empty"
        else:
            by_remote = {str(r["remote_id"]): dict(r) for r in conn.execute(
                "SELECT clip_id, remote_id, published_at FROM clips WHERE remote_id IS NOT NULL")}
            tracked = clips_needing_tracking(comments_db_path, now)
            captured = skipped_old = unmapped = 0
            with conn:
                for rid, m in items.items():
                    clip = by_remote.get(rid)
                    clip_id = clip["clip_id"] if clip else f"remote:{rid}"
                    pub_raw = (clip or {}).get("published_at") or m.get("published_at_utc")
                    pub = None
                    if pub_raw:
                        try:
                            pub = datetime.fromisoformat(str(pub_raw).replace("Z", "+00:00"))
                            if pub.tzinfo is None:
                                pub = pub.replace(tzinfo=timezone.utc)
                        except ValueError:
                            pub = None
                    age_h = round((now - pub).total_seconds() / 3600, 2) if pub else None
                    if clip_id not in tracked and (age_h is None or age_h > max_age_days * 24):
                        skipped_old += 1
                        continue
                    if clip is None:
                        unmapped += 1
                    if force:
                        conn.execute("DELETE FROM intraday_metrics WHERE clip_id = ? AND slot_key = ?", (clip_id, slot_key))
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO intraday_metrics (
                            clip_id, observed_at_utc, slot_key, slot_label, remote_id, age_hours,
                            views, likes, comments, shares, source
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'tiktok_public_ytdlp_flat')
                        """,
                        (clip_id, now.isoformat(timespec="seconds"), slot_key, slot_label, rid, age_h,
                         m.get("views"), m.get("likes"), m.get("comments"), m.get("shares")),
                    )
                    captured += 1
            out.update({"status": "captured", "profile_items": len(items), "captured": captured,
                        "skipped_older_than_max_age": skipped_old, "unmapped_remote_ids": unmapped})
    conn.close()
    out["reply_outcomes"] = update_outcomes(comments_db_path, db_path, now)
    return out


def merge_intraday_from(src_path: Path, db_path: Path = DB_PATH) -> dict[str, Any]:
    """Append-only merge of intraday_metrics from another host's DB copy (INSERT OR IGNORE)."""
    conn = connect_db(db_path)
    before = conn.execute("SELECT COUNT(*) FROM intraday_metrics").fetchone()[0]
    conn.execute("ATTACH DATABASE ? AS src", (str(src_path),))
    with conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO intraday_metrics
            SELECT s.clip_id, s.observed_at_utc, s.slot_key, s.slot_label, s.remote_id, s.age_hours,
                   s.views, s.likes, s.comments, s.shares, s.source
            FROM src.intraday_metrics s
            """
        )
        conn.execute(
            """
            UPDATE OR IGNORE intraday_metrics SET clip_id = (
                SELECT c.clip_id FROM clips c WHERE c.remote_id = intraday_metrics.remote_id
            ) WHERE clip_id LIKE 'remote:%'
              AND EXISTS (SELECT 1 FROM clips c WHERE c.remote_id = intraday_metrics.remote_id)
            """
        )
    after = conn.execute("SELECT COUNT(*) FROM intraday_metrics").fetchone()[0]
    conn.execute("DETACH DATABASE src")
    conn.close()
    return {"rows_before": before, "rows_after": after, "rows_added": after - before}


def main() -> int:
    parser = argparse.ArgumentParser(description="SQLite daily telemetry & 1d/1w calibration DB manager.")
    parser.add_argument("--sync", action="store_true", help="Sync data/own_channel.jsonl & prediction logs into SQLite.")
    parser.add_argument("--daily-snapshot", action="store_true", help="Refresh public metrics, grade 1d/1w predictions, and update SQLite.")
    parser.add_argument("--link-post", action="store_true", help="Register/tag a published clip's remote_id and source_lane.")
    parser.add_argument("--intraday-snapshot", action="store_true", help="3x/day public snapshot (clips <=7d) + Prism Reply checkpoint update. Idempotent per slot.")
    parser.add_argument("--force", action="store_true", help="With --intraday-snapshot: re-capture the current slot.")
    parser.add_argument("--max-age-days", type=float, default=7.0)
    parser.add_argument("--merge-intraday-from", type=Path, default=None, help="Merge intraday_metrics from another DB copy (append-only).")
    parser.add_argument("--comments-db", type=Path, default=None)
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

    if args.intraday_snapshot:
        res = intraday_snapshot(args.db, args.comments_db, force=args.force, max_age_days=args.max_age_days)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.merge_intraday_from:
        print(json.dumps(merge_intraday_from(args.merge_intraday_from, args.db), indent=2))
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
