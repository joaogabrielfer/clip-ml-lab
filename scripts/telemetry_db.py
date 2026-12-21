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
import csv
import json
import re
import sqlite3
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from channels_config import (
    DEFAULT_CHANNEL_ID,
    get_channel_config,
    normalize_channel_id,
)
from storage_guard import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "clip_telemetry.db"
OWN_JSONL = DATA_DIR / "own_channel.jsonl"
CAL_LOG_JSONL = DATA_DIR / "prediction_calibration_log.jsonl"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS clips (
    clip_id TEXT PRIMARY KEY,
    channel_id TEXT NOT NULL DEFAULT 'primary',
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
    channel_id TEXT NOT NULL DEFAULT 'primary',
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

CREATE TABLE IF NOT EXISTS studio_analytics (
    clip_id TEXT NOT NULL,
    channel_id TEXT NOT NULL DEFAULT 'primary',
    observed_date TEXT NOT NULL,
    observed_at_utc TEXT,
    remote_id TEXT,
    views INTEGER,
    likes INTEGER,
    comments INTEGER,
    shares INTEGER,
    saves INTEGER,
    new_followers INTEGER,
    avg_watch_sec REAL,
    completion_pct REAL,
    retention_2s_pct REAL,
    retention_5s_pct REAL,
    fyp_traffic_pct REAL,
    search_traffic_pct REAL,
    profile_traffic_pct REAL,
    retention_curve_json TEXT,
    view_curve_json TEXT,
    source TEXT,
    PRIMARY KEY (clip_id, observed_date),
    FOREIGN KEY (clip_id) REFERENCES clips(clip_id)
);

CREATE TABLE IF NOT EXISTS channel_audience_analytics (
    channel_id TEXT NOT NULL DEFAULT 'primary',
    observed_date TEXT NOT NULL,
    window_days INTEGER NOT NULL DEFAULT 7,
    observed_at_utc TEXT,
    total_followers INTEGER,
    net_followers INTEGER,
    active_hours_json TEXT,
    demographics_json TEXT,
    traffic_sources_json TEXT,
    search_queries_json TEXT,
    views_daily_series_json TEXT,
    source TEXT,
    PRIMARY KEY (channel_id, observed_date, window_days)
);

-- M5 Passive Causal Experiment Wiring (W3 CUPED Edit Experiments + W1/W3/W4 Flags)
CREATE TABLE IF NOT EXISTS edit_experiments (
    clip_id TEXT NOT NULL,
    channel_id TEXT NOT NULL DEFAULT 'primary',
    experiment_name TEXT NOT NULL DEFAULT 'w3_edit_technique_v1',
    assigned_at_utc TEXT NOT NULL,
    arm TEXT NOT NULL,
    propensity REAL NOT NULL,
    technique_tag TEXT,
    farol_pre_edit_score REAL,
    timeline_dsl_valid INTEGER,
    status TEXT NOT NULL DEFAULT 'assigned',
    notes TEXT,
    PRIMARY KEY (clip_id, experiment_name)
);

CREATE TABLE IF NOT EXISTS causal_experiment_flags (
    flag_id TEXT PRIMARY KEY,
    track TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    channel_id TEXT NOT NULL DEFAULT 'primary',
    assigned_at_utc TEXT NOT NULL,
    arm TEXT NOT NULL,
    propensity REAL NOT NULL,
    covariate_json TEXT,
    metadata_json TEXT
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

CREATE TABLE IF NOT EXISTS clip_backlog (
    backlog_id TEXT PRIMARY KEY,
    channel_id TEXT NOT NULL DEFAULT 'primary',
    video_id TEXT NOT NULL,
    video_url TEXT,
    video_title TEXT,
    source_channel TEXT,
    source_lane TEXT,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    duration_sec REAL NOT NULL,
    duration_bucket TEXT,
    proposed_title TEXT,
    title_variants_json TEXT,
    transcript TEXT,
    opening_5s TEXT,
    farol_score_0_100 REAL,
    farol_tier TEXT,
    farol_model_version TEXT,
    studio_fyp_z REAL,
    p_breakout_3k REAL,
    bateia_score_0_100 REAL,
    boundary_score_0_100 REAL,
    proposer_source TEXT NOT NULL DEFAULT 'lume-propose-1.0',
    status TEXT NOT NULL DEFAULT 'available',
    claimed_clip_id TEXT,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scout_audit_runs (
    audit_id TEXT PRIMARY KEY,
    channel_id TEXT NOT NULL DEFAULT 'primary',
    audited_at_utc TEXT NOT NULL,
    contender_name TEXT NOT NULL,
    local_version TEXT NOT NULL DEFAULT 'lume-propose-1.0',
    n_shared_episodes INTEGER DEFAULT 0,
    n_local_clips INTEGER DEFAULT 0,
    n_contender_clips INTEGER DEFAULT 0,
    veio_episodes_found INTEGER DEFAULT 0,
    contender_episodes_found INTEGER DEFAULT 0,
    veio_missed_episodes_count INTEGER DEFAULT 0,
    veio_recall_vs_contender REAL,
    local_farol_mean REAL,
    contender_farol_mean REAL,
    farol_delta REAL,
    local_p3k_mean REAL,
    contender_p3k_mean REAL,
    local_studio_fyp_mean REAL,
    contender_studio_fyp_mean REAL,
    local_boundary_mean REAL,
    contender_boundary_mean REAL,
    boundary_delta REAL,
    local_ge60_share REAL,
    contender_ge60_share REAL,
    episode_win_rate REAL,
    backlog_saved_count INTEGER DEFAULT 0,
    verdict TEXT,
    details_json TEXT
);

CREATE TABLE IF NOT EXISTS scout_miss_log (
    miss_id TEXT PRIMARY KEY,
    audit_id TEXT NOT NULL,
    channel_id TEXT NOT NULL DEFAULT 'primary',
    miss_type TEXT NOT NULL,
    video_id TEXT NOT NULL,
    video_title TEXT,
    source_channel TEXT,
    start_sec REAL,
    end_sec REAL,
    duration_sec REAL,
    contender_farol_score REAL,
    local_best_farol_score REAL,
    farol_gap REAL,
    root_cause TEXT,
    suggested_action TEXT,
    backlog_id TEXT,
    resolved INTEGER NOT NULL DEFAULT 0,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS propose_discard_log (
    discard_id TEXT PRIMARY KEY,
    run_at_utc TEXT NOT NULL,
    channel_id TEXT NOT NULL DEFAULT 'primary',
    video_id TEXT NOT NULL,
    start_sec REAL,
    end_sec REAL,
    duration_sec REAL,
    proposed_title TEXT,
    farol_score_0_100 REAL,
    farol_tier TEXT,
    bateia_score_0_100 REAL,
    boundary_score_0_100 REAL,
    triage_passed INTEGER,
    triage_reason TEXT,
    saturation_sim_7d REAL,
    saturation_penalty REAL,
    discard_reason TEXT NOT NULL,
    opening_5s TEXT
);

CREATE TABLE IF NOT EXISTS veio_seed_sources (
    seed_id TEXT PRIMARY KEY,
    channel_id TEXT NOT NULL DEFAULT 'primary',
    seed_type TEXT NOT NULL,
    value TEXT NOT NULL,
    label TEXT,
    added_by TEXT NOT NULL DEFAULT 'sonnet-audit',
    active INTEGER NOT NULL DEFAULT 1,
    times_used INTEGER NOT NULL DEFAULT 0,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_veio_seeds_channel_active ON veio_seed_sources(channel_id, active, seed_type);
CREATE INDEX IF NOT EXISTS idx_clip_backlog_channel_status ON clip_backlog(channel_id, status, farol_score_0_100 DESC);
CREATE INDEX IF NOT EXISTS idx_clip_backlog_video ON clip_backlog(video_id);
CREATE INDEX IF NOT EXISTS idx_scout_audit_channel_time ON scout_audit_runs(channel_id, audited_at_utc DESC);
CREATE INDEX IF NOT EXISTS idx_scout_miss_channel_type ON scout_miss_log(channel_id, miss_type, resolved);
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
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA_SQL)
    migrations_applied = False
    cols = {r[1] for r in conn.execute("PRAGMA table_info(edit_metrics)").fetchall()}
    if "prosody_json" not in cols:
        conn.execute("ALTER TABLE edit_metrics ADD COLUMN prosody_json TEXT")
        migrations_applied = True
    for tbl in ("clips", "intraday_metrics", "studio_analytics", "predictions"):
        tcols = {r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
        if "channel_id" not in tcols:
            conn.execute(f"ALTER TABLE {tbl} ADD COLUMN channel_id TEXT NOT NULL DEFAULT 'primary'")
            migrations_applied = True
    aud_cols = {r[1] for r in conn.execute("PRAGMA table_info(channel_audience_analytics)").fetchall()}
    if "channel_id" not in aud_cols:
        conn.executescript(
            """
            CREATE TABLE channel_audience_analytics_v2 (
                channel_id TEXT NOT NULL DEFAULT 'primary',
                observed_date TEXT NOT NULL,
                window_days INTEGER NOT NULL DEFAULT 7,
                observed_at_utc TEXT,
                total_followers INTEGER,
                net_followers INTEGER,
                active_hours_json TEXT,
                demographics_json TEXT,
                traffic_sources_json TEXT,
                search_queries_json TEXT,
                views_daily_series_json TEXT,
                source TEXT,
                PRIMARY KEY (channel_id, observed_date, window_days)
            );
            INSERT INTO channel_audience_analytics_v2 (
                channel_id, observed_date, window_days, observed_at_utc, total_followers, net_followers,
                active_hours_json, demographics_json, traffic_sources_json,
                search_queries_json, views_daily_series_json, source
            )
            SELECT 'primary', observed_date, window_days, observed_at_utc, total_followers, net_followers,
                   active_hours_json, demographics_json, traffic_sources_json,
                   search_queries_json, views_daily_series_json, source
            FROM channel_audience_analytics;
            DROP TABLE channel_audience_analytics;
            ALTER TABLE channel_audience_analytics_v2 RENAME TO channel_audience_analytics;
            """
        )
        migrations_applied = True
    conn.execute("CREATE INDEX IF NOT EXISTS idx_clips_channel ON clips(channel_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_intraday_channel_slot ON intraday_metrics(channel_id, slot_key)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_studio_channel ON studio_analytics(channel_id, observed_date)")
    if migrations_applied:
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
    channel_id: str = DEFAULT_CHANNEL_ID,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    cid = normalize_channel_id(channel_id)
    conn = connect_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    with conn:
        conn.execute(
            """
            INSERT INTO clips (clip_id, channel_id, folder, remote_id, remote_url, source_lane, source_group, title, duration_sec, updated_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(clip_id) DO UPDATE SET
                channel_id=COALESCE(NULLIF(excluded.channel_id, ''), clips.channel_id),
                remote_id=COALESCE(NULLIF(excluded.remote_id, ''), clips.remote_id),
                remote_url=COALESCE(NULLIF(excluded.remote_url, ''), clips.remote_url),
                source_lane=COALESCE(NULLIF(excluded.source_lane, ''), clips.source_lane),
                source_group=COALESCE(NULLIF(excluded.source_group, ''), clips.source_group),
                title=COALESCE(NULLIF(excluded.title, ''), clips.title),
                duration_sec=COALESCE(excluded.duration_sec, clips.duration_sec),
                updated_at_utc=excluded.updated_at_utc
            """,
            (clip_id, cid, clip_id, remote_id or None, remote_url or None, source_lane or None, source_group or None, title or None, duration_sec, now_iso),
        )
        if remote_id:
            # Re-key intraday points captured before the clip was linked (`remote:<id>` placeholders).
            conn.execute(
                "UPDATE OR IGNORE intraday_metrics SET clip_id = ?, channel_id = ? WHERE remote_id = ? AND clip_id = ?",
                (clip_id, cid, remote_id, f"remote:{remote_id}"),
            )
    row = dict(conn.execute("SELECT * FROM clips WHERE clip_id = ?", (clip_id,)).fetchone())
    conn.close()
    return row


def grade_sqlite_predictions(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Grades ungraded 1d (>=24h) & 1w (>=168h) predictions across ALL channels directly in SQLite."""
    if not db_path.exists():
        return {"ok": False, "newly_graded_d1": 0, "newly_graded_w1": 0}
    conn = connect_db(db_path)
    clips_by_key: dict[str, dict[str, Any]] = {}
    obs_by_clip: dict[str, list[tuple[float, int, int]]] = {}  # clip_id -> [(age_h, views, comments)]

    for r in conn.execute("SELECT clip_id, channel_id, folder, duration_bucket FROM clips"):
        cid = str(r["clip_id"])
        rec = {
            "clip_id": cid,
            "channel_id": str(r["channel_id"] or DEFAULT_CHANNEL_ID),
            "folder": str(r["folder"] or cid),
            "duration_bucket": str(r["duration_bucket"] or "unknown"),
        }
        clips_by_key[cid] = rec
        if rec["folder"]:
            clips_by_key.setdefault(rec["folder"], rec)

    # Gather observations from daily_metrics & intraday_metrics
    for r in conn.execute(
        "SELECT clip_id, age_hours, views, comments FROM daily_metrics WHERE views IS NOT NULL AND age_hours IS NOT NULL"
    ):
        obs_by_clip.setdefault(str(r["clip_id"]), []).append(
            (float(r["age_hours"]), int(r["views"]), int(r["comments"] or 0))
        )
    for r in conn.execute(
        "SELECT clip_id, age_hours, views, comments FROM intraday_metrics WHERE views IS NOT NULL AND age_hours IS NOT NULL"
    ):
        obs_by_clip.setdefault(str(r["clip_id"]), []).append(
            (float(r["age_hours"]), int(r["views"]), int(r["comments"] or 0))
        )

    # Supplement with latest studio_analytics views when clip already has >=24h age
    studio_max: dict[str, tuple[int, int]] = {}
    for r in conn.execute(
        "SELECT clip_id, MAX(views) mv, MAX(COALESCE(comments, 0)) mc FROM studio_analytics WHERE views IS NOT NULL GROUP BY clip_id"
    ):
        studio_max[str(r["clip_id"])] = (int(r["mv"]), int(r["mc"] or 0))

    # Build per-(channel, bucket) & per-channel mature view distributions for percentile grading
    dist_cb: dict[tuple[str, str], list[int]] = {}
    dist_c: dict[str, list[int]] = {}
    for cid, pts in obs_by_clip.items():
        cinfo = clips_by_key.get(cid)
        if not cinfo:
            continue
        mature_pts = [p for p in pts if p[0] >= 24.0]
        if not mature_pts:
            continue
        best_v = max(p[1] for p in mature_pts)
        if cid in studio_max:
            best_v = max(best_v, studio_max[cid][0])
        ch = cinfo["channel_id"]
        dist_cb.setdefault((ch, cinfo["duration_bucket"]), []).append(best_v)
        dist_c.setdefault(ch, []).append(best_v)

    def _pct(ch: str, bucket: str, views: int) -> float:
        arr = dist_cb.get((ch, bucket))
        if not arr or len(arr) < 5:
            arr = dist_c.get(ch) or [v for vs in dist_c.values() for v in vs]
        if not arr:
            return 50.0
        return round(100.0 * sum(1 for v in arr if v <= views) / len(arr), 2)

    newly_d1 = 0
    newly_w1 = 0
    by_channel_d1: dict[str, int] = {}
    with conn:
        preds = conn.execute(
            "SELECT clip_id, model_version, predicted_score_0_100, d1_views, w1_views FROM predictions"
        ).fetchall()
        for p in preds:
            p_cid = str(p["clip_id"])
            cinfo = clips_by_key.get(p_cid)
            if not cinfo:
                continue
            canon_cid = cinfo["clip_id"]
            pts = sorted(obs_by_clip.get(canon_cid) or [], key=lambda x: x[0])
            if not pts:
                continue
            pred_score = float(p["predicted_score_0_100"] or 50.0)
            ch = cinfo["channel_id"]
            bkt = cinfo["duration_bucket"]

            d1_views = p["d1_views"]
            if d1_views is None:
                ge24 = [pt for pt in pts if pt[0] >= 24.0]
                if ge24:
                    # Pick observation closest to 24h (earliest >=24h)
                    _, v1, c1 = ge24[0]
                    pct1 = _pct(ch, bkt, v1)
                    err1 = round(pct1 - pred_score, 2)
                    conn.execute(
                        """
                        UPDATE predictions
                        SET d1_views = ?, d1_comments = ?, d1_actual_pct = ?, d1_error_pct = ?
                        WHERE clip_id = ? AND model_version = ?
                        """,
                        (v1, c1, pct1, err1, p_cid, p["model_version"]),
                    )
                    d1_views = v1
                    newly_d1 += 1
                    by_channel_d1[ch] = by_channel_d1.get(ch, 0) + 1

            if p["w1_views"] is None:
                ge168 = [pt for pt in pts if pt[0] >= 168.0]
                if ge168:
                    _, vw, cw = ge168[0]
                    if canon_cid in studio_max and studio_max[canon_cid][0] > vw:
                        vw = studio_max[canon_cid][0]
                        cw = max(cw, studio_max[canon_cid][1])
                    pctw = _pct(ch, bkt, vw)
                    errw = round(pctw - pred_score, 2)
                    growth = round(vw / max(int(d1_views), 1), 3) if d1_views is not None else None
                    conn.execute(
                        """
                        UPDATE predictions
                        SET w1_views = ?, w1_comments = ?, w1_actual_pct = ?, w1_error_pct = ?, growth_1d_to_1w = ?
                        WHERE clip_id = ? AND model_version = ?
                        """,
                        (vw, cw, pctw, errw, growth, p_cid, p["model_version"]),
                    )
                    newly_w1 += 1
    conn.close()
    return {
        "ok": True,
        "newly_graded_d1": newly_d1,
        "newly_graded_w1": newly_w1,
        "newly_graded_d1_by_channel": by_channel_d1,
    }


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
    summary["sqlite_multichannel_grade"] = grade_sqlite_predictions(db_path)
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
    channel_id: str = DEFAULT_CHANNEL_ID,
) -> dict[str, Any]:
    """Headless 3x/day public snapshot (stdlib + yt-dlp; no GPU, media, browser or cookies).

    Idempotent per (channel_id, slot_key): if the current slot is already captured it skips
    the network call and only refreshes due Lume Faísca checkpoints.
    """
    import os

    from comments_db import COMMENTS_DB_PATH, clips_needing_tracking, update_outcomes

    cid = normalize_channel_id(channel_id)
    comments_db_path = comments_db_path or COMMENTS_DB_PATH
    now = now or datetime.now(timezone.utc)
    slot_key, slot_label = current_slot(now)
    conn = connect_db(db_path)
    already = conn.execute(
        "SELECT COUNT(*) FROM intraday_metrics WHERE slot_key = ? AND channel_id = ?",
        (slot_key, cid),
    ).fetchone()[0]
    out: dict[str, Any] = {
        "channel_id": cid,
        "slot_key": slot_key,
        "slot_label": slot_label,
        "observed_at_utc": now.isoformat(timespec="seconds"),
    }

    if already and not force:
        out["status"] = "already_captured"
        out["rows_in_slot"] = already
    else:
        if fetcher is None:
            from public_metrics import fetch_profile_metrics

            cfg = get_channel_config(cid)
            profile = str(cfg.get("profile_url") or "").strip()
            if not profile and cid == DEFAULT_CHANNEL_ID:
                profile = os.environ.get("CLIP_ML_TIKTOK_PROFILE_URL", "").strip()
            fetcher = lambda: fetch_profile_metrics(profile)  # noqa: E731
        items = fetcher() or {}
        if not items:
            out["status"] = "fetch_failed_or_empty"
        else:
            by_remote = {
                str(r["remote_id"]): dict(r)
                for r in conn.execute(
                    "SELECT clip_id, channel_id, remote_id, published_at FROM clips WHERE remote_id IS NOT NULL"
                )
            }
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
                        conn.execute(
                            "DELETE FROM intraday_metrics WHERE clip_id = ? AND slot_key = ? AND channel_id = ?",
                            (clip_id, slot_key, cid),
                        )
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO intraday_metrics (
                            clip_id, channel_id, observed_at_utc, slot_key, slot_label, remote_id, age_hours,
                            views, likes, comments, shares, source
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'tiktok_public_ytdlp_flat')
                        """,
                        (clip_id, cid, now.isoformat(timespec="seconds"), slot_key, slot_label, rid, age_h,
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
        src_cols = {r[1] for r in conn.execute("PRAGMA src.table_info(intraday_metrics)").fetchall()}
        if "channel_id" in src_cols:
            conn.execute(
                """
                INSERT OR IGNORE INTO intraday_metrics (
                    clip_id, channel_id, observed_at_utc, slot_key, slot_label, remote_id, age_hours,
                    views, likes, comments, shares, source
                )
                SELECT s.clip_id, s.channel_id, s.observed_at_utc, s.slot_key, s.slot_label, s.remote_id, s.age_hours,
                       s.views, s.likes, s.comments, s.shares, s.source
                FROM src.intraday_metrics s
                """
            )
        else:
            conn.execute(
                """
                INSERT OR IGNORE INTO intraday_metrics (
                    clip_id, channel_id, observed_at_utc, slot_key, slot_label, remote_id, age_hours,
                    views, likes, comments, shares, source
                )
                SELECT s.clip_id, 'primary', s.observed_at_utc, s.slot_key, s.slot_label, s.remote_id, s.age_hours,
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


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip().replace("%", "").replace(",", ".")
    if not s or s.lower() in ("none", "null", "n/a", "-", "--"):
        return None
    # Support "0:19" or "19.2s" watch time formats from TikTok Studio exports
    if ":" in s:
        parts = s.split(":")
        try:
            if len(parts) == 2:
                return float(parts[0]) * 60.0 + float(parts[1])
            if len(parts) == 3:
                return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        except ValueError:
            return None
    s = re.sub(r"[^0-9.\-]", "", s)
    try:
        return float(s) if s else None
    except ValueError:
        return None


def _opt_int(val: Any) -> int | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    if not s or s in ("none", "null", "n/a", "-", "--"):
        return None
    mult = 1.0
    if s.endswith("k") or s.endswith("mil"):
        mult = 1000.0
        s = re.sub(r"(k|mil)$", "", s).strip()
    elif s.endswith("m"):
        mult = 1_000_000.0
        s = s[:-1].strip()
    s = s.replace(",", ".")
    # Handle PT-BR thousands separator like "12.450" when mult==1
    if mult == 1.0 and re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
        s = s.replace(".", "")
    s = re.sub(r"[^0-9.\-]", "", s)
    try:
        return int(round(float(s) * mult)) if s else None
    except ValueError:
        return None


def _norm_title_key(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()[:64]


def _pick_field(row: dict[str, Any], *aliases: str) -> Any:
    lower_map = {str(k).strip().lower(): v for k, v in row.items()}
    for a in aliases:
        if a in row and row[a] not in (None, ""):
            return row[a]
        al = a.lower()
        if al in lower_map and lower_map[al] not in (None, ""):
            return lower_map[al]
    return None


def ingest_studio_analytics(
    input_path: Path,
    db_path: Path = DB_PATH,
    source_tag: str = "tiktok_studio_export",
    channel_id: str = DEFAULT_CHANNEL_ID,
) -> dict[str, Any]:
    """Idempotently ingest private TikTok Studio analytics (JSON, JSONL, or CSV) into SQLite.

    Captures retention (2s/3s, 5s, avg_watch_sec, completion_pct), saves, new_followers,
    traffic sources (FYP/Search/Profile %), and optional retention/view curves, while
    backfilling `daily_metrics` via COALESCE so existing public counters stay intact.
    """
    cid_scope = normalize_channel_id(channel_id)
    if not input_path.exists():
        raise FileNotFoundError(f"Studio analytics file not found: {input_path}")

    raw_rows: list[dict[str, Any]] = []
    audience_obj: dict[str, Any] | None = None
    suf = input_path.suffix.lower()
    if suf == ".csv":
        with input_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            raw_rows = list(csv.DictReader(f))
    elif suf == ".jsonl":
        for line in input_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                obj = json.loads(line)
                if isinstance(obj, dict):
                    raw_rows.append(obj)
    else:
        parsed = json.loads(input_path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(parsed, list):
            raw_rows = [r for r in parsed if isinstance(r, dict)]
        elif isinstance(parsed, dict):
            if isinstance(parsed.get("audience"), dict):
                audience_obj = parsed["audience"]
            elif isinstance(parsed.get("channel_overview"), dict):
                audience_obj = parsed["channel_overview"]
            elif any(k in parsed for k in ("active_hours", "active_hours_json", "demographics", "search_queries")):
                audience_obj = parsed
            for key in ("clips", "videos", "items", "rows", "data"):
                if isinstance(parsed.get(key), list):
                    raw_rows = [r for r in parsed[key] if isinstance(r, dict)]
                    break
            else:
                if audience_obj is None:
                    raw_rows = [parsed]

    conn = connect_db(db_path)
    by_clip: dict[str, str] = {}
    by_folder: dict[str, str] = {}
    by_remote: dict[str, str] = {}
    by_title: dict[str, str] = {}
    # Load other channels first, then target channel_id so target channel always wins collisions
    for r in conn.execute(
        "SELECT clip_id, channel_id, folder, remote_id, title FROM clips "
        "ORDER BY CASE WHEN channel_id = ? THEN 1 ELSE 0 END ASC",
        (cid_scope,),
    ):
        cid = str(r["clip_id"])
        by_clip[cid] = cid
        if r["remote_id"]:
            by_remote[str(r["remote_id"])] = cid
        if str(r["channel_id"] or DEFAULT_CHANNEL_ID) == cid_scope:
            if r["folder"]:
                by_folder[str(r["folder"])] = cid
            if r["title"]:
                tk = _norm_title_key(str(r["title"]))
                if tk:
                    by_title[tk] = cid

    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    today_str = now_dt.strftime("%Y-%m-%d")

    ingested = 0
    unmatched: list[str] = []
    with conn:
        for row in raw_rows:
            cid_raw = str(_pick_field(row, "clip_id", "folder") or "").strip()
            rid_raw = str(_pick_field(row, "remote_id", "video_id", "item_id", "post_id") or "").strip()
            url_raw = str(_pick_field(row, "remote_url", "url", "video_link", "link", "link do vídeo") or "").strip()
            if not rid_raw and url_raw:
                m = re.search(r"/video/(\d+)", url_raw)
                if m:
                    rid_raw = m.group(1)
            title_raw = str(_pick_field(row, "title", "video_title", "título", "descrição", "caption") or "").strip()

            clip_id = (
                by_clip.get(cid_raw)
                or by_folder.get(cid_raw)
                or by_remote.get(rid_raw)
                or (by_title.get(_norm_title_key(title_raw)) if title_raw else None)
            )
            if not clip_id:
                unmatched.append(rid_raw or cid_raw or title_raw[:40] or "unknown")
                continue

            obs_date = str(_pick_field(row, "observed_date", "date") or today_str)[:10]
            views = _opt_int(_pick_field(row, "views", "video_views", "total_views", "visualizações", "visualizacoes"))
            likes = _opt_int(_pick_field(row, "likes", "curtidas"))
            comments = _opt_int(_pick_field(row, "comments", "comentários", "comentarios"))
            shares = _opt_int(_pick_field(row, "shares", "compartilhamentos"))
            saves = _opt_int(_pick_field(row, "saves", "favorites", "salvos", "favoritos"))
            new_fol = _opt_int(_pick_field(row, "new_followers", "followers_gained", "novos_seguidores", "novos seguidores"))
            avg_w = _opt_float(_pick_field(row, "avg_watch_sec", "average_watch_time", "avg_watch_time", "tempo médio de visualização", "tempo_medio_sec"))
            comp = _opt_float(_pick_field(row, "completion_pct", "watched_full_video_pct", "watched_full_video", "assistiram ao vídeo completo", "full_watch_pct"))
            r2 = _opt_float(_pick_field(row, "retention_2s_pct", "retention_3s_pct", "continued_watching_2s_pct", "retencao_2s", "retencao_3s"))
            r5 = _opt_float(_pick_field(row, "retention_5s_pct", "retencao_5s", "hook_retention_5s"))
            fyp = _opt_float(_pick_field(row, "fyp_traffic_pct", "for_you_pct", "para_voce_pct", "para você"))
            srch = _opt_float(_pick_field(row, "search_traffic_pct", "search_pct", "pesquisa_pct"))
            prof = _opt_float(_pick_field(row, "profile_traffic_pct", "profile_pct", "perfil_pct"))
            rcurve = _pick_field(row, "retention_curve", "retention_curve_json")
            vcurve = _pick_field(row, "view_curve", "view_curve_json")
            rcurve_s = json.dumps(rcurve, ensure_ascii=False) if isinstance(rcurve, (list, dict)) else (str(rcurve) if rcurve else None)
            vcurve_s = json.dumps(vcurve, ensure_ascii=False) if isinstance(vcurve, (list, dict)) else (str(vcurve) if vcurve else None)
            src = str(_pick_field(row, "source") or source_tag)

            conn.execute(
                """
                INSERT INTO studio_analytics (
                    clip_id, channel_id, observed_date, observed_at_utc, remote_id,
                    views, likes, comments, shares, saves, new_followers,
                    avg_watch_sec, completion_pct, retention_2s_pct, retention_5s_pct,
                    fyp_traffic_pct, search_traffic_pct, profile_traffic_pct,
                    retention_curve_json, view_curve_json, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(clip_id, observed_date) DO UPDATE SET
                    channel_id=excluded.channel_id,
                    observed_at_utc=excluded.observed_at_utc,
                    remote_id=COALESCE(excluded.remote_id, studio_analytics.remote_id),
                    views=COALESCE(excluded.views, studio_analytics.views),
                    likes=COALESCE(excluded.likes, studio_analytics.likes),
                    comments=COALESCE(excluded.comments, studio_analytics.comments),
                    shares=COALESCE(excluded.shares, studio_analytics.shares),
                    saves=COALESCE(excluded.saves, studio_analytics.saves),
                    new_followers=COALESCE(excluded.new_followers, studio_analytics.new_followers),
                    avg_watch_sec=COALESCE(excluded.avg_watch_sec, studio_analytics.avg_watch_sec),
                    completion_pct=COALESCE(excluded.completion_pct, studio_analytics.completion_pct),
                    retention_2s_pct=COALESCE(excluded.retention_2s_pct, studio_analytics.retention_2s_pct),
                    retention_5s_pct=COALESCE(excluded.retention_5s_pct, studio_analytics.retention_5s_pct),
                    fyp_traffic_pct=COALESCE(excluded.fyp_traffic_pct, studio_analytics.fyp_traffic_pct),
                    search_traffic_pct=COALESCE(excluded.search_traffic_pct, studio_analytics.search_traffic_pct),
                    profile_traffic_pct=COALESCE(excluded.profile_traffic_pct, studio_analytics.profile_traffic_pct),
                    retention_curve_json=COALESCE(excluded.retention_curve_json, studio_analytics.retention_curve_json),
                    view_curve_json=COALESCE(excluded.view_curve_json, studio_analytics.view_curve_json),
                    source=excluded.source
                """,
                (
                    clip_id, cid_scope, obs_date, now_iso, rid_raw or None,
                    views, likes, comments, shares, saves, new_fol,
                    avg_w, comp, r2, r5, fyp, srch, prof,
                    rcurve_s, vcurve_s, src,
                ),
            )
            # Backfill daily_metrics so existing downstream queries automatically see retention & saves
            conn.execute(
                """
                UPDATE daily_metrics
                SET saves = COALESCE(?, saves),
                    avg_watch_sec = COALESCE(?, avg_watch_sec),
                    completion_pct = COALESCE(?, completion_pct),
                    new_followers = COALESCE(?, new_followers)
                WHERE clip_id = ?
                  AND observed_date = (SELECT MAX(observed_date) FROM daily_metrics WHERE clip_id = ?)
                """,
                (saves, avg_w, comp, new_fol, clip_id, clip_id),
            )
            ingested += 1

        audience_ingested = False
        if audience_obj:
            aud_date = str(_pick_field(audience_obj, "observed_date", "date") or today_str)[:10]
            win_days = _opt_int(_pick_field(audience_obj, "window_days", "days")) or 7
            tot_fol = _opt_int(_pick_field(audience_obj, "total_followers", "followers"))
            net_fol = _opt_int(_pick_field(audience_obj, "net_followers", "new_followers"))
            def _j(v: Any) -> str | None:
                if v is None:
                    return None
                return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            conn.execute(
                """
                INSERT INTO channel_audience_analytics (
                    channel_id, observed_date, window_days, observed_at_utc, total_followers, net_followers,
                    active_hours_json, demographics_json, traffic_sources_json,
                    search_queries_json, views_daily_series_json, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(channel_id, observed_date, window_days) DO UPDATE SET
                    observed_at_utc=excluded.observed_at_utc,
                    total_followers=COALESCE(excluded.total_followers, channel_audience_analytics.total_followers),
                    net_followers=COALESCE(excluded.net_followers, channel_audience_analytics.net_followers),
                    active_hours_json=COALESCE(excluded.active_hours_json, channel_audience_analytics.active_hours_json),
                    demographics_json=COALESCE(excluded.demographics_json, channel_audience_analytics.demographics_json),
                    traffic_sources_json=COALESCE(excluded.traffic_sources_json, channel_audience_analytics.traffic_sources_json),
                    search_queries_json=COALESCE(excluded.search_queries_json, channel_audience_analytics.search_queries_json),
                    views_daily_series_json=COALESCE(excluded.views_daily_series_json, channel_audience_analytics.views_daily_series_json),
                    source=excluded.source
                """,
                (
                    cid_scope, aud_date, win_days, now_iso, tot_fol, net_fol,
                    _j(_pick_field(audience_obj, "active_hours", "active_hours_json", "most_active_times")),
                    _j(_pick_field(audience_obj, "demographics", "demographics_json")),
                    _j(_pick_field(audience_obj, "traffic_sources", "traffic_sources_json")),
                    _j(_pick_field(audience_obj, "search_queries", "search_queries_json", "top_searches")),
                    _j(_pick_field(audience_obj, "views_daily_series", "views_daily_series_json", "overview_series")),
                    str(_pick_field(audience_obj, "source") or source_tag),
                ),
            )
            audience_ingested = True

    total_clips = conn.execute("SELECT COUNT(*) FROM clips WHERE channel_id = ?", (cid_scope,)).fetchone()[0]
    studio_clips = conn.execute("SELECT COUNT(DISTINCT clip_id) FROM studio_analytics WHERE channel_id = ?", (cid_scope,)).fetchone()[0]
    daily_ret_clips = conn.execute(
        "SELECT COUNT(DISTINCT d.clip_id) FROM daily_metrics d JOIN clips c ON c.clip_id = d.clip_id "
        "WHERE c.channel_id = ? AND d.avg_watch_sec IS NOT NULL",
        (cid_scope,),
    ).fetchone()[0]
    aud_rows = conn.execute("SELECT COUNT(*) FROM channel_audience_analytics WHERE channel_id = ?", (cid_scope,)).fetchone()[0]
    conn.close()
    return {
        "channel_id": cid_scope,
        "input_file": str(input_path),
        "rows_seen": len(raw_rows),
        "ingested": ingested,
        "audience_ingested": audience_ingested,
        "audience_snapshots_total": aud_rows,
        "unmatched_count": len(unmatched),
        "unmatched_sample": unmatched[:8],
        "studio_analytics_clips": studio_clips,
        "daily_metrics_with_retention_clips": daily_ret_clips,
        "total_clips": total_clips,
        "retention_coverage_pct": round(100.0 * max(studio_clips, daily_ret_clips) / max(total_clips, 1), 1),
    }


def view_curve_summary(db_path: Path = DB_PATH, channel_id: str | None = None) -> dict[str, Any]:
    """Summarize weekly views trajectory, intraday velocity shapes, and TikTok Studio retention coverage."""
    cid_filter: str | None = None
    if channel_id and channel_id.strip().lower() != "all":
        cid_filter = normalize_channel_id(channel_id)
    conn = connect_db(db_path)
    # 1. Per-clip latest matured metrics grouped by ISO publish week
    weekly: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    if cid_filter:
        rows = conn.execute(
            """
            SELECT c.clip_id, c.published_at, c.duration_sec,
                   d.views, d.comments, d.age_hours, d.avg_watch_sec, d.completion_pct, d.saves
            FROM clips c
            JOIN daily_metrics d ON d.clip_id = c.clip_id
            WHERE c.channel_id = ?
              AND d.observed_date = (SELECT MAX(d2.observed_date) FROM daily_metrics d2 WHERE d2.clip_id = c.clip_id)
              AND d.views IS NOT NULL
              AND c.published_at IS NOT NULL
            """,
            (cid_filter,),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT c.clip_id, c.published_at, c.duration_sec,
                   d.views, d.comments, d.age_hours, d.avg_watch_sec, d.completion_pct, d.saves
            FROM clips c
            JOIN daily_metrics d ON d.clip_id = c.clip_id
            WHERE d.observed_date = (SELECT MAX(d2.observed_date) FROM daily_metrics d2 WHERE d2.clip_id = c.clip_id)
              AND d.views IS NOT NULL
              AND c.published_at IS NOT NULL
            """
        ).fetchall()
    ret_pairs: list[tuple[int, float, float]] = []
    for r in rows:
        if r["age_hours"] is not None and float(r["age_hours"]) < 24.0:
            continue
        pub = str(r["published_at"])[:10]
        try:
            dt = datetime.fromisoformat(pub)
            iso_yr, iso_wk, _ = dt.isocalendar()
            wk_key = f"{iso_yr}-W{iso_wk:02d}"
        except ValueError:
            continue
        v = int(r["views"])
        cm = int(r["comments"] or 0)
        weekly[wk_key].append((v, cm, float(r["duration_sec"] or 0.0)))
        if r["avg_watch_sec"] is not None and r["completion_pct"] is not None:
            ret_pairs.append((v, float(r["avg_watch_sec"]), float(r["completion_pct"])))

    weekly_out = []
    for wk in sorted(weekly.keys()):
        items = weekly[wk]
        vs = sorted(x[0] for x in items)
        cs = [x[1] for x in items]
        n = len(vs)
        med = vs[n // 2] if n % 2 == 1 else int(round(0.5 * (vs[n // 2 - 1] + vs[n // 2])))
        p75 = vs[min(n - 1, int(round(0.75 * (n - 1))))]
        weekly_out.append({
            "week": wk,
            "n_mature_clips": n,
            "median_views": med,
            "p75_views": p75,
            "mean_views": int(round(sum(vs) / n)),
            "max_views": max(vs),
            "hit_ge_1k_pct": round(100.0 * sum(1 for v in vs if v >= 1000) / n, 1),
            "hit_ge_3k_pct": round(100.0 * sum(1 for v in vs if v >= 3000) / n, 1),
            "mean_comments": round(sum(cs) / n, 1),
        })

    # 2. Intraday growth curve ratios (first <=12h snapshot vs 24h vs >=72h)
    intra_by_clip: dict[str, list[tuple[float, int]]] = defaultdict(list)
    intra_q = (
        "SELECT clip_id, age_hours, views FROM intraday_metrics WHERE age_hours IS NOT NULL AND views IS NOT NULL"
        + (" AND channel_id = ?" if cid_filter else "")
    )
    for r in conn.execute(intra_q, (cid_filter,) if cid_filter else ()):
        intra_by_clip[str(r["clip_id"])].append((float(r["age_hours"]), int(r["views"])))
    ratios_6_to_24: list[float] = []
    ratios_24_to_72: list[float] = []
    for pts in intra_by_clip.values():
        pts.sort()
        early = [v for h, v in pts if 2.0 <= h <= 12.0 and v > 0]
        d1 = [v for h, v in pts if 20.0 <= h <= 36.0 and v > 0]
        d3 = [v for h, v in pts if h >= 68.0 and v > 0]
        if early and d1:
            ratios_6_to_24.append(d1[-1] / early[0])
        if d1 and d3:
            ratios_24_to_72.append(d3[-1] / d1[0])

    # 3. 1d -> 1w growth from predictions table
    if cid_filter:
        g1w = [
            float(r[0])
            for r in conn.execute(
                "SELECT p.growth_1d_to_1w FROM predictions p JOIN clips c ON c.clip_id = p.clip_id "
                "WHERE c.channel_id = ? AND p.growth_1d_to_1w IS NOT NULL",
                (cid_filter,),
            )
        ]
        total_clips = conn.execute("SELECT COUNT(*) FROM clips WHERE channel_id = ?", (cid_filter,)).fetchone()[0]
        studio_clips = conn.execute("SELECT COUNT(DISTINCT clip_id) FROM studio_analytics WHERE channel_id = ?", (cid_filter,)).fetchone()[0]
        daily_ret_clips = conn.execute(
            "SELECT COUNT(DISTINCT d.clip_id) FROM daily_metrics d JOIN clips c ON c.clip_id = d.clip_id "
            "WHERE c.channel_id = ? AND d.avg_watch_sec IS NOT NULL",
            (cid_filter,),
        ).fetchone()[0]
        aud_row = conn.execute(
            "SELECT channel_id, observed_date, window_days, total_followers, active_hours_json, search_queries_json "
            "FROM channel_audience_analytics WHERE channel_id = ? ORDER BY observed_date DESC LIMIT 1",
            (cid_filter,),
        ).fetchone()
    else:
        g1w = [float(r[0]) for r in conn.execute("SELECT growth_1d_to_1w FROM predictions WHERE growth_1d_to_1w IS NOT NULL")]
        total_clips = conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0]
        studio_clips = conn.execute("SELECT COUNT(DISTINCT clip_id) FROM studio_analytics").fetchone()[0]
        daily_ret_clips = conn.execute("SELECT COUNT(DISTINCT clip_id) FROM daily_metrics WHERE avg_watch_sec IS NOT NULL").fetchone()[0]
        aud_row = conn.execute(
            "SELECT channel_id, observed_date, window_days, total_followers, active_hours_json, search_queries_json "
            "FROM channel_audience_analytics ORDER BY observed_date DESC LIMIT 1"
        ).fetchone()

    by_channel: dict[str, dict[str, Any]] = {}
    for cr in conn.execute(
        "SELECT channel_id, COUNT(*) AS n_clips FROM clips GROUP BY channel_id ORDER BY n_clips DESC"
    ).fetchall():
        ch = str(cr["channel_id"] or DEFAULT_CHANNEL_ID)
        sc = conn.execute("SELECT COUNT(DISTINCT clip_id) FROM studio_analytics WHERE channel_id = ?", (ch,)).fetchone()[0]
        by_channel[ch] = {
            "clips": int(cr["n_clips"]),
            "studio_analytics_clips": int(sc),
        }

    latest_audience = None
    if aud_row:
        latest_audience = {
            "channel_id": aud_row["channel_id"],
            "observed_date": aud_row["observed_date"],
            "window_days": aud_row["window_days"],
            "total_followers": aud_row["total_followers"],
            "active_hours": json.loads(aud_row["active_hours_json"]) if aud_row["active_hours_json"] else None,
            "search_queries": json.loads(aud_row["search_queries_json"]) if aud_row["search_queries_json"] else None,
        }
    conn.close()

    def _med(xs: list[float]) -> float | None:
        if not xs:
            return None
        s = sorted(xs)
        return round(s[len(s) // 2], 3)

    return {
        "channel_id": cid_filter or "all",
        "total_clips": total_clips,
        "studio_analytics_clips": studio_clips,
        "daily_retention_clips": daily_ret_clips,
        "retention_coverage_pct": round(100.0 * max(studio_clips, daily_ret_clips) / max(total_clips, 1), 1),
        "by_channel": by_channel,
        "latest_channel_audience": latest_audience,
        "intraday_clips_tracked": len(intra_by_clip),
        "growth_curves": {
            "n_clips_6h_to_24h": len(ratios_6_to_24),
            "median_6h_to_24h_mult": _med(ratios_6_to_24),
            "n_clips_24h_to_72h": len(ratios_24_to_72),
            "median_24h_to_72h_mult": _med(ratios_24_to_72),
            "n_preds_1d_to_1w": len(g1w),
            "median_1d_to_1w_mult": _med(g1w),
        },
        "weekly_trajectory": weekly_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="SQLite daily telemetry & 1d/1w calibration DB manager.")
    parser.add_argument("--sync", action="store_true", help="Sync data/own_channel.jsonl & prediction logs into SQLite.")
    parser.add_argument("--daily-snapshot", action="store_true", help="Refresh public metrics, grade 1d/1w predictions, and update SQLite.")
    parser.add_argument("--link-post", action="store_true", help="Register/tag a published clip's remote_id and source_lane.")
    parser.add_argument("--intraday-snapshot", action="store_true", help="3x/day public snapshot (clips <=7d) + Prism Reply checkpoint update. Idempotent per slot.")
    parser.add_argument("--force", action="store_true", help="With --intraday-snapshot: re-capture the current slot.")
    parser.add_argument("--max-age-days", type=float, default=7.0)
    parser.add_argument("--merge-intraday-from", type=Path, default=None, help="Merge intraday_metrics from another DB copy (append-only).")
    parser.add_argument("--ingest-studio", type=Path, default=None, help="Ingest private TikTok Studio analytics CSV/JSON/JSONL into SQLite.")
    parser.add_argument("--studio-source", type=str, default="tiktok_studio_export")
    parser.add_argument("--view-curves", action="store_true", help="Print weekly views trajectory, intraday growth multipliers, and retention coverage.")
    parser.add_argument("--comments-db", type=Path, default=None)
    parser.add_argument("--channel", type=str, default=None, help="Channel ID (default: primary; use 'all' with --view-curves).")
    parser.add_argument("--clip-id", type=str, default="")
    parser.add_argument("--remote-id", type=str, default="")
    parser.add_argument("--remote-url", type=str, default="")
    parser.add_argument("--source-lane", type=str, default="", help="timely_news | personal_catalog | debate_podcast")
    parser.add_argument("--source-group", type=str, default="")
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()
    ch = normalize_channel_id(args.channel) if args.channel and args.channel.strip().lower() != "all" else DEFAULT_CHANNEL_ID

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
            channel_id=ch,
            db_path=args.db,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.intraday_snapshot:
        res = intraday_snapshot(
            args.db,
            args.comments_db,
            force=args.force,
            max_age_days=args.max_age_days,
            channel_id=ch,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.ingest_studio:
        print(
            json.dumps(
                ingest_studio_analytics(
                    args.ingest_studio,
                    args.db,
                    source_tag=args.studio_source,
                    channel_id=ch,
                ),
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.view_curves:
        print(json.dumps(view_curve_summary(args.db, channel_id=args.channel), indent=2, ensure_ascii=False))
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
