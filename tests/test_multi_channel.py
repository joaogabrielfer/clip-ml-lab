"""Unit tests for native multi-channel (--channel <id>) config, SQLite migrations & isolation."""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import channels_config as cc  # noqa: E402
import comments_db as cdb  # noqa: E402
import lume_veio as lv  # noqa: E402
import reply_studio as rs  # noqa: E402
import telemetry_db as tdb  # noqa: E402


def test_channels_config_loading_and_archive_partitioning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / ".env").write_text(
        "CLIP_ML_TIKTOK_PROFILE_URL=https://www.tiktok.com/@primary_test\n"
        "CLIP_ML_MEDIA_ARCHIVE_DIR=/tmp/mock-archive\n"
        "CLIP_ML_SOURCE_CHANNELS=https://youtube.com/@src1\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "data" / "channels.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        json.dumps(
            {
                "channels": {
                    "multi_voice_hub": {
                        "display_name": "Hub",
                        "profile_url": "https://www.tiktok.com/@hub_test",
                        "source_channels": ["https://youtube.com/@c1", "https://youtube.com/@c2"],
                        "media_archive_subdir": "multi_voice_hub",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    for k in ("CLIP_ML_MEDIA_ARCHIVE_DIR", "CLIP_ML_TIKTOK_PROFILE_URL", "CLIP_ML_SOURCE_CHANNELS"):
        monkeypatch.delenv(k, raising=False)
    reg = cc.load_channels_registry(config_path=cfg_path, root=tmp_path)
    assert "primary" in reg and "multi_voice_hub" in reg
    assert reg["primary"]["profile_url"] == "https://www.tiktok.com/@primary_test"
    assert len(reg["multi_voice_hub"]["source_channels"]) == 2
    assert cc.resolve_media_archive_dir("primary", config_path=cfg_path, root=tmp_path) == Path("/tmp/mock-archive")
    assert cc.resolve_media_archive_dir("multi_voice_hub", config_path=cfg_path, root=tmp_path) == Path(
        "/tmp/mock-archive/multi_voice_hub"
    )
    with pytest.raises(ValueError):
        cc.normalize_channel_id("bad channel!")


def test_legacy_db_migration_and_multi_channel_studio_isolation(tmp_path: Path):
    db_path = tmp_path / "legacy.db"
    # Build a legacy schema without channel_id on clips/studio_analytics/channel_audience_analytics
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE clips (clip_id TEXT PRIMARY KEY, folder TEXT, remote_id TEXT, remote_url TEXT,
            platform TEXT, source_group TEXT, source_lane TEXT, title TEXT, duration_sec REAL,
            duration_bucket TEXT, published_at TEXT, updated_at_utc TEXT);
        CREATE TABLE daily_metrics (clip_id TEXT NOT NULL, observed_date TEXT NOT NULL, observed_at_utc TEXT,
            age_hours REAL, views INTEGER, likes INTEGER, comments INTEGER, shares INTEGER, saves INTEGER,
            avg_watch_sec REAL, completion_pct REAL, new_followers INTEGER, source TEXT,
            PRIMARY KEY (clip_id, observed_date));
        CREATE TABLE edit_metrics (clip_id TEXT PRIMARY KEY, edit_status TEXT, edit_score_0_100 REAL);
        CREATE TABLE intraday_metrics (clip_id TEXT NOT NULL, observed_at_utc TEXT NOT NULL, slot_key TEXT,
            slot_label TEXT, remote_id TEXT, age_hours REAL, views INTEGER, likes INTEGER, comments INTEGER,
            shares INTEGER, source TEXT, PRIMARY KEY (clip_id, observed_at_utc));
        CREATE TABLE studio_analytics (clip_id TEXT NOT NULL, observed_date TEXT NOT NULL, observed_at_utc TEXT,
            remote_id TEXT, views INTEGER, likes INTEGER, comments INTEGER, shares INTEGER, saves INTEGER,
            new_followers INTEGER, avg_watch_sec REAL, completion_pct REAL, retention_2s_pct REAL,
            retention_5s_pct REAL, fyp_traffic_pct REAL, search_traffic_pct REAL, profile_traffic_pct REAL,
            retention_curve_json TEXT, view_curve_json TEXT, source TEXT, PRIMARY KEY (clip_id, observed_date));
        CREATE TABLE channel_audience_analytics (observed_date TEXT NOT NULL, window_days INTEGER NOT NULL DEFAULT 7,
            observed_at_utc TEXT, total_followers INTEGER, net_followers INTEGER, active_hours_json TEXT,
            demographics_json TEXT, traffic_sources_json TEXT, search_queries_json TEXT, views_daily_series_json TEXT,
            source TEXT, PRIMARY KEY (observed_date, window_days));
        INSERT INTO clips (clip_id, folder, remote_id, title, published_at)
        VALUES ('post-001', 'post-001', '111', 'Old primary clip', '2026-12-01T12:00:00Z');
        INSERT INTO daily_metrics (clip_id, observed_date, age_hours, views, comments)
        VALUES ('post-001', '2026-12-03', 48.0, 2500, 30);
        INSERT INTO channel_audience_analytics (observed_date, window_days, total_followers)
        VALUES ('2026-12-10', 7, 1000);
        """
    )
    conn.commit()
    conn.close()

    # Migrates cleanly without losing legacy primary data
    tdb.link_post(
        clip_id="hub-001",
        remote_id="222",
        title="Second channel clip",
        duration_sec=68.0,
        channel_id="multi_voice_hub",
        db_path=db_path,
    )
    conn = tdb.connect_db(db_path)
    conn.execute("UPDATE clips SET published_at = '2026-12-05T12:00:00Z' WHERE clip_id = 'hub-001'")
    conn.execute(
        "INSERT INTO daily_metrics (clip_id, observed_date, age_hours, views, comments) VALUES ('hub-001', '2026-12-07', 48.0, 9000, 120)"
    )
    conn.commit()
    conn.close()

    # Ingest Studio audience analytics on the SAME observed_date for two distinct channels (no PK collision!)
    st_primary = tmp_path / "studio_primary.json"
    st_primary.write_text(
        json.dumps(
            {
                "clips": [{"clip_id": "post-001", "observed_date": "2026-12-10", "retention_5s_pct": 52.0, "avg_watch_sec": 19.0, "completion_pct": 21.0}],
                "audience": {"observed_date": "2026-12-10", "window_days": 7, "total_followers": 1050, "active_hours": {"peak_hours_local": ["20:00"]}},
            }
        ),
        encoding="utf-8",
    )
    st_hub = tmp_path / "studio_hub.json"
    st_hub.write_text(
        json.dumps(
            {
                "clips": [{"clip_id": "hub-001", "observed_date": "2026-12-10", "retention_5s_pct": 64.0, "avg_watch_sec": 28.5, "completion_pct": 33.0}],
                "audience": {"observed_date": "2026-12-10", "window_days": 7, "total_followers": 420, "active_hours": {"peak_hours_local": ["19:00"]}},
            }
        ),
        encoding="utf-8",
    )
    res_p = tdb.ingest_studio_analytics(st_primary, db_path=db_path, channel_id="primary")
    res_h = tdb.ingest_studio_analytics(st_hub, db_path=db_path, channel_id="multi_voice_hub")
    assert res_p["channel_id"] == "primary" and res_p["ingested"] == 1 and res_p["audience_ingested"]
    assert res_h["channel_id"] == "multi_voice_hub" and res_h["ingested"] == 1 and res_h["audience_ingested"]

    # Curves filter cleanly per channel AND show both in pooled summary
    curves_all = tdb.view_curve_summary(db_path=db_path)
    assert curves_all["total_clips"] == 2
    assert set(curves_all["by_channel"].keys()) == {"primary", "multi_voice_hub"}

    curves_hub = tdb.view_curve_summary(db_path=db_path, channel_id="multi_voice_hub")
    assert curves_hub["channel_id"] == "multi_voice_hub"
    assert curves_hub["total_clips"] == 1
    assert curves_hub["latest_channel_audience"]["total_followers"] == 420

    # Intraday snapshot is idempotent per (channel_id, slot_key) so channel 2 can capture the same slot
    now = datetime(2026, 12, 11, 16, 0, tzinfo=timezone.utc)
    comments_db = tmp_path / "comments.db"
    snap_p = tdb.intraday_snapshot(
        db_path=db_path,
        comments_db_path=comments_db,
        now=now,
        channel_id="primary",
        fetcher=lambda: {"111": {"views": 2600, "likes": 120, "comments": 31, "shares": 8, "published_at_utc": "2026-12-10T12:00:00Z"}},
    )
    snap_h = tdb.intraday_snapshot(
        db_path=db_path,
        comments_db_path=comments_db,
        now=now,
        channel_id="multi_voice_hub",
        fetcher=lambda: {"222": {"views": 9500, "likes": 450, "comments": 130, "shares": 40, "published_at_utc": "2026-12-10T12:00:00Z"}},
    )
    assert snap_p["status"] == "captured" and snap_p["channel_id"] == "primary"
    assert snap_h["status"] == "captured" and snap_h["channel_id"] == "multi_voice_hub"


def test_veio_and_faisca_channel_isolation(tmp_path: Path):
    clip_db = tmp_path / "clips.db"
    comments_db = tmp_path / "comments.db"
    tdb.link_post(clip_id="p1", remote_id="1001", title="Primary", channel_id="primary", db_path=clip_db)
    tdb.link_post(clip_id="e1", remote_id="2002", title="Econ Lab", channel_id="everyday_econ_lab", db_path=clip_db)
    now = datetime(2026, 12, 11, 18, 0, tzinfo=timezone.utc)
    c = tdb.connect_db(clip_db)
    c.execute("UPDATE clips SET published_at = '2026-12-10T18:00:00Z'")
    c.commit()
    c.close()

    lv.log_discoveries_to_db(
        [{"video_id": "yt_abc", "channel": "Src", "title": "Ep", "source_lane": "debate_podcast", "veio_score": 8.2}],
        db_path=clip_db,
        channel_id="everyday_econ_lab",
    )
    c = tdb.connect_db(clip_db)
    row = c.execute("SELECT channel_id FROM veio_discoveries WHERE video_id = 'yt_abc'").fetchone()
    c.close()
    assert row["channel_id"] == "everyday_econ_lab"

    # Comments DB migration + channel-scoped reply queue
    cconn = cdb.connect(comments_db)
    for cid, clip_id, txt in [
        ("c1", "p1", "mas como funciona isso na pratica? voce acha que muda mesmo?"),
        ("c2", "e1", "com salario minimo hoje nao sobra nada no mercado, como resolver?"),
    ]:
        cconn.execute(
            """
            INSERT INTO comments (comment_id, source_type, platform, clip_id, text, commented_at_utc, likes, category, is_toxic)
            VALUES (?, 'own', 'tiktok', ?, ?, '2026-12-11T10:00:00Z', 12, 'question', 0)
            """,
            (cid, clip_id, txt),
        )
    cconn.commit()
    cconn.close()

    q = rs.build_queue(
        db_path=comments_db,
        clip_db_path=clip_db,
        do_assign=False,
        now=now,
        min_score=0.0,
        channel_id="everyday_econ_lab",
    )
    assert [it["clip_id"] for it in q["queue"]] == ["e1"]


def test_multichannel_sqlite_prediction_grading(tmp_path: Path):
    db_path = tmp_path / "mc_grade.db"
    tdb.link_post(clip_id="hub-01", remote_id="9001", title="Hub A", duration_sec=70.0, channel_id="multi_voice_hub", db_path=db_path)
    tdb.link_post(clip_id="hub-02", remote_id="9002", title="Hub B", duration_sec=65.0, channel_id="multi_voice_hub", db_path=db_path)
    conn = tdb.connect_db(db_path)
    with conn:
        conn.execute(
            "INSERT INTO predictions (clip_id, model_version, predicted_score_0_100, predicted_tier) VALUES ('hub-01', 'lume-farol-3.0', 78.0, 'A')"
        )
        conn.execute(
            "INSERT INTO predictions (clip_id, model_version, predicted_score_0_100, predicted_tier) VALUES ('hub-02', 'lume-farol-3.0', 45.0, 'B')"
        )
        conn.execute(
            "INSERT INTO intraday_metrics (clip_id, observed_at_utc, slot_key, slot_label, remote_id, age_hours, views, likes, comments, shares, source, channel_id) "
            "VALUES ('hub-01', '2026-12-16T12:00:00Z', '2026-12-16@10', '10:00', '9001', 30.0, 420, 30, 8, 2, 'test', 'multi_voice_hub')"
        )
        conn.execute(
            "INSERT INTO intraday_metrics (clip_id, observed_at_utc, slot_key, slot_label, remote_id, age_hours, views, likes, comments, shares, source, channel_id) "
            "VALUES ('hub-02', '2026-12-16T12:00:00Z', '2026-12-16@10', '10:00', '9002', 30.0, 90, 5, 1, 0, 'test', 'multi_voice_hub')"
        )
    conn.close()

    res = tdb.grade_sqlite_predictions(db_path=db_path)
    assert res["ok"] is True
    assert res["newly_graded_d1"] == 2
    assert res["newly_graded_d1_by_channel"]["multi_voice_hub"] == 2

    conn = tdb.connect_db(db_path)
    r1 = conn.execute("SELECT d1_views, d1_actual_pct FROM predictions WHERE clip_id = 'hub-01'").fetchone()
    r2 = conn.execute("SELECT d1_views, d1_actual_pct FROM predictions WHERE clip_id = 'hub-02'").fetchone()
    conn.close()
    assert r1["d1_views"] == 420 and r1["d1_actual_pct"] == 100.0
    assert r2["d1_views"] == 90 and r2["d1_actual_pct"] == 50.0
