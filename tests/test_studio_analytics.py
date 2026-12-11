"""Tests for TikTok Studio per-clip retention & channel audience timing ingestion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from telemetry_db import connect_db, ingest_studio_analytics, view_curve_summary


def _seed_db(db_path: Path) -> None:
    conn = connect_db(db_path)
    with conn:
        conn.execute(
            "INSERT INTO clips (clip_id, folder, remote_id, title, duration_sec, published_at) "
            "VALUES ('c_001', 'post-001', '759000111222', 'Salário mínimo', 65.0, '2026-12-08T15:00:00Z')"
        )
        conn.execute(
            "INSERT INTO daily_metrics (clip_id, observed_date, age_hours, views, likes, comments, shares, source) "
            "VALUES ('c_001', '2026-12-10', 48.0, 4200, 310, 45, 22, 'public')"
        )
    conn.close()


def test_ingest_studio_json_clips_and_audience(tmp_path: Path) -> None:
    db = tmp_path / "telemetry.db"
    _seed_db(db)
    payload = {
        "clips": [
            {
                "remote_id": "759000111222",
                "observed_date": "2026-12-10",
                "avg_watch_sec": "0:24",
                "completion_pct": "34.5%",
                "retention_2s_pct": 68.2,
                "retention_5s_pct": 51.4,
                "saves": 88,
                "new_followers": 19,
                "fyp_traffic_pct": 91.0,
                "retention_curve": [{"sec": 0, "pct": 100}, {"sec": 5, "pct": 51.4}, {"sec": 65, "pct": 34.5}],
            }
        ],
        "audience": {
            "observed_date": "2026-12-10",
            "window_days": 7,
            "total_followers": 12450,
            "net_followers": 380,
            "active_hours": {"peak_hours_local": [12, 19, 20, 21], "mon": {"20": 920}},
            "search_queries": [{"query": "escala 6x1", "share_pct": 14.2}],
        },
    }
    src = tmp_path / "studio.json"
    src.write_text(json.dumps(payload), encoding="utf-8")

    res = ingest_studio_analytics(src, db_path=db, source_tag="test_studio")
    assert res["ingested"] == 1
    assert res["audience_ingested"] is True
    assert res["retention_coverage_pct"] == 100.0

    conn = connect_db(db)
    dm = conn.execute("SELECT saves, avg_watch_sec, completion_pct, new_followers FROM daily_metrics WHERE clip_id='c_001'").fetchone()
    assert dm["saves"] == 88
    assert abs(dm["avg_watch_sec"] - 24.0) < 1e-6
    assert abs(dm["completion_pct"] - 34.5) < 1e-6
    assert dm["new_followers"] == 19
    conn.close()

    curves = view_curve_summary(db)
    assert curves["studio_analytics_clips"] == 1
    assert curves["latest_channel_audience"]["total_followers"] == 12450
    assert curves["latest_channel_audience"]["active_hours"]["peak_hours_local"] == [12, 19, 20, 21]


def test_ingest_studio_csv_pt_br(tmp_path: Path) -> None:
    db = tmp_path / "telemetry.db"
    _seed_db(db)
    csv_file = tmp_path / "studio.csv"
    csv_file.write_text(
        "Link do vídeo,Tempo médio de visualização,Assistiram ao vídeo completo,Salvos,Novos seguidores\n"
        "https://www.tiktok.com/@creator/video/759000111222,19.4s,28.1%,42,9\n",
        encoding="utf-8",
    )
    res = ingest_studio_analytics(csv_file, db_path=db)
    assert res["ingested"] == 1
    assert res["unmatched_count"] == 0
