from __future__ import annotations

import sqlite3
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

import channel_reach as cr
import channels_config as cc
import lume_propose as lp
import lume_veio as lv

START = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
TEST = {"id": "t", "start": "2026-03-01", "block_days": 3, "n_blocks": 12, "arms": [4, 9]}


def _db(tmp_path: Path, clips: list[tuple[str, datetime, float]], ages: tuple[float, ...] = (3.0, 9.0, 26.0), scores: dict[str, float] | None = None) -> Path:
    """Clips with a published time and a level: log views = level + 0.5 * log(age)."""
    db = tmp_path / "t.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE clips (clip_id, published_at, channel_id, remote_id);"
        "CREATE TABLE daily_metrics (clip_id, observed_at_utc, views, age_hours);"
        "CREATE TABLE intraday_metrics (clip_id, observed_at_utc, views, age_hours);"
        "CREATE TABLE predictions (clip_id, model_version, predicted_score_0_100, predicted_at_utc);"
    )
    for cid, pub, level in clips:
        conn.execute("INSERT INTO clips VALUES (?, ?, 'primary', NULL)", (cid, pub.isoformat()))
        for age in ages:
            table = "daily_metrics" if age >= 24 else "intraday_metrics"
            conn.execute(f"INSERT INTO {table} VALUES (?, ?, ?, ?)", (cid, (pub + timedelta(hours=age)).isoformat(), float(np.expm1(level + 0.5 * np.log(age))), age))
        conn.execute("INSERT INTO predictions VALUES (?, ?, ?, ?)", (cid, cr.FAROL_ID, (scores or {}).get(cid, 50.0), (pub - timedelta(hours=1)).isoformat()))
    conn.commit()
    conn.close()
    return db


def test_heat_never_reads_views_observed_later(tmp_path: Path):
    clips = [(f"c{k}", START + timedelta(hours=3 * k), 5.0) for k in range(60)]
    now = START + timedelta(hours=3 * 60)
    base = cr.HeatModel(cr.load_clips("primary", _db(tmp_path, clips))).at(now.timestamp() / 3600)
    assert base is not None and abs(base["heat"]) < 0.05
    # the newest clip explodes, but only its later snapshots show it
    db = tmp_path / "t.db"
    conn = sqlite3.connect(db)
    conn.execute("UPDATE daily_metrics SET views = 900000 WHERE clip_id IN ('c57', 'c58', 'c59')")
    conn.execute("UPDATE intraday_metrics SET views = 900000 WHERE clip_id = 'c59' AND observed_at_utc > ?", (now.isoformat(),))
    conn.commit()
    conn.close()
    assert cr.HeatModel(cr.load_clips("primary", db)).at(now.timestamp() / 3600) == base


def test_packaged_and_imported_rows_are_one_clip(tmp_path: Path):
    db = _db(tmp_path, [("jones_a", START, 5.0)])
    conn = sqlite3.connect(db)
    conn.execute("UPDATE clips SET remote_id = '1'")
    conn.executemany("INSERT INTO clips VALUES (?, NULL, 'primary', ?)", [("a", "1"), ("b", "2"), ("not_posted", None)])
    conn.execute("UPDATE predictions SET clip_id = 'a'")
    conn.execute("INSERT INTO intraday_metrics SELECT 'a', observed_at_utc, views, age_hours FROM intraday_metrics")
    conn.execute("INSERT INTO intraday_metrics VALUES ('b', ?, 100, 2.0)", ((START + timedelta(hours=5)).isoformat(),))
    conn.commit()
    conn.close()
    clips = cr.load_clips("primary", db)
    assert set(clips) == {"1", "2"} and len(clips["1"]["obs"]) == 3
    # not imported yet: the publish time comes from the snapshot age
    assert clips["2"]["published"] == pytest.approx((START + timedelta(hours=3)).timestamp() / 3600)
    [row] = cr._mature(clips, date(2026, 1, 1), db)
    assert row["farol"] == 50.0


def test_heat_level_follows_recent_clips(tmp_path: Path):
    clips = [(f"c{k}", START + timedelta(hours=3 * k), 5.0 + 0.1 * (k % 3) + (2.0 if k >= 52 else 0.0)) for k in range(60)]
    db = _db(tmp_path, clips)
    assert cr.channel_heat("primary", START + timedelta(hours=180), db)["level"] == "hot"
    assert cr.channel_heat("primary", START + timedelta(hours=20), db)["level"] == "unknown"
    assert cr.channel_heat("other_channel", START + timedelta(hours=180), db)["level"] == "unknown"


def test_heat_test_waits_for_enough_days(tmp_path: Path):
    # the level swings every 4 days and the Farol score is constant, so only heat can order the clips
    clips = [(f"c{k}", START + timedelta(hours=6 * k), 5.0 + (2.0 if k // 16 % 2 else 0.0)) for k in range(160)]
    db = _db(tmp_path, clips, scores={f"c{k}": 50.0 + k % 2 for k in range(160)})
    early = cr.evaluate_heat("primary", date(2026, 1, 30), db)
    assert early["status"] == "collecting" and "gain_ci95_pp" not in early
    res = cr.evaluate_heat("primary", date(2026, 1, 1), db, n_boot=200)
    assert res["n_days"] >= cr.HEAT_TEST_DAYS and res["status"] == "confirmed"


def test_volume_blocks_are_paired_and_fixed():
    days = [date(2026, 3, 1) + timedelta(days=k) for k in range(36)]
    arms = [cr.volume_arm(TEST, d) for d in days]
    assert arms == [cr.volume_arm(TEST, d) for d in days]
    assert Counter(a["posts"] for a in arms) == {4: 18, 9: 18}
    for pair in range(6):
        assert {arms[pair * 6]["posts"], arms[pair * 6 + 3]["posts"]} == {4, 9}
    assert sum(a["washout_day"] for a in arms) == 12
    assert cr.volume_arm(TEST, date(2026, 2, 28)) is None and cr.volume_arm(TEST, date(2026, 4, 6)) is None
    assert cr.volume_arm(None, days[0]) is None


@pytest.mark.parametrize("lift", [0.0, 1.0])
def test_volume_readout_recovers_the_effect_on_the_best_clips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lift: float):
    monkeypatch.setattr(cr, "channel_rules", lambda cid: {"volume_test": TEST})
    clips, scores = [], {}
    for k in range(36):
        d = date(2026, 3, 1) + timedelta(days=k)
        posts = cr.volume_arm(TEST, d)["posts"]
        for j in range(posts):
            cid = f"d{k}_{j}"
            clips.append((cid, datetime(d.year, d.month, d.day, 12, tzinfo=timezone.utc) + timedelta(minutes=30 * j), 5.0 - 0.2 * j + (lift if posts == 4 else 0.0)))
            scores[cid] = 90.0 - j
    res = cr.evaluate_volume("primary", _db(tmp_path, clips, scores=scores))
    assert res["status"] == "done" and res["pairs_done"] == 6 and res["off_plan_days"] == []
    assert res["top_clips_views_ratio_low_vs_high"] == pytest.approx(np.exp(lift), rel=0.02)
    assert (res["randomization_p_top_clips"] < 0.05) == (lift > 0)


def test_exact_post_counts_only_on_test_dates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db = _db(tmp_path, [("a", START, 5.0)])
    monkeypatch.setattr(cr, "channel_rules", lambda cid: {"volume_test": TEST} if cid == "primary" else {})
    now = datetime(2026, 2, 27, 15, tzinfo=timezone.utc)
    plan, other = cr.daily_plan("primary", now, db), cr.daily_plan("other", now, db)
    assert list(plan["posts_by_day"]) == ["2026-03-01", "2026-03-02"] and "exactly" in plan["rules"][0]
    assert other["posts_by_day"] == {} and not any("exactly" in r for r in other["rules"])


def test_policy_file_is_the_only_60s_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = tmp_path / "channels.json"
    cfg.write_text('{"channels": {"extra": {"min_ge60_share": 0.5}}}')
    policy = tmp_path / "policy.json"
    monkeypatch.setattr(cc, "POLICY_PATH", policy)
    long = {"video_id": "a", "start_sec": 0, "end_sec": 70, "duration_sec": 70, "farol_score_0_100": 50, "farol_tier": "B", "transcript": "um"}
    shorts = [{"video_id": f"s{k}", "start_sec": 0, "end_sec": 30, "duration_sec": 30, "farol_score_0_100": 90 - k, "farol_tier": "A", "transcript": f"tema{k}"} for k in range(4)]
    for share, longs in ((0.0, 0), (0.45, 1)):
        policy.write_text(f'{{"min_ge60_share": {share}}}')
        assert cc.get_channel_config("extra", config_path=cfg)["min_ge60_share"] == share
        for dpp in (True, False):
            slate = lp.select_balanced_slate([dict(c) for c in [*shorts, long]], count=2, min_ge60_ratio=cc.ge60_share(), use_dpp=dpp)
            assert sum(c["duration_sec"] >= 60 for c in slate) == longs


def test_own_source_is_matched_by_handle():
    tracked = ["https://www.youtube.com/@FulanaDeTal/videos"]
    assert cc.is_own_source("Fulana de Tal", tracked)
    assert not cc.is_own_source("Podcast X", tracked) and not cc.is_own_source("", tracked) and not cc.is_own_source(None, tracked)


def _scout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rules: dict) -> list[dict]:
    db = tmp_path / "s.db"
    conn = sqlite3.connect(db)
    lv.ensure_veio_table(conn)
    conn.executescript("CREATE TABLE clips (clip_id, source_group, channel_id); CREATE TABLE daily_metrics (clip_id, views);")
    for vid, best in (("provenEp001", 5000), ("ordinaryEp1", 200)):
        conn.executemany("INSERT INTO clips VALUES (?, ?, 'primary')", [(f"{vid}{k}", vid) for k in range(9)])
        conn.execute("INSERT INTO daily_metrics VALUES (?, ?)", (f"{vid}0", best))
    conn.commit()
    conn.close()
    monkeypatch.setattr(lv, "channel_rules", lambda cid=None: rules)
    old = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()

    def playlist(target: str, start: int = 1, end: int = 20, timeout_sec: int = 45):
        if "@fulana" in target and start == 1:
            return [{"id": f"ownVideo{k:03d}", "title": f"Conversa {k}", "channel": "Fulana", "duration": 5400, "view_count": 900000, "timestamp": old} for k in range(6)]
        if target.startswith("ytsearch12"):
            guests = [{"id": f"guestEp{k:04d}", "title": f"Fulana no podcast {k}", "channel": "Podcast X", "duration": 5400, "view_count": 9000, "timestamp": old} for k in range(6)]
            return guests + [{"id": v, "title": "Fulana", "channel": "Podcast X", "duration": 5400, "view_count": 9000, "timestamp": old} for v in ("provenEp001", "ordinaryEp1")]
        return []

    return lv.run_discovery(
        channels=["https://www.youtube.com/@fulana/videos"], search_queries=["Fulana"], catalog_sample=0, use_buzz=False, db_path=db, log_db=False,
        top_episodes=8, playlist_fetcher=playlist, meta_fetcher=lambda url: None,
    )["top_episodes"]


def test_scout_limits_own_channel_and_keeps_proven_episodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    rules = {"own_channel_max_share": 0.15, "proven_episode_min_views": 1000, "proven_episode_clip_cap": 20}
    eps = _scout(tmp_path, monkeypatch, rules)
    assert sum(e["channel"] == "Fulana" for e in eps) == 1
    proven = next(e for e in eps if e["video_id"] == "provenEp001")
    assert (proven["cuts_taken"], proven["clip_cap"], proven["fatigue_cuts"]) == (9, 20, 0)
    assert "ordinaryEp1" not in {e["video_id"] for e in eps}


def test_scout_without_rules_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    eps = _scout(tmp_path, monkeypatch, {})
    assert sum(e["channel"] == "Fulana" for e in eps) == 6
    assert "provenEp001" not in {e["video_id"] for e in eps}


def test_backfill_respects_the_own_channel_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(lp, "channel_rules", lambda cid=None: {"own_channel_max_share": 0.15})
    monkeypatch.setattr(lp, "get_channel_config", lambda cid=None: {"source_channels": ["https://www.youtube.com/@fulana/videos"]})
    db = tmp_path / "b.db"
    conn = lp.connect_db(db)
    conn.execute("CREATE TABLE IF NOT EXISTS veio_video_meta (video_id TEXT, channel TEXT)")
    conn.executemany("INSERT INTO veio_video_meta (video_id, channel) VALUES (?, 'Fulana')", [("own1",), ("own2",), ("own3",)])
    conn.commit()
    conn.close()

    def row(vid: str, score: float) -> dict:
        return {"backlog_id": vid, "video_id": vid, "start_sec": 0, "end_sec": 30, "duration_sec": 30, "farol_tier": "A", "farol_score_0_100": score, "source_channel": ""}

    monkeypatch.setattr(lp, "list_backlog", lambda **k: [row("own1", 95), row("own2", 94), row("own3", 93), row("guest1", 80), row("guest2", 79)])
    monkeypatch.setattr(lp, "apply_7d_topic_saturation_penalty", lambda items, **k: items)
    out, added = lp._backfill_tier_a_from_backlog([], channel_id="primary", count=9, target_tier_a=5, db_path=db)
    assert added == 3 and sorted(c["video_id"] for c in out) == ["guest1", "guest2", "own1"]
