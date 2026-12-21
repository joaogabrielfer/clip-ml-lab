"""Unit tests for Lume Veio 1.1: real publish/live-end dates, next-day deferral queue & Whisper fallback."""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import lume_veio as lv  # noqa: E402
import transcribe_ephemeral as te  # noqa: E402
import whisper_transcribe as wt  # noqa: E402


def _ts(iso: str) -> float:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def test_resolve_publish_timestamp_vod_live_and_unknown():
    # Regular VOD with exact timestamp
    vod_ts = _ts("2026-12-15T15:00:00Z")
    ts, src, live_st = lv.resolve_publish_timestamp({"timestamp": vod_ts, "live_status": "not_live"})
    assert ts == vod_ts and src == "yt_timestamp" and live_st == "not_live"

    # Finished live: prefers stream-end timestamp over release_timestamp (start)
    start_ts = _ts("2026-12-15T18:00:00Z")
    end_ts = _ts("2026-12-15T21:10:00Z")
    ts2, src2, live_st2 = lv.resolve_publish_timestamp(
        {"was_live": True, "live_status": "was_live", "release_timestamp": start_ts, "timestamp": end_ts, "duration": 11400}
    )
    assert ts2 == end_ts and src2 == "live_end_timestamp" and live_st2 == "was_live"

    # Finished live with only start + duration -> estimates live end as start + duration
    ts3, src3, _ = lv.resolve_publish_timestamp(
        {"was_live": True, "live_status": "was_live", "release_timestamp": start_ts, "duration": 7200}
    )
    assert ts3 == start_ts + 7200 and src3 == "live_start_plus_duration"

    # Ongoing live -> never treated as ready
    ts4, src4, live_st4 = lv.resolve_publish_timestamp({"live_status": "is_live", "is_live": True})
    assert ts4 is None and src4 == "live_ongoing" and live_st4 == "is_live"

    # Missing date -> never fabricates fake 7.0 age
    ts5, src5, _ = lv.resolve_publish_timestamp({"title": "No date metadata"})
    assert ts5 is None and src5 == "unknown"


def test_embargo_fields_never_fake_7_days():
    now = _ts("2026-12-16T12:00:00Z")
    # 10 hours old -> embargoed with exact +24h release timestamp
    pub10 = _ts("2026-12-16T02:00:00Z")
    emb = lv.compute_embargo_fields(pub10, "live_end_timestamp", "was_live", now, embargo_hours=24.0)
    assert emb["ready_to_cut"] is False
    assert emb["embargo_status"] == "embargoed_lt24h"
    assert emb["age_hours"] == 10.0
    assert emb["hours_until_release"] == 14.0
    assert emb["published_at_utc"] == "2026-12-16T02:00:00+00:00"
    assert emb["release_at_utc"] == "2026-12-17T02:00:00+00:00"
    assert emb["release_at_local"] == "2026-12-16T23:00:00-03:00"
    assert emb["age_is_estimated"] is False

    # Unknown date -> age_days is None & age_is_estimated is True (never fake 7.0)
    unk = lv.compute_embargo_fields(None, "unknown", "not_live", now, embargo_hours=24.0)
    assert unk["age_days"] is None
    assert unk["age_hours"] is None
    assert unk["age_is_estimated"] is True
    assert unk["embargo_status"] == "unknown_date"


def test_defer_queue_auto_enqueue_and_next_day_promotion(tmp_path: Path):
    db_path = tmp_path / "telemetry.db"
    conn = sqlite3.connect(str(db_path))
    lv.ensure_veio_table(conn)
    conn.commit()
    conn.close()

    day1 = _ts("2026-12-16T12:00:00Z")
    # One mature video (48h old) and one brand-new live (6h after live end -> embargoed)
    flat_items = [
        {"id": "matureVid01", "title": "Debate antigo mas forte", "view_count": 40000, "duration": 2400, "channel": "Canal A"},
        {"id": "freshLive02", "title": "Live urgente sobre escala 6x1", "view_count": 90000, "duration": 5400, "channel": "Canal A"},
    ]
    meta_by_id = {
        "matureVid01": {
            "id": "matureVid01",
            "title": "Debate antigo mas forte",
            "channel": "Canal A",
            "duration": 2400,
            "view_count": 40000,
            "timestamp": _ts("2026-12-14T12:00:00Z"),
            "live_status": "not_live",
        },
        "freshLive02": {
            "id": "freshLive02",
            "title": "Live urgente sobre escala 6x1",
            "channel": "Canal A",
            "duration": 5400,
            "view_count": 90000,
            "release_timestamp": _ts("2026-12-16T04:00:00Z"),
            "timestamp": _ts("2026-12-16T06:00:00Z"),
            "was_live": True,
            "live_status": "was_live",
        },
    }

    def fake_playlist(target: str, start: int = 1, end: int = 20, timeout_sec: int = 45):
        return flat_items if start == 1 else []

    def fake_meta(url: str):
        for vid, m in meta_by_id.items():
            if vid in url:
                return dict(m)
        return None

    # Day 1 run: freshLive02 is <24h -> excluded from top_episodes and auto-queued for Day 2
    r1 = lv.run_discovery(
        channels=["https://youtube.com/@canal_a"],
        search_queries=[],
        catalog_sample=0,
        use_buzz=False,
        db_path=db_path,
        channel_id="primary",
        now_ts=day1,
        playlist_fetcher=fake_playlist,
        meta_fetcher=fake_meta,
    )
    assert r1["model_version"] in ("lume-veio-1.1", "lume-veio-2.0")
    assert [e["video_id"] for e in r1["top_episodes"]] == ["matureVid01"]
    assert r1["top_episodes"][0]["age_hours"] == 48.0
    assert r1["top_episodes"][0]["age_days"] == 2.0
    assert r1["n_deferred_lt24h"] == 1
    assert r1["deferred_queue"][0]["video_id"] == "freshLive02"
    assert r1["deferred_queue"][0]["release_at_utc"] == "2026-12-17T06:00:00+00:00"

    # Another channel does NOT see primary's deferred queue
    snap_other = lv.get_defer_queue_snapshot(db_path, "everyday_econ_lab", now_ts=day1)
    assert snap_other["n_pending"] == 0

    # Day 2 run (after 2026-12-17T06:00Z): even if YouTube playlist no longer lists freshLive02,
    # Lume Veio automatically promotes it from veio_defer_queue!
    day2 = _ts("2026-12-17T10:00:00Z")
    r2 = lv.run_discovery(
        channels=["https://youtube.com/@canal_a"],
        search_queries=[],
        catalog_sample=0,
        use_buzz=False,
        db_path=db_path,
        channel_id="primary",
        now_ts=day2,
        playlist_fetcher=lambda *a, **k: [],  # empty feed today!
        meta_fetcher=fake_meta,
    )
    assert "freshLive02" in r2["promoted_from_queue"]
    assert [e["video_id"] for e in r2["top_episodes"]] == ["freshLive02"]
    assert r2["top_episodes"][0]["from_defer_queue"] is True
    assert r2["top_episodes"][0]["ready_to_cut"] is True
    assert r2["top_episodes"][0]["age_hours"] == 28.0


def test_whisper_fallback_mines_captionless_episode_and_caches_vtt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Mock yt-dlp caption call to produce zero subtitle files
    class DummyProc:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(lv.subprocess, "run", lambda *a, **k: DummyProc())
    monkeypatch.setattr(lv, "_attach_farol_silver_labels", lambda *a, **k: None)  # never call a live GPU worker

    # Build a synthetic multi-cue WEBVTT (>90s of PT-BR speech) via fake Whisper runner
    sample_sentences = [
        "Vocês acham normal trabalhar seis dias na semana para ganhar salário mínimo e não conseguir pagar o mercado?",
        "Olha o absurdo que aconteceu ontem no Congresso quando votaram contra a redução da jornada de trabalho.",
        "Enquanto o trabalhador acorda cinco da manhã e pega ônibus lotado, o banco bate recorde de lucro bilionário.",
        "Mas aí vem o comentarista milionário na televisão dizer que se acabar a escala seis por um o país quebra.",
        "Quebra nada! Quebrou quando criaram férias? Quebrou quando criaram o décimo terceiro salário? Nunca quebrou!",
        "A verdade é simples: quem produz toda a riqueza desse país é quem bate ponto todo dia e não quem especula.",
    ]

    def fake_whisper(video_url: str, work_dir: Path, duration_sec=None, whisper_model="small", whisper_max_sec=2700):
        vtt = work_dir / "whisper_fallback.vtt"
        lines = ["WEBVTT", ""]
        t = 22.0
        for idx in range(18):
            s = sample_sentences[idx % len(sample_sentences)]
            lines.append(f"{wt.fmt_vtt_ts(t)} --> {wt.fmt_vtt_ts(t + 6.5)}")
            lines.append(s)
            lines.append("")
            t += 7.0
        vtt.write_text("\n".join(lines), encoding="utf-8")
        return vtt, {"ok": True, "model": whisper_model, "device": "cpu", "segments": 18, "audio_duration_sec": 150.0, "offset_sec": 0.0, "elapsed_sec": 1.2}

    cache_dir = tmp_path / "vtt_cache"
    res = lv.fetch_ephemeral_captions_and_mine(
        video_url="https://www.youtube.com/watch?v=noCapsVid99",
        top_k=2,
        video_id="noCapsVid99",
        duration_sec=180.0,
        whisper_fallback=True,
        cache_transcripts=True,
        transcript_cache_dir=cache_dir,
        whisper_runner=fake_whisper,
    )
    assert res["captions_available"] is False
    assert res["transcript_available"] is True
    assert res["transcript_source"] == "whisper_asr_fallback"
    assert res["whisper_fallback_used"] is True
    assert len(res["windows_lt60"]) >= 1
    assert len(res["windows_ge60"]) >= 1
    assert (cache_dir / "noCapsVid99.vtt").exists()

    # Second call hits cached VTT without re-running Whisper
    res2 = lv.fetch_ephemeral_captions_and_mine(
        video_url="https://www.youtube.com/watch?v=noCapsVid99",
        top_k=2,
        video_id="noCapsVid99",
        whisper_fallback=True,
        cache_transcripts=True,
        transcript_cache_dir=cache_dir,
        whisper_runner=lambda **k: (_ for _ in ()).throw(AssertionError("should have used cache")),
    )
    assert res2["transcript_source"] == "cached_vtt"
    assert len(res2["windows_lt60"]) >= 1


def test_whisper_vtt_formatter():
    assert wt.fmt_vtt_ts(0.0) == "00:00:00.000"
    assert wt.fmt_vtt_ts(65.25) == "00:01:05.250"
    assert wt.fmt_vtt_ts(3661.5) == "01:01:01.500"


def test_veio_2_0_learned_ranker_beats_repost_channels():
    model = lv._load_veio_v2_model()
    assert model is not None
    assert model["model_id"] == "lume-veio-2.0"
    assert model["metrics_5fold_cv"]["beats_v1_gate"] is True

    good_debate = {
        "video_id": "deb00000001",
        "title": "Debate completo sobre economia e trabalho no podcast",
        "channel": "Podcast Principal",
        "source_lane": "debate_podcast",
        "discovery_surface": "search",
        "views": 250000,
        "veio_score": 6.5,
        "buzz_matches": [],
        "cuts_taken": 0,
        "available_backlog_clips": 0,
    }
    repost_clip = {
        "video_id": "rep00000002",
        "title": "MELHORES MOMENTOS react cortes do debate",
        "channel": "Cortes Aleatorios Oficial",
        "source_lane": "personal_catalog",
        "discovery_surface": "channel_catalog",
        "views": 12000,
        "veio_score": 6.5,
        "buzz_matches": [],
        "cuts_taken": 0,
        "available_backlog_clips": 0,
    }
    s_good = lv.score_veio_v2_rerank(good_debate, model=model, speaker_tokens=["economia"])
    s_rep = lv.score_veio_v2_rerank(repost_clip, model=model, speaker_tokens=["economia"])
    assert s_good["veio_model_version"] == "lume-veio-2.0"
    assert s_good["veio_v2_select_prob"] > s_rep["veio_v2_select_prob"]
    assert s_good["veio_score"] > s_rep["veio_score"]


def test_audio_download_always_asks_for_the_original_language(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # `worstaudio` ranks AI dubs below the original, so it picked the English dub on every auto-dubbed episode.
    calls: list[list[str]] = []

    def fake_run(cmd, *_a, **_k):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    monkeypatch.setattr(lv.subprocess, "run", fake_run)
    lv._download_ephemeral_audio_and_whisper("https://youtu.be/x", tmp_path, duration_sec=9000.0)
    te.download_tiny_audio("https://youtu.be/x", "x", tmp_path)
    assert len(calls) == 3  # section download, its full-track retry, and the Shorts transcriber
    for cmd in calls:
        assert cmd[cmd.index("-S") + 1].split(",")[0] == "lang"
        assert "worstaudio" not in " ".join(cmd)


def test_english_captions_never_replace_portuguese(tmp_path: Path):
    (tmp_path / "vid.en.vtt").write_text("WEBVTT")
    assert lv._pick_caption_file(tmp_path) is None  # translation only -> Whisper on the original audio
    (tmp_path / "vid.pt.vtt").write_text("WEBVTT")
    assert lv._pick_caption_file(tmp_path).name == "vid.pt.vtt"
    (tmp_path / "vid.pt-orig.srt").write_text("1")
    assert lv._pick_caption_file(tmp_path).name == "vid.pt-orig.srt"
    assert not any(lang.startswith("en") for lang in lv.CAPTION_LANGS)


def _seed_rows(db: Path) -> dict[str, dict]:
    return {s["value"]: s for s in lv.list_seed_sources("primary", db_path=db)}


def test_guest_channel_seed_must_be_a_channel_link(tmp_path: Path):
    db = tmp_path / "t.db"
    bad = lv.upsert_seed_source(channel_id="primary", seed_type="guest_channel", value="https://www.youtube.com/watch?v=abcdefghijk", db_path=db)
    assert bad == {"ok": False, "error": "guest_channel_needs_a_channel_url"}
    for link in ("https://www.youtube.com/@podcast_x/videos", "https://youtube.com/@podcast_x", "@podcast_x"):
        assert lv.upsert_seed_source(channel_id="primary", seed_type="guest_channel", value=link, db_path=db)["ok"]
    assert list(_seed_rows(db)) == ["https://www.youtube.com/@podcast_x"]
    assert lv.channel_base_url("https://www.youtube.com/channel/UC123/videos") == "https://www.youtube.com/channel/UC123"


def test_guest_channels_are_searched_for_the_speaker(tmp_path: Path):
    db = tmp_path / "t.db"
    lv.upsert_seed_source(channel_id="primary", seed_type="guest_channel", value="@podcast_x", label="Podcast X", db_path=db)
    targets: list[str] = []

    def fake_playlist(target: str, start: int = 1, end: int = 20, timeout_sec: int = 45):
        targets.append(target)
        if "@podcast_x/search" in target:
            return [
                {"id": "speakerEp01", "title": "FULANA DE SOUZA - Podcast X #10", "duration": 7200, "view_count": 90000},
                {"id": "otherGuest1", "title": "Outro convidado - Podcast X #11", "duration": 7200, "view_count": 900000},
            ]
        return []

    res = lv.run_discovery(
        channels=[], search_queries=["Fulána de Souza"], use_buzz=False, db_path=db, playlist_fetcher=fake_playlist, meta_fetcher=lambda url: None,
        include_embargoed=True,
    )
    assert "https://www.youtube.com/@podcast_x/search?query=Ful%C3%A1na+de+Souza" in targets
    found = {e["video_id"]: e for e in res["top_episodes"]}
    assert set(found) == {"speakerEp01"}
    assert found["speakerEp01"]["discovery_surface"] == "sonnet_seed_channel"
    assert found["speakerEp01"]["channel"] == "Podcast X"


def test_every_seed_gets_a_turn(tmp_path: Path):
    db = tmp_path / "t.db"
    for i in range(lv.MAX_SEED_QUERIES + 3):
        lv.upsert_seed_source(channel_id="primary", seed_type="search_query", value=f"consulta {i}", db_path=db)
    seen: list[str] = []

    def fake_playlist(target: str, start: int = 1, end: int = 20, timeout_sec: int = 45):
        seen.append(target)
        return []

    kwargs = dict(channels=[], search_queries=[], use_buzz=False, db_path=db, playlist_fetcher=fake_playlist, meta_fetcher=lambda url: None)
    lv.run_discovery(**kwargs, log_db=False)
    assert all(s["times_used"] == 0 for s in _seed_rows(db).values())
    seen.clear()
    lv.run_discovery(**kwargs)
    lv.run_discovery(**kwargs)
    assert len(set(seen)) == lv.MAX_SEED_QUERIES + 3


def test_recently_shown_episodes_cool_down_until_the_editor_decides(tmp_path: Path):
    db = tmp_path / "t.db"
    conn = sqlite3.connect(str(db))
    lv.ensure_veio_table(conn)
    conn.execute("CREATE TABLE clips (clip_id TEXT, source_group TEXT)")
    conn.executemany(
        "INSERT INTO veio_discoveries (discovered_at_utc, video_id, editor_decision) VALUES ('2026-12-20T12:00:00+00:00', ?, ?)",
        [("shownNoPick", None), ("shownPicked", "selected")],
    )
    conn.commit()
    conn.close()
    stats = lv.load_episode_usage_stats(db, "primary", now_ts=_ts("2026-12-20T22:00:00Z"))
    assert stats["shownNoPick"]["last_shown_hours"] == 10.0
    assert "shownPicked" not in stats


def test_channel_page_entries_inherit_the_channel_name(monkeypatch: pytest.MonkeyPatch):
    def fake_run(payload: dict):
        return lambda *a, **k: lv.subprocess.CompletedProcess(a, 0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(lv.subprocess, "run", fake_run({"channel": "Canal A", "entries": [{"id": "a"}, None, {"id": "b", "channel": "Convidado"}]}))
    assert [e["channel"] for e in lv.fetch_flat_playlist("https://youtube.com/@canal_a")] == ["Canal A", "Convidado"]
    monkeypatch.setattr(lv.subprocess, "run", fake_run({"uploader": "youtube", "entries": [{"id": "a"}]}))
    assert "channel" not in lv.fetch_flat_playlist("ytsearch5:x")[0]
