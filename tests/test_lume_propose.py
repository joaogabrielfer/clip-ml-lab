#!/usr/bin/env python3
"""Unit tests for Lume Propose 1.0: sentence snapping, Farol-ranked clip_backlog & weekly Sonnet audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import lume_propose as lp
from score_candidates import load_model


SAMPLE_VTT = """WEBVTT

00:00:40.000 --> 00:00:46.000
e foi isso que aconteceu no final da semana passada

00:00:47.000 --> 00:00:54.000
Veja, o setor bancário no Brasil já trabalha 30 horas semanais e bate recorde de lucro todo ano.

00:00:54.200 --> 00:01:02.000
Ninguém quebrou! As 400 maiores empresas de capital aberto cresceram 30% no lucro ano passado.

00:01:02.200 --> 00:01:11.000
Enquanto isso o trabalhador na escala 6 por 1 passa 12 horas fora de casa e não consegue pagar o aluguel.

00:01:11.200 --> 00:01:19.000
Você concorda que dá para reduzir a jornada sem quebrar a economia? Ou seja, a conta fecha sim!

00:01:20.000 --> 00:01:27.000
mas aí entra outro problema de

00:01:30.000 --> 00:01:40.000
Olha, o problema da escala 6 por 1 não é produtividade, é quanto do lucro fica com o patrão.

00:01:40.200 --> 00:01:52.000
Desde 1932 a jornada é de 8 horas por dia nas indústrias de São Paulo, quase 100 anos depois.

00:01:52.200 --> 00:02:05.000
Teve segunda, terceira e quarta revolução industrial, computador, automação, bilhões em lucro líquido.

00:02:05.200 --> 00:02:18.000
Mesmo assim dizem que reduzir a jornada vai destruir o país. Por que nos bancos de 30 horas não destruiu?

00:02:18.200 --> 00:02:34.000
Porque na prática nunca foi sobre falta de dinheiro, foi sempre sobre quem manda no tempo do trabalhador!

00:02:35.000 --> 00:02:42.000
e aí depois a gente fala sobre
"""


def test_boundary_scorer_rewards_clean_sentences_over_mid_clause_cuts() -> None:
    clean = (
        "Veja, os bancos no Brasil trabalham 30 horas semanais e lucram bilhões todo ano. "
        "Ninguém quebrou! Ou seja, dá para reduzir a jornada do trabalhador sim!"
    )
    messy = (
        "fora do salário. Eu já comprei um terno lá na Câmara e no final o governo perde a"
    )
    sc_clean = lp.score_boundary_quality(clean)
    sc_messy = lp.score_boundary_quality(messy)
    assert sc_clean["boundary_score_0_100"] >= 80.0
    assert sc_clean["clean_start"] is True
    assert sc_clean["clean_end"] is True
    assert sc_messy["boundary_score_0_100"] <= 45.0
    assert sc_messy["clean_end"] is False


def test_propose_windows_snaps_edges_and_respects_used_windows(tmp_path: Path) -> None:
    vtt = tmp_path / "demo_ep.vtt"
    vtt.write_text(SAMPLE_VTT, encoding="utf-8")
    bateia = load_model(ROOT / "models" / "ranker_v2.json")

    cands = lp.propose_windows_for_episode(
        vtt,
        video_id="demo_ep_111",
        bateia_model=bateia,
        skip_intro_sec=35.0,
        top_lt60=4,
        top_ge60=4,
    )
    assert len(cands) >= 1
    # Top candidate should avoid the dangling orphan start at 40s and dangling end at 120s/155s
    best = cands[0]
    assert best["boundary_score_0_100"] >= 70.0
    assert best["start_sec"] >= 46.5
    assert not best["transcript"].lower().endswith("problema de")

    # Passing the picked window as used should exclude overlapping proposals
    cands_after = lp.propose_windows_for_episode(
        vtt,
        video_id="demo_ep_111",
        bateia_model=bateia,
        used_windows=[(best["start_sec"], best["end_sec"])],
        skip_intro_sec=35.0,
        top_lt60=4,
        top_ge60=4,
    )
    for c in cands_after:
        ov = min(c["end_sec"], best["end_sec"]) - max(c["start_sec"], best["start_sec"])
        assert ov < 8.0


def test_clip_backlog_upsert_dedup_and_claim_lifecycle(tmp_path: Path) -> None:
    db = tmp_path / "test_backlog.db"
    items = [
        {
            "video_id": "vid12345678",
            "video_title": "Debate 6x1",
            "source_channel": "Canal Teste",
            "start_sec": 47.0,
            "end_sec": 79.0,
            "duration_sec": 32.0,
            "proposed_title": "Bancos têm 30h e lucram bilhões",
            "transcript": "Veja, bancos lucram bilhões.",
            "opening_5s": "Veja, bancos lucram bilhões.",
            "farol_score_0_100": 72.5,
            "farol_tier": "A",
            "boundary_score_0_100": 92.0,
        },
        {
            # Tier C should be ignored by min_tier='B'
            "video_id": "vid12345678",
            "start_sec": 130.0,
            "end_sec": 170.0,
            "duration_sec": 40.0,
            "proposed_title": "Corte fraco",
            "transcript": "Texto fraco.",
            "farol_score_0_100": 28.0,
            "farol_tier": "C",
            "boundary_score_0_100": 50.0,
        },
    ]
    r1 = lp.upsert_backlog_items(items, channel_id="primary", db_path=db)
    assert r1["inserted"] == 1
    assert r1["skipped"] == 1

    avail = lp.list_backlog(channel_id="primary", db_path=db, sync_used_windows=False)
    assert len(avail) == 1
    bid = avail[0]["backlog_id"]
    assert avail[0]["farol_score_0_100"] == 72.5

    # Higher-scoring overlapping proposal updates available backlog item cleanly
    better = dict(items[0], start_sec=48.0, end_sec=80.0, farol_score_0_100=78.4)
    r2 = lp.upsert_backlog_items([better], channel_id="primary", db_path=db)
    assert r2["updated"] == 1
    assert lp.list_backlog(channel_id="primary", db_path=db, sync_used_windows=False)[0]["farol_score_0_100"] == 78.4

    # Claiming protects it from being overwritten or returned as available
    cl = lp.update_backlog_status(bid, status="claimed", claimed_clip_id="post-999-test", db_path=db)
    assert cl["ok"] is True
    assert lp.list_backlog(channel_id="primary", db_path=db, sync_used_windows=False) == []
    r3 = lp.upsert_backlog_items([dict(better, farol_score_0_100=91.0)], channel_id="primary", db_path=db)
    assert r3["skipped"] == 1


def test_anti_goodhart_triage_blocks_superchat_housekeeping() -> None:
    hk = lp.triage_candidate_local(
        {"transcript": "Vamos fazer mais duas rodadas porque aí tem um super chat esperando.", "duration_sec": 26.0},
        channel_id="primary",
        use_gpu_worker=False,
    )
    assert hk["triage_passed"] is False
    assert hk["is_housekeeping"] is True

    ok = lp.triage_candidate_local(
        {"transcript": "Veja, os bancos no Brasil trabalham 30 horas semanais e lucram bilhões todo ano.", "duration_sec": 45.0},
        channel_id="primary",
        use_gpu_worker=False,
    )
    assert ok["triage_passed"] is True


def test_weekly_scout_audit_logs_misses_and_populates_backlog(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "audit.db"
    cache_dir = tmp_path / "veio_transcripts"
    cache_dir.mkdir()
    (cache_dir / "ep_shared_01.vtt").write_text(SAMPLE_VTT, encoding="utf-8")
    monkeypatch.setattr(lp, "TRANSCRIPT_CACHE_DIR", cache_dir)
    monkeypatch.setattr(lp, "STAGING_DIR", tmp_path / "staging")

    veio_json = tmp_path / "veio.json"
    veio_json.write_text(
        json.dumps({"ranked_videos": [{"video_id": "ep_shared_01", "title": "Debate 6x1"}], "deferred_videos": []}),
        encoding="utf-8",
    )
    sonnet_json = tmp_path / "sonnet.json"
    sonnet_json.write_text(
        json.dumps({
            "contender": "claude-sonnet-low",
            "discovered_episodes": [
                {"video_id": "ep_shared_01", "channel": "Canal A", "title": "Debate 6x1"},
                {"video_id": "ep_missed_02", "channel": "Canal Novo", "title": "Entrevista Inedita"},
            ],
            "proposed_clips": [
                {
                    "clip_id": "sonnet_1",
                    "video_id": "ep_shared_01",
                    "channel": "Canal A",
                    "video_title": "Debate 6x1",
                    "proposed_title": "Bancos lucram bilhões",
                    "start_sec": 47,
                    "end_sec": 80,
                    "duration_sec": 33,
                    "transcript": "e foi isso. Veja, o setor bancário trabalha 30 horas e lucra bilhões mas falta de",
                }
            ],
        }),
        encoding="utf-8",
    )

    res = lp.run_scout_audit(
        sonnet_json_path=sonnet_json,
        veio_json_path=veio_json,
        channel_id="primary",
        use_gpu_worker=False,
        rewrite_titles=False,
        save_backlog=True,
        ignore_used_windows=True,
        db_path=db,
    )
    assert res["discovery_audit"]["veio_missed_episodes_count"] == 1
    assert res["discovery_audit"]["veio_recall_vs_contender"] == 0.5
    assert res["clip_bakeoff"]["n_shared_episodes"] == 1
    # Local sentence snapper should beat the mid-sentence contender clip on boundary quality
    assert res["clip_bakeoff"]["local_boundary_mean"] > res["clip_bakeoff"]["contender_boundary_mean"]
    assert res["backlog_saved_count"] >= 1

    hist = lp.get_audit_history(channel_id="primary", db_path=db)
    assert len(hist["audit_runs"]) == 1
    assert any(m["miss_type"] == "missed_episode" and m["video_id"] == "ep_missed_02" for m in hist["open_misses"])
    # Verify missed guest channel & video were auto-absorbed into veio_seed_sources!
    assert res["discovery_audit"]["seeds_auto_absorbed"] >= 1
    from lume_veio import list_seed_sources
    seeds = list_seed_sources("primary", db_path=db)
    assert any(s["seed_type"] == "search_query" and "Canal Novo" in s["value"] for s in seeds)
    assert any(s["seed_type"] == "seed_video" and s["value"] == "ep_missed_02" for s in seeds)


def test_graduated_episode_fatigue_and_backlog_cooldown(tmp_path: Path) -> None:
    from lume_veio import score_episode_candidate
    ep_long = {
        "id": "longdebate1",
        "title": "Debate completo sobre trabalho",
        "channel": "Podcast X",
        "duration": 5400,  # 90 min -> cap 8 clips
        "view_count": 50000,
        "timestamp": 1_700_000_000,
    }
    now = 1_700_200_000.0
    fresh = score_episode_candidate(ep_long, "debate_podcast", {}, now_ts=now, usage_stats={"cuts_taken": 0, "available_backlog": 0, "last_shown_hours": None})
    two_cuts = score_episode_candidate(ep_long, "debate_podcast", {}, now_ts=now, usage_stats={"cuts_taken": 2, "available_backlog": 0, "last_shown_hours": None})
    backlog_sat = score_episode_candidate(ep_long, "debate_podcast", {}, now_ts=now, usage_stats={"cuts_taken": 0, "available_backlog": 4, "last_shown_hours": 12.0})
    exhausted = score_episode_candidate(ep_long, "debate_podcast", {}, now_ts=now, usage_stats={"cuts_taken": 8, "available_backlog": 0, "last_shown_hours": None})

    assert fresh["exhausted"] is False
    assert two_cuts["exhausted"] is False  # 90m debate still eligible after 2 cuts!
    assert two_cuts["clip_cap"] == 8
    assert two_cuts["veio_score"] < fresh["veio_score"]
    # Backlog-saturated + recently-shown episode gets pushed down so daily slates rotate cleanly
    assert backlog_sat["veio_score"] < fresh["veio_score"] - 1.5
    assert exhausted["exhausted"] is True


def test_7d_topic_saturation_penalty_and_discard_logging(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from telemetry_db import connect_db

    db = tmp_path / "sat.db"
    conn = connect_db(db)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    conn.execute(
        "INSERT INTO clips (clip_id, channel_id, title, published_at) VALUES (?, 'primary', ?, ?)",
        ("recent_1", "Jornada 6x1 escravidao moderna salario minimo trabalhador", today),
    )
    conn.commit()
    conn.close()

    cands = [
        {
            "clip_id": "dup_cand",
            "video_id": "v1",
            "start_sec": 10.0,
            "end_sec": 75.0,
            "duration_sec": 65.0,
            "proposed_title": "Jornada 6x1 salario minimo escravidao moderna trabalhador",
            "opening_5s": "Jornada 6x1 trabalhador salario minimo",
            "transcript": "Jornada 6x1 escravidao moderna salario minimo trabalhador brasileiro.",
            "farol_score_0_100": 72.0,
            "farol_tier": "A",
            "boundary_score_0_100": 85.0,
            "triage_passed": True,
        },
        {
            "clip_id": "fresh_cand",
            "video_id": "v2",
            "start_sec": 30.0,
            "end_sec": 95.0,
            "duration_sec": 65.0,
            "proposed_title": "Privatizacao energia eletrica blackout tarifa abusiva",
            "opening_5s": "Privatizacao energia eletrica",
            "transcript": "Privatizacao da energia eletrica gerou blackout e tarifa abusiva nas capitais.",
            "farol_score_0_100": 70.5,
            "farol_tier": "A",
            "boundary_score_0_100": 85.0,
            "triage_passed": True,
        },
    ]
    ranked = lp.apply_7d_topic_saturation_penalty(cands, channel_id="primary", db_path=db)
    by_id = {c["clip_id"]: c for c in ranked}
    # Raw Farol score preserved untouched; duplicate topic gets light saturation penalty
    assert by_id["dup_cand"]["farol_score_0_100"] == 72.0
    assert by_id["dup_cand"]["saturation_penalty"] > 1.5
    assert by_id["fresh_cand"]["saturation_penalty"] == 0.0
    assert ranked[0]["clip_id"] == "fresh_cand"

    logged = lp.log_propose_discards(ranked, [ranked[0]], channel_id="primary", db_path=db)
    assert logged == 1
    conn = connect_db(db)
    row = conn.execute("SELECT discard_reason, saturation_penalty FROM propose_discard_log").fetchone()
    conn.close()
    assert row is not None and row["discard_reason"] in ("topic_saturation_7d", "below_slate_cutoff")


def test_modal_playbook_anti_echo_json_extractor() -> None:
    import modal_viral_playbook as mvp

    # Must reject echoed schema placeholder with pipe-delimited enums and pick real JSON after thinking
    echo_plus_real = (
        '{}\n'
        '{"hook_mechanism": "cold_mid_sentence | confrontation", "pacing_style": "rapid_punch_in | calm_authority", '
        '"why_it_worked_editorially": "2 concise sentences explaining the transferable editing technique"}\n'
        'Final answer:\n'
        '{"hook_mechanism": "confrontation", "pacing_style": "rapid_punch_in", '
        '"camera_moves": [{"t_sec": 0.0, "mode": "speaker_closeup", "why": "locks eye contact"}], '
        '"why_it_worked_editorially": "Opens mid-rebuttal with crisp punch-in at 2s."}'
    )
    parsed = mvp.extract_timeline_json(echo_plus_real)
    assert parsed is not None
    assert parsed["hook_mechanism"] == "confrontation"
    assert parsed["pacing_style"] == "rapid_punch_in"
    # Pure placeholder must return None
    pure_placeholder = '{"hook_mechanism": "cold_mid_sentence | stat_shock", "pacing_style": "rapid_punch_in | calm_authority"}'
    assert mvp.extract_timeline_json(pure_placeholder) is None


