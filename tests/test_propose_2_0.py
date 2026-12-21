#!/usr/bin/env python3
"""Unit tests for M2b (Propose 2.0 + Veio Yield Engine)."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_propose_recall import _is_oracle_hit, localize_clip_in_transcript  # noqa: E402
from lume_propose import (  # noqa: E402
    LOCAL_PROPOSE_VERSION,
    _backfill_tier_a_from_backlog,
    _crowd_signal_score,
    build_utterance_units,
    detect_cold_open_question,
    propose_windows_for_episode,
    run_local_propose,
    score_with_farol_worker,
    upsert_backlog_items,
)
from lume_veio import (  # noqa: E402
    BATEIA_MODEL_PATH,
    ensure_veio_table,
    extract_chapters,
    extract_comment_timestamp_clusters,
    extract_heatmap_peaks,
    load_video_signals,
    save_video_signals,
)
from score_candidates import load_model  # noqa: E402
from telemetry_db import connect_db  # noqa: E402


def _make_sample_vtt(path: Path, n_blocks: int = 80) -> Path:
    lines = ["WEBVTT", ""]
    t = 40.0
    sentences = [
        "Mas você acha mesmo que o trabalhador aguenta pagar esse preço absurdo no mercado?",
        "Olha só o dado concreto: 42 bilhões de reais saíram direto do bolso da população em 2026.",
        "Enquanto isso os bancos lucram recorde histórico sem gerar um único emprego decente!",
        "Na verdade, o problema é estrutural e todo mundo sente isso na pele quando chega o fim do mês.",
        ">> Espera aí, mas por que ninguém fala dessa isenção fiscal bilionária na televisão aberta?",
        "Porque quem manda no orçamento prefere cortar do SUS e da escola pública, simples assim.",
    ]
    for i in range(n_blocks):
        st = t
        en = t + 4.5
        txt = sentences[i % len(sentences)]
        if i == 18:
            txt = ">> Qual é o maior golpe contra o salário mínimo no Brasil hoje?"
        lines.append(f"00:{int(st)//60:02d}:{st%60:06.3f} --> 00:{int(en)//60:02d}:{en%60:06.3f}")
        lines.append(txt)
        lines.append("")
        t = en + 0.5
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_veio_heatmap_chapters_comment_clusters_and_sqlite_roundtrip(tmp_path: Path) -> None:
    hm = extract_heatmap_peaks([
        {"start_time": 10.0, "end_time": 15.0, "value": 0.20},
        {"start_time": 120.0, "end_time": 125.0, "value": 0.92},
        {"start_time": 125.0, "end_time": 130.0, "value": 0.70},
        {"start_time": 300.0, "end_time": 305.0, "value": 0.85},
    ])
    assert len(hm) == 2
    assert hm[0]["center_sec"] == pytest.approx(122.5, abs=0.2)

    chs = extract_chapters([{"start_time": 0.0, "end_time": 180.0, "title": "Abertura"}, {"start_time": 180.0, "end_time": 600.0, "title": "Salário mínimo"}])
    assert len(chs) == 2 and chs[1]["start_sec"] == 180.0

    clusters = extract_comment_timestamp_clusters([
        {"text": "2:05 essa resposta foi absurda!", "like_count": 40},
        {"text": "02:11 jantou ao vivo kkkk", "like_count": 15},
        {"text": "10:30 melhor trecho da entrevista", "like_count": 3},
    ], cluster_radius_sec=12.0, duration_sec=900.0)
    assert len(clusters) == 2
    assert clusters[0]["count"] == 2
    assert 124.0 <= clusters[0]["center_sec"] <= 132.0

    db = tmp_path / "test.db"
    conn = connect_db(db)
    ensure_veio_table(conn)
    conn.close()
    save_video_signals("vid12345678", heatmap=hm, chapters=chs, comment_clusters=clusters, rms_peaks=[{"sec": 126.0, "rms_db": -12.0, "z_score": 2.1}], db_path=db)
    loaded = load_video_signals("vid12345678", db_path=db)
    assert len(loaded["heatmap"]) == 2
    assert len(loaded["chapters"]) == 2
    assert len(loaded["comment_clusters"]) == 2
    assert len(loaded["rms_peaks"]) == 1


def test_propose_v2_multi_signal_pools_and_cold_open_question(tmp_path: Path) -> None:
    assert LOCAL_PROPOSE_VERSION == "lume-propose-2.0"
    vtt = _make_sample_vtt(tmp_path / "ep1.vtt", n_blocks=90)
    model = load_model(BATEIA_MODEL_PATH)
    sigs = {
        "heatmap": [{"start_sec": 125.0, "end_sec": 135.0, "center_sec": 130.0, "value": 0.95}],
        "chapters": [{"start_sec": 130.0, "end_sec": 260.0, "title": "Golpe contra o salário"}],
        "comment_clusters": [{"center_sec": 132.0, "start_sec": 120.0, "end_sec": 144.0, "count": 4, "weighted_score": 12.0}],
        "rms_peaks": [{"sec": 134.0, "rms_db": -11.5, "z_score": 2.4}],
    }
    c1 = propose_windows_for_episode(vtt, video_id="ep1", bateia_model=model, top_lt60=4, top_ge60=4, enable_propose_v2=False)
    c2 = propose_windows_for_episode(vtt, video_id="ep1", bateia_model=model, top_lt60=12, top_ge60=12, video_signals=sigs, enable_propose_v2=True)
    assert len(c2) > len(c1)
    pools = {c.get("proposal_pool") for c in c2}
    assert "crowd" in pools
    assert any(c.get("crowd_sources") for c in c2)
    assert any(c.get("cold_open_question") for c in c2)

    sc, srcs = _crowd_signal_score(115.0, 165.0, sigs)
    assert sc > 60.0 and "heatmap" in srcs and "comment_cluster" in srcs


def test_content_only_worker_payload_strips_pseudo_title() -> None:
    captured: dict[str, Any] = {}

    class _Resp:
        status = 200
        def __enter__(self) -> "_Resp": return self
        def __exit__(self, *args: Any) -> None: return None
        def read(self) -> bytes:
            return json.dumps({"viral_score_0_100": 78.0, "tier": "A", "scoring_profile": "content_only"}).encode("utf-8")

    def _fake_urlopen(req: Any, timeout: int = 30) -> _Resp:
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _Resp()

    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        res = score_with_farol_worker(
            clip_id="c1",
            title="garbage pseudo title first 10 words",
            transcript="Texto falado de teste com argumento forte.",
            duration_sec=65.0,
            scoring_profile="content_only",
        )
    assert res is not None and res["scoring_profile"] == "content_only"
    assert captured["body"]["title"] == ""
    assert captured["body"]["scoring_profile"] == "content_only"


def test_adaptive_tier_a_mining_and_backlog_backfill(tmp_path: Path) -> None:
    db = tmp_path / "telemetry.db"
    conn = connect_db(db)
    ensure_veio_table(conn)
    conn.close()

    # Seed 2 available Tier-A items in clip_backlog from a separate video
    upsert_backlog_items(
        [
            {
                "video_id": "backlog_vid_A",
                "start_sec": 100.0,
                "end_sec": 168.0,
                "duration_sec": 68.0,
                "proposed_title": "Salário e escala 6x1",
                "transcript": "Texto forte sobre escala 6x1 e jornada de trabalho no Brasil.",
                "opening_5s": "A escala 6x1 acabou com a saúde do trabalhador.",
                "farol_score_0_100": 88.0,
                "farol_tier": "A",
                "boundary_score_0_100": 90.0,
            },
            {
                "video_id": "backlog_vid_B",
                "start_sec": 200.0,
                "end_sec": 245.0,
                "duration_sec": 45.0,
                "proposed_title": "Juros do Banco Central",
                "transcript": "Os juros altos drenam o orçamento público todos os anos.",
                "opening_5s": "Ninguém explica quanto a taxa Selic custa.",
                "farol_score_0_100": 85.0,
                "farol_tier": "A",
                "boundary_score_0_100": 88.0,
            },
        ],
        channel_id="primary",
        db_path=db,
    )

    # Start with a weak selected slate (0 Tier-A) -> backfill should pull both Tier-A backlog gems!
    weak_slate = [
        {"video_id": "fresh_1", "clip_id": "f1", "start_sec": 50.0, "end_sec": 115.0, "duration_sec": 65.0, "farol_score_0_100": 52.0, "farol_tier": "B", "boundary_score_0_100": 75.0, "slate_rank_score": 52.0},
        {"video_id": "fresh_1", "clip_id": "f2", "start_sec": 140.0, "end_sec": 185.0, "duration_sec": 45.0, "farol_score_0_100": 48.0, "farol_tier": "B", "boundary_score_0_100": 70.0, "slate_rank_score": 48.0},
    ]
    merged, added = _backfill_tier_a_from_backlog(
        weak_slate, channel_id="primary", count=3, target_tier_a=2, db_path=db
    )
    assert added == 2
    assert len(merged) == 3
    assert sum(1 for c in merged if c.get("from_backlog_backfill")) == 2
    assert sum(1 for c in merged if str(c.get("farol_tier")).upper() == "A") == 2


def test_eval_propose_recall_localization_and_hit() -> None:
    units = build_utterance_units([
        (10.0, 15.0, "Abertura tranquila sobre a pauta do dia."),
        (15.5, 22.0, "O imposto sobre grandes fortunas poderia financiar a saúde pública inteira."),
        (22.5, 30.0, "Enquanto isso o trabalhador paga imposto alto sobre o arroz e o feijão."),
        (30.5, 36.0, "Mudando agora para outro assunto completamente diferente."),
    ])
    loc = localize_clip_in_transcript(
        "O imposto sobre grandes fortunas poderia financiar a saúde pública inteira enquanto o trabalhador paga imposto alto sobre o arroz e o feijão",
        units,
        duration_sec=16.0,
    )
    assert loc is not None
    st, en, jac = loc
    assert st <= 16.0 and en >= 29.0 and jac >= 0.4
    assert _is_oracle_hit({"start_sec": 15.0, "end_sec": 31.0, "transcript": ""}, st, en, set())
