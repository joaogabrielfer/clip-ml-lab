"""Unit tests for Lume Farol 3.1 artifact schema, channel-conditioned profiles & TikTok Studio FYP Gate."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lume_core.artifacts import load_model_artifact  # noqa: E402
import score_v2_0 as sv2  # noqa: E402
from stylometry import extract_stylometry  # noqa: E402


def test_farol_3_1_artifact_schema_and_channel_conditioned_scoring(monkeypatch):
    art_path = ROOT / "models" / "lume_farol_3_1.json"
    assert art_path.exists(), "models/lume_farol_3_1.json must exist"
    art = load_model_artifact(art_path)

    assert art["model_version"] == "lume-farol-3.1"
    assert art["studio_fyp_branch"] is not None
    assert art["br_left_generalist_branch"] is not None
    assert "cross_creator_profile" in art
    assert "tail_6branch_head" in art["breakout_calibration"]["ge_3k"]
    assert art["eval_summary"]["leak_check"] == {"id_overlap": 0, "source_overlap": 0}
    assert art["eval_summary"]["unseen_br_left_channel_disjoint"]["acc_3x"] >= 0.58

    dim = len(art["emb_mean"])
    rng = np.random.default_rng(7)
    fake_vecs = [rng.standard_normal(dim) for _ in range(4)]
    fake_vecs = [v / (np.linalg.norm(v) + 1e-8) for v in fake_vecs]
    call_idx = {"i": 0}

    def _fake_encode(backbone, tokenizer, text, max_length):
        v = fake_vecs[call_idx["i"] % len(fake_vecs)]
        call_idx["i"] += 1
        return v

    monkeypatch.setattr(sv2, "_encode_vec", _fake_encode)
    monkeypatch.setattr(
        sv2,
        "_score_rubric_dims",
        lambda lm, tok, rec, keys: {k: 0.72 for k in keys},
    )

    class DummyBackbone:
        _full_causal_lm = object()

    tr = "Você acha normal trabalhar seis dias por semana pra ganhar salário mínimo e não sobrar nada no mercado?"
    sty = extract_stylometry(title="Escala 6x1 e salário", caption="", transcript=tr, duration_sec=65.0)
    base_rec = {
        "clip_id": "test-clip-1",
        "duration_sec": 65.0,
        "text": {"title": "Escala 6x1 e salário", "transcript": tr, "first_5s_text": tr[:80]},
        "stylometry": sty,
    }

    call_idx["i"] = 0
    out_primary = sv2.score_record_v2_0(art, DummyBackbone(), None, {**base_rec, "channel_id": "primary"})
    call_idx["i"] = 0
    out_hub = sv2.score_record_v2_0(art, DummyBackbone(), None, {**base_rec, "channel_id": "multi_voice_hub"})

    assert out_primary["model_version"] == "lume-farol-3.1"
    assert out_primary["scoring_profile"] == "primary"
    assert out_hub["scoring_profile"] == "cross_creator"
    assert out_primary["studio_fyp_z"] is not None
    assert out_primary["predicted_save_z"] is not None
    assert out_primary["predicted_retention_z"] is not None
    assert out_primary["br_generalist_z"] is not None
    assert 0.0 <= out_primary["viral_score_0_100"] <= 100.0
    assert 0.0 <= out_hub["viral_score_0_100"] <= 100.0
    assert out_primary["raw_score"] != out_hub["raw_score"]
