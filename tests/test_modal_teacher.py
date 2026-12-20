"""Unit tests for Stage 0 Residual Fix R1 (scripts/modal_teacher.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import modal_teacher as mt  # noqa: E402


def test_resolve_teacher_config_defaults_and_overrides() -> None:
    emb_cfg = mt.resolve_teacher_config("Qwen/Qwen3-Embedding-8B")
    assert emb_cfg["pooling"] == "last"
    assert emb_cfg["layer_frac"] == 1.0
    assert emb_cfg["max_transcript_chars"] == 2400
    assert emb_cfg["max_len"] == 768

    vlm_cfg = mt.resolve_teacher_config("meta-models/Muse-Glimmer-1.5-30B")
    assert vlm_cfg["pooling"] == "prompt_eol"
    assert vlm_cfg["layer_frac"] == 0.7

    custom_cfg = mt.resolve_teacher_config("meta-models/Muse-Glimmer-1.5-30B", layer_frac=0.6, pooling="hybrid")
    assert custom_cfg["pooling"] == "hybrid"
    assert custom_cfg["layer_frac"] == 0.6


def test_select_hidden_layer_intermediate_and_last() -> None:
    # Simulate 37 hidden states (embedding layer + 36 transformer blocks)
    hidden = [f"layer_{i}" for i in range(37)]
    idx_70, val_70 = mt.select_hidden_layer(hidden, 0.70)
    assert idx_70 == round(0.70 * 36)
    assert val_70 == f"layer_{idx_70}"

    idx_last, val_last = mt.select_hidden_layer(hidden, 1.0)
    assert idx_last == 36
    assert val_last == "layer_36"


def test_build_extraction_payloads_preserves_long_transcript(monkeypatch: pytest.MonkeyPatch) -> None:
    long_tr = ("palavra " * 250).strip()  # ~2000 chars (> 520 legacy cap!)
    fake_rec = {
        "clip_id": "long_1",
        "folder": "post_long_1",
        "production": {"duration_sec": 75.0, "duration_bucket": "60s_90s"},
        "text": {"title": "Teste longo", "transcript": long_tr},
    }
    monkeypatch.setattr("prism_bench._load_own_mature", lambda: [fake_rec])
    monkeypatch.setattr("prism_bench._load_external_transcribed", lambda: [])

    payloads = mt.build_extraction_payloads(
        include_external=False,
        include_br_left=False,
        max_transcript_chars=2400,
        pooling="prompt_eol",
        model_id="meta-models/Muse-Glimmer-1.5-30B",
    )
    assert len(payloads) == 1
    assert len(payloads[0]["full_prompt"]) > 1800
    assert payloads[0]["full_prompt"].endswith("Resumo do potencial viral em uma palavra:")


def test_incremental_meta_compatibility_checks(tmp_path: Path) -> None:
    cfg_a = mt.resolve_teacher_config("meta-models/Muse-Glimmer-1.5-30B", layer_frac=0.7, max_len=768)
    cfg_b = mt.resolve_teacher_config("meta-models/Muse-Glimmer-1.5-30B", layer_frac=0.8, max_len=768)

    # Legacy npz without meta_json must fail loudly unless force_rebuild=True
    legacy_npz = tmp_path / "legacy.npz"
    np.savez_compressed(legacy_npz, clip_ids=np.array(["a"]), embeddings=np.zeros((1, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="missing meta_json"):
        mt._check_npz_meta_compatibility(legacy_npz, cfg_a)
    mt._check_npz_meta_compatibility(legacy_npz, cfg_a, force_rebuild=True)

    # Matching meta_json passes; mismatched layer_frac fails loudly
    good_npz = tmp_path / "good.npz"
    np.savez_compressed(
        good_npz,
        clip_ids=np.array(["a"]),
        embeddings=np.zeros((1, 4), dtype=np.float32),
        meta_json=np.array(json.dumps(cfg_a, sort_keys=True)),
    )
    mt._check_npz_meta_compatibility(good_npz, cfg_a)
    with pytest.raises(ValueError, match="config mismatch"):
        mt._check_npz_meta_compatibility(good_npz, cfg_b)
    mt._check_npz_meta_compatibility(good_npz, cfg_b, force_rebuild=True)
