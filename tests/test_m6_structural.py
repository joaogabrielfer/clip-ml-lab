#!/usr/bin/env python3
"""Unit tests for M6 (Compact NPZ artifacts, lume_core shared package, README auto-sync)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lume_core.artifacts import compact_model_json, load_model_artifact, save_compact_model_json  # noqa: E402
from lume_core.metrics import pairwise_accuracy, roc_auc, sigmoid, spearman_rho  # noqa: E402
from lume_core.readme_sync import sync_readme  # noqa: E402


def test_compact_model_roundtrip_and_numeric_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    art = {
        "model_version": "lume-test-1.0",
        "small_meta": [1.0, 2.0, 3.0],
        "pca_components": rng.normal(size=(8, 128)).tolist(),
        "nested": {
            "emb_mean": rng.normal(size=(256,)).tolist(),
            "large_scale_vec": (rng.normal(size=(128,)) * 1e6).tolist(),
            "label": "kept_inline",
        },
    }
    p = tmp_path / "dummy_model.json"
    p.write_text(json.dumps(art, indent=2), encoding="utf-8")
    before_lines = p.read_text(encoding="utf-8").count("\n")

    stats = compact_model_json(p)
    assert stats["arrays_extracted"] == 3
    assert stats["line_reduction_pct"] >= 90.0
    assert stats["json_lines"] < before_lines * 0.10
    assert stats["max_abs_diff"] <= 1e-5
    assert (tmp_path / "dummy_model.weights.npz").exists()

    reloaded = load_model_artifact(p)
    assert reloaded["model_version"] == "lume-test-1.0"
    assert reloaded["small_meta"] == [1.0, 2.0, 3.0]
    assert reloaded["nested"]["label"] == "kept_inline"
    np.testing.assert_allclose(reloaded["pca_components"], art["pca_components"], atol=1e-5)
    np.testing.assert_allclose(reloaded["nested"]["large_scale_vec"], art["nested"]["large_scale_vec"], atol=1e-5)

    # Also verify direct save_compact_model_json on an uncompacted dict
    p2 = tmp_path / "direct.json"
    save_compact_model_json(p2, art)
    reloaded2 = load_model_artifact(p2)
    np.testing.assert_allclose(reloaded2["nested"]["emb_mean"], art["nested"]["emb_mean"], atol=1e-5)


def test_tracked_farol_models_are_compacted_and_loadable() -> None:
    models_dir = ROOT / "models"
    total_lines = sum(p.read_text(encoding="utf-8").count("\n") for p in models_dir.glob("*.json"))
    # Was 572,204 lines before M6; must stay >85% reduced (< 85,000 lines; actually ~12,500)
    assert total_lines < 25_000, f"Expected compacted models/*.json LOC < 25k, got {total_lines}"

    for name in ("lume_farol_3_1.json", "lume_farol_3_0.json", "lume_farol_2_3.json", "lume_farol_2_2.json"):
        p = models_dir / name
        raw = json.loads(p.read_text(encoding="utf-8"))
        assert "_weights_npz" in raw, f"{name} must use compact .weights.npz sidecar"
        assert (models_dir / raw["_weights_npz"]).exists()
        hydrated = load_model_artifact(p)
        assert isinstance(hydrated["emb_mean"], list) and len(hydrated["emb_mean"]) > 100


def test_lume_core_metrics_sanity() -> None:
    assert abs(sigmoid(0.0) - 0.5) < 1e-9
    assert spearman_rho([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) > 0.999
    assert pairwise_accuracy([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0


def test_readme_is_in_sync_with_registry_and_leaderboard() -> None:
    res = sync_readme(write=False)
    assert res["in_sync"] is True, "README.md is out of sync — run `python3 -m lume_core.readme_sync --write`"
