#!/usr/bin/env python3
"""Unit tests for M5 (Lapida 2.0 NLI Gate + MIPROv2, Timeline DSL CFG, Faísca DPO, Causal W1/W3/W4)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from causal_experiments import (  # noqa: E402
    assign_edit_experiment,
    compute_cuped_ate,
    log_causal_flag,
)
from lapida_2_0 import check_nli_entailment_gate  # noqa: E402
from telemetry_db import connect_db  # noqa: E402
from timeline_dsl_cfg import (  # noqa: E402
    TIMELINE_DSL_JSON_SCHEMA,
    decode_and_repair_timeline_dsl,
    validate_timeline_dsl,
)
from train_reply_ranker_dpo import _fit_dpo_pairwise, extract_dpo_reply_features  # noqa: E402


def test_lapida2_nli_entailment_blocks_hallucinations_and_passes_grounded() -> None:
    tr = "O Brasil gastou 42 milhões de reais em subsídios enquanto o salário mínimo não acompanha o aluguel nas capitais."
    ok = check_nli_entailment_gate("42 milhões em subsídios e o salário mínimo no aluguel", tr)
    assert ok["passed"] is True and ok["entailment_score"] >= 0.70

    # Invented number
    bad_num = check_nli_entailment_gate("99 milhões em subsídios e o salário mínimo", tr)
    assert bad_num["passed"] is False and any("invented_number" in r for r in bad_num["reasons"])

    # Magnitude swap (milhões -> bilhões)
    bad_mag = check_nli_entailment_gate("42 bilhões em subsídios para o aluguel", tr)
    assert bad_mag["passed"] is False and any("ungrounded_magnitude" in r for r in bad_mag["reasons"])

    # Hallucinated entity
    bad_ent = check_nli_entailment_gate("Ministro Zorgon corta salário mínimo nas capitais", tr)
    assert bad_ent["passed"] is False and any("ungrounded_entity" in r for r in bad_ent["reasons"])

    # AI slop
    bad_slop = check_nli_entailment_gate("Você não vai acreditar no salário mínimo e aluguel", tr)
    assert bad_slop["passed"] is False and "ai_slop_cliche" in bad_slop["reasons"]

    # Optional worker NLI contradiction hook
    bad_w = check_nli_entailment_gate(
        "Subsídios e salário mínimo no aluguel",
        tr,
        worker_nli_fn=lambda _t, _tr: {"entailed": False, "contradiction": True, "confidence": 0.92},
    )
    assert bad_w["passed"] is False and "worker_nli_contradiction" in bad_w["reasons"]


def test_timeline_dsl_cfg_schema_and_repair_100pct_valid() -> None:
    assert "hook_mechanism" in TIMELINE_DSL_JSON_SCHEMA["required"]
    # Malformed fenced LLM output with trailing comma, unsafe placement, out-of-order timestamps, bad enums
    noisy_raw = """```json
    {
      "hook_mechanism": "question_hook",
      "pacing_style": "super_fast",
      "camera_moves": [
        {"t_sec": 12.0, "mode": "zoom_in", "why": "Punchline emphasis"},
        {"t_sec": 0.0, "mode": "close_up", "why": "Direct opener"},
      ],
      "audio_rhythm_cues": [
        {"t_sec": 999.0, "op": "pause_cut", "why": "Remove silence"}
      ],
      "graphic_overlays": [
        {"t_sec": 1.0, "type": "stat", "placement": "bottom", "text_pattern": "42 milhões"}
      ],
      "caption_style": "bold_pop"
    }
    ```"""
    repaired = decode_and_repair_timeline_dsl(noisy_raw, duration_sec=45.0)
    ok, errs = validate_timeline_dsl(repaired, duration_sec=45.0)
    assert ok is True, f"Expected valid repaired DSL, got {errs}"
    # Timestamps clamped & monotonic, bottom placement auto-lifted into mobile safe zone
    assert repaired["camera_moves"][0]["t_sec"] == 0.0
    assert repaired["audio_rhythm_cues"][0]["t_sec"] <= 45.0
    assert repaired["graphic_overlays"][0]["placement"] == "lower_safe"

    # Completely garbage string still projects to a valid minimal safe timeline
    empty_rep = decode_and_repair_timeline_dsl("not json at all", duration_sec=35.0)
    ok2, errs2 = validate_timeline_dsl(empty_rep, duration_sec=35.0)
    assert ok2 is True, f"Fallback DSL invalid: {errs2}"


def test_faisca_dpo_features_and_pairwise_solver() -> None:
    fa = extract_dpo_reply_features("mas ele falou só da taxa ou do orçamento inteiro?", "esse número aí não bate nada", "criticism")
    fb = extract_dpo_reply_features("Excelente reflexão! Vale ressaltar que o contexto do vídeo apresenta uma perspectiva relevante.", "esse número aí não bate nada", "criticism")
    assert fa["concise_under_70_chars"] == 1.0
    assert fb["formal_robotic"] > fa["formal_robotic"]

    rng = np.random.default_rng(19)
    n = 80
    X_diff = rng.normal(size=(n, 5))
    true_w = np.array([1.2, -0.9, 0.7, -0.5, 0.4])
    y = ((X_diff @ true_w) > 0).astype(np.float64)
    w_hat = _fit_dpo_pairwise(X_diff, y, np.ones(n), w_ref=np.zeros(5), beta=1.0, lam=2.0)
    acc = float(np.mean(((X_diff @ w_hat) > 0) == (y > 0.5)))
    assert acc >= 0.90


def test_causal_wiring_idempotent_assignment_and_cuped_variance_reduction(tmp_path: Path) -> None:
    db = tmp_path / "causal.db"
    a1 = assign_edit_experiment("clip_001", channel_id="primary", farol_pre_edit_score=74.5, timeline_dsl_valid=True, db_path=db)
    a2 = assign_edit_experiment("clip_001", channel_id="primary", farol_pre_edit_score=99.0, db_path=db)
    assert a1["arm"] in ("treatment", "control")
    # Strict idempotency: second call returns original locked assignment
    assert a2["arm"] == a1["arm"]
    assert a2["farol_pre_edit_score"] == pytest.approx(74.5)

    fl = log_causal_flag("W4", "reply_clip_009", arm="control_holdout", propensity=0.20, db_path=db)
    assert fl["track"] == "W4"

    conn = connect_db(db)
    assert conn.execute("SELECT COUNT(*) FROM edit_experiments").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM causal_experiment_flags").fetchone()[0] == 2
    conn.close()

    # CUPED variance reduction test: Y = 0.8 * X + 0.5 * T + noise
    rng = np.random.default_rng(123)
    n = 120
    x_cov = rng.normal(size=n)
    t_arm = (rng.uniform(size=n) < 0.8).astype(np.float64)
    y_out = 0.85 * x_cov + 0.50 * t_arm + rng.normal(scale=0.35, size=n)
    res = compute_cuped_ate(y_out, t_arm, x_cov)
    assert res["ok"] is True
    assert res["variance_reduction_pct"] >= 55.0
    assert res["cuped_se"] < res["raw_se"]
    assert 0.20 <= res["cuped_ate"] <= 0.80
