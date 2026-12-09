"""Unit tests for PrismBench 1.0 metrics, calibration, leakage checks, and promotion gates."""

from __future__ import annotations

import numpy as np
import pytest

import prism_bench as pb


def test_evqa_composite_perfect_and_inverse():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    perfect = pb.evqa_composite(y, y * 2.0 + 1.0)
    assert perfect["srocc"] == pytest.approx(1.0, abs=1e-4)
    assert perfect["plcc"] == pytest.approx(1.0, abs=1e-4)
    assert perfect["evqa_composite"] == pytest.approx(1.0, abs=1e-4)

    inverse = pb.evqa_composite(y, -y)
    assert inverse["evqa_composite"] == pytest.approx(-1.0, abs=1e-4)


def test_expected_calibration_error_and_brier():
    # Perfectly calibrated predictions
    probs = [0.0, 0.0, 1.0, 1.0]
    labels = [0, 0, 1, 1]
    assert pb.brier_score(probs, labels) == 0.0
    assert pb.expected_calibration_error(probs, labels) == 0.0

    # Maximally miscalibrated predictions
    bad_probs = [1.0, 1.0, 0.0, 0.0]
    assert pb.brier_score(bad_probs, labels) == 1.0
    assert pb.expected_calibration_error(bad_probs, labels) == 1.0


def test_assert_zero_leakage_passes_and_raises():
    ok = pb.assert_zero_leakage({"a", "b"}, {"c", "d"}, {"ep1"}, {"ep2"})
    assert ok == {"id_overlap": 0, "source_overlap": 0}

    with pytest.raises(AssertionError, match="DATA LEAKAGE"):
        pb.assert_zero_leakage({"a", "b"}, {"b", "c"}, {"ep1"}, {"ep2"})

    with pytest.raises(AssertionError, match="DATA LEAKAGE"):
        pb.assert_zero_leakage({"a"}, {"b"}, {"ep1"}, {"ep1"})


def test_fit_temperature_scale_positive_on_ordered_pairs():
    diffs = np.array([2.0, 1.5, 1.0, -0.5, -1.2, -2.0, 0.8, -0.9, 1.1, -1.5])
    labels = np.array([1, 1, 1, 0, 0, 0, 1, 0, 1, 0])
    beta = pb.fit_temperature_scale(diffs, labels)
    assert beta > 0.0


def test_promotion_gates_pass_and_reject_regression():
    champ = {"overall": {"pairwise_acc": 0.60, "ece": 0.05, "brier": 0.24}, "ge_60s": {"pairwise_acc": 0.62}}
    dur = {"overall": {"pairwise_acc": 0.50}}
    blind = {"overall": {"pairwise_acc": 0.72}}
    leak = {"id_overlap": 0, "source_overlap": 0}
    ops = {"forbidden_media_found": 0, "missing_active_artifacts": []}

    res = pb.evaluate_promotion_gates(champ, dur, blind, leak, ops)
    assert res["all_passed"] is True

    # Regress >=60s accuracy -> must fail gate
    bad_champ = {"overall": {"pairwise_acc": 0.60, "ece": 0.05, "brier": 0.24}, "ge_60s": {"pairwise_acc": 0.50}}
    res_bad = pb.evaluate_promotion_gates(bad_champ, dur, blind, leak, ops)
    assert res_bad["all_passed"] is False
    assert res_bad["gates"]["monetizable_ge60_non_regression"] is False

    # Leakage present -> must fail gate
    res_leak = pb.evaluate_promotion_gates(champ, dur, blind, {"id_overlap": 1, "source_overlap": 0}, ops)
    assert res_leak["all_passed"] is False
    assert res_leak["gates"]["zero_data_leakage"] is False


def test_canonical_model_alias_resolution():
    assert pb._canonical_model_id("v2.0_fused_qwen3_4b_probe") == "lume-farol-2.0"
    assert pb._canonical_model_id("prism-oracle-2.0") == "lume-farol-2.0"
    assert pb._canonical_model_id("ranker_v2.2") == "lume-bateia-1.2"
    assert pb._canonical_model_id("lume-farol-2.1") == "lume-farol-2.1"


def test_lume_veio_episode_scoring_and_lane_inference():
    import lume_veio as lv

    bandit = {
        "timely_news": {"n": 5, "mean_log_views": 5.5, "ucb_bonus": 0.12},
        "debate_podcast": {"n": 3, "mean_log_views": 6.0, "ucb_bonus": 0.28},
        "personal_catalog": {"n": 4, "mean_log_views": 5.3, "ucb_bonus": 0.05},
    }
    ep = {
        "id": "abc12345678",
        "title": "Debate quente sobre economia e trabalho em 2026",
        "view_count": 50000,
        "duration": 3600,
        "upload_date": "20261207",
    }
    lane = lv.infer_lane(ep, "search")
    assert lane == "debate_podcast"
    scored = lv.score_episode_candidate(ep, lane, bandit, now_ts=1796745600.0)
    assert scored["video_id"] == "abc12345678"
    assert scored["veio_score"] > 0.0
    assert scored["source_lane"] == "debate_podcast"


def test_lume_lab_overview_contract():
    import judge_app as ja
    from storage_guard import PROJECT_ROOT

    assert (PROJECT_ROOT / "models" / "registry.json").exists()
    assert ja.LEADERBOARD_PATH == PROJECT_ROOT / "models" / "prismbench_leaderboard.json"
    st = ja.AppState(
        PROJECT_ROOT / "data" / "nonexistent.db",
        PROJECT_ROOT / "data" / "nonexistent_c.db",
        False,
        None,
        8765,
    )
    assert st.bench_status["running"] is False


def test_modal_teacher_slug_and_soft_distillation_fit():
    import eval_cloud_teacher as ect
    import modal_teacher as mt

    assert mt.model_slug("Qwen/Qwen3-Embedding-8B") == "qwen3-embedding-8b"
    assert mt.model_slug("Qwen/Qwen4-35B-A3B") == "qwen4-35b-a3b"

    # Soft-target logistic fit should learn positive weight on positively correlated feature
    diffs = np.array([[2.0, 0.1], [1.5, -0.2], [-2.0, -0.1], [-1.5, 0.2]], dtype=np.float64)
    soft_y = np.array([0.9, 0.85, 0.1, 0.15], dtype=np.float64)
    sw = np.ones(4, dtype=np.float64)
    w = ect.fit_soft_pairwise_logreg_l2(diffs, soft_y, sw, l2_reg=1.0)
    assert w[0] > 0.2


def test_breakout_platt_calibrator_monotonic_and_high_auc() -> None:
    from train_lume_farol_2_3 import fit_platt_calibrator

    scores = np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.8, 2.2, 2.8], dtype=np.float64)
    y_bin = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.float64)
    cal = fit_platt_calibrator(scores, y_bin)
    assert cal["slope"] > 0.0
    assert cal["oof_roc_auc"] >= 0.95
    assert cal["n_positives"] == 3


def test_veio_feedback_and_outcome_grading(tmp_path: Path) -> None:
    import sqlite3
    from lume_veio import ensure_veio_table, grade_veio_outcomes, log_discoveries_to_db, record_discovery_feedback

    db = tmp_path / "test_tel.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE clips (clip_id TEXT PRIMARY KEY, source_group TEXT)")
    conn.execute("CREATE TABLE daily_metrics (clip_id TEXT, views INTEGER)")
    conn.execute("INSERT INTO clips VALUES ('c1', 'abc12345678')")
    conn.execute("INSERT INTO daily_metrics VALUES ('c1', 4200)")
    ensure_veio_table(conn)
    conn.commit()
    conn.close()

    log_discoveries_to_db(
        [
            {"video_id": "abc12345678", "channel": "ChA", "title": "Good", "source_lane": "debate_podcast", "discovery_surface": "search", "veio_score": 7.1, "views": 50000},
            {"video_id": "xyz98765432", "channel": "ChB", "title": "Bad", "source_lane": "social_buzz", "discovery_surface": "buzz_search", "veio_score": 4.2, "views": 1000},
        ],
        db_path=db,
    )
    fb = record_discovery_feedback("xyz98765432", "rejected", "attack_channel", db_path=db)
    assert fb["rows_updated"] == 1
    gr = grade_veio_outcomes(db_path=db)
    assert gr["ok"] is True
    assert gr["with_editor_decision"] == 2
    assert gr["with_real_views_yield"] == 1
