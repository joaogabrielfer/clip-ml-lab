"""Unit tests for PrismBench 1.0 metrics, calibration, leakage checks, and promotion gates."""

from __future__ import annotations

from pathlib import Path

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
    champ = {
        "overall": {"pairwise_acc": 0.71, "ece": 0.03, "brier": 0.19},
        "ge_60s": {"pairwise_acc": 0.76},
        "topk_yield": {"top20_median_view_lift": 2.8},
    }
    dur = {"overall": {"pairwise_acc": 0.50}}
    blind = {"overall": {"pairwise_acc": 0.69}, "ge_60s": {"pairwise_acc": 0.78}}
    bateia = {"overall": {"pairwise_acc": 0.68}}
    studio = {"n_matched_studio": 60, "n_retention_5s": 30, "retention_5s_spearman": 0.28, "survival_c_index": 0.62}
    conf = {"emitted": True, "nominal_coverage": 0.85, "empirical_coverage": 0.86}
    leak = {"id_overlap": 0, "source_overlap": 0}
    ops = {"forbidden_media_found": 0, "missing_active_artifacts": []}

    res = pb.evaluate_promotion_gates(
        champ,
        dur,
        blind,
        leak,
        ops,
        bateia_1_2_blind=bateia,
        walk_forward_champion=blind,
        studio_champion=studio,
        conformal_champion=conf,
        strict_v2=True,
    )
    assert res["all_passed"] is True
    assert res["n_gates"] == 12

    # Weak/overfit baseline (Farol 3.0 pattern: high CV 68%, collapsed blind 48.9%, Brier 0.24) MUST fail!
    overfit = {"overall": {"pairwise_acc": 0.68, "ece": 0.04, "brier": 0.24}, "ge_60s": {"pairwise_acc": 0.74}}
    overfit_blind = {"overall": {"pairwise_acc": 0.489}, "ge_60s": {"pairwise_acc": 0.55}}
    res_ov = pb.evaluate_promotion_gates(
        overfit,
        dur,
        overfit_blind,
        leak,
        ops,
        bateia_1_2_blind=bateia,
        walk_forward_champion=overfit_blind,
        strict_v2=True,
    )
    assert res_ov["all_passed"] is False
    assert res_ov["gates"]["generalization_gap_ok"] is False
    assert res_ov["gates"]["beats_bateia_on_walkforward_blind"] is False
    assert res_ov["gates"]["calibration_brier_ok"] is False

    # Leakage present -> must fail gate
    res_leak = pb.evaluate_promotion_gates(champ, dur, blind, {"id_overlap": 1, "source_overlap": 0}, ops)
    assert res_leak["all_passed"] is False
    assert res_leak["gates"]["zero_data_leakage"] is False


def test_prismbench_2_0_metrics_and_sqlite_track4(tmp_path):
    import sqlite3

    # Cluster bootstrap CI
    flags = [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    clusters = [f"ep{i // 2}" for i in range(len(flags))]
    ci = pb.cluster_bootstrap_ci(flags, clusters, n_boot=200, seed=7)
    assert ci is not None and 0.0 <= ci[0] <= ci[1] <= 1.0

    # Top-K selection yield
    views = [100, 200, 300, 500, 4000, 12000, 150, 250, 400, 600]
    scores = [10, 20, 30, 40, 88, 95, 15, 25, 35, 45]
    tk = pb.compute_topk_selection_yield(views, scores, top_frac=0.20)
    assert tk["breakout_recall_3k_top20"] == 1.0
    assert tk["breakout_recall_10k_top20"] == 1.0
    assert tk["top20_median_view_lift"] > 10.0

    # AURC & Conformal coverage
    aurc = pb.compute_aurc([0.9, 0.8, 0.7, 0.2, 0.1], [0.0, 0.0, 0.0, 1.0, 1.0])
    assert aurc is not None and aurc < 0.2
    cm = pb.compute_conformal_metrics(
        np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        np.array([0.5, 1.5, 2.5, 3.5, 9.0]),
        np.array([1.5, 2.5, 3.5, 4.5, 10.0]),
        nominal_coverage=0.80,
    )
    assert cm["emitted"] is True and cm["empirical_coverage"] == 0.8

    # Walk-forward splits enforce zero source leakage
    recs = [
        {"clip_id": f"c{i}", "published_at": f"2026-11-{1 + (i // 2):02d}T12:00:00Z", "source": {"source_group": f"ep{i // 2}"}}
        for i in range(40)
    ]
    wfs = pb.make_walk_forward_splits(recs, n_windows=3, min_train_frac=0.50)
    assert len(wfs) >= 2
    for sp in wfs:
        assert sp["leak_check"]["id_overlap"] == 0
        assert sp["leak_check"]["source_overlap"] == 0

    # Track 2C Survival C-index
    assert pb.concordance_index(np.array([10, 20, 30, 40, 50]), np.array([1, 2, 3, 4, 5])) == 1.0

    # Track 4 reads SQLite predictions including lume-farol-3.1 & enforces matched channel/duration/window
    db = tmp_path / "t4.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE clips (clip_id TEXT PRIMARY KEY, channel_id TEXT, duration_sec REAL, duration_bucket TEXT, published_at TEXT)")
    conn.execute("CREATE TABLE daily_metrics (clip_id TEXT, age_hours REAL, views INTEGER, comments INTEGER)")
    conn.execute(
        "CREATE TABLE predictions (clip_id TEXT, model_version TEXT, channel_id TEXT, predicted_score_0_100 REAL, "
        "predicted_tier TEXT, predicted_at_utc TEXT, d1_views INTEGER, d1_comments INTEGER, d1_error_pct REAL, "
        "w1_views INTEGER, w1_comments INTEGER, w1_error_pct REAL)"
    )
    conn.executemany("INSERT INTO clips VALUES (?, ?, ?, ?, ?)", [
        ("c1", "primary", 65.0, "60s_90s", "2026-12-10T12:00:00Z"),
        ("c2", "primary", 70.0, "60s_90s", "2026-12-12T12:00:00Z"),
        ("c3", "other_ch", 65.0, "60s_90s", "2026-12-12T12:00:00Z"),  # must NOT pair with primary!
    ])
    conn.executemany("INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [
        ("c1", "lume-farol-3.1", "primary", 82.0, "A", "2026-12-10T10:00:00Z", 5000, 30, 5.0, None, None, None),
        ("c2", "lume-farol-3.1", "primary", 30.0, "C", "2026-12-12T10:00:00Z", 400, 2, 10.0, None, None, None),
        ("c3", "lume-farol-3.1", "other_ch", 90.0, "A", "2026-12-12T10:00:00Z", 100, 1, 80.0, None, None, None),
    ])
    conn.commit()
    conn.close()
    res_t4 = pb.eval_prospective_live(db_path=db, legacy_jsonl_path=tmp_path / "none.jsonl")
    assert "lume-farol-3.1" in res_t4
    assert res_t4["lume-farol-3.1"]["d1"]["n_graded"] == 3
    assert res_t4["lume-farol-3.1"]["d1"]["n_pairs_2x"] == 1  # only (c1, c2) same channel!
    assert res_t4["lume-farol-3.1"]["d1"]["pairwise_acc_2x"] == 1.0


def test_m1b_walk_forward_fallback_guard_conformal_and_challenger_cli(tmp_path):
    import json

    # 1. Missing walk_forward_champion under strict_v2 must flag fallback & fail beats_bateia
    champ = {
        "overall": {"pairwise_acc": 0.71, "ece": 0.03, "brier": 0.19},
        "ge_60s": {"pairwise_acc": 0.76},
        "topk_yield": {"top20_median_view_lift": 2.8},
    }
    dur = {"overall": {"pairwise_acc": 0.50}}
    blind = {"overall": {"pairwise_acc": 0.69}, "ge_60s": {"pairwise_acc": 0.78}}
    leak = {"id_overlap": 0, "source_overlap": 0}
    ops = {"forbidden_media_found": 0, "missing_active_artifacts": []}
    res_fb = pb.evaluate_promotion_gates(champ, dur, blind, leak, ops, walk_forward_champion=None, strict_v2=True)
    assert res_fb["walk_forward_fallback_used"] is True
    assert res_fb["gates"]["beats_bateia_on_walkforward_blind"] is False

    # 2. eval_conformal_calibration returns real coverage & Exploit-slice acc when intervals emitted
    recs = [
        {"clip_id": f"c{i}", "duration_bucket": "60s_90s", "latest_metrics": {"views": 100 * (i + 1)}, "norm_metrics": {"bucket_percentile": (i + 1) / 6.0}}
        for i in range(6)
    ]
    preds = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    intervals = [(0.05, 0.30), (0.20, 0.50), (0.35, 0.65), (0.60, 0.85), (0.65, 0.95), (0.75, 1.0)]
    cf = pb.eval_conformal_calibration(recs, preds, intervals, nominal_coverage=0.85, exploit_threshold=0.60)
    assert cf["emitted"] is True
    assert cf["empirical_coverage"] == 1.0
    assert cf["exploit_slice_coverage"] == 0.5

    # Not emitted keeps conformal_coverage_ok true with explicit label
    cf_none = pb.eval_conformal_calibration(recs, preds, None)
    assert cf_none["emitted"] is False
    assert cf_none["label"] == "not emitted"

    # 3. run_challenger_eval reads staged JSON and builds comparison without touching models/
    ch_path = tmp_path / "challenger.json"
    ch_path.write_text(json.dumps({
        "model_version": "lume-farol-4.0-alpha-test",
        "prismbench_metrics": {
            "cv": champ,
            "blind": blind,
            "walk_forward": blind,
            "studio": {"n_matched_studio": 50, "n_retention_5s": 30, "retention_5s_spearman": 0.22, "survival_c_index": 0.61},
            "conformal": {"emitted": True, "nominal_coverage": 0.85, "empirical_coverage": 0.86},
            "br_left": {"acc_3x": 0.64},
            "leak_check": leak,
        },
    }), encoding="utf-8")
    out = pb.run_challenger_eval(ch_path, save_report=False)
    assert out["challenger_id"] == "lume-farol-4.0-alpha-test"
    # Embedded metrics alone pass the old absolute gates but can never be promoted without a matched cohort
    assert out["legacy_absolute_gates"]["all_passed"] is True
    assert out["recomputed_from_raw"] is False
    assert out["promotion_gates"]["all_passed"] is False
    assert out["promotion_gates"]["gates"]["matched_cohort_recomputed"] is False
    assert out["promotion_gates"]["walk_forward_fallback_used"] is False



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
