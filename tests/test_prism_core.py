"""Core unit tests for stylometry, Prism Cutter edit critic, SQLite telemetry, and repo audit."""

from __future__ import annotations

from pathlib import Path

import analyze_edit
import audit_repo
import stylometry
import telemetry_db


def test_stylometry_money_regex_precision_and_comment_spark():
    # Everyday noun 'reais' without currency must NOT trigger has_money_ref
    clean_text = "Pessoas reais enfrentam problemas concretos todos os dias na cidade."
    st_clean = stylometry.extract_stylometry(
        title="Pessoas reais no debate",
        caption="",
        transcript=clean_text,
        duration_sec=65.0,
        first_3s_text="Pessoas reais enfrentam",
        first_5s_text="Pessoas reais enfrentam problemas concretos",
    )
    assert st_clean["has_money_ref"] == 0

    # Explicit currency + debate/stance markers must trigger cleanly
    spark_text = "Eu prefiro discutir o salário de R$ 1.500 do que jogar FIFA, você concorda ou discorda?"
    st_spark = stylometry.extract_stylometry(
        title="Salário de R$ 1.500 ou FIFA?",
        caption="",
        transcript=spark_text,
        duration_sec=68.0,
        first_3s_text="Eu prefiro discutir",
        first_5s_text="Eu prefiro discutir o salário de R$ 1.500",
    )
    assert st_spark["has_money_ref"] == 1
    assert st_spark["pop_culture_hits"] >= 1
    assert st_spark["comment_spark_proxy"] >= 1


def test_prism_cutter_evaluate_edit_pass_and_fail():
    policy = analyze_edit.DEFAULT_POLICY

    good_metrics = {
        "duration_sec": 68.0,
        "width": 1080,
        "height": 1920,
        "fps": 30.0,
        "aspect_ratio": 0.5625,
        "is_vertical_9_16": 1,
        "first_speech_delay_sec": 0.10,
        "opening_3s_silence_ratio": 0.08,
        "overall_rms_db": -14.0,
        "clipping_ratio": 0.0,
        "longest_mid_silence_sec": 0.45,
        "mid_silence_count_ge_0_6s": 0,
        "visual_changes_per_min": 8.0,
        "longest_static_shot_sec": 7.5,
        "longest_static_shot_start_sec": 12.0,
        "bottom_overlay_collision_risk": 0.12,
        "right_rail_collision_risk": 0.10,
    }
    res_pass = analyze_edit.evaluate_edit(good_metrics, policy)
    assert res_pass["edit_status"] == "PASS"
    assert res_pass["edit_score_0_100"] >= 90.0

    bad_metrics = {
        **good_metrics,
        "is_vertical_9_16": 0,
        "width": 1920,
        "height": 1080,
        "aspect_ratio": 1.7778,
        "first_speech_delay_sec": 0.85,
        "longest_static_shot_sec": 20.0,
    }
    res_fail = analyze_edit.evaluate_edit(bad_metrics, policy)
    assert res_fail["edit_status"] == "FAIL"
    action_names = {a["action"] for a in res_fail["edit_actions"]}
    assert "fix_aspect_ratio" in action_names
    assert "trim_opening_silence" in action_names
    assert "insert_visual_change" in action_names


def test_sqlite_telemetry_db_isolated(tmp_path: Path):
    db_file = tmp_path / "test_telemetry.db"
    row = telemetry_db.link_post(
        clip_id="test_clip_001",
        remote_id="999000111",
        source_lane="debate_podcast",
        title="Test clip",
        duration_sec=64.5,
        db_path=db_file,
    )
    assert row["clip_id"] == "test_clip_001"
    assert row["source_lane"] == "debate_podcast"

    eval_res = {"edit_score_0_100": 92.0, "edit_status": "PASS", "edit_actions": []}
    analyze_edit.save_edit_metrics_to_db(
        "test_clip_001",
        {"duration_sec": 64.5, "width": 1080, "height": 1920, "is_vertical_9_16": 1},
        eval_res,
        db_path=db_file,
    )
    conn = telemetry_db.connect_db(db_file)
    saved = conn.execute("SELECT edit_score_0_100, edit_status FROM edit_metrics WHERE clip_id = ?", ("test_clip_001",)).fetchone()
    conn.close()
    assert saved["edit_score_0_100"] == 92.0
    assert saved["edit_status"] == "PASS"


def test_repo_registry_and_zero_media_audit():
    assert audit_repo.check_registry() == []
    assert audit_repo.check_zero_media_in_repo() == []
