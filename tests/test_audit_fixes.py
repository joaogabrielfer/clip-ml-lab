#!/usr/bin/env python3
"""Regression tests verifying all external-audit math, leakage, calibration & ops fixes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from causal_experiments import evaluate_w1_intraday_forecaster  # noqa: E402
from lapida_2_0 import check_nli_entailment_gate  # noqa: E402
from score_farol_4_0 import _predict_kernel_one, score_record_farol_4_from_features  # noqa: E402
from telemetry_db import connect_db  # noqa: E402
from train_lume_farol_4_0 import (  # noqa: E402
    _residualize_saves_follows_on_views,
    fit_dual_kernel_ridge_loo,
    orthogonal_channel_center,
    predict_dual_kernel_ridge,
    serialize_kernel_model,
)


def test_block_loo_matches_bruteforce_leave_one_group_out() -> None:
    rng = np.random.default_rng(17)
    n, d = 18, 12
    X = rng.normal(size=(n, d))
    y = rng.normal(size=n)
    groups = [f"ep_{i // 3}" for i in range(n)]  # 6 episodes of 3 clips each

    km = fit_dual_kernel_ridge_loo(X, y, w_lin=1.0, metric_mode="cosine", lambdas=(3.0,), groups=groups)
    loo_fast = km["loo_preds"]

    # Brute-force leave-one-episode-out refit (using the same y_mean centering as Hat formula)
    yc = y - float(np.mean(y))
    x_n = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    k_all = x_n @ x_n.T
    loo_bf = np.zeros(n, dtype=np.float64)
    for g in sorted(set(groups)):
        va = [i for i, gi in enumerate(groups) if gi == g]
        tr = [i for i, gi in enumerate(groups) if gi != g]
        k_tr = k_all[np.ix_(tr, tr)]
        alpha_tr = np.linalg.solve(k_tr + 3.0 * np.eye(len(tr)), yc[tr])
        loo_bf[va] = float(np.mean(y)) + k_all[np.ix_(va, tr)] @ alpha_tr

    np.testing.assert_allclose(loo_fast, loo_bf, atol=1e-4)


def test_channel_center_geometry_and_primal_cosine_collapse() -> None:
    rng = np.random.default_rng(23)
    # Create strongly anisotropic vectors packed around a mean cone
    cone = np.ones(32) * 5.0
    X = cone + rng.normal(scale=0.4, size=(30, 32))
    y = rng.normal(size=30)
    chs = [f"ch_{i % 5}" for i in range(30)]

    Xc, yc, eb_m = orthogonal_channel_center(X, y, chs, prior_strength=4.0)
    x_center = np.asarray(eb_m["global_x_mu"], dtype=np.float64)
    km = fit_dual_kernel_ridge_loo(Xc, yc, w_lin=1.0, metric_mode="cosine", lambdas=(2.0,), groups=chs, x_center=x_center)
    ser = serialize_kernel_model(km)

    # Pure cosine kernel must collapse to primal_weights (zero x_support bloat!) and preserve x_center
    assert "primal_weights" in ser and "x_support" not in ser and "alpha" not in ser
    assert "x_center" in ser and len(ser["x_center"]) == 32

    # Primal single-clip inference must match dual batch inference to < 1e-5
    x_test = cone + rng.normal(scale=0.4, size=(4, 32))
    p_batch = predict_dual_kernel_ridge(km, x_test)
    for i in range(4):
        p_one = _predict_kernel_one(ser, x_test[i])
        assert abs(p_one - float(p_batch[i])) < 1e-5


def test_taste_ols_residual_removes_view_denominator_coupling() -> None:
    rng = np.random.default_rng(9)
    log_views = rng.uniform(5.0, 12.0, size=100)
    # Viral dilution: saves+follows grows sublinearly (0.75 * log_views) + true taste signal
    log_sf = 0.75 * log_views + rng.normal(scale=0.3, size=100)
    resid = _residualize_saves_follows_on_views(log_sf, log_views)
    # Residual must be orthogonal to log_views (zero mechanical negative bias!)
    assert abs(float(np.corrcoef(resid, log_views)[0, 1])) < 1e-8


def test_conformal_exploit_routing_is_reachable_when_qhat_above_040() -> None:
    # Minimal dummy Farol 4.0 artifact with q_hat = 0.48 (previously made 'exploit' impossible)
    art = {
        "model_version": "lume-farol-4.0",
        "model_family": "farol-4",
        "extraction_config": {"layer_keys": ["l70"], "rubric_keys": [], "surprisal_features": [], "stylometry_features": []},
        "norms": {"viral_k": {"mean": 0.0, "std": 1.0}, "hook_body_k": {"mean": 0.0, "std": 1.0}, "compact": {"mean": 0.0, "std": 1.0}, "bateia_core": {"mean": 0.0, "std": 1.0}},
        "heads": {
            "viral_kernel": {"metric_mode": "cosine", "y_mean": 0.0, "primal_weights": [1.0, 0.0, 0.0, 0.0]},
            "hook_body_kernel": {"metric_mode": "cosine", "y_mean": 0.0, "primal_weights": [0.0] * 8},
            "compact_ridge": {"medians": [0.0, 0.0], "means": [0.0, 0.0], "stds": [1.0, 1.0], "weights": [0.0, 0.0], "intercept": 0.0},
            "bateia_core": {"feature_names": [], "medians": [], "means": [], "stds": [], "weights": []},
        },
        "profiles": {
            "primary": {
                "blend_weights": {"viral_k": 1.0},
                "calibration": {"oof_sorted_scores": [float(i) / 100.0 for i in range(100)], "tier_a_min_raw": 0.70, "tier_b_min_raw": 0.40},
            }
        },
        "conformal": {"nominal_coverage": 0.85, "q_hat": 0.48, "q_hat_ge60": 0.46, "exploit_p_min": 0.72, "exploit_p_low_min": 0.24, "explore_p_high_min": 0.65},
    }
    feats = {
        "layers": {"l70": np.array([1.0, 0.0, 0.0, 0.0]), "hook_l70": np.array([1.0, 0.0, 0.0, 0.0])},
        "surprisal": np.zeros(0),
        "rubric": {},
        "tension": 0.0,
    }
    rec = {"clip_id": "c1", "duration_sec": 68.0, "text": {"title": "Test", "transcript": "Texto de teste"}, "stylometry": {}}
    out = score_record_farol_4_from_features(art, rec, feats)
    assert out["viral_score_0_100"] >= 90.0
    assert out["conformal"]["routing"] == "exploit"


def test_lapida2_catches_sentence_initial_hallucinated_entity_and_allows_paraphrase() -> None:
    tr = "O salário mínimo ficou estagnado enquanto o aluguel subiu nas capitais brasileiras durante o último ano."
    bad = check_nli_entailment_gate("Zorgon corta salário mínimo nas capitais brasileiras", tr)
    assert bad["passed"] is False and any("ungrounded_entity" in r for r in bad["reasons"])

    ok_para = check_nli_entailment_gate("Por que o salário mínimo não acompanha o aluguel nas capitais?", tr)
    assert ok_para["passed"] is True, f"Valid PT-BR negation paraphrase should pass: {ok_para}"


def test_w1_intraday_sql_uses_latest_snapshot_in_window(tmp_path: Path) -> None:
    db = tmp_path / "w1.db"
    conn = connect_db(db)
    for i in range(18):
        cid = f"clip_{i:02d}"
        conn.execute("INSERT INTO clips (clip_id, source_group) VALUES (?, ?)", (cid, f"ep_{i // 2}"))
        # Earliest poll at 0.5h has noisy views (unrelated to 7d), latest poll at 5.5h tracks 7d cleanly!
        v7 = int(1000 * (i + 1))
        conn.execute("INSERT INTO intraday_metrics (clip_id, observed_at_utc, slot_key, age_hours, views, likes, comments) VALUES (?, ?, ?, ?, ?, ?, ?)", (cid, "2026-12-01T01:00:00Z", "s1", 0.5, 500 - i * 10, 5, 1))
        conn.execute("INSERT INTO intraday_metrics (clip_id, observed_at_utc, slot_key, age_hours, views, likes, comments) VALUES (?, ?, ?, ?, ?, ?, ?)", (cid, "2026-12-01T06:00:00Z", "s2", 5.5, int(v7 * 0.25), 20, 4))
        conn.execute("INSERT INTO daily_metrics (clip_id, observed_date, observed_at_utc, age_hours, views) VALUES (?, ?, ?, ?, ?)", (cid, "2026-12-08", "2026-12-08T06:00:00Z", 168.0, v7))
    conn.commit()
    conn.close()

    res = evaluate_w1_intraday_forecaster(db_path=db, max_early_hours=6.0)
    assert res["ok"] is True and res["n_clips"] == 18
    # Because it selects the 5.5h snapshot (not the inverted 0.5h snapshot), Spearman rho must be strongly positive!
    assert res["oof_spearman_rho"] >= 0.85, f"Expected latest-snapshot rho >= 0.85, got {res}"
