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
from farol4_features_core import fit_isotropic_transform, hook_body_tension  # noqa: E402
from score_farol_4_0 import _predict_kernel_one, _predict_survival_one, score_record_farol_4_from_features  # noqa: E402
from telemetry_db import connect_db  # noqa: E402
from train_lume_farol_4_0 import (  # noqa: E402
    _held_out_preds,
    apply_locally_weighted_conformal,
    fit_locally_weighted_conformal,
    fit_survival_hazard_head,
    predict_survival_watch_sec,
    serialize_survival_head,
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


def _cone(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    """LLM-like anisotropic rows: large shared mean plus one dominant nuisance direction."""
    return 5.0 + 3.0 * rng.normal(size=(n, 1)) * np.linspace(-1, 1, d) + rng.normal(scale=0.4, size=(n, d))


def test_isotropic_kernel_matches_between_trainer_and_runtime_after_npz_round_trip(tmp_path: Path) -> None:
    from lume_core.artifacts import load_model_artifact, save_compact_model_json

    rng = np.random.default_rng(5)
    X, X_new = _cone(rng, 40, 64), _cone(rng, 20, 64)
    y = rng.normal(size=40)
    groups = [f"ep_{i // 4}" for i in range(40)]
    for mode, w_lin in (("cosine", 1.0), ("hybrid", 0.5)):
        for k_drop in (0, 2):
            km = fit_dual_kernel_ridge_loo(X, y, w_lin=w_lin, metric_mode=mode, lambdas=(1.0,), groups=groups, k_drops=(k_drop,))
            assert ("top_pcs" in km) == (k_drop > 0)
            path = tmp_path / f"{mode}{k_drop}.json"
            save_compact_model_json(path, {"head": serialize_kernel_model(km)})
            ser = load_model_artifact(path)["head"]
            batch = predict_dual_kernel_ridge(km, X_new)
            one = np.array([_predict_kernel_one(ser, x) for x in X_new])
            assert float(np.max(np.abs(one - batch))) < 1e-5, (mode, k_drop)


def test_isotropic_transform_removes_the_cone() -> None:
    rng = np.random.default_rng(6)
    X = _cone(rng, 50, 32)

    def _mean_cos(m: np.ndarray) -> float:
        u = m / np.linalg.norm(m, axis=1, keepdims=True)
        return float((np.abs(u @ u.T).sum() - len(u)) / (len(u) * (len(u) - 1)))

    center, pcs = fit_isotropic_transform(X, 1)
    Z = (X - center) - ((X - center) @ pcs.T) @ pcs
    assert _mean_cos(X) > 0.7 and _mean_cos(Z) < 0.25
    np.testing.assert_allclose(pcs @ pcs.T, np.eye(1), atol=1e-8)
    # Tension on raw vectors barely moves; on centered ones it separates same-topic from opposite-topic hooks
    body = np.array([[10.0, 1.0], [10.0, 1.0]])
    hook = np.array([[10.0, 1.0], [10.0, -1.0]])
    tf = {"body_center": np.array([10.0, 0.0]), "hook_center": np.array([10.0, 0.0])}
    assert np.ptp(hook_body_tension(body, hook)) < 0.05
    np.testing.assert_allclose(hook_body_tension(body, hook, tf), [0.0, 2.0], atol=1e-9)


def test_weighted_kernel_ridge_uses_the_weighted_mean_and_norms_use_held_out_predictions() -> None:
    rng = np.random.default_rng(8)
    X = rng.normal(size=(30, 6))
    y = np.r_[np.zeros(15), np.full(15, 10.0)]
    w = np.r_[np.full(15, 1.0), np.full(15, 0.01)]
    km = fit_dual_kernel_ridge_loo(X, y, w_lin=1.0, metric_mode="cosine", lambdas=(1e6,), sample_weights=w)
    assert abs(km["y_mean"] - 1.5 / 15.15) < 1e-9  # not the plain mean of 5.0
    full = predict_dual_kernel_ridge(km, X)
    mixed = _held_out_preds(km, np.r_[full, 7.0], list(range(30)))
    np.testing.assert_allclose(mixed[:30], km["loo_preds"])
    assert mixed[30] == 7.0


def test_proportional_hazards_head_recovers_shared_risk_and_matches_runtime() -> None:
    rng = np.random.default_rng(12)
    n = 60
    X = rng.normal(size=(n, 5))
    base = np.array([-0.4, -1.0, -1.2, -1.5, -1.6, -1.8, -2.0])
    edges = [0, 2, 3, 5, 10, 20, 30, 60]
    curves = []
    for i in range(n):
        surv, pts = 1.0, [{"sec": 0, "pct": 100.0}]
        for k, a in enumerate(base):
            surv *= 1.0 - 1.0 / (1.0 + np.exp(-(a + 0.6 * X[i, 0])))
            pts.append({"sec": edges[k + 1], "pct": 100.0 * surv})
        curves.append(pts)
    durs = np.full(n, 60.0)
    groups = [f"ep_{i // 3}" for i in range(n)]
    head = fit_survival_hazard_head(X, curves, durs, groups=groups)
    w = np.asarray(head["model"]["weights"])
    assert w[0] > 0.4 and np.max(np.abs(w[1:])) < 0.1
    assert head["loo_hazards"].shape == (n, 7)
    ser = serialize_survival_head(head)
    watch, _ = predict_survival_watch_sec(head, X[:5], durs[:5])
    for i in range(5):
        assert abs(_predict_survival_one(ser, X[i], 60.0)[0] - watch[i]) < 1e-3

    # Whole episodes are held out: siblings with identical features and curves cannot leak into each other's prediction
    dup = fit_survival_hazard_head(np.repeat(rng.normal(size=(12, 30)), 3, axis=0), [curves[i // 3] for i in range(36)], np.full(36, 60.0), groups=[f"e{i // 3}" for i in range(36)], lambdas=(0.01,))
    solo = fit_survival_hazard_head(np.repeat(rng.normal(size=(12, 30)), 3, axis=0), [curves[i // 3] for i in range(36)], np.full(36, 60.0), lambdas=(0.01,))
    assert dup["loo_mse"] > solo["loo_mse"]


def test_locally_weighted_conformal_covers_and_separates_confident_from_uncertain_clips() -> None:
    rng = np.random.default_rng(21)

    def _draw(n: int) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray]:
        knn = rng.uniform(0.0, 1.0, size=n)
        s = rng.uniform(0.0, 1.0, size=n)
        y = np.clip(s + rng.normal(size=n) * (0.03 + 0.35 * knn), 0.0, 1.0)  # error grows away from training support
        return s, y, {"head_spread": rng.uniform(size=n), "knn_dist": knn}, rng.uniform(size=n) > 0.5

    s, y, comps, ge = _draw(400)
    cfg = fit_locally_weighted_conformal(s, y, comps, ge, [f"g{i // 2}" for i in range(400)])
    s2, y2, c2, ge2 = _draw(2000)
    p, ints, routes = apply_locally_weighted_conformal(cfg, s2, c2, ge2)
    lo, hi = np.array(ints).T
    cov = float(np.mean((y2 >= lo) & (y2 <= hi)))
    assert 0.80 <= cov <= 0.91
    near, far = c2["knn_dist"] < 0.2, c2["knn_dist"] > 0.8
    assert np.mean((hi - lo)[near]) < 0.7 * np.mean((hi - lo)[far])
    # Same high p_hat, different routes: `exploit` is no longer a synonym for a high score
    top = p > 0.85
    r = np.array(routes)
    assert np.mean(r[top & near] == "exploit") > 0.9 and np.mean(r[top & far] == "exploit") < 0.4
