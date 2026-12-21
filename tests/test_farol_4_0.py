#!/usr/bin/env python3
"""Unit tests for Lume Farol 4.0-alpha core math, isolation guards, survival hazards, conformal & scorer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from farol4_features_core import (  # noqa: E402
    RUBRIC_ANSWER_CUE,
    RUBRIC_KEYS_6,
    SURPRISAL_FEATURE_NAMES,
    build_farol4_card,
    calibrate_rubric_logits,
    check_json_meta_compatible,
    check_npz_meta_compatible,
    compute_surprisal_features,
    expected_meta,
    extract_survival_hazards_from_curve,
    normalize_cover_title,
    survival_expected_watch_sec,
)
from score_farol_4_0 import score_record_farol_4_from_features  # noqa: E402
from train_lume_farol_2_3 import fit_platt_calibrator  # noqa: E402
from train_lume_farol_4_0 import (  # noqa: E402
    _compute_kernel_matrix,
    _l2_normalize_rows,
    apply_split_conformal,
    fit_dual_kernel_ridge_loo,
    fit_split_conformal,
    fit_survival_hazard_head,
    orthogonal_channel_center,
    serialize_kernel_model,
    serialize_survival_head,
    _fit_std_ridge_loo,
    _serialize_std_ridge,
)


def test_rubric_cue_no_trailing_space_and_null_calibration() -> None:
    assert not RUBRIC_ANSWER_CUE.endswith(" ")
    cal = calibrate_rubric_logits({"scroll_stop_hook": 1.2, "br_relatability": -0.5}, {"scroll_stop_hook": 0.7, "br_relatability": -0.5})
    assert cal["scroll_stop_hook"] == pytest.approx(0.5, abs=1e-5)
    assert cal["br_relatability"] == pytest.approx(0.0, abs=1e-5)


def test_title_casing_normalization_and_content_only_card() -> None:
    assert normalize_cover_title("SALÁRIO MÍNIMO NO BRASIL E A CLT HOJE") == "Salário mínimo no brasil e a CLT hoje"
    assert normalize_cover_title("Já está em sentence case") == "Já está em sentence case"
    rec = {
        "duration_sec": 75.0,
        "text": {"title": "TESTE GRITANTE", "transcript": "x " * 1500, "first_5s_text": "Começa forte", "language": "pt"},
    }
    card_full = build_farol4_card(rec, include_title=True)
    card_co = build_farol4_card(rec, include_title=False)
    assert len(card_full) > 1800
    assert "TESTE GRITANTE" not in card_full
    assert "Sem título definido ainda" in card_co


def test_surprisal_features_shape_and_twist_direction() -> None:
    # Low opening surprisal -> sharp twist in bin 1 -> low payoff resolution
    s = np.concatenate([np.full(10, 1.0), np.full(10, 5.0), np.full(10, 3.0), np.full(10, 3.5), np.full(10, 1.2)])
    h = np.concatenate([np.full(10, 1.5), np.full(10, 3.5), np.full(10, 2.5), np.full(10, 2.2), np.full(10, 1.0)])
    feat = compute_surprisal_features(s, h)
    assert feat.shape == (len(SURPRISAL_FEATURE_NAMES),)
    assert np.all(np.isfinite(feat))
    assert feat[SURPRISAL_FEATURE_NAMES.index("surp_hook_twist")] > 3.0
    assert feat[SURPRISAL_FEATURE_NAMES.index("surp_payoff_drop")] > 1.5


def test_dual_kernel_hat_matrix_loo_matches_bruteforce() -> None:
    rng = np.random.default_rng(7)
    n, d = 18, 24
    x = rng.normal(size=(n, d))
    y = x[:, 0] * 1.5 - x[:, 1] * 0.8 + rng.normal(scale=0.1, size=n)
    lam = 1.0
    fit = fit_dual_kernel_ridge_loo(x, y, w_lin=0.5, metric_mode="hybrid", lambdas=(lam,))
    # Brute-force LOO predictions using exact same gamma & mean-centering on each N-1 subset
    xn = _l2_normalize_rows(x)
    k_full = _compute_kernel_matrix(xn, xn, w_lin=0.5, gamma=fit["gamma"], metric_mode="hybrid")
    # Note: Hat-matrix formula uses fixed global y_mean; verify residual identity exactly.
    yc = y - np.mean(y)
    bf = []
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        k_tt = k_full[np.ix_(keep, keep)]
        alpha_i = np.linalg.solve(k_tt + lam * np.eye(n - 1), yc[keep])
        bf.append(float(k_full[i, keep] @ alpha_i + np.mean(y)))
    np.testing.assert_allclose(fit["loo_preds"], np.array(bf), atol=1e-6)


def test_survival_hazard_curve_and_expected_watch() -> None:
    curve = [
        {"sec": 0, "pct": 100},
        {"sec": 2, "pct": 60},
        {"sec": 3, "pct": 48},
        {"sec": 5, "pct": 40},
        {"sec": 10, "pct": 28},
        {"sec": 20, "pct": 18},
        {"sec": 30, "pct": 12},
        {"sec": 60, "pct": 6},
    ]
    h, m = extract_survival_hazards_from_curve(curve, 60.0)
    assert h.shape == (7,)
    assert np.all(m == 1.0)
    assert h[0] == pytest.approx(0.40, abs=1e-4)  # 0->2s exit hazard
    ew = survival_expected_watch_sec(h, 60.0)
    assert 10.0 < ew < 22.0
    # Studio exports one value per second; the head once trained on zero clips because only dicts were parsed
    per_second = [100, 80, 60, 48, 44, 40] + [28] * 5
    h_flat, m_flat = extract_survival_hazards_from_curve(json.dumps(per_second), 10.4)
    np.testing.assert_allclose(h_flat[:3], [0.40, 0.20, 1 - 40 / 48])
    assert m_flat.tolist() == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    # Short clip censors late bins
    _, m_short = extract_survival_hazards_from_curve(curve[:5], 10.0)
    assert m_short[0] == 1.0 and m_short[-1] == 0.0


def test_orthogonal_eb_channel_centering_shrinks_small_channels() -> None:
    x = np.array([[10.0, 0.0], [10.0, 0.0], [10.0, 0.0], [10.0, 0.0], [0.0, 0.0]])
    y = np.array([5.0, 5.0, 5.0, 5.0, 1.0])
    chs = ["big", "big", "big", "big", "tiny"]
    _, y_c, meta = orthogonal_channel_center(x, y, chs, prior_strength=4.0)
    assert meta["shrink_factors"]["big"] > meta["shrink_factors"]["tiny"]
    assert abs(y_c[0]) > 0.0  # shrunk toward global mean, not identically zero


def make_toy_farol4() -> tuple[dict, dict, dict]:
    """Small `(artifact, features, record)` fitted with the trainer's own functions."""
    rng = np.random.default_rng(11)
    cal_s = rng.normal(size=80)
    cal_y = np.clip(0.5 + 0.2 * cal_s + rng.normal(scale=0.12, size=80), 0.0, 1.0)
    ccfg = fit_split_conformal(cal_s, cal_y, nominal_coverage=0.85)
    xk = rng.normal(size=(16, 12))
    yk = rng.normal(size=16)
    km = serialize_kernel_model(fit_dual_kernel_ridge_loo(xk, yk, lambdas=(1.0,)))
    xc = rng.normal(size=(16, 1 + 1 + 18 + 6 + 1))  # 1 sty + dur + 18 surp + 6 rub + tension
    rm = _serialize_std_ridge(_fit_std_ridge_loo(xc, yk, lambdas=(5.0,)))
    surv = serialize_survival_head(fit_survival_hazard_head(xc, [[{"sec": 0, "pct": 100}, {"sec": 2, "pct": 60}, {"sec": 5, "pct": 40}, {"sec": 10, "pct": 25}] for _ in range(16)], np.full(16, 30.0)))
    art = {
        "model_version": "lume-farol-4.0-alpha",
        "model_family": "farol-4",
        "extraction_config": {
            "layer_keys": ["l60", "l70", "l80"],
            "rubric_keys": list(RUBRIC_KEYS_6),
            "stylometry_features": ["word_count"],
        },
        "profiles": {
            "primary": {"blend_weights": {"viral_k": 0.5, "compact": 0.2, "hook_5s": 0.1, "survival": 0.1, "taste": 0.1}, "calibration": {"oof_sorted_scores": [-1.0, 0.0, 1.0], "tier_a_min_raw": 0.5, "tier_b_min_raw": -0.2}},
            "content_only": {"blend_weights": {"viral_k": 0.65, "compact": 0.05, "hook_5s": 0.1, "survival": 0.1, "taste": 0.1}, "calibration": {"oof_sorted_scores": [-1.0, 0.0, 1.0], "tier_a_min_raw": 0.5, "tier_b_min_raw": -0.2}},
            "cross_creator": {"blend_weights": {"viral_k": 0.2, "br_gen": 0.8}, "calibration": {"oof_sorted_scores": [-1.0, 0.0, 1.0], "tier_a_min_raw": 0.5, "tier_b_min_raw": -0.2}},
        },
        "conformal": ccfg,
        "norms": {k: {"mean": 0.0, "std": 1.0} for k in ("viral_k", "compact", "hook_5s", "survival", "taste")},
        "heads": {
            "viral_kernel": km,
            "compact_ridge": rm,
            "hook_5s_kernel": serialize_kernel_model(fit_dual_kernel_ridge_loo(rng.normal(size=(16, 4)), yk, lambdas=(1.0,))),
            "hook_5s_ridge": rm,
            "survival_hazard": surv,
            "watch_ridge": rm,
            "taste_kernel": km,
            "taste_ridge": rm,
            "br_left_specialist": {"kernel": km, "norm": {"mean": 0.0, "std": 1.0}},
        },
        # Built by the trainer's own fitter: a hand-written dict once hid a key mismatch with the scorer.
        "breakout_calibration": {k: fit_platt_calibrator(cal_s, (cal_y > 0.5).astype(float)) for k in ("ge_750", "ge_3k")},
    }
    feats = {
        "layers": {"l60": rng.normal(size=4), "l70": rng.normal(size=4), "l80": rng.normal(size=4), "hook_l70": rng.normal(size=4)},
        "surprisal": np.zeros(18),
        "rubric_cal_logits": {k: 0.1 for k in RUBRIC_KEYS_6},
        "rubric_cal_probs": {k: 0.52 for k in RUBRIC_KEYS_6},
    }
    rec = {"clip_id": "t1", "channel_id": "primary", "duration_sec": 45.0, "text": {"title": "Oi", "transcript": "um dois tres"}, "stylometry": {"word_count": 3.0}}
    return art, feats, rec


def test_split_conformal_coverage_and_scorer_dispatch() -> None:
    rng = np.random.default_rng(11)
    cal_s = rng.normal(size=80)
    cal_y = np.clip(0.5 + 0.2 * cal_s + rng.normal(scale=0.12, size=80), 0.0, 1.0)
    ccfg = fit_split_conformal(cal_s, cal_y, nominal_coverage=0.85)
    test_s = rng.normal(size=80)
    test_y = np.clip(0.5 + 0.2 * test_s + rng.normal(scale=0.12, size=80), 0.0, 1.0)
    _, ints = apply_split_conformal(ccfg, test_s)
    cov = np.mean([(lo <= y <= hi) for (lo, hi), y in zip(ints, test_y)])
    assert 0.72 <= cov <= 0.98

    # End-to-end pure-CPU Farol 4.0 scorer check (content_only vs primary vs cross_creator)
    art, feats, rec = make_toy_farol4()
    out_p = score_record_farol_4_from_features(art, rec, feats)
    out_co = score_record_farol_4_from_features(art, rec, feats, scoring_profile="content_only")
    out_cc = score_record_farol_4_from_features(art, {**rec, "channel_id": "multi_voice_hub"}, feats)
    assert out_p["scoring_profile"] == "primary"
    assert out_co["scoring_profile"] == "content_only"
    assert out_cc["scoring_profile"] == "cross_creator"
    assert 0.0 <= out_p["conformal"]["p_low"] <= out_p["conformal"]["p_high"] <= 1.0
    assert out_p["predicted_watch_sec"] is not None
    assert 0.0 < out_p["breakout_prob_3k"] < 1.0 and 0.0 < out_p["breakout_prob_750"] < 1.0


def test_meta_json_guards(tmp_path: Path) -> None:
    meta = expected_meta("Qwen/Qwen3-4B-Instruct-2507")
    npz = tmp_path / "layers.npz"
    np.savez_compressed(npz, clip_ids=np.array(["a"]), l70=np.zeros((1, 4)), meta_json=np.array(json.dumps(meta)))
    check_npz_meta_compatible(npz, meta)
    with pytest.raises(ValueError):
        check_npz_meta_compatible(npz, {**meta, "max_len": 256})

    jp = tmp_path / "rubric.json"
    jp.write_text(json.dumps({"_meta": meta, "clips": {}}), encoding="utf-8")
    check_json_meta_compatible(jp, meta)
    with pytest.raises(ValueError):
        check_json_meta_compatible(jp, {**meta, "include_title": False})
