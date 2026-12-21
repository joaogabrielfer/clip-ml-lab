#!/usr/bin/env python3
"""Comprehensive unit tests for M3 Offline Companions:
  - Propose 2.0: 1D DP Saliency + LOCO Hook Surgery + Greedy MAP DPP Slate Selection
  - Veio 3.0: Elkan-Noto PU Learning + Contextual LinUCB + YT MM:SS Comment Density
  - Talhe 2.0: Cut-to-Prosody Phase Alignment + Hook-vs-Body Pacing + Prosodic Dissonance
  - Quilate 2.0: Conformal Gating + 3-Question Micro-Rubric + Bradley-Terry Log-Odds + Swap Debiasing
  - Bateia 2.0: Compiled Char-Ngram (3-5g) FastLinear + Rust/Python Golden Parity (< 1e-4)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_edit import compute_talhe_v2_signals  # noqa: E402
from judge_v3 import (  # noqa: E402
    aggregate_bradley_terry_log_odds,
    compare_two_clips_v2,
    should_trigger_quilate,
    simulate_conformal_gating_savings,
)
from lume_propose import (  # noqa: E402
    _compute_episode_idf,
    _cosine_bag,
    _topic_bag,
    build_utterance_units,
    compute_unit_saliency,
    dp_select_saliency_spans,
    loco_hook_trim,
    select_balanced_slate,
    select_dpp_slate,
)
from lume_veio import BATEIA_MODEL_PATH, score_veio_v3_rerank  # noqa: E402
from score_candidates import build_candidate_from_args, compute_char_ngram_vector, load_model, score_record  # noqa: E402
from train_lume_veio_3_0 import (  # noqa: E402
    ContextualLinUCBBandit,
    compute_comment_ts_density,
    extract_veio3_features,
    fit_elkan_noto_pu,
)
from train_talhe_2_0 import TALHE2_FEATURES, score_talhe_2_0  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Propose 2.0: 1D DP Saliency + LOCO Hook Surgery + Greedy MAP DPP Slate
# ---------------------------------------------------------------------------


def _sample_units() -> list[dict[str, Any]]:
    cues = [
        (40.0, 45.0, "Bom, então, deixa o like e se inscreve no canal galera."),
        (45.5, 52.0, "Mas você sabe quanto custou a isenção fiscal de 42 bilhões este ano?"),
        (52.5, 60.0, "Enquanto isso o salário mínimo não acompanha o preço do aluguel."),
        (60.5, 68.0, "Os bancos lucraram recorde histórico sem gerar um único emprego decente."),
        (68.5, 76.0, "Por isso o trabalhador sente a conta apertar todo fim de mês!"),
        (86.0, 92.0, "Mudando de assunto, boa noite galera do super chat."),
        (92.5, 100.0, "Olha só esse dado absurdo sobre a jornada de trabalho 6x1 no Brasil."),
        (100.5, 108.0, "Quem defende manter essa escala nunca pegou dois ônibus lotados às cinco da manhã."),
        (108.5, 116.0, "Reduzir a jornada com produtividade aumenta o emprego e melhora a saúde pública."),
        (116.5, 124.0, "A realidade é simples: o povo não aguenta mais trabalhar até a exaustão."),
    ]
    return build_utterance_units(cues)


def test_propose_dp_saliency_selects_non_overlapping_peaks() -> None:
    units = _sample_units()
    idf = _compute_episode_idf(units)
    sal = compute_unit_saliency(units, idf)
    assert len(sal) == len(units)
    # Housekeeping unit should score much lower than rhetorical question + number unit
    assert sal[1] > sal[0]
    spans = dp_select_saliency_spans(units, idf, min_d=24.0, max_d=45.0, target_d=32.0, skip_intro_sec=35.0, max_spans=4)
    assert len(spans) >= 2
    # Strictly non-overlapping
    ordered = sorted(spans, key=lambda s: s["start_sec"])
    for a, b in zip(ordered[:-1], ordered[1:]):
        assert a["end_sec"] <= b["start_sec"]


def test_propose_loco_hook_trim_drops_weak_preamble() -> None:
    units = _sample_units()[:5]
    model = load_model(BATEIA_MODEL_PATH)
    res = loco_hook_trim(
        units,
        0,
        4,
        video_id="vid_test",
        bateia_model=model,
        min_d=24.0,
        max_drop_units=2,
        recommend_threshold=3.0,
        auto_apply_threshold=5.0,
    )
    assert res["loco_trim_delta"] > 3.0
    assert res["loco_trim_recommended"] is True
    assert res["loco_trim_drop_units"] == 1
    assert res["loco_trim_start_sec"] > units[0]["start"]


def test_propose_dpp_slate_improves_diversity_and_keeps_ge60_quota() -> None:
    # Two near-duplicate high-scoring clips on the same topic + diverse alternatives
    cands = [
        {"clip_id": "a1", "video_id": "v1", "start_sec": 10.0, "end_sec": 75.0, "duration_sec": 65.0, "farol_score_0_100": 85.0, "slate_rank_score": 85.0, "farol_tier": "A", "proposed_title": "Juros Selic bancos orçamento", "opening_5s": "Juros Selic bancos", "transcript": "Os juros da Selic drenam bilhões do orçamento público para os bancos privados."},
        {"clip_id": "a2", "video_id": "v1", "start_sec": 120.0, "end_sec": 185.0, "duration_sec": 65.0, "farol_score_0_100": 84.5, "slate_rank_score": 84.5, "farol_tier": "A", "proposed_title": "Juros Selic bancos orçamento público", "opening_5s": "Juros Selic bancos", "transcript": "Os juros da Selic drenam bilhões do orçamento público para os bancos privados hoje."},
        {"clip_id": "b1", "video_id": "v2", "start_sec": 20.0, "end_sec": 88.0, "duration_sec": 68.0, "farol_score_0_100": 82.0, "slate_rank_score": 82.0, "farol_tier": "A", "proposed_title": "Escala 6x1 saúde transporte", "opening_5s": "Escala 6x1", "transcript": "A escala de trabalho destrói o descanso de quem enfrenta ônibus lotado toda semana."},
        {"clip_id": "c1", "video_id": "v3", "start_sec": 30.0, "end_sec": 70.0, "duration_sec": 40.0, "farol_score_0_100": 80.0, "slate_rank_score": 80.0, "farol_tier": "A", "proposed_title": "Aluguel moradia periferia", "opening_5s": "Aluguel caro", "transcript": "O preço do aluguel nas capitais engole metade da renda familiar na periferia."},
        {"clip_id": "tier_c", "video_id": "v4", "start_sec": 10.0, "end_sec": 75.0, "duration_sec": 65.0, "farol_score_0_100": 25.0, "slate_rank_score": 25.0, "farol_tier": "C", "proposed_title": "Fraco", "opening_5s": "Fraco", "transcript": "Texto fraco bloqueado."},
    ]
    dpp_slate = select_dpp_slate(cands, count=3, min_ge60_ratio=0.5, max_per_video=4, allow_tier_c=False)
    greedy_slate = select_balanced_slate(cands, count=3, min_ge60_ratio=0.5, max_per_video=4, allow_tier_c=False, use_dpp=False)
    assert len(dpp_slate) == 3
    assert all(c["farol_tier"] != "C" for c in dpp_slate)
    assert sum(1 for c in dpp_slate if c["duration_sec"] >= 60.0) >= 2
    assert all("dpp_marginal_gain" in c for c in dpp_slate)

    def _mean_cos(sl: list[dict[str, Any]]) -> float:
        bags = [_topic_bag(f"{x['proposed_title']} {x['transcript']}") for x in sl]
        sims = [_cosine_bag(bags[i], bags[j]) for i in range(len(bags)) for j in range(i + 1, len(bags))]
        return sum(sims) / max(len(sims), 1)

    assert _mean_cos(dpp_slate) < _mean_cos(greedy_slate)


# ---------------------------------------------------------------------------
# 2. Veio 3.0: Elkan-Noto PU + Contextual LinUCB + YT MM:SS Comment Density
# ---------------------------------------------------------------------------


def test_veio3_elkan_noto_pu_and_linucb_bandit() -> None:
    rng = np.random.default_rng(42)
    X_pos = rng.normal(loc=1.2, scale=0.8, size=(30, 4))
    X_neg = rng.normal(loc=-1.2, scale=0.8, size=(30, 4))
    Z_lab = np.vstack([X_pos, X_neg])
    y_lab = np.array([1.0] * 30 + [0.0] * 30)
    w_lab = np.ones(60)
    Z_unl = np.vstack([rng.normal(loc=1.1, scale=0.8, size=(15, 4)), rng.normal(loc=-1.1, scale=0.8, size=(15, 4))])

    fit = fit_elkan_noto_pu(Z_lab, y_lab, w_lab, Z_unl, l2=4.0, unlabeled_weight_cap=0.30)
    assert 0.25 <= fit["c_hat"] <= 0.96
    assert fit["n_unlabeled_used"] == 30
    scores_pos = Z_unl[:15] @ fit["w"] + fit["b"]
    scores_neg = Z_unl[15:] @ fit["w"] + fit["b"]
    assert float(np.mean(scores_pos)) > float(np.mean(scores_neg)) + 1.0

    # Contextual LinUCB: exploration shrinks with observations and mean tracks higher reward
    bandit = ContextualLinUCBBandit(d=6, ridge_lambda=2.0, alpha=0.40)
    ctx = np.array([1.0, 0.7, 0.5, 1.0, 0.4, 1.0])
    _, mean0, bonus0 = bandit.score("debate_podcast", ctx)
    for _ in range(8):
        bandit.update("debate_podcast", ctx, reward=0.85)
    _, mean1, bonus1 = bandit.score("debate_podcast", ctx)
    assert bonus1 < bonus0
    assert mean1 > mean0

    # Round-trip serialization + timestamp comment density + score_veio_v3_rerank
    reloaded = ContextualLinUCBBandit.from_dict(bandit.to_dict())
    u_a, _, _ = bandit.score("debate_podcast", ctx)
    u_b, _, _ = reloaded.score("debate_podcast", ctx)
    assert abs(u_a - u_b) < 1e-4

    dens = compute_comment_ts_density([{"count": 5, "weighted_score": 14.0}, {"count": 2, "weighted_score": 3.0}], duration_sec=1200.0)
    assert dens > 0.3

    feats = extract_veio3_features(
        title="Debate intenso sobre salário mínimo?",
        channel="Podcast Exemplo",
        source_lane="debate_podcast",
        discovery_surface="search",
        views=85000,
        veio_v1_score=6.5,
        buzz_matched=True,
        comment_clusters=[{"count": 4, "weighted_score": 10.0}],
        heatmap_peaks=[{"center_sec": 320.0, "value": 0.9}],
        duration_sec=1800.0,
    )
    assert len(feats) == 19
    fake_model = {
        "model_id": "lume-veio-3.0",
        "elkan_noto_c_hat": 0.65,
        "alpha_yield_head": 0.20,
        "alpha_linucb_head": 0.10,
        "scaler_mean": [0.0] * 19,
        "scaler_std": [1.0] * 19,
        "weights": [0.2] * 19,
        "bias": 0.0,
        "yield_weights": [0.1] * 19,
        "yield_bias": 5.0,
        "yield_norm_median": 5.0,
        "yield_norm_std": 1.0,
        "linucb_norm_median": 0.5,
        "linucb_norm_std": 0.25,
        "linucb_bandit": bandit.to_dict(),
    }
    ep_out = score_veio_v3_rerank(
        {"title": "Debate intenso?", "channel": "Podcast Exemplo", "source_lane": "debate_podcast", "discovery_surface": "search", "views": 85000, "veio_score": 6.5, "duration_sec": 1800.0},
        model=fake_model,
        video_signals={"comment_clusters": [{"count": 4, "weighted_score": 10.0}], "heatmap": [{"center_sec": 320.0, "value": 0.9}]},
    )
    assert ep_out["veio_model_version"] == "lume-veio-3.0"
    assert ep_out["comment_ts_density"] > 0.0
    assert ep_out["veio_v3_linucb_bonus"] > 0.0


# ---------------------------------------------------------------------------
# 3. Talhe 2.0: Cut-to-Prosody Phase Alignment + Hook-vs-Body + Prosodic Dissonance
# ---------------------------------------------------------------------------


def test_talhe2_physics_signals_and_scorer() -> None:
    aligned_metrics = {
        "_cut_timestamps_sec": [4.0, 8.5, 16.0, 24.0],
        "_pause_transition_times_sec": [3.95, 8.60, 15.85, 24.10],
        "hook_8s_vpm": 15.0,
        "body_vpm": 7.5,
        "hook_8s_motion_ratio": 1.4,
        "hook_8s_energy_ratio": 1.15,
        "energy_dynamic_range_db": 7.0,  # calm/deadpan vocal delivery
        "opening_energy_boost_db": -1.5,
        "prosody": {"opening_5s_pitch_std_hz": 12.0},
    }
    jarring_metrics = dict(aligned_metrics)
    jarring_metrics["_cut_timestamps_sec"] = [2.1, 6.2, 12.3, 20.4]

    sig_aligned = compute_talhe_v2_signals(
        aligned_metrics,
        transcript="Que absurdo! Isso é um escândalo e uma mentira contra bilhões do povo!",
    )
    sig_jarring = compute_talhe_v2_signals(
        jarring_metrics,
        transcript="Que absurdo! Isso é um escândalo e uma mentira contra bilhões do povo!",
    )
    assert sig_aligned["cut_prosody_phase_alignment_ratio"] == 1.0
    assert sig_aligned["jarring_mid_word_cuts_count"] == 0
    assert sig_jarring["cut_prosody_phase_alignment_ratio"] == 0.0
    assert sig_jarring["jarring_mid_word_cuts_count"] == 4
    assert sig_aligned["hook_vs_body_pacing_ratio"] > 1.2
    # High lexical heat + calm vocal delivery -> positive deadpan dissonance
    assert sig_aligned["prosodic_dissonance_signed"] > 0.25
    assert sig_aligned["prosodic_dissonance_score"] > 0.25

    fake_talhe = {
        "model_id": "lume-talhe-2.0",
        "feature_names": TALHE2_FEATURES,
        "medians": [0.0] * len(TALHE2_FEATURES),
        "means": [0.0] * len(TALHE2_FEATURES),
        "stds": [1.0] * len(TALHE2_FEATURES),
        "weights": [0.1] * len(TALHE2_FEATURES),
        "oof_sorted_scores": [-1.0, 0.0, 1.0, 2.0],
    }
    scored = score_talhe_2_0(aligned_metrics, fake_talhe, transcript="Que absurdo!")
    assert 0.0 <= scored["talhe_v2_score_0_100"] <= 100.0


# ---------------------------------------------------------------------------
# 4. Quilate 2.0: Conformal Gating + Micro-Rubric + Bradley-Terry Log-Odds
# ---------------------------------------------------------------------------


def test_quilate2_conformal_gating_and_bt_micro_rubric() -> None:
    # Disjoint conformal intervals -> skip Quilate!
    g_skip = should_trigger_quilate((72.0, 86.0), (40.0, 56.0))
    assert g_skip["trigger"] is False
    assert g_skip["farol_clear_winner"] == "A"

    # Overlapping conformal intervals -> trigger Quilate!
    g_trig = should_trigger_quilate((60.0, 74.0), (66.0, 80.0))
    assert g_trig["trigger"] is True
    assert g_trig["overlap_width"] > 0.0

    # Latency savings simulation across spread scores
    sim = simulate_conformal_gating_savings([10.0, 20.0, 35.0, 50.0, 65.0, 80.0, 95.0], q_hat=8.0)
    assert sim["savings_pct"] >= 60.0

    # Bradley-Terry log-odds aggregation
    agg = aggregate_bradley_terry_log_odds({"hook_stop": 0.80, "debate_spark": 0.70, "clarity_payoff": 0.60})
    assert agg["winner"] == "A" and agg["prob_a_wins"] > 0.70 and agg["bt_log_odds"] > 0.8

    # End-to-end compare_two_clips_v2: skipped path & active symmetric swap path
    clip_a = {"clip_id": "A", "duration_sec": 62.0, "text": {"title": "Hook A", "transcript": "Texto A forte."}}
    clip_b = {"clip_id": "B", "duration_sec": 64.0, "text": {"title": "Hook B", "transcript": "Texto B fraco."}}

    res_skip = compare_two_clips_v2(None, None, clip_a, clip_b, conformal_a=(80.0, 90.0), conformal_b=(40.0, 52.0))
    assert res_skip["skipped_by_conformal"] is True
    assert res_skip["winner"] == "A"

    # Mock scorer that always prefers whichever slot contains "Hook A" (+ slight position bias +0.06 toward slot A)
    def _mock_scorer(prompt: str) -> float:
        a_block = prompt.split("=== CLIP B ===")[0]
        return 0.78 if "Hook A" in a_block else 0.34

    res_live = compare_two_clips_v2(
        None, None, clip_a, clip_b,
        conformal_a=(65.0, 79.0), conformal_b=(63.0, 77.0),
        scorer_fn=_mock_scorer,
    )
    assert res_live["skipped_by_conformal"] is False
    assert res_live["winner"] == "A"
    assert set(res_live["criteria"].keys()) == {"hook_stop", "debate_spark", "clarity_payoff"}
    assert res_live["mean_position_swap_bias"] > 0.0
    # Debiased symmetric prob = 0.5 * (0.78 + (1 - 0.34)) = 0.72
    assert res_live["prob_a_wins"] == pytest.approx(0.72, abs=0.01)


# ---------------------------------------------------------------------------
# 5. Bateia 2.0: Compiled Char-Ngram FastLinear + Golden Parity Verification
# ---------------------------------------------------------------------------


def test_bateia2_char_ngram_fastlinear_and_golden_fixture() -> None:
    v1 = compute_char_ngram_vector("Salário mínimo", "Por que R$ 1.500 não paga o aluguel?", n_buckets=128)
    v2 = compute_char_ngram_vector("Salário mínimo", "Por que R$ 1.500 não paga o aluguel?", n_buckets=128)
    assert v1.shape == (128,)
    assert np.allclose(v1, v2)
    assert abs(float(np.linalg.norm(v1)) - 1.0) < 1e-6

    golden_path = ROOT_DIR / "tests" / "fixtures" / "bateia_v2_char_ngram_golden.json"
    assert golden_path.exists(), "Golden parity fixture missing"
    fixture = json.loads(golden_path.read_text(encoding="utf-8"))

    model_v13 = load_model(BATEIA_MODEL_PATH)
    for case in fixture["ranker_v2_cases"]:
        rec = build_candidate_from_args(case["title"], case["transcript"], "", case["duration_sec"], None, "golden")
        sc = score_record(rec, model_v13)
        assert abs(sc["raw_score"] - case["expected_raw_score"]) < 1e-4
        assert sc["tier"] == case["expected_tier"]

    model_v20 = fixture["char_ngram_artifact"]
    for case in fixture["char_ngram_cases"]:
        rec = build_candidate_from_args(case["title"], case["transcript"], "", case["duration_sec"], None, "golden_v2")
        sc = score_record(rec, model_v20)
        assert abs(sc["raw_score"] - case["expected_raw_score"]) < 1e-4
        assert sc["tier"] == case["expected_tier"]
