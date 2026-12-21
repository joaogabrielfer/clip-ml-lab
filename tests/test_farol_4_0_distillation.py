#!/usr/bin/env python3
"""Unit tests for M4 Cloud Distillation & Story-Arc Deduplication (Farol 4.0)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from farol4_features_core import RUBRIC_KEYS_6, SURPRISAL_FEATURE_NAMES  # noqa: E402
from score_farol_4_0 import score_record_farol_4_from_features  # noqa: E402
from prism_bench import paired_episode_bootstrap  # noqa: E402
from story_arc_dedup import (  # noqa: E402
    assign_story_arc_clusters,
    make_story_arc_and_creator_disjoint_kfolds,
    parse_publish_epoch_days,
)
from train_lume_farol_4_0 import _serialize_std_ridge, fit_dual_kernel_ridge_loo, serialize_kernel_model  # noqa: E402
from train_lume_farol_4_0_distilled import (  # noqa: E402
    AV_PHYSICAL_12,
    META_HEADS,
    compute_teacher_committee_on_train,
    filter_external_to_cutoff,
    _tune_distilled_meta_weights,
    fit_kl_margin_distilled_student,
)
from train_ranker_v2 import V2_COMMENT_SPARK_11  # noqa: E402


def test_story_arc_dedup_clusters_7d_multi_creator_and_splits_disjoint() -> None:
    recs = [
        {"clip_id": "c1", "_channel": "creator_a", "published_at": "2026-12-01T10:00:00Z", "text": {"title": "Escala 6x1 aprovada comissão trabalho", "transcript": "A escala 6x1 foi votada na comissão de trabalho com forte repercussão sindical."}},
        {"clip_id": "c2", "_channel": "creator_b", "published_at": "2026-12-03T15:00:00Z", "text": {"title": "Escala 6x1 comissão trabalho reação", "transcript": "A escala 6x1 foi votada na comissão de trabalho com forte repercussão sindical hoje."}},
        # Same topic but 20 days later -> outside 7-day story-arc window!
        {"clip_id": "c3", "_channel": "creator_c", "published_at": "2026-12-22T10:00:00Z", "text": {"title": "Escala 6x1 aprovada comissão trabalho", "transcript": "A escala 6x1 foi votada na comissão de trabalho com forte repercussão sindical."}},
        {"clip_id": "c4", "_channel": "creator_d", "published_at": "2026-12-02T10:00:00Z", "text": {"title": "Taxa Selic juros banco central", "transcript": "O comitê de política monetária manteve a taxa de juros elevada."}},
        {"clip_id": "c5", "_channel": "creator_e", "published_at": "2026-12-04T10:00:00Z", "text": {"title": "Transporte público tarifa zero", "transcript": "A tarifa zero nos ônibus municipais impulsiona o comércio local."}},
        {"clip_id": "c6", "_channel": "creator_f", "published_at": "2026-12-05T10:00:00Z", "text": {"title": "Preço do aluguel nas capitais", "transcript": "O déficit habitacional pressiona o custo da moradia nas regiões metropolitanas."}},
    ]
    cids, stats = assign_story_arc_clusters(recs, window_days=7.0, jaccard_threshold=0.35)
    assert cids[0] == cids[1], "Same event within 7d across 2 creators must share story-arc cluster"
    assert cids[0] != cids[2], "Same topic 21 days later must NOT merge into 7-day story-arc cluster"
    assert stats["n_multi_creator_arcs"] == 1

    folds = make_story_arc_and_creator_disjoint_kfolds(recs, cids, k=3)
    for tr_i, va_i in folds:
        tr_chs = {recs[i]["_channel"] for i in tr_i}
        va_chs = {recs[i]["_channel"] for i in va_i}
        tr_arcs = {cids[i] for i in tr_i}
        va_arcs = {cids[i] for i in va_i}
        assert tr_chs.isdisjoint(va_chs)
        assert tr_arcs.isdisjoint(va_arcs)


def test_teacher_committee_disagreement_dampener_and_kl_margin_solver() -> None:
    rng = np.random.default_rng(7)
    n = 40
    z_true = rng.normal(size=n)
    recs = [
        {"clip_id": f"cl_{i}", "duration_sec": 35.0 if i % 2 == 0 else 70.0, "source": {"source_group": f"g_{i // 2}"}, "production": {"duration_bucket": "30-59s" if i % 2 == 0 else "60-90s"}, "norm_metrics": {"log1p_views": float(5.0 + z_true[i])}}
        for i in range(n)
    ]
    # Two cross-family teachers aligned with z_true + differing noise on second half
    t1_emb = np.column_stack([z_true, rng.normal(scale=0.3, size=(n, 7))])
    t2_emb = np.column_stack([z_true, rng.normal(scale=0.3, size=(n, 7))])
    teachers = {
        "muse_30b": {"map": {f"cl_{i}": t1_emb[i].astype(np.float32) for i in range(n)}},
        "qwen3_8b": {"map": {f"cl_{i}": t2_emb[i].astype(np.float32) for i in range(n)}},
    }
    comm = compute_teacher_committee_on_train(recs, z_true, {}, teachers)
    assert len(comm["teacher_names"]) == 2
    assert np.all((comm["damp"] > 0.0) & (comm["damp"] <= 1.0))
    # Verify exact 1 / (1 + sigma) relationship
    assert np.allclose(comm["damp"], 1.0 / (1.0 + comm["sigma"]), atol=1e-6)

    # Fit KL + Pairwise Margin student on correlated student features
    X_stu = np.column_stack([z_true + rng.normal(scale=0.35, size=n), rng.normal(size=(n, 4))])
    stu = fit_kl_margin_distilled_student(X_stu, recs, t_bar=comm["t_bar"], sigma=comm["sigma"], y_true=z_true, tau=1.5, eta_margin=0.35)
    assert stu["n_pairs"] > 50
    preds = ((X_stu - stu["means"]) / stu["stds"]) @ stu["weights"]
    # Positive correlation with ground truth
    assert float(np.corrcoef(preds, z_true)[0, 1]) > 0.70

    # Episode-cluster bootstrap delta: good model vs inverted model
    boot = paired_episode_bootstrap(recs, preds, -preds, n_boot=200, seed=1)["overall"]
    assert boot["delta_pp"] > 30.0
    assert boot["ci95_pp"][0] > 0.0 and boot["p_new_beats_ref"] > 0.95 and boot["p_signflip"] < 0.05
    same = paired_episode_bootstrap(recs, preds, 3.0 * preds + 1.0, n_boot=200, seed=1)["overall"]
    assert same["delta_pp"] == 0.0 and same["ci95_pp"] == [0.0, 0.0] and same["p_signflip"] == 1.0


def test_external_cutoff_drops_future_and_undated_clips() -> None:
    recs = [
        {"clip_id": "past", "published_at": "2026-12-01T10:00:00Z"},
        {"clip_id": "same_day_later", "published_at": "2026-12-02T18:00:00Z"},
        {"clip_id": "undated", "latest_metrics": {"observed_at_utc": "2026-12-01T00:00:00Z"}},
    ]
    cutoff = parse_publish_epoch_days({"published_at": "2026-12-02T12:00:00Z"})
    assert [r["clip_id"] for r in filter_external_to_cutoff(recs, cutoff)] == ["past"]
    assert len(filter_external_to_cutoff(recs, None)) == 3


def test_nested_meta_weights_follow_the_informative_head_and_stay_on_the_simplex() -> None:
    rng = np.random.default_rng(3)
    n = 80
    y = rng.normal(size=n)
    recs = [
        {"clip_id": f"c{i}", "duration_sec": 70.0, "duration_bucket": "60s_90s", "latest_metrics": {"views": float(np.expm1(6 + y[i]))}, "norm_metrics": {"log1p_views": float(6 + y[i])}}
        for i in range(n)
    ]
    noise = {h: rng.normal(size=n) for h in META_HEADS}
    w = _tune_distilled_meta_weights(recs, {**noise, "distill_k": y}, {})
    assert abs(sum(w.values()) - 1.0) < 1e-3 and min(w.values()) >= 0.0
    assert w["distill_k"] > 0.28  # grid tops out at 0.30
    assert w["ext_distill_k"] < 0.24


def test_score_farol_4_distilled_and_stage2_av_fusion() -> None:
    rng = np.random.default_rng(11)
    d_emb = 16
    xs = rng.normal(size=(12, d_emb))
    xhb = rng.normal(size=(12, d_emb * 2))
    y = rng.normal(size=12)
    km_v = serialize_kernel_model(fit_dual_kernel_ridge_loo(xs, y))
    km_hb = serialize_kernel_model(fit_dual_kernel_ridge_loo(xhb, y))
    n_comp = len(V2_COMMENT_SPARK_11) + 1 + len(SURPRISAL_FEATURE_NAMES) + len(RUBRIC_KEYS_6) + 1
    dummy_ridge = _serialize_std_ridge({
        "medians": np.zeros(n_comp),
        "means": np.zeros(n_comp),
        "stds": np.ones(n_comp),
        "weights": np.full(n_comp, 0.05),
        "intercept": 0.0,
        "l2": 20.0,
    })
    dummy_kl = _serialize_std_ridge({
        "medians": np.zeros(4 + n_comp),
        "means": np.zeros(4 + n_comp),
        "stds": np.ones(4 + n_comp),
        "weights": np.full(4 + n_comp, 0.05),
        "intercept": 0.0,
        "l2": 20.0,
    })
    dummy_av = _serialize_std_ridge({
        "medians": np.zeros(len(AV_PHYSICAL_12)),
        "means": np.zeros(len(AV_PHYSICAL_12)),
        "stds": np.ones(len(AV_PHYSICAL_12)),
        "weights": np.full(len(AV_PHYSICAL_12), 0.25),
        "intercept": 0.0,
        "l2": 30.0,
    })
    artifact: dict[str, Any] = {
        "model_version": "lume-farol-4.0",
        "model_family": "farol-4",
        "extraction_config": {
            "layer_keys": ["l70"],
            "rubric_keys": list(RUBRIC_KEYS_6),
            "stylometry_features": list(V2_COMMENT_SPARK_11),
        },
        "profiles": {
            "primary": {
                "blend_weights": {"viral_k": 0.30, "hook_body_k": 0.20, "distill_k": 0.25, "distill_kl": 0.15, "ext_distill_k": 0.10},
                "calibration": {"oof_sorted_scores": [-1.5, -0.5, 0.0, 0.5, 1.5], "tier_a_min_raw": 0.5, "tier_b_min_raw": -0.5},
            },
        },
        "conformal": {"nominal_coverage": 0.85, "q_hat": 0.22},
        "norms": {
            k: {"mean": 0.0, "std": 1.0}
            for k in ("viral_k", "hook_body_k", "compact", "distill_k", "distill_kl", "ext_distill_k", "av_physical")
        },
        "heads": {
            "viral_kernel": km_v,
            "hook_body_kernel": km_hb,
            "compact_ridge": dummy_ridge,
            "distill_kernel": km_hb,
            "distill_kl_ridge": dummy_kl,
            "ext_distill_kernel": km_v,
            "ext_distill_meta": {"layer_keys": ["l70"]},
            "av_physical_ridge": dummy_av,
            "av_physical_meta": {"feature_names": list(AV_PHYSICAL_12), "stage2_blend_weight": 0.20},
        },
    }
    rec = {"clip_id": "test_1", "duration_sec": 65.0, "text": {"title": "Salário mínimo e 6x1?", "transcript": "Você acha justo trabalhar 6 dias seguidos por um salário mínimo?"}}
    feats = {
        "layers": {"l70": rng.normal(size=d_emb), "hook_l70": rng.normal(size=d_emb)},
        "surprisal": np.zeros(len(SURPRISAL_FEATURE_NAMES)),
        "rubric_cal_logits": {k: 0.2 for k in RUBRIC_KEYS_6},
    }
    s1 = score_record_farol_4_from_features(artifact, rec, feats, av_metrics=None)
    assert s1["component_z"]["av_physical"] == 0.0
    assert s1["component_z"]["distill_k"] != 0.0

    av_metrics = {fn: 2.0 for fn in AV_PHYSICAL_12}
    s2 = score_record_farol_4_from_features(artifact, rec, feats, av_metrics=av_metrics)
    assert s2["component_z"]["av_physical"] > 0.0
    assert s2["raw_score"] != s1["raw_score"]
