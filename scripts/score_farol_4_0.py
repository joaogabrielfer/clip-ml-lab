#!/usr/bin/env python3
"""Runtime scorer for staged/promoted Lume Farol 4.0 artifacts (`model_family == 'farol-4'`).

Supports:
  - `primary` profile (default for flagship channel)
  - `content_only` profile (pre-Lapida Propose 2.0 scoring without pseudo-title depression)
  - `cross_creator` profile (non-primary channels using EB-shrunk BR Left Dual-Kernel specialist)
  - Split-Conformal `[p_low, p_high]` intervals at 85% nominal coverage
  - Editorial gate diagnostics: `hook_5s_z`, `predicted_watch_sec`, `taste_z`, `rubric_scores`
"""

from __future__ import annotations

import bisect
import math
from typing import Any

import numpy as np

from farol4_features_core import (
    CONFORMAL_SPREAD_HEADS,
    SURPRISAL_FEATURE_NAMES,
    apply_isotropic_transform,
    conformal_route,
    conformal_sigma,
    hook_body_tension,
    knn_cosine_distance,
    survival_expected_watch_sec,
)
from farol4_forward import extract_single_clip_farol4, get_yes_no_tensors
from stylometry import duration_bucket, extract_stylometry


def _l2_norm_1d(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def _predict_kernel_one(km: dict[str, Any], x_vec: np.ndarray) -> float:
    xn = _l2_norm_1d(apply_isotropic_transform(x_vec, km.get("x_center"), km.get("top_pcs")))
    mode = str(km.get("metric_mode") or "hybrid")
    if mode == "cosine" and km.get("primal_weights") is not None:
        return float(xn @ np.asarray(km["primal_weights"], dtype=np.float64)) + float(km["y_mean"])
    xs = np.asarray(km["x_support"], dtype=np.float64)
    alpha = np.asarray(km["alpha"], dtype=np.float64)
    k_lin = xs @ xn
    if mode == "cosine":
        k = k_lin
    else:
        sq = np.maximum(0.0, 2.0 - 2.0 * np.clip(k_lin, -1.0, 1.0))
        k_rbf = np.exp(-float(km["gamma"]) * sq)
        k = k_rbf if mode == "rbf" else (float(km["w_lin"]) * k_lin + (1.0 - float(km["w_lin"])) * k_rbf)
    return float(k @ alpha) + float(km["y_mean"])


def _predict_std_ridge_one(rm: dict[str, Any], x_vec: np.ndarray) -> float:
    meds = np.asarray(rm["medians"], dtype=np.float64)
    mu = np.asarray(rm["means"], dtype=np.float64)
    sd = np.asarray(rm["stds"], dtype=np.float64)
    w = np.asarray(rm["weights"], dtype=np.float64)
    x = np.asarray(x_vec, dtype=np.float64)
    xf = np.where(np.isfinite(x), x, meds)
    xz = np.clip((xf - mu) / sd, -4.0, 4.0)
    return float(xz @ w) + float(rm["intercept"])


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(np.clip(x, -20.0, 20.0))))


def _predict_survival_one(sh: dict[str, Any], x_compact: np.ndarray, dur_sec: float) -> tuple[float, list[float]]:
    if sh.get("alphas") is not None:  # proportional hazards (4.0.2+)
        risk = _predict_std_ridge_one(sh["model"], x_compact)
        hazards = [_sigmoid(float(np.clip(a + risk, -8.0, 8.0))) for a in sh["alphas"]]
    else:  # one independent ridge per bin (4.0 / 4.0-alpha artifacts)
        hazards = [
            _sigmoid(float(np.clip(_predict_std_ridge_one(bm["model"], x_compact), -8.0, 8.0))) if bm.get("fitted") else float(bm.get("default_h", 0.12))
            for bm in sh["bin_models"]
        ]
    w_sec = survival_expected_watch_sec(np.asarray(hazards, dtype=np.float64), dur_sec, tuple(sh["bin_edges"]))
    return w_sec, [round(h, 4) for h in hazards]


def _z(val: float, norm: dict[str, float]) -> float:
    return (float(val) - float(norm["mean"])) / max(float(norm["std"]), 1e-6)


def score_record_farol_4_from_features(
    artifact: dict[str, Any],
    rec: dict[str, Any],
    feats: dict[str, Any],
    *,
    scoring_profile: str | None = None,
    av_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure-CPU scoring given pre-extracted Farol 4.0 features (unit-testable with zero GPU!)."""
    cfg = artifact["extraction_config"]
    layer_keys: list[str] = list(cfg["layer_keys"])
    rubric_keys: list[str] = list(cfg["rubric_keys"])
    sty_feats: list[str] = list(cfg["stylometry_features"])

    layers = feats["layers"]
    xk = np.concatenate([_l2_norm_1d(np.asarray(layers[lk], dtype=np.float64)) for lk in layer_keys])
    xh = _l2_norm_1d(np.asarray(layers["hook_l70"], dtype=np.float64))
    xhb = np.concatenate([_l2_norm_1d(np.asarray(layers["l70"], dtype=np.float64)), xh])

    dur = float(rec.get("duration_sec") or 30.0)
    st = rec.get("stylometry") or {}
    if not st:
        txt = rec.get("text") or {}
        tr = str(txt.get("transcript") or "")
        st = extract_stylometry(
            title=str(txt.get("title") or ""),
            caption=str(txt.get("caption") or ""),
            transcript=tr,
            duration_sec=dur,
            first_3s_text=" ".join(tr.split()[:10]),
            first_5s_text=str(txt.get("first_5s_text") or " ".join(tr.split()[:18])),
        )
    s_vec = np.array([np.nan if st.get(fn) is None else float(st[fn]) for fn in sty_feats], dtype=np.float64)
    surp = np.asarray(feats.get("surprisal") if feats.get("surprisal") is not None else np.zeros(len(SURPRISAL_FEATURE_NAMES)), dtype=np.float64)
    rcal = feats.get("rubric_cal_logits") or {}
    r_vec = np.array([float(rcal.get(k, 0.0)) for k in rubric_keys], dtype=np.float64)
    tension = float(hook_body_tension(_l2_norm_1d(np.asarray(layers["l70"], dtype=np.float64)), xh, artifact.get("tension_transform"))[0])
    x_compact = np.concatenate([s_vec, np.array([math.log1p(max(dur, 1.0))], dtype=np.float64), surp, r_vec, np.array([tension], dtype=np.float64)])

    heads = artifact["heads"]
    norms = artifact["norms"]

    comps: dict[str, float] = {
        "viral_k": _z(_predict_kernel_one(heads["viral_kernel"], xk), norms["viral_k"]),
        "hook_body_k": _z(_predict_kernel_one(heads["hook_body_kernel"], xhb), norms["hook_body_k"]) if heads.get("hook_body_kernel") and "hook_body_k" in norms else 0.0,
        "compact": _z(_predict_std_ridge_one(heads["compact_ridge"], x_compact), norms["compact"]),
        "bateia_core": 0.0,
        "hook_5s": 0.0,
        "survival": 0.0,
        "taste": 0.0,
        "br_gen": 0.0,
        "distill_k": 0.0,
        "distill_kl": 0.0,
        "ext_distill_k": 0.0,
        "av_physical": 0.0,
    }
    if heads.get("distill_kernel") and "distill_k" in norms:
        comps["distill_k"] = _z(_predict_kernel_one(heads["distill_kernel"], xhb), norms["distill_k"])
    if heads.get("distill_kl_ridge") and "distill_kl" in norms:
        # Concatenated student representation: [viral_k, hook_body_k, compact, distill_k, x_compact]
        x_kl = np.concatenate([
            np.array([comps["viral_k"], comps["hook_body_k"], comps["compact"], comps["distill_k"]], dtype=np.float64),
            x_compact,
        ])
        comps["distill_kl"] = _z(_predict_std_ridge_one(heads["distill_kl_ridge"], x_kl), norms["distill_kl"])
    if heads.get("ext_distill_kernel") and "ext_distill_k" in norms:
        ext_lks = list((heads.get("ext_distill_meta") or {}).get("layer_keys") or layer_keys)
        x_ext = np.concatenate([_l2_norm_1d(np.asarray(layers[lk], dtype=np.float64)) for lk in ext_lks])
        comps["ext_distill_k"] = _z(_predict_kernel_one(heads["ext_distill_kernel"], x_ext), norms["ext_distill_k"])
    if av_metrics and heads.get("av_physical_ridge") and "av_physical" in norms:
        av_names = list((heads.get("av_physical_meta") or {}).get("feature_names") or [])
        pros = av_metrics.get("prosody") if isinstance(av_metrics.get("prosody"), dict) else {}
        av_vec = np.array([
            np.nan if (av_metrics.get(fn) if av_metrics.get(fn) is not None else pros.get(fn)) is None
            else float(av_metrics.get(fn) if av_metrics.get(fn) is not None else pros.get(fn))
            for fn in av_names
        ], dtype=np.float64)
        if av_vec.size == len(av_names) and av_vec.size > 0:
            comps["av_physical"] = _z(_predict_std_ridge_one(heads["av_physical_ridge"], av_vec), norms["av_physical"])
    if heads.get("bateia_core") and "bateia_core" in norms:
        bc = heads["bateia_core"]
        b_vals = [
            bc["medians"][i] if (dur if fn == "duration_sec" else st.get(fn)) is None else float(dur if fn == "duration_sec" else st[fn])
            for i, fn in enumerate(bc["feature_names"])
        ]
        bx = np.asarray(b_vals, dtype=np.float64)
        bm = np.asarray(bc["means"], dtype=np.float64)
        bs = np.asarray(bc["stds"], dtype=np.float64)
        bz = np.clip((bx - bm) / np.where(bs < 1e-8, 1.0, bs), -4.0, 4.0)
        comps["bateia_core"] = _z(float(bz @ np.asarray(bc["weights"], dtype=np.float64)), norms["bateia_core"])
    pred_watch_sec: float | None = None
    hazards: list[float] | None = None

    if heads.get("hook_5s_kernel") and heads.get("hook_5s_ridge"):
        h_raw = 0.55 * _predict_kernel_one(heads["hook_5s_kernel"], xh) + 0.45 * _predict_std_ridge_one(heads["hook_5s_ridge"], x_compact)
        comps["hook_5s"] = _z(h_raw, norms["hook_5s"])
    if heads.get("watch_ridge"):
        pw = _predict_std_ridge_one(heads["watch_ridge"], x_compact)
        if heads.get("survival_hazard"):
            sw, hazards = _predict_survival_one(heads["survival_hazard"], x_compact, dur)
            pw = 0.50 * sw + 0.50 * pw
        pred_watch_sec = round(max(0.0, pw), 2)
        comps["survival"] = _z(pw, norms["survival"])
    if heads.get("taste_kernel") and heads.get("taste_ridge"):
        t_raw = 0.55 * _predict_kernel_one(heads["taste_kernel"], xk) + 0.45 * _predict_std_ridge_one(heads["taste_ridge"], x_compact)
        comps["taste"] = _z(t_raw, norms["taste"])
    if heads.get("br_left_specialist"):
        br = heads["br_left_specialist"]
        br_lks = list(br.get("layer_keys") or layer_keys)
        x_br = np.concatenate([_l2_norm_1d(np.asarray(layers[lk], dtype=np.float64)) for lk in br_lks])
        comps["br_gen"] = _z(_predict_kernel_one(br["kernel"], x_br), br["norm"])

    ch_id = str(rec.get("channel_id") or "primary").strip().lower()
    if scoring_profile and scoring_profile in artifact["profiles"]:
        prof_name = scoring_profile
    elif ch_id != "primary" and "cross_creator" in artifact["profiles"]:
        prof_name = "cross_creator"
    else:
        prof_name = "primary"
    prof = artifact["profiles"][prof_name]
    bw = prof["blend_weights"]
    raw_score = sum(float(w) * comps.get(k, 0.0) for k, w in bw.items())
    # Stage-2 optional L2-shrunk audiovisual physical scalar fusion (0.0 in Stage-1 when av_metrics is None)
    av_blend_w = float((heads.get("av_physical_meta") or {}).get("stage2_blend_weight") or 0.0)
    if av_metrics and av_blend_w > 0.0 and "av_physical" not in bw:
        raw_score = (1.0 - av_blend_w) * raw_score + av_blend_w * comps["av_physical"]

    cal = prof["calibration"]
    oof_s = cal["oof_sorted_scores"]
    p_hat = bisect.bisect_right(oof_s, raw_score) / max(len(oof_s), 1)
    conf = artifact.get("conformal") or {}
    # Mondrian duration-bucket conformal radius when calibrated, else global q_hat
    if dur >= 60.0 and conf.get("q_hat_ge60") is not None:
        q_hat = float(conf["q_hat_ge60"])
    elif dur < 60.0 and conf.get("q_hat_lt60") is not None:
        q_hat = float(conf["q_hat_lt60"])
    else:
        q_hat = float(conf.get("q_hat", 0.25))
    ood_distance: float | None = None
    if conf.get("sigma_model"):  # locally weighted: the radius is q_hat times this clip's own predicted error
        hk = heads["hook_body_kernel"]
        x_unit = _l2_norm_1d(apply_isotropic_transform(xhb, hk.get("x_center"), hk.get("top_pcs")))
        ood_distance = float(knn_cosine_distance(x_unit, np.asarray(hk["x_support"], dtype=np.float64))[0])
        spread = float(np.std([comps[k] for k in CONFORMAL_SPREAD_HEADS]))
        q_hat *= float(conformal_sigma(conf["sigma_model"], spread, ood_distance, dur >= 60.0)[0]) + float(conf["eps"])
    p_low = round(max(0.0, p_hat - q_hat), 4)
    p_high = round(min(1.0, p_hat + q_hat), 4)
    tier = "A" if raw_score >= cal["tier_a_min_raw"] else ("B" if raw_score >= cal["tier_b_min_raw"] else "C")

    # Reachable adaptive conformal routing (avoids dead exploit branch when q_hat > 0.40)
    exploit_p_min = float(conf.get("exploit_p_min", 0.72))
    exploit_low_min = float(conf.get("exploit_p_low_min", max(0.20, round(exploit_p_min - q_hat, 4))))
    explore_high_min = float(conf.get("explore_p_high_min", 0.65))
    if conf.get("sigma_model"):
        conf_routing = conformal_route(p_low, p_high, conf)
    elif p_hat >= exploit_p_min and p_low >= exploit_low_min:
        conf_routing = "exploit"
    elif p_high >= explore_high_min:
        conf_routing = "explore"
    else:
        conf_routing = "reject"

    out: dict[str, Any] = {
        "clip_id": rec.get("clip_id", "candidate"),
        "channel_id": ch_id,
        "scoring_profile": prof_name,
        "title": (rec.get("text") or {}).get("title", ""),
        "duration_sec": dur,
        "duration_bucket": rec.get("duration_bucket") or duration_bucket(dur),
        "model_version": str(artifact.get("model_version") or "lume-farol-4.0-alpha"),
        "viral_score_0_100": round(p_hat * 100.0, 1),
        "tier": tier,
        "raw_score": round(raw_score, 5),
        "conformal": {
            "nominal_coverage": float(conf.get("nominal_coverage", 0.85)),
            "q_hat": round(q_hat, 4),
            "p_low": p_low,
            "p_high": p_high,
            "routing": conf_routing,
            "ood_distance": round(ood_distance, 4) if ood_distance is not None else None,
        },
        "hook_body_tension": round(tension, 4),
        "component_z": {k: round(v, 3) for k, v in comps.items()},
        "predicted_watch_sec": pred_watch_sec,
        "survival_hazards": hazards,
        "high_taste_guardrail": bool(comps["taste"] >= 0.70),
        "comment_spark_proxy": st.get("comment_spark_proxy"),
    }
    if feats.get("rubric_cal_probs"):
        out["rubric_scores"] = feats["rubric_cal_probs"]
    bcal = artifact.get("breakout_calibration") or {}
    if bcal.get("ge_3k"):
        p3 = _sigmoid(float(bcal["ge_3k"]["slope"]) * raw_score + float(bcal["ge_3k"]["intercept"]))
        out["breakout_prob_3k"] = round(p3, 4)
    if bcal.get("ge_750"):
        p750 = _sigmoid(float(bcal["ge_750"]["slope"]) * raw_score + float(bcal["ge_750"]["intercept"]))
        out["breakout_prob_750"] = round(p750, 4)
    return out


def score_record_farol_4(
    artifact: dict[str, Any],
    backbone: Any,
    tokenizer: Any,
    rec: dict[str, Any],
    *,
    scoring_profile: str | None = None,
    yes_no_tensors: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Full GPU inference entrypoint reusing warm `Qwen3-4B` from `./lume worker`."""
    full_lm = getattr(backbone, "_full_causal_lm", backbone)
    yes_t, no_t = yes_no_tensors or get_yes_no_tensors(tokenizer, full_lm.device)
    include_title = scoring_profile != "content_only"
    feats = extract_single_clip_farol4(
        full_lm,
        tokenizer,
        rec,
        yes_t,
        no_t,
        null_logits=(artifact.get("rubric_null_logits") or None),
        include_title=include_title,
    )
    return score_record_farol_4_from_features(artifact, rec, feats, scoring_profile=scoring_profile)
