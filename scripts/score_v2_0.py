#!/usr/bin/env python3
"""Lume Farol 3.0 Champion Scorer (backward-compatible with Farol 2.0 / 2.1 / 2.2 / 2.3).

Scores candidate clips in ~0.4s/clip on a single local 6 GB GPU using `models/lume_farol_3_0.json`
(5-Branch Multi-Teacher Cloud-Distilled Qwen3-4B: Main Probe + Opening-5s Hook + 4-Beat Narrative
Trajectory & Payoff PCA + Pure PCA-16 + Core-8 Bateia + 5-Dim Zero-Shot Viral Rubric +
Dedicated Tail-Weighted P(>=3k) Viral Breakout Head), with optional `--log-prediction`.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from build_phase3_dataset import _clip_card
from prediction_tracker import log_prediction
from storage_guard import PROJECT_ROOT
from stylometry import duration_bucket, extract_stylometry

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from lume_core.artifacts import load_model_artifact

DEFAULT_3_1 = PROJECT_ROOT / "models" / "lume_farol_3_1.json"
DEFAULT_3_0 = PROJECT_ROOT / "models" / "lume_farol_3_0.json"
DEFAULT_2_3 = PROJECT_ROOT / "models" / "lume_farol_2_3.json"
DEFAULT_2_2 = PROJECT_ROOT / "models" / "lume_farol_2_2.json"
DEFAULT_2_1 = PROJECT_ROOT / "models" / "lume_farol_2_1.json"
PROBE_PATH = (
    DEFAULT_3_1 if DEFAULT_3_1.exists()
    else (
        DEFAULT_3_0 if DEFAULT_3_0.exists()
        else (
            DEFAULT_2_3 if DEFAULT_2_3.exists()
            else (DEFAULT_2_2 if DEFAULT_2_2.exists() else (DEFAULT_2_1 if DEFAULT_2_1.exists() else (PROJECT_ROOT / "models" / "v2_0_probe.json")))
        )
    )
)

RUBRIC_QUESTIONS: dict[str, str] = {
    "scroll_stop_hook": "Os primeiros 5 segundos criam tensão imediata, curiosidade ou provocação que fazem a pessoa parar de rolar o feed?",
    "debate_polarity": "O trecho apresenta uma opinião forte, contraste direto ou tese controversa que divide opiniões nos comentários?",
    "br_relatability": "O assunto conecta com o cotidiano concreto do brasileiro (salário, trabalho, cultura pop, futebol, preços, política real)?",
    "self_contained": "O corte faz sentido completo sozinho, sem depender de contexto externo não explicado no próprio vídeo?",
    "comment_bait": "O trecho provoca as pessoas a concordarem, discordarem ou comentarem uma experiência própria?",
    "emotional_stakes": "Há carga emocional clara (indignação, ironia, humor afiado, surpresa ou urgência) em vez de tom acadêmico seco?",
}


def _beat_prompts(rec: dict[str, Any]) -> tuple[str, str]:
    txt = rec.get("text") or {}
    title = (txt.get("title") or "").strip()
    words = (txt.get("transcript") or "").strip().split()
    n = len(words)
    if n <= 24:
        mid = " ".join(words)
        payoff = " ".join(words[-min(18, n):])
    else:
        s1 = max(12, int(n * 0.22))
        s2 = max(s1 + 8, int(n * 0.78))
        mid = " ".join(words[s1:s2]).strip() or " ".join(words[:n])
        payoff = " ".join(words[s2:]).strip() or " ".join(words[-20:])
    mid_p = (
        "Analyze the narrative escalation, concrete example, and retention momentum in the middle of this short-form clip:\n"
        f"Title: {title}\nMiddle: {mid[:380]}"
    )
    payoff_p = (
        "Analyze the punchline, resolution, twist, or comment-provoking payoff at the ending of this short-form clip:\n"
        f"Title: {title}\nEnding: {payoff[:260]}"
    )
    return mid_p, payoff_p


def _score_rubric_dims(full_lm, tokenizer, rec: dict[str, Any], keys: list[str]) -> dict[str, float]:
    import torch

    yes_ids = [tokenizer.encode(s, add_special_tokens=False)[0] for s in ("Sim", "SIM", "Yes", "YES")]
    no_ids = [tokenizer.encode(s, add_special_tokens=False)[0] for s in ("Não", "Nao", "NÃO", "No", "NO")]
    yes_t = torch.tensor(sorted(set(yes_ids)), device=full_lm.device)
    no_t = torch.tensor(sorted(set(no_ids)), device=full_lm.device)

    card = _clip_card(rec, max_transcript_chars=420)
    out: dict[str, float] = {}
    for k in keys:
        q = RUBRIC_QUESTIONS.get(k)
        if not q:
            out[k] = 0.5
            continue
        prompt = (
            "Você é um editor rigoroso de cortes virais curtos em PT-BR.\n"
            f"{card}\n\n"
            f"Pergunta: {q}\n"
            "Responda apenas Sim ou Não: "
        )
        inp = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=320).to(full_lm.device)
        with torch.no_grad():
            logits = full_lm(**inp, use_cache=False).logits[0, -1, :].float()
            l_yes = float(torch.logsumexp(logits[yes_t], dim=0).item())
            l_no = float(torch.logsumexp(logits[no_t], dim=0).item())
            out[k] = round(float(1.0 / (1.0 + math.exp(-float(np.clip(l_yes - l_no, -20.0, 20.0))))), 5)
    return out


def _embed_prompt(rec: dict[str, Any]) -> str:
    return (
        "Analyze the viral hook, conversational tension, debate spark, and clarity of this short-form clip:\n"
        + _clip_card(rec, max_transcript_chars=520)
    )


def _hook_prompt(rec: dict[str, Any]) -> str:
    txt = rec.get("text") or {}
    title = (txt.get("title") or "").strip()
    f5 = (txt.get("first_5s_text") or "").strip()
    if not f5:
        f5 = " ".join((txt.get("transcript") or "").strip().split()[:20])
    return (
        "Analyze the scroll-stopping hook, tension, and curiosity gap of the opening 5 seconds of this short-form clip:\n"
        f"Title: {title}\nOpening 5s: {f5}"
    )


def attach_full_causal_lm(model: Any) -> None:
    """Expose the parent CausalLM on its backbone for zero-shot rubric logits with zero extra VRAM.

    A plain `model.model.x = model` registers the parent as a submodule of its own child, and any
    `output_hidden_states=True` pass (Farol 4.0) then recurses through that cycle until it crashes.
    """
    object.__setattr__(model.model, "_full_causal_lm", model)


def load_v2_0_scorer(probe_path: Path = PROBE_PATH):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    artifact = load_model_artifact(probe_path)
    base_model = artifact["base_embedding_model"]

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_cfg,
        device_map={"": 0} if torch.cuda.is_available() else "auto",
        dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
    )
    model.eval()
    attach_full_causal_lm(model)
    return artifact, model.model, tokenizer


def _encode_vec(backbone, tokenizer, text: str, max_length: int) -> np.ndarray:
    import torch

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(backbone.device)
    with torch.no_grad():
        h = backbone(**inputs, use_cache=False).last_hidden_state[0].float()
        m = h.mean(dim=0)
        l = h[-1]
        vec = 0.5 * (m / (m.norm() + 1e-8) + l / (l.norm() + 1e-8))
        return (vec / (vec.norm() + 1e-8)).cpu().numpy().astype(np.float64)


def score_record_v2_0(
    artifact: dict[str, Any],
    backbone,
    tokenizer,
    rec: dict[str, Any],
    *,
    scoring_profile: str | None = None,
) -> dict[str, Any]:
    if artifact.get("model_family") == "farol-4":
        from score_farol_4_0 import score_record_farol_4

        return score_record_farol_4(artifact, backbone, tokenizer, rec, scoring_profile=scoring_profile)
    vec = _encode_vec(backbone, tokenizer, _embed_prompt(rec), max_length=256)

    parts: list[np.ndarray] = []
    sty_feats = artifact.get("stylometry_features") or []
    if sty_feats:
        st = rec.get("stylometry") or {}
        meds = artifact["feat_medians"]
        vals = [meds[i] if st.get(fn) is None else float(st[fn]) for i, fn in enumerate(sty_feats)]
        parts.append(np.array(vals, dtype=np.float64))

    pca_comps = np.array(artifact["pca_components"], dtype=np.float64)
    emb_mean = np.array(artifact["emb_mean"], dtype=np.float64)
    if pca_comps.size > 0:
        parts.append((vec - emb_mean) @ pca_comps.T)

    x = np.concatenate(parts)
    means = np.array(artifact["feat_means"], dtype=np.float64)
    stds = np.array(artifact["feat_stds"], dtype=np.float64)
    z = (x - means) / np.where(stds < 1e-8, 1.0, stds)
    xb_base = z.copy()

    # Lume Farol 2.2+: append Opening-5s Hook-Body Semantic Tension + Hook PCA-6
    hook_b = artifact.get("hook_branch")
    hook_tension = None
    t_z_scalar = 0.0
    hvec = None
    if hook_b:
        hvec = _encode_vec(backbone, tokenizer, _hook_prompt(rec), max_length=128)
        hook_tension = 1.0 - float(np.dot(vec, hvec))
        t_z = (hook_tension - float(hook_b["tension_mean"])) / max(float(hook_b["tension_std"]), 1e-6)
        t_z_scalar = float(t_z)
        h_mean = np.array(hook_b["hook_emb_mean"], dtype=np.float64)
        h_comps = np.array(hook_b["hook_pca_components"], dtype=np.float64)
        hp = (hvec - h_mean) @ h_comps.T
        hp_m = np.array(hook_b["hook_pca_means"], dtype=np.float64)
        hp_s = np.array(hook_b["hook_pca_stds"], dtype=np.float64)
        hp_z = (hp - hp_m) / np.where(hp_s < 1e-8, 1.0, hp_s)
        z = np.concatenate([z, np.array([t_z], dtype=np.float64), hp_z])

    # Lume Farol 3.0: 4-Beat Narrative Trajectory (Hook->Mid->Payoff) + Payoff PCA-4 in Branch 1
    beats_ext = artifact.get("probe_beats_extension")
    arc_b = artifact.get("arc_payoff_branch")
    arc_vals = None
    pvec = None
    if (beats_ext or arc_b) and hvec is not None:
        mid_p, pay_p = _beat_prompts(rec)
        mvec = _encode_vec(backbone, tokenizer, mid_p, max_length=160)
        pvec = _encode_vec(backbone, tokenizer, pay_p, max_length=128)
        arc_vals = np.array([
            1.0 - float(np.dot(hvec, mvec)),
            1.0 - float(np.dot(mvec, pvec)),
            1.0 - float(np.dot(hvec, pvec)),
            1.0 - float(np.dot(vec, pvec)),
        ], dtype=np.float64)
        if beats_ext:
            a_m = np.array(beats_ext["arc_means"], dtype=np.float64)
            a_s = np.array(beats_ext["arc_stds"], dtype=np.float64)
            arc_z1 = (arc_vals - a_m) / np.where(a_s < 1e-8, 1.0, a_s)
            p_m = np.array(beats_ext["payoff_emb_mean"], dtype=np.float64)
            p_c4 = np.array(beats_ext["payoff_pca4_components"], dtype=np.float64)
            pp4 = (pvec - p_m) @ p_c4.T
            pp4_m = np.array(beats_ext["payoff_pca4_means"], dtype=np.float64)
            pp4_s = np.array(beats_ext["payoff_pca4_stds"], dtype=np.float64)
            pp4_z = (pp4 - pp4_m) / np.where(pp4_s < 1e-8, 1.0, pp4_s)
            z = np.concatenate([z, arc_z1, pp4_z])

    w = np.array(artifact["weights"], dtype=np.float64)
    probe_raw = float(z @ w)

    # Support Farol 2.1 (2-branch), 2.2/2.3 (3-branch), 3.0 (5-branch), and 3.1 (7-branch channel-conditioned)
    bateia = artifact.get("bateia_branch")
    pure_q = artifact.get("pure_pca16_branch")
    rubric_b = artifact.get("rubric_branch")
    studio_b = artifact.get("studio_fyp_branch")
    br_b = artifact.get("br_left_generalist_branch")
    rubric_scores: dict[str, float] | None = None
    r_logits: np.ndarray | None = None
    rz_vec: np.ndarray | None = None
    zp = zq = zb = za = zr = zs = zbr = 0.0
    pred_save_z: float | None = None
    pred_ret_z: float | None = None

    ch_id = str(rec.get("channel_id") or "primary").strip().lower()
    cc_profile = artifact.get("cross_creator_profile")
    use_cc = (ch_id != "primary") and isinstance(cc_profile, dict)
    scoring_profile = "cross_creator" if use_cc else "primary"
    blend = (
        (cc_profile.get("blend_weights") or artifact.get("blend_weights"))
        if use_cc
        else (artifact.get("blend_weights") or {"probe": 0.60, "bateia": 0.40})
    )
    cal = (cc_profile.get("calibration") or artifact["calibration"]) if use_cc else artifact["calibration"]

    if bateia:
        pn = artifact["probe_norm"]
        zp = (probe_raw - float(pn["mean"])) / max(float(pn["std"]), 1e-6)
        raw_score = float(blend.get("probe", 0.60)) * zp

        if pure_q and blend.get("pure_pca16", 0.0) > 0.0:
            qm = np.array(pure_q["emb_mean"], dtype=np.float64)
            qc = np.array(pure_q["pca_components"], dtype=np.float64)
            qx = (vec - qm) @ qc.T
            qz = (qx - np.array(pure_q["means"], dtype=np.float64)) / np.where(
                np.array(pure_q["stds"], dtype=np.float64) < 1e-8, 1.0, np.array(pure_q["stds"], dtype=np.float64)
            )
            q_raw = float(qz @ np.array(pure_q["weights"], dtype=np.float64))
            qn = artifact["pure_pca16_norm"]
            zq = (q_raw - float(qn["mean"])) / max(float(qn["std"]), 1e-6)
            raw_score += float(blend["pure_pca16"]) * zq

        st = rec.get("stylometry") or {}
        b_vals = []
        for i, fn in enumerate(bateia["feature_names"]):
            v = rec.get("duration_sec") if fn == "duration_sec" else st.get(fn)
            b_vals.append(bateia["medians"][i] if v is None else float(v))
        bx = np.array(b_vals, dtype=np.float64)
        bm = np.array(bateia["means"], dtype=np.float64)
        bs = np.array(bateia["stds"], dtype=np.float64)
        bz = (bx - bm) / np.where(bs < 1e-8, 1.0, bs)
        bw = np.array(bateia["weights"], dtype=np.float64)
        bateia_raw = float(bz @ bw)
        bn = artifact["bateia_norm"]
        zb = (bateia_raw - float(bn["mean"])) / max(float(bn["std"]), 1e-6)
        raw_score += float(blend.get("bateia", 0.40)) * zb

        if arc_b and blend.get("arc_payoff", 0.0) > 0.0 and arc_vals is not None and pvec is not None:
            am = np.array(arc_b["arc_means"], dtype=np.float64)
            asd = np.array(arc_b["arc_stds"], dtype=np.float64)
            az = (arc_vals - am) / np.where(asd < 1e-8, 1.0, asd)
            pm = np.array(arc_b["payoff_emb_mean"], dtype=np.float64)
            pc6 = np.array(arc_b["payoff_pca6_components"], dtype=np.float64)
            pp6 = (pvec - pm) @ pc6.T
            pp6m = np.array(arc_b["payoff_pca6_means"], dtype=np.float64)
            pp6s = np.array(arc_b["payoff_pca6_stds"], dtype=np.float64)
            pp6z = (pp6 - pp6m) / np.where(pp6s < 1e-8, 1.0, pp6s)
            a_raw = float(np.concatenate([az, pp6z]) @ np.array(arc_b["weights"], dtype=np.float64))
            an = artifact["arc_payoff_norm"]
            za = (a_raw - float(an["mean"])) / max(float(an["std"]), 1e-6)
            raw_score += float(blend["arc_payoff"]) * za

        if rubric_b and (blend.get("rubric", 0.0) > 0.0 or studio_b or br_b):
            full_lm = getattr(backbone, "_full_causal_lm", None)
            r_keys = list(rubric_b["keys"])
            if full_lm is not None:
                rubric_scores = _score_rubric_dims(full_lm, tokenizer, rec, r_keys)
                r_logits = np.array([
                    math.log(float(np.clip(rubric_scores[k], 1e-4, 1.0 - 1e-4)) / (1.0 - float(np.clip(rubric_scores[k], 1e-4, 1.0 - 1e-4))))
                    for k in r_keys
                ], dtype=np.float64)
                rm = np.array(rubric_b["means"], dtype=np.float64)
                rs = np.array(rubric_b["stds"], dtype=np.float64)
                rz_vec = (r_logits - rm) / np.where(rs < 1e-8, 1.0, rs)
                r_raw = float(rz_vec @ np.array(rubric_b["weights"], dtype=np.float64))
                rn = artifact["rubric_norm"]
                zr = (r_raw - float(rn["mean"])) / max(float(rn["std"]), 1e-6)
                raw_score += float(blend.get("rubric", 0.0)) * zr

        if studio_b:
            k_st = int(studio_b["pca_k"])
            rz_in = rz_vec if rz_vec is not None else np.zeros(5, dtype=np.float64)
            x_st = np.concatenate([xb_base[: len(sty_feats) + k_st], np.array([t_z_scalar], dtype=np.float64), rz_in])
            s_raw = float(x_st @ np.array(studio_b["weights"], dtype=np.float64)) + float(studio_b["intercept"])
            sn = studio_b["norm"]
            zs = (s_raw - float(sn["mean"])) / max(float(sn["std"]), 1e-6)
            raw_score += float(blend.get("studio", 0.0)) * zs
            if "save_weights" in studio_b:
                sv_raw = float(x_st @ np.array(studio_b["save_weights"], dtype=np.float64)) + float(studio_b["save_intercept"])
                svn = studio_b["save_norm"]
                pred_save_z = round((sv_raw - float(svn["mean"])) / max(float(svn["std"]), 1e-6), 3)
            if "retention_weights" in studio_b:
                rt_raw = float(x_st @ np.array(studio_b["retention_weights"], dtype=np.float64)) + float(studio_b["retention_intercept"])
                rtn = studio_b["retention_norm"]
                pred_ret_z = round((rt_raw - float(rtn["mean"])) / max(float(rtn["std"]), 1e-6), 3)

        if br_b:
            st_dict = rec.get("stylometry") or {}
            s_br = np.array([
                br_b["sty_medians"][i] if st_dict.get(fn) is None else float(st_dict[fn])
                for i, fn in enumerate(sty_feats)
            ], dtype=np.float64)
            dur_br = math.log1p(float(rec.get("duration_sec") or 30.0))
            ep_br = (vec - np.array(br_b["emb_mean"], dtype=np.float64)) @ np.array(br_b["pca_components"], dtype=np.float64).T
            t_br = float(hook_tension) if hook_tension is not None else float(br_b["tension_default"])
            rub_br = r_logits if r_logits is not None else np.array(br_b["rubric_defaults"], dtype=np.float64)
            x_br_raw = np.concatenate([s_br, np.array([dur_br], dtype=np.float64), ep_br, np.array([t_br], dtype=np.float64), rub_br])
            x_br_sd = np.array(br_b["x_stds"], dtype=np.float64)
            x_br = (x_br_raw - np.array(br_b["x_means"], dtype=np.float64)) / np.where(x_br_sd < 1e-8, 1.0, x_br_sd)
            br_raw = float(x_br @ np.array(br_b["weights"], dtype=np.float64))
            brn = br_b["norm"]
            zbr = (br_raw - float(brn["mean"])) / max(float(brn["std"]), 1e-6)
            raw_score += float(blend.get("br_gen", 0.0)) * zbr
    else:
        raw_score = probe_raw

    model_ver = str(artifact.get("model_version") or "lume-farol-2.0")
    oof_sorted = cal["oof_sorted_scores"]
    pct = 100.0 * bisect.bisect_right(oof_sorted, raw_score) / max(len(oof_sorted), 1)
    tier = "A" if raw_score >= cal["tier_a_min_raw"] else ("B" if raw_score >= cal["tier_b_min_raw"] else "C")
    out = {
        "clip_id": rec.get("clip_id", "candidate"),
        "channel_id": ch_id,
        "scoring_profile": scoring_profile,
        "title": (rec.get("text") or {}).get("title", ""),
        "duration_sec": float(rec.get("duration_sec") or 0.0),
        "duration_bucket": rec.get("duration_bucket") or duration_bucket(float(rec.get("duration_sec") or 0.0)),
        "model_version": model_ver,
        "viral_score_0_100": round(pct, 1),
        "tier": tier,
        "raw_score": round(raw_score, 5),
        "comment_spark_proxy": (rec.get("stylometry") or {}).get("comment_spark_proxy"),
    }
    if hook_tension is not None:
        out["hook_body_tension"] = round(hook_tension, 4)
    if arc_vals is not None:
        out["narrative_arc"] = {
            "hook_to_mid": round(float(arc_vals[0]), 4),
            "mid_to_payoff": round(float(arc_vals[1]), 4),
            "hook_to_payoff": round(float(arc_vals[2]), 4),
            "full_to_payoff": round(float(arc_vals[3]), 4),
        }
    if rubric_scores is not None:
        out["rubric_scores"] = rubric_scores
    if studio_b:
        out["studio_fyp_z"] = round(float(zs), 3)
        if pred_save_z is not None:
            out["predicted_save_z"] = pred_save_z
        if pred_ret_z is not None:
            out["predicted_retention_z"] = pred_ret_z
    if br_b:
        out["br_generalist_z"] = round(float(zbr), 3)
    bcal = artifact.get("breakout_calibration") or {}
    if "ge_3k" in bcal:
        t6 = bcal["ge_3k"].get("tail_6branch_head")
        t5 = bcal["ge_3k"].get("tail_5branch_head")
        if t6 and bateia and studio_b:
            bv = np.array([zp, zq, zb, za, zr, zs], dtype=np.float64)
            z3 = float(bv @ np.array(t6["weights"], dtype=np.float64)) + float(t6["intercept"])
        elif t5 and bateia:
            bv = np.array([zp, zq, zb, za, zr], dtype=np.float64)
            z3 = float(bv @ np.array(t5["weights"], dtype=np.float64)) + float(t5["intercept"])
        else:
            z3 = float(bcal["ge_3k"]["slope"]) * raw_score + float(bcal["ge_3k"]["intercept"])
        out["p_breakout_3k"] = round(float(1.0 / (1.0 + math.exp(-float(np.clip(z3, -25.0, 25.0))))), 4)
    if "ge_750" in bcal:
        z7 = float(bcal["ge_750"]["slope"]) * raw_score + float(bcal["ge_750"]["intercept"])
        out["p_top10_750"] = round(float(1.0 / (1.0 + math.exp(-float(np.clip(z7, -25.0, 25.0))))), 4)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Score candidate clip(s) with Lume Farol Champion.")
    parser.add_argument("--clip-id", type=str, default="candidate")
    parser.add_argument("--channel", type=str, default="primary", help="Target channel_id (primary uses primary profile; others use cross_creator profile)")
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--transcript", type=str, default="")
    parser.add_argument("--transcript-file", type=Path, default=None)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--lang", type=str, default="pt")
    parser.add_argument("--log-prediction", action="store_true", help="Log score to 1d/1w calibration tracker.")
    parser.add_argument("--probe", type=Path, default=PROBE_PATH)
    parser.add_argument("--cold", action="store_true", help="Bypass warm local GPU worker and load model directly.")
    args = parser.parse_args()

    tr = args.transcript
    if args.transcript_file and args.transcript_file.exists():
        tr = args.transcript_file.read_text(encoding="utf-8").strip()
    if not tr:
        raise SystemExit("Provide --transcript or --transcript-file.")

    # Auto-route to persistent warm GPU worker (`./lume worker`) for ~200ms scoring when available
    if not args.cold and args.probe == PROBE_PATH:
        import urllib.request

        try:
            payload = json.dumps({
                "clip_id": args.clip_id,
                "channel_id": args.channel,
                "title": args.title,
                "transcript": tr,
                "duration_sec": args.duration,
                "lang": args.lang,
                "log_prediction": args.log_prediction,
            }).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:8766/score",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                if resp.status == 200:
                    print(resp.read().decode("utf-8"))
                    return 0
        except Exception:
            pass

    f3 = " ".join(tr.split()[:10])
    f5 = " ".join(tr.split()[:18])
    sty = extract_stylometry(
        title=args.title,
        caption="",
        transcript=tr,
        duration_sec=args.duration,
        first_3s_text=f3,
        first_5s_text=f5,
    )
    rec = {
        "clip_id": args.clip_id,
        "channel_id": args.channel,
        "duration_sec": args.duration,
        "duration_bucket": duration_bucket(args.duration),
        "text": {"title": args.title, "transcript": tr, "first_5s_text": f5, "language": args.lang},
        "stylometry": sty,
    }

    artifact, backbone, tokenizer = load_v2_0_scorer(args.probe)
    out = score_record_v2_0(artifact, backbone, tokenizer, rec)
    if args.log_prediction:
        log_prediction(
            clip_id=args.clip_id,
            model_version=out["model_version"],
            predicted_score_0_100=out["viral_score_0_100"],
            predicted_tier=out["tier"],
            predicted_comment_spark=out.get("comment_spark_proxy"),
            title=args.title,
            duration_sec=args.duration,
        )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
