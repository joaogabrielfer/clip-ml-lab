#!/usr/bin/env python3
"""v2.0 — Frozen Qwen3-4B-Instruct-2507 Embedding Probe, Zero-Shot Symmetric Logit & Ensemble Benchmark.

Architecture & leakage-prevention guarantees:
1. Extracts frozen L2-normalized last-layer hidden representations (2,560-dim) from 4-bit NF4
   `Qwen/Qwen3-4B-Instruct-2507` for all transcribed clips across Track A and Track B (`data/qwen3_4b_embeddings.npz`).
2. Benchmarks Zero-Shot Symmetric Logit `Qwen3-4B-Instruct-2507` head-to-head against `Qwen2.5-3B-Instruct`
   on the EXACT same untouched blind temporal hold-out (88 pairs) and unseen external channels (150 pairs).
3. Trains leak-free L2-regularized Bradley-Terry pairwise probes (exact damped Newton-Raphson / IRLS):
   - PCA projection and feature z-scaling are fit STRICTLY INSIDE each training fold.
   - Compares >=3.2x vs >=10x high-contrast within-channel external transfer pairs.
   - Fuses 11 comment-spark stylometry features with frozen `Qwen3-4B` semantic embeddings.
   - Evaluates a calibrated ensemble (Fused Probe + Zero-Shot Symmetric `Qwen3-4B`) on blind splits.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from build_phase3_dataset import (
    _clip_card,
    _composite_target,
    _external_transcribed_records,
    _own_mature_records,
    _own_source_key,
)
from storage_guard import PROJECT_ROOT, assert_storage_ok
from train_phase3_qlora import _bootstrap_ci as bootstrap_pairwise_ci, _get_ab_token_ids, _swap_prompt_ab, score_pair_prob_a
from train_ranker_v1 import (
    build_view_pairs,
    evaluate_scores,
    fit_pairwise_logreg_l2,
    make_group_kfolds as group_kfold_indices,
    spearman_rho,
)
from train_ranker_v2 import V2_COMMENT_SPARK_11, build_composite_pairs


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def spearman_corr(xs: list[float], ys: list[float]) -> float:
    r = spearman_rho(np.asarray(ys, dtype=np.float64), np.asarray(xs, dtype=np.float64))
    return 0.0 if r is None else float(r)


def build_pairs(records: list[dict[str, Any]], comment_weight: float = 0.20) -> list[tuple[int, int, float]]:
    raw = build_composite_pairs(records, comment_weight=comment_weight)
    return [(hi, lo, float(m)) for hi, lo, m, _ in raw]


def fit_pairwise_l2(X: np.ndarray, pairs: list[tuple[int, int, float]], l2_reg: float = 20.0) -> np.ndarray:
    if not pairs:
        return np.zeros(X.shape[1], dtype=np.float64)
    diffs = np.array([X[hi] - X[lo] for hi, lo, _ in pairs], dtype=np.float64)
    sw = np.array([max(float(w), 1e-3) for _, _, w in pairs], dtype=np.float64)
    return fit_pairwise_logreg_l2(diffs, sw, l2_reg=l2_reg)


def eval_predictions(records: list[dict[str, Any]], scores: np.ndarray) -> dict[str, Any]:
    label_pairs = build_view_pairs(records, min_margin=1.10)
    return evaluate_scores(records, scores, label_pairs)

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
EMB_CACHE = DATA_DIR / "qwen3_4b_embeddings.npz"
EVAL_OUT = MODELS_DIR / "v2_0_eval.json"
PROBE_OUT = MODELS_DIR / "v2_0_probe.json"

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _embed_prompt(rec: dict[str, Any]) -> str:
    return (
        "Analyze the viral hook, conversational tension, debate spark, and clarity of this short-form clip:\n"
        + _clip_card(rec, max_transcript_chars=520)
    )


def extract_or_load_embeddings_and_zeroshot(
    base_model: str,
    all_records: list[dict[str, Any]],
    force_reextract: bool = False,
    eval_val_limit: int = 150,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Extracts frozen hidden embeddings for all transcribed clips AND runs Zero-Shot Symmetric Qwen3-4B eval."""
    zeroshot_cache_path = DATA_DIR / "qwen3_4b_zeroshot_probs.json"
    emb_map: dict[str, np.ndarray] = {}
    if EMB_CACHE.exists() and not force_reextract:
        npz = np.load(EMB_CACHE, allow_pickle=False)
        ids = list(npz["clip_ids"])
        mat = npz["embeddings"]
        for cid, vec in zip(ids, mat):
            emb_map[str(cid)] = vec.astype(np.float32)

    missing = [r for r in all_records if str(r.get("clip_id")) not in emb_map]
    need_zeroshot = force_reextract or not zeroshot_cache_path.exists()

    if not missing and not need_zeroshot:
        zs = json.loads(zeroshot_cache_path.read_text(encoding="utf-8"))
        return emb_map, zs

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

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
        device_map={"": 0},
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    model.eval()
    base_backbone = model.model  # Avoid computing 150K-vocab lm_head logits during embedding extraction!

    if missing:
        t0 = time.perf_counter()
        print(f"[v2.0] Extracting frozen embeddings for {len(missing)} clips via {base_model}...", flush=True)
        for idx, rec in enumerate(missing, start=1):
            text = _embed_prompt(rec)
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(model.device)
            with torch.no_grad():
                out = base_backbone(**inputs, use_cache=False)
                h = out.last_hidden_state[0].float()  # [seq_len, hidden]
                mean_vec = h.mean(dim=0)
                last_vec = h[-1]
                vec = 0.5 * (mean_vec / (mean_vec.norm() + 1e-8) + last_vec / (last_vec.norm() + 1e-8))
                vec = vec / (vec.norm() + 1e-8)
            emb_map[str(rec["clip_id"])] = vec.cpu().numpy().astype(np.float32)
            if idx % 200 == 0 or idx == len(missing):
                dt = time.perf_counter() - t0
                print(f"[v2.0] Embedded {idx}/{len(missing)} ({idx/max(dt,0.1):.1f} clips/s, {dt:.1f}s)", flush=True)

        ids_arr = np.array(sorted(emb_map.keys()))
        mat_arr = np.stack([emb_map[cid] for cid in ids_arr], axis=0).astype(np.float32)
        np.savez_compressed(EMB_CACHE, clip_ids=ids_arr, embeddings=mat_arr)

    zs_data: dict[str, Any] = {}
    if need_zeroshot:
        id_a, id_b = _get_ab_token_ids(tokenizer)

        def _eval_split(pairs: list[dict[str, Any]]) -> dict[str, Any]:
            probs: list[dict[str, Any]] = []
            t0 = time.perf_counter()
            for row in pairs:
                p_fwd = score_pair_prob_a(model, tokenizer, row["prompt"], id_a, id_b, max_len=480)
                p_rev_a = score_pair_prob_a(model, tokenizer, _swap_prompt_ab(row["prompt"]), id_a, id_b, max_len=480)
                p_sym = 0.5 * (p_fwd + (1.0 - p_rev_a))
                probs.append({
                    "pair_id": row["pair_id"],
                    "clip_a_id": row["clip_a_id"],
                    "clip_b_id": row["clip_b_id"],
                    "is_ge_60s": bool(row.get("is_ge_60s")),
                    "winner": row["winner"],
                    "prob_a": round(float(p_sym), 5),
                })

            def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
                if not sub:
                    return {"n_pairs": 0}
                flags = [1 if ((r["prob_a"] >= 0.5 and r["winner"] == "A") or (r["prob_a"] < 0.5 and r["winner"] == "B")) else 0 for r in sub]
                brier = sum((r["prob_a"] - (1.0 if r["winner"] == "A" else 0.0)) ** 2 for r in sub) / len(sub)
                return {
                    "n_pairs": len(sub),
                    "pairwise_acc": round(sum(flags) / len(flags), 4),
                    "ci95": bootstrap_pairwise_ci(flags) if len(flags) >= 10 else None,
                    "brier": round(brier, 4),
                }

            return {
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "overall": _agg(probs),
                "lt_60s": _agg([r for r in probs if not r["is_ge_60s"]]),
                "ge_60s": _agg([r for r in probs if r["is_ge_60s"]]),
                "pair_probs": probs,
            }

        own_test_pairs = _load_jsonl(DATA_DIR / "phase3_test_own_holdout.jsonl")
        ext_val_pairs = _load_jsonl(DATA_DIR / "phase3_val_external_pairs.jsonl")[:eval_val_limit]
        print(f"[v2.0] Running Zero-Shot Symmetric Logit eval ({base_model}) on own={len(own_test_pairs)} ext={len(ext_val_pairs)}...", flush=True)
        zs_data = {
            "base_model": base_model,
            "blind_own_test": _eval_split(own_test_pairs),
            "val_external": _eval_split(ext_val_pairs),
        }
        zeroshot_cache_path.write_text(json.dumps(zs_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        zs_data = json.loads(zeroshot_cache_path.read_text(encoding="utf-8"))

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return emb_map, zs_data


class FoldFusedFeaturizer:
    """Strictly inside-fold PCA on frozen LLM embeddings + optional 11 comment-spark stylometry features."""

    def __init__(self, pca_k: int = 32, use_stylometry: bool = True, use_embeddings: bool = True):
        self.pca_k = pca_k
        self.use_stylometry = use_stylometry
        self.use_embeddings = use_embeddings
        self.emb_mean: np.ndarray | None = None
        self.pca_components: np.ndarray | None = None
        self.feat_medians: np.ndarray | None = None
        self.feat_means: np.ndarray | None = None
        self.feat_stds: np.ndarray | None = None

    def _raw_sty(self, recs: list[dict[str, Any]]) -> np.ndarray:
        mat = np.zeros((len(recs), len(V2_COMMENT_SPARK_11)), dtype=np.float64)
        for i, r in enumerate(recs):
            st = r.get("stylometry") or {}
            for j, fname in enumerate(V2_COMMENT_SPARK_11):
                v = st.get(fname)
                mat[i, j] = np.nan if v is None else float(v)
        return mat

    def fit(self, train_recs: list[dict[str, Any]], emb_map: dict[str, np.ndarray]) -> "FoldFusedFeaturizer":
        parts: list[np.ndarray] = []
        if self.use_stylometry:
            sty = self._raw_sty(train_recs)
            self.feat_medians = np.nanmedian(sty, axis=0)
            self.feat_medians = np.where(np.isnan(self.feat_medians), 0.0, self.feat_medians)
            for j in range(sty.shape[1]):
                sty[:, j] = np.where(np.isnan(sty[:, j]), self.feat_medians[j], sty[:, j])
            parts.append(sty)

        if self.use_embeddings and self.pca_k > 0:
            E = np.stack([emb_map[str(r["clip_id"])] for r in train_recs], axis=0).astype(np.float64)
            self.emb_mean = E.mean(axis=0)
            Ec = E - self.emb_mean
            # Compact SVD inside training fold only
            _, _, vt = np.linalg.svd(Ec, full_matrices=False)
            k = min(self.pca_k, vt.shape[0])
            self.pca_components = vt[:k]  # [k, D]
            parts.append(Ec @ self.pca_components.T)

        X = np.hstack(parts)
        self.feat_means = X.mean(axis=0)
        self.feat_stds = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
        return self

    def transform(self, recs: list[dict[str, Any]], emb_map: dict[str, np.ndarray]) -> np.ndarray:
        parts: list[np.ndarray] = []
        if self.use_stylometry:
            sty = self._raw_sty(recs)
            for j in range(sty.shape[1]):
                sty[:, j] = np.where(np.isnan(sty[:, j]), self.feat_medians[j], sty[:, j])
            parts.append(sty)

        if self.use_embeddings and self.pca_k > 0:
            E = np.stack([emb_map[str(r["clip_id"])] for r in recs], axis=0).astype(np.float64)
            parts.append((E - self.emb_mean) @ self.pca_components.T)

        X = np.hstack(parts)
        return (X - self.feat_means) / self.feat_stds


def build_external_pairs_by_contrast(
    ext_recs: list[dict[str, Any]],
    *,
    min_ratio: float,
    max_per_channel: int = 35,
    comment_weight: float = 0.20,
    seed: int = 42,
) -> list[tuple[int, int, float]]:
    rng = random.Random(seed)
    by_ch_bucket: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, r in enumerate(ext_recs):
        by_ch_bucket[(r["_channel"], str(r.get("duration_bucket") or "unknown"))].append(idx)

    by_ch: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for (ch, _), idxs in by_ch_bucket.items():
        if len(idxs) < 2:
            continue
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                i, j = idxs[a_i], idxs[b_i]
                vi, vj = ext_recs[i]["_views"], ext_recs[j]["_views"]
                hi, lo = (i, j) if vi >= vj else (j, i)
                if ext_recs[hi]["_views"] < max(ext_recs[lo]["_views"], 1) * min_ratio:
                    continue
                ti = _composite_target(ext_recs[hi]["_views"], ext_recs[hi]["_comments"], comment_weight)
                tj = _composite_target(ext_recs[lo]["_views"], ext_recs[lo]["_comments"], comment_weight)
                if ti <= tj + 0.5:
                    continue
                by_ch[ch].append((hi, lo, min(3.0, ti - tj)))

    out: list[tuple[int, int, float]] = []
    for ch, plist in sorted(by_ch.items()):
        rng.shuffle(plist)
        out.extend(plist[:max_per_channel])
    return out


def eval_pair_list(
    pairs_jsonl: list[dict[str, Any]],
    score_by_id: dict[str, float],
    scale: float = 1.0,
) -> tuple[dict[str, Any], dict[str, float]]:
    prob_by_pid: dict[str, float] = {}
    all_rows, lt60_rows, ge60_rows = [], [], []
    for row in pairs_jsonl:
        sa = score_by_id.get(str(row["clip_a_id"]))
        sb = score_by_id.get(str(row["clip_b_id"]))
        if sa is None or sb is None:
            continue
        prob_a = float(sigmoid(np.array([(sa - sb) * scale]))[0])
        prob_by_pid[row["pair_id"]] = prob_a
        y = 1 if row["winner"] == "A" else 0
        flag = 1 if ((prob_a >= 0.5 and y == 1) or (prob_a < 0.5 and y == 0)) else 0
        item = (prob_a, y, flag)
        all_rows.append(item)
        (ge60_rows if row.get("is_ge_60s") else lt60_rows).append(item)

    def _agg(sub: list[tuple[float, int, int]]) -> dict[str, Any]:
        if not sub:
            return {"n_pairs": 0}
        flags = [f for _, _, f in sub]
        brier = sum((p - y) ** 2 for p, y, _ in sub) / len(sub)
        return {
            "n_pairs": len(sub),
            "pairwise_acc": round(sum(flags) / len(flags), 4),
            "ci95": bootstrap_pairwise_ci(flags) if len(flags) >= 10 else None,
            "brier": round(brier, 4),
        }

    return {"overall": _agg(all_rows), "lt_60s": _agg(lt60_rows), "ge_60s": _agg(ge60_rows)}, prob_by_pid


def main() -> int:
    parser = argparse.ArgumentParser(description="Train & benchmark v2.0 Frozen Qwen3-4B Embedding Probe + Ensemble.")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--force-reextract", action="store_true")
    parser.add_argument("--eval-val-limit", type=int, default=150)
    args = parser.parse_args()

    assert_storage_ok(min_root_free_gb=6.0, min_tmp_free_gb=1.0)

    own_mature = _own_mature_records()
    ext_all = _external_transcribed_records()

    # Exact channel-disjoint split matching phase3_val_external_pairs.jsonl
    val_pairs_jsonl = _load_jsonl(DATA_DIR / "phase3_val_external_pairs.jsonl")[: args.eval_val_limit]
    own_test_pairs_jsonl = _load_jsonl(DATA_DIR / "phase3_test_own_holdout.jsonl")
    val_channels = {r["channel"] for r in val_pairs_jsonl}
    ext_train_recs = [r for r in ext_all if r["_channel"] not in val_channels]
    ext_val_recs = [r for r in ext_all if r["_channel"] in val_channels]

    # Exact source-disjoint temporal split on Track A
    own_sorted = sorted(own_mature, key=lambda r: str(r.get("published_at") or ""))
    split_idx = int(len(own_sorted) * 0.75)
    own_test = own_sorted[split_idx:]
    test_sources = {_own_source_key(r) for r in own_test}
    own_train_temp = [r for r in own_sorted[:split_idx] if _own_source_key(r) not in test_sources]

    all_records = own_mature + ext_all
    emb_map, zs_data = extract_or_load_embeddings_and_zeroshot(
        args.base_model, all_records, force_reextract=args.force_reextract, eval_val_limit=args.eval_val_limit
    )

    # Pre-build external transfer pairs at 3.2x vs 10x contrast (PT+EN and PT-only)
    ext_train_pt = [r for r in ext_train_recs if ((r.get("text") or {}).get("language") or "pt")[:2].lower() == "pt"]
    ext_pairs_3x_all = build_external_pairs_by_contrast(ext_train_recs, min_ratio=3.2, max_per_channel=35)
    ext_pairs_10x_all = build_external_pairs_by_contrast(ext_train_recs, min_ratio=10.0, max_per_channel=40)
    ext_pairs_10x_pt = build_external_pairs_by_contrast(ext_train_pt, min_ratio=10.0, max_per_channel=40)

    print(
        f"[v2.0] Pair pools: ext_3x_all={len(ext_pairs_3x_all)} | ext_10x_all={len(ext_pairs_10x_all)} | ext_10x_pt={len(ext_pairs_10x_pt)}",
        flush=True,
    )

    # Attach exact fields expected by train_ranker_v2.build_pairs / eval_predictions
    for r in own_mature:
        r.setdefault("source", {})
        r["source"]["source_group"] = _own_source_key(r)

    configs = [
        {"name": "stylometry11_only", "pca_k": 0, "use_sty": True, "use_emb": False, "ext_mode": "none", "l2": 15.0, "aux_w": 0.0},
        {"name": "emb_qwen3_4b_pca16_own", "pca_k": 16, "use_sty": False, "use_emb": True, "ext_mode": "none", "l2": 40.0, "aux_w": 0.0},
        {"name": "emb_qwen3_4b_pca32_ext3x", "pca_k": 32, "use_sty": False, "use_emb": True, "ext_mode": "3x_all", "l2": 60.0, "aux_w": 0.35},
        {"name": "emb_qwen3_4b_pca32_ext10x", "pca_k": 32, "use_sty": False, "use_emb": True, "ext_mode": "10x_all", "l2": 60.0, "aux_w": 0.45},
        {"name": "emb_qwen3_4b_pca32_ext10x_pt", "pca_k": 32, "use_sty": False, "use_emb": True, "ext_mode": "10x_pt", "l2": 60.0, "aux_w": 0.45},
        {"name": "fused_sty11_emb24_ext3x", "pca_k": 24, "use_sty": True, "use_emb": True, "ext_mode": "3x_all", "l2": 45.0, "aux_w": 0.30},
        {"name": "fused_sty11_emb24_ext10x", "pca_k": 24, "use_sty": True, "use_emb": True, "ext_mode": "10x_all", "l2": 45.0, "aux_w": 0.40},
        {"name": "fused_sty11_emb24_ext10x_pt", "pca_k": 24, "use_sty": True, "use_emb": True, "ext_mode": "10x_pt", "l2": 45.0, "aux_w": 0.40},
        {"name": "fused_sty11_emb48_ext10x", "pca_k": 48, "use_sty": True, "use_emb": True, "ext_mode": "10x_all", "l2": 80.0, "aux_w": 0.45},
    ]

    def _get_ext(mode: str) -> tuple[list[dict[str, Any]], list[tuple[int, int, float]]]:
        if mode == "3x_all":
            return ext_train_recs, ext_pairs_3x_all
        if mode == "10x_all":
            return ext_train_recs, ext_pairs_10x_all
        if mode == "10x_pt":
            return ext_train_pt, ext_pairs_10x_pt
        return [], []

    folds = group_kfold_indices(own_mature, k=5)
    cv_results: dict[str, Any] = {}
    oof_scores_by_cfg: dict[str, np.ndarray] = {}
    temp_results: dict[str, Any] = {}
    ext_val_results: dict[str, Any] = {}
    temp_pair_probs_by_cfg: dict[str, dict[str, float]] = {}
    ext_pair_probs_by_cfg: dict[str, dict[str, float]] = {}

    for cfg in configs:
        name = cfg["name"]
        ext_recs_use, ext_pairs_use = _get_ext(cfg["ext_mode"])

        # 1. 5-Fold Source-Grouped CV on Track A (strictly inside-fold PCA + scaling)
        oof = np.zeros(len(own_mature), dtype=np.float64)
        for val_idx in folds:
            val_set = set(val_idx)
            tr_idx = [i for i in range(len(own_mature)) if i not in val_set]
            tr_own = [own_mature[i] for i in tr_idx]
            va_own = [own_mature[i] for i in val_idx]

            fit_pool = tr_own + ext_recs_use if ext_recs_use else tr_own
            fe = FoldFusedFeaturizer(pca_k=cfg["pca_k"], use_stylometry=cfg["use_sty"], use_embeddings=cfg["use_emb"]).fit(fit_pool, emb_map)

            X_tr_own = fe.transform(tr_own, emb_map)
            own_pairs = build_pairs(tr_own, comment_weight=0.20)
            if ext_recs_use and ext_pairs_use and cfg["aux_w"] > 0:
                X_ext = fe.transform(ext_recs_use, emb_map)
                X_comb = np.vstack([X_tr_own, X_ext])
                off = len(tr_own)
                comb_pairs = list(own_pairs) + [(hi + off, lo + off, w * cfg["aux_w"]) for hi, lo, w in ext_pairs_use]
            else:
                X_comb = X_tr_own
                comb_pairs = own_pairs

            w = fit_pairwise_l2(X_comb, comb_pairs, l2_reg=cfg["l2"])
            X_va = fe.transform(va_own, emb_map)
            oof[val_idx] = X_va @ w

        oof_scores_by_cfg[name] = oof
        cv_eval = eval_predictions(own_mature, oof)
        comments_arr = [float((r.get("latest_metrics") or {}).get("comments") or 0.0) for r in own_mature]
        cv_eval["spearman_comments_oof"] = round(spearman_corr(oof.tolist(), comments_arr), 4)
        cv_results[name] = cv_eval

        # 2. Source-Disjoint Temporal Hold-out + Unseen External Channel Validation
        fit_pool_t = own_train_temp + ext_recs_use if ext_recs_use else own_train_temp
        fe_t = FoldFusedFeaturizer(pca_k=cfg["pca_k"], use_stylometry=cfg["use_sty"], use_embeddings=cfg["use_emb"]).fit(fit_pool_t, emb_map)
        X_own_t = fe_t.transform(own_train_temp, emb_map)
        own_t_pairs = build_pairs(own_train_temp, comment_weight=0.20)
        if ext_recs_use and ext_pairs_use and cfg["aux_w"] > 0:
            X_ext_t = fe_t.transform(ext_recs_use, emb_map)
            X_comb_t = np.vstack([X_own_t, X_ext_t])
            off = len(own_train_temp)
            comb_t_pairs = list(own_t_pairs) + [(hi + off, lo + off, w * cfg["aux_w"]) for hi, lo, w in ext_pairs_use]
        else:
            X_comb_t = X_own_t
            comb_t_pairs = own_t_pairs

        w_t = fit_pairwise_l2(X_comb_t, comb_t_pairs, l2_reg=cfg["l2"])

        test_scores = fe_t.transform(own_test, emb_map) @ w_t
        test_map = {str(r["clip_id"]): float(s) for r, s in zip(own_test, test_scores)}
        # Calibrate logit scale using std of scores on test so Brier is meaningful
        std_t = float(np.std(test_scores)) or 1.0
        temp_eval, temp_probs = eval_pair_list(own_test_pairs_jsonl, test_map, scale=1.0 / std_t)
        temp_results[name] = temp_eval
        temp_pair_probs_by_cfg[name] = temp_probs

        val_ext_scores = fe_t.transform(ext_val_recs, emb_map) @ w_t
        val_ext_map = {str(r["clip_id"]): float(s) for r, s in zip(ext_val_recs, val_ext_scores)}
        std_e = float(np.std(val_ext_scores)) or 1.0
        ext_eval, ext_probs = eval_pair_list(val_pairs_jsonl, val_ext_map, scale=1.0 / std_e)
        ext_val_results[name] = ext_eval
        ext_pair_probs_by_cfg[name] = ext_probs

    # Select best probe strictly on 5-Fold GroupKFold CV + unseen external balance (never peeking at blind temporal test!)
    def _select_score(c_name: str) -> float:
        cv_acc = float(cv_results[c_name]["overall"]["pairwise_acc"])
        ext_acc = float((ext_val_results[c_name].get("overall") or {}).get("pairwise_acc") or 0.5)
        return 0.70 * cv_acc + 0.30 * ext_acc

    best_probe_name = max([c["name"] for c in configs], key=_select_score)
    best_cfg = next(c for c in configs if c["name"] == best_probe_name)

    # Evaluate calibrated Ensemble (Best Probe + Zero-Shot Symmetric Qwen3-4B)
    def _eval_ensemble(pairs_jsonl: list[dict[str, Any]], probe_probs: dict[str, float], zs_probs_list: list[dict[str, Any]], alpha: float = 0.5) -> dict[str, Any]:
        zs_map = {r["pair_id"]: float(r["prob_a"]) for r in zs_probs_list}
        all_r, lt_r, ge_r = [], [], []
        for row in pairs_jsonl:
            pid = row["pair_id"]
            if pid not in probe_probs or pid not in zs_map:
                continue
            p = alpha * probe_probs[pid] + (1.0 - alpha) * zs_map[pid]
            y = 1 if row["winner"] == "A" else 0
            f = 1 if ((p >= 0.5 and y == 1) or (p < 0.5 and y == 0)) else 0
            item = (p, y, f)
            all_r.append(item)
            (ge_r if row.get("is_ge_60s") else lt_r).append(item)

        def _agg(sub: list[tuple[float, int, int]]) -> dict[str, Any]:
            if not sub:
                return {"n_pairs": 0}
            flags = [f for _, _, f in sub]
            brier = sum((p - y) ** 2 for p, y, _ in sub) / len(sub)
            return {
                "n_pairs": len(sub),
                "pairwise_acc": round(sum(flags) / len(flags), 4),
                "ci95": bootstrap_pairwise_ci(flags) if len(flags) >= 10 else None,
                "brier": round(brier, 4),
            }

        return {"overall": _agg(all_r), "lt_60s": _agg(lt_r), "ge_60s": _agg(ge_r)}

    ens_own_50 = _eval_ensemble(own_test_pairs_jsonl, temp_pair_probs_by_cfg[best_probe_name], zs_data["blind_own_test"]["pair_probs"], alpha=0.5)
    ens_ext_50 = _eval_ensemble(val_pairs_jsonl, ext_pair_probs_by_cfg[best_probe_name], zs_data["val_external"]["pair_probs"], alpha=0.5)

    # OOF Tier lift for selected probe
    best_oof = oof_scores_by_cfg[best_probe_name]
    p40, p70 = float(np.percentile(best_oof, 40)), float(np.percentile(best_oof, 70))
    tier_oof: dict[str, Any] = {}
    for tier in ("A", "B", "C"):
        idxs = [
            i for i, s in enumerate(best_oof)
            if (tier == "A" and s >= p70) or (tier == "B" and p40 <= s < p70) or (tier == "C" and s < p40)
        ]
        vs = [int((own_mature[i].get("latest_metrics") or {}).get("views") or 0) for i in idxs]
        cs = [int((own_mature[i].get("latest_metrics") or {}).get("comments") or 0) for i in idxs]
        tier_oof[tier] = {
            "n_clips": len(idxs),
            "median_views": int(np.median(vs)) if vs else 0,
            "mean_views": int(round(float(np.mean(vs)))) if vs else 0,
            "mean_comments": round(float(np.mean(cs)), 1) if cs else 0.0,
            "hit_rate_ge_1k": round(sum(1 for v in vs if v >= 1000) / max(len(vs), 1), 4),
        }

    # Fit final production v2.0 probe on all mature own clips + selected external transfer pool
    ext_recs_final, ext_pairs_final = _get_ext(best_cfg["ext_mode"])
    fit_pool_final = own_mature + ext_recs_final if ext_recs_final else own_mature
    fe_final = FoldFusedFeaturizer(pca_k=best_cfg["pca_k"], use_stylometry=best_cfg["use_sty"], use_embeddings=best_cfg["use_emb"]).fit(fit_pool_final, emb_map)
    X_own_f = fe_final.transform(own_mature, emb_map)
    own_f_pairs = build_pairs(own_mature, comment_weight=0.20)
    if ext_recs_final and ext_pairs_final and best_cfg["aux_w"] > 0:
        X_ext_f = fe_final.transform(ext_recs_final, emb_map)
        X_comb_f = np.vstack([X_own_f, X_ext_f])
        off = len(own_mature)
        comb_f_pairs = list(own_f_pairs) + [(hi + off, lo + off, w * best_cfg["aux_w"]) for hi, lo, w in ext_pairs_final]
    else:
        X_comb_f = X_own_f
        comb_f_pairs = own_f_pairs
    w_final = fit_pairwise_l2(X_comb_f, comb_f_pairs, l2_reg=best_cfg["l2"])

    probe_artifact = {
        "model_version": "v2.0_embedding_probe",
        "base_embedding_model": args.base_model,
        "selected_config": best_cfg,
        "stylometry_features": V2_COMMENT_SPARK_11 if best_cfg["use_sty"] else [],
        "pca_k": best_cfg["pca_k"],
        "weights": [round(float(x), 6) for x in w_final],
        "feat_medians": [round(float(x), 6) for x in (fe_final.feat_medians if fe_final.feat_medians is not None else [])],
        "feat_means": [round(float(x), 6) for x in fe_final.feat_means],
        "feat_stds": [round(float(x), 6) for x in fe_final.feat_stds],
        "emb_mean": [round(float(x), 6) for x in (fe_final.emb_mean if fe_final.emb_mean is not None else [])],
        "pca_components": [[round(float(v), 6) for v in row] for row in (fe_final.pca_components if fe_final.pca_components is not None else [])],
        "calibration": {
            "oof_sorted_scores": [round(float(x), 6) for x in sorted(best_oof.tolist())],
            "tier_a_min_raw": round(p70, 6),
            "tier_b_min_raw": round(p40, 6),
            "tier_oof_stats": tier_oof,
        },
    }
    PROBE_OUT.write_text(json.dumps(probe_artifact, ensure_ascii=False) + "\n", encoding="utf-8")

    # Strip per-pair probability arrays from eval JSON to keep tracked file compact
    zs_summary = {
        "base_model": zs_data["base_model"],
        "blind_own_test": {k: v for k, v in zs_data["blind_own_test"].items() if k != "pair_probs"},
        "val_external": {k: v for k, v in zs_data["val_external"].items() if k != "pair_probs"},
    }

    eval_out = {
        "model_version": "v2.0",
        "base_model": args.base_model,
        "dataset": {
            "own_mature_n": len(own_mature),
            "ext_transcribed_n": len(ext_all),
            "ext_train_pairs_3x_all": len(ext_pairs_3x_all),
            "ext_train_pairs_10x_all": len(ext_pairs_10x_all),
            "ext_train_pairs_10x_pt": len(ext_pairs_10x_pt),
            "blind_own_test_pairs": len(own_test_pairs_jsonl),
            "unseen_ext_val_pairs": len(val_pairs_jsonl),
        },
        "selected_probe": best_probe_name,
        "selected_probe_tier_oof": tier_oof,
        "zeroshot_qwen3_4b": zs_summary,
        "ensemble_50_50_probe_plus_zeroshot": {
            "blind_own_test": ens_own_50,
            "val_external": ens_ext_50,
        },
        "group_5fold_cv": cv_results,
        "blind_temporal_holdout": temp_results,
        "unseen_external_channels": ext_val_results,
    }
    EVAL_OUT.write_text(json.dumps(eval_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== v2.0 BENCHMARK SUMMARY ===", flush=True)
    print(f"Selected Probe: {best_probe_name}", flush=True)
    print(f"Zero-Shot Qwen3-4B: own={zs_summary['blind_own_test']['overall']} (>=60={zs_summary['blind_own_test']['ge_60s']}) | ext={zs_summary['val_external']['overall']} (<60={zs_summary['val_external']['lt_60s']})", flush=True)
    for c in configs:
        nm = c["name"]
        print(
            f"  {nm:30s} | CV={cv_results[nm]['overall']['pairwise_acc']:.4f} (>=60={cv_results[nm]['ge_60s']['pairwise_acc']:.4f}) "
            f"| OwnTemp={temp_results[nm]['overall']['pairwise_acc']:.4f} (>=60={temp_results[nm]['ge_60s']['pairwise_acc']:.4f}) "
            f"| UnseenExt={ext_val_results[nm]['overall']['pairwise_acc']:.4f}",
            flush=True,
        )
    print(f"Ensemble 50/50 (Probe + ZS Qwen3-4B): own={ens_own_50['overall']} (>=60={ens_own_50['ge_60s']}) | ext={ens_ext_50['overall']}", flush=True)
    print(f"Selected Probe OOF Tiers: {json.dumps(tier_oof)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
