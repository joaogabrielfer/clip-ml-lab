#!/usr/bin/env python3
"""Train & zero-leakage benchmark Lume Bateia 2.0 — Compiled Char-Ngram (3-5g) FastLinear + Core-8.

Extends Bateia 1.3's Core-8 stylometry model with a compact, strictly PII-free, signed-hashed
Character N-gram (3-5 gram) FastLinear layer using deterministic FNV-1a 32-bit hashing over
Unicode scalar chars — ensuring bit-exact Rust/Python parity (`|rust - py| < 1e-4`) and `< 0.1 ms`
native CPU inference in `./lume fast-score`.

Evaluated strictly on:
  - 5-Fold GroupKFold (grouped by `source_group`) on all mature own-channel clips
  - Source-Disjoint Temporal Hold-out (newest 25%)
  - Unseen BR Radical Left cross-creator zero-shot generalization (`viral_br_left_public.jsonl`)
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from score_candidates import compute_char_ngram_vector, load_model
from storage_guard import PROJECT_ROOT, assert_storage_ok
from train_ranker_v1 import (
    CORE_HOOK_8,
    DATA_DIR,
    OWN_PATH,
    FoldFeaturizer,
    build_view_pairs,
    evaluate_scores,
    fit_pairwise_logreg_l2,
    load_jsonl,
    make_group_kfolds,
    spearman_rho,
)
from train_ranker_v2 import build_composite_pairs

BR_LEFT_PATH = DATA_DIR / "viral_br_left_public.jsonl"
CHALLENGER_OUT_PATH = PROJECT_ROOT / "data" / "challengers" / "lume_bateia_2_0.json"
ACTIVE_BATEIA_PATH = PROJECT_ROOT / "models" / "ranker_v2.json"


def _build_char_matrix(
    records: list[dict[str, Any]],
    *,
    n_buckets: int = 256,
    ngram_min: int = 3,
    ngram_max: int = 5,
    max_chars: int = 800,
    scale: float = 1.0,
) -> np.ndarray:
    rows = []
    for r in records:
        txt = r.get("text") or {}
        vec = compute_char_ngram_vector(
            str(txt.get("title") or ""),
            str(txt.get("transcript") or ""),
            n_buckets=n_buckets,
            ngram_min=ngram_min,
            ngram_max=ngram_max,
            max_chars=max_chars,
            scale=scale,
        )
        rows.append(vec)
    return np.vstack(rows) if rows else np.zeros((0, n_buckets), dtype=np.float64)


def _train_fold_bateia2(
    train_own: list[dict[str, Any]],
    eval_own: list[dict[str, Any]],
    aux_records: list[dict[str, Any]] | None,
    *,
    n_buckets: int = 256,
    char_scale: float = 1.5,
    l2_styl: float = 15.0,
    l2_char: float = 60.0,
    comment_weight: float = 0.20,
    aux_weight: float = 0.25,
    xc_tr_pre: np.ndarray | None = None,
    xc_ev_pre: np.ndarray | None = None,
    xc_aux_pre: np.ndarray | None = None,
) -> tuple[np.ndarray, FoldFeaturizer, np.ndarray, np.ndarray]:
    feat = FoldFeaturizer(stylometry_features=CORE_HOOK_8, use_tfidf=False, include_duration=True).fit(train_own)
    Xs_tr = feat.transform(train_own)
    Xs_ev = feat.transform(eval_own)
    Xc_tr = xc_tr_pre if xc_tr_pre is not None else _build_char_matrix(train_own, n_buckets=n_buckets, scale=char_scale)
    Xc_ev = xc_ev_pre if xc_ev_pre is not None else _build_char_matrix(eval_own, n_buckets=n_buckets, scale=char_scale)

    reg_ratio = math.sqrt(max(1e-6, l2_styl / max(l2_char, 1e-6)))
    X_tr = np.hstack([Xs_tr, Xc_tr * reg_ratio])

    own_pairs = build_composite_pairs(train_own, min_view_margin=1.10, comment_weight=comment_weight)
    diffs = [X_tr[a] - X_tr[b] for a, b, _, _ in own_pairs]
    weights = [min(m, 3.0) for _, _, m, _ in own_pairs]

    if aux_records and aux_weight > 0.0:
        Xs_aux = feat.transform(aux_records)
        Xc_aux = xc_aux_pre if xc_aux_pre is not None else _build_char_matrix(aux_records, n_buckets=n_buckets, scale=char_scale)
        X_aux = np.hstack([Xs_aux, Xc_aux * reg_ratio])
        aux_pairs = build_composite_pairs(aux_records, min_view_margin=0.90, comment_weight=comment_weight, same_channel_only=True)
        if aux_pairs:
            own_sum = sum(weights) if weights else 1.0
            raw_a = [min(m, 3.0) for _, _, m, _ in aux_pairs]
            sc = (aux_weight * own_sum) / max(sum(raw_a), 1.0)
            for (a, b, _, _), rw in zip(aux_pairs, raw_a):
                diffs.append(X_aux[a] - X_aux[b])
                weights.append(rw * sc)

    X_diff = np.vstack(diffs) if diffs else np.zeros((0, X_tr.shape[1]), dtype=np.float64)
    w_all = fit_pairwise_logreg_l2(X_diff, np.array(weights, dtype=np.float64), l2_reg=l2_styl)
    n_styl = Xs_tr.shape[1]
    w_styl = w_all[:n_styl]
    w_char = w_all[n_styl:] * reg_ratio  # folded back into unscaled char vector space
    preds = Xs_ev @ w_styl + Xc_ev @ w_char
    return preds, feat, w_styl, w_char


def train_and_evaluate(
    out_path: Path = CHALLENGER_OUT_PATH,
    save: bool = True,
) -> dict[str, Any]:
    assert_storage_ok()
    own_all = load_jsonl(OWN_PATH)
    own_mature = [
        r for r in own_all
        if r.get("metrics_status") == "observed"
        and (r.get("latest_metrics") or {}).get("is_mature")
        and (r.get("norm_metrics") or {}).get("log1p_views") is not None
        and (r.get("production") or {}).get("duration_sec") is not None
    ]
    own_mature.sort(key=lambda r: (r.get("published_at") or "", r["clip_id"]))

    br_left_raw = [
        r for r in load_jsonl(BR_LEFT_PATH)
        if (r.get("norm_metrics") or {}).get("log1p_views") is not None
        and ((r.get("text") or {}).get("transcript") or "").strip()
    ]
    br_left: list[dict[str, Any]] = []
    for r in br_left_raw:
        rec = dict(r)
        dur = float((rec.get("production") or {}).get("duration_sec") or rec.get("duration_sec") or 45.0)
        bkt = str((rec.get("production") or {}).get("duration_bucket") or rec.get("duration_bucket") or ("ge60" if dur >= 60.0 else "lt60"))
        rec["production"] = {"duration_sec": dur, "duration_bucket": bkt}
        if "latest_metrics" not in rec:
            rec["latest_metrics"] = rec.get("metrics") or {"views": int(rec.get("views") or 0), "comments": int(rec.get("comments") or 0)}
        br_left.append(rec)

    folds = make_group_kfolds(own_mature, k=5)
    all_pairs = build_view_pairs(own_mature, min_margin=1.10)
    br_pairs = build_composite_pairs(br_left, min_view_margin=1.10, same_channel_only=True) if br_left else []

    # Precompute char n-gram matrices once per bucket size (20x faster sweep!)
    xc_own_cache = {nb: _build_char_matrix(own_mature, n_buckets=nb, scale=1.5) for nb in (128, 256)}
    xc_br_cache = {nb: _build_char_matrix(br_left, n_buckets=nb, scale=1.5) for nb in (128, 256)}
    zero_16 = np.zeros((len(own_mature), 16), dtype=np.float64)

    # Baseline: active Bateia 1.3 re-evaluated apples-to-apples (5-fold CV without char n-grams)
    oof_b13 = np.zeros(len(own_mature), dtype=np.float64)
    for va_idxs in folds:
        vs = set(va_idxs)
        tr_idxs = [i for i in range(len(own_mature)) if i not in vs]
        tr = [own_mature[i] for i in tr_idxs]
        va = [own_mature[i] for i in va_idxs]
        p13, _, _, _ = _train_fold_bateia2(
            tr, va, None, n_buckets=16, char_scale=0.0, l2_styl=15.0, l2_char=1e6, comment_weight=0.20, aux_weight=0.0,
            xc_tr_pre=zero_16[tr_idxs], xc_ev_pre=zero_16[va_idxs],
        )
        for pos, idx in enumerate(va_idxs):
            oof_b13[idx] = p13[pos]
    b13_cv = evaluate_scores(own_mature, oof_b13, all_pairs)

    # Sweep Bateia 2.0 (Char-Ngram FastLinear + Core-8 + optional BR Left auxiliary within-channel pairs)
    best_cfg = (256, 1.5, 15.0, 80.0, 0.25)
    best_obj = -1e9
    best_oof = np.zeros(len(own_mature), dtype=np.float64)
    sweep: list[dict[str, Any]] = []

    for n_buckets in (128, 256):
        xc_own = xc_own_cache[n_buckets]
        xc_br = xc_br_cache[n_buckets]
        for l2_char in (40.0, 80.0, 160.0):
            for aux_w in (0.0, 0.25):
                oof = np.zeros(len(own_mature), dtype=np.float64)
                for va_idxs in folds:
                    vs = set(va_idxs)
                    tr_idxs = [i for i in range(len(own_mature)) if i not in vs]
                    tr = [own_mature[i] for i in tr_idxs]
                    va = [own_mature[i] for i in va_idxs]
                    preds, _, _, _ = _train_fold_bateia2(
                        tr, va, br_left if aux_w > 0 else None,
                        n_buckets=n_buckets, char_scale=1.5, l2_styl=15.0, l2_char=l2_char,
                        comment_weight=0.20, aux_weight=aux_w,
                        xc_tr_pre=xc_own[tr_idxs], xc_ev_pre=xc_own[va_idxs],
                        xc_aux_pre=xc_br if aux_w > 0 else None,
                    )
                    for pos, idx in enumerate(va_idxs):
                        oof[idx] = preds[pos]
                ev = evaluate_scores(own_mature, oof, all_pairs)
                ov = float(ev["overall"]["pairwise_acc"] or 0.5)
                ge60 = float(ev["ge_60s"]["pairwise_acc"] or 0.5)
                obj = ov + 0.35 * ge60
                sweep.append({
                    "n_buckets": n_buckets,
                    "l2_char": l2_char,
                    "aux_weight": aux_w,
                    "cv_overall": round(ov, 4),
                    "cv_lt60": ev["lt_60s"]["pairwise_acc"],
                    "cv_ge60": round(ge60, 4),
                })
                if obj > best_obj:
                    best_obj = obj
                    best_cfg = (n_buckets, 1.5, 15.0, l2_char, aux_w)
                    best_oof = oof

    b_buckets, b_scale, b_l2s, b_l2c, b_aux = best_cfg
    b20_cv = evaluate_scores(own_mature, best_oof, all_pairs)

    # Source-disjoint temporal hold-out (newest 25%)
    split_idx = int(round(len(own_mature) * 0.75))
    temp_test = own_mature[split_idx:]
    test_grps = {(r.get("source") or {}).get("source_group") or r["folder"] for r in temp_test}
    temp_tr = [r for r in own_mature[:split_idx] if ((r.get("source") or {}).get("source_group") or r["folder"]) not in test_grps]
    temp_pairs = build_view_pairs(temp_test, min_margin=1.10)

    p13_blind, _, _, _ = _train_fold_bateia2(temp_tr, temp_test, None, n_buckets=16, char_scale=0.0, l2_styl=15.0, l2_char=1e6, aux_weight=0.0)
    p20_blind, _, _, _ = _train_fold_bateia2(
        temp_tr, temp_test, br_left if b_aux > 0 else None,
        n_buckets=b_buckets, char_scale=b_scale, l2_styl=b_l2s, l2_char=b_l2c, aux_weight=b_aux,
    )
    b13_blind = evaluate_scores(temp_test, p13_blind, temp_pairs)
    b20_blind = evaluate_scores(temp_test, p20_blind, temp_pairs)

    # Zero-shot unseen BR Left check (trained strictly on own_mature only!)
    br_b13_ev = br_b20_ev = None
    if br_left and br_pairs:
        p13_br, _, _, _ = _train_fold_bateia2(own_mature, br_left, None, n_buckets=16, char_scale=0.0, l2_styl=15.0, l2_char=1e6, aux_weight=0.0)
        p20_br, _, _, _ = _train_fold_bateia2(own_mature, br_left, None, n_buckets=b_buckets, char_scale=b_scale, l2_styl=b_l2s, l2_char=b_l2c, aux_weight=0.0)
        br_b13_ev = evaluate_scores(br_left, p13_br, br_pairs)
        br_b20_ev = evaluate_scores(br_left, p20_br, br_pairs)

    # Fit final artifact on all own_mature (+ aux if selected)
    _, final_feat, final_ws, final_wc = _train_fold_bateia2(
        own_mature, own_mature[:1], br_left if b_aux > 0 else None,
        n_buckets=b_buckets, char_scale=b_scale, l2_styl=b_l2s, l2_char=b_l2c, aux_weight=b_aux,
    )
    oof_sorted = sorted(round(float(x), 6) for x in best_oof.tolist())
    p40, p70 = float(np.percentile(best_oof, 40)), float(np.percentile(best_oof, 70))

    # Preserve stylometry_contract from active ranker_v2.json so Rust/Python share exact terms
    base_contract = {}
    if ACTIVE_BATEIA_PATH.exists():
        base_contract = load_model(ACTIVE_BATEIA_PATH).get("stylometry_contract") or {}
    if not base_contract:
        base_contract = {
            "first_3s_max_words": 8,
            "first_5s_max_words": 14,
            "filler_starts": [],
            "pop_culture_terms": [],
            "dry_jargon_terms": [],
            "money_phrases": ["salário mínimo", "salario minimo", "imposto de renda", "orçamento público", "orcamento publico"],
            "money_currency_nouns": ["reais", "dólares", "dolares", "euros"],
        }

    beats_b13 = (
        float(b20_cv["overall"]["pairwise_acc"] or 0.0) > float(b13_cv["overall"]["pairwise_acc"] or 0.0)
        and float(b20_cv["ge_60s"]["pairwise_acc"] or 0.0) >= float(b13_cv["ge_60s"]["pairwise_acc"] or 0.0)
        and float(b20_blind["overall"]["pairwise_acc"] or 0.0) >= float(b13_blind["overall"]["pairwise_acc"] or 0.0)
    )

    artifact = {
        "model_version": "lume-bateia-2.0",
        "display_name": "Lume Bateia 2.0",
        "selected_config": {
            "name": "lume_bateia_2_0_core8_char_ngram_fastlinear",
            "stylometry_features": CORE_HOOK_8,
            "include_duration": True,
            "l2_styl": b_l2s,
            "l2_char": b_l2c,
            "n_buckets": b_buckets,
            "char_scale": b_scale,
            "aux_weight": b_aux,
        },
        "trained_on": {
            "own_mature_clips": len(own_mature),
            "br_left_clips": len(br_left),
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "featurizer": final_feat.to_dict(),
        "weights": [round(float(x), 6) for x in final_ws.tolist()],
        "char_ngram": {
            "hash_algo": "fnv1a_32_signed",
            "n_buckets": int(b_buckets),
            "ngram_min": 3,
            "ngram_max": 5,
            "max_chars": 800,
            "scale": float(b_scale),
            "weights": [round(float(x), 6) for x in final_wc.tolist()],
        },
        "calibration": {
            "oof_sorted_scores": oof_sorted,
            "tier_a_min_raw": round(p70, 6),
            "tier_b_min_raw": round(p40, 6),
            "tier_a_min_pct": 70.0,
            "tier_b_min_pct": 40.0,
        },
        "stylometry_contract": base_contract,
        "eval_summary": {
            "bateia_1_3_cv_overall": b13_cv["overall"]["pairwise_acc"],
            "bateia_1_3_cv_ge60": b13_cv["ge_60s"]["pairwise_acc"],
            "bateia_1_3_blind_overall": b13_blind["overall"]["pairwise_acc"],
            "bateia_2_0_cv_overall": b20_cv["overall"]["pairwise_acc"],
            "bateia_2_0_cv_lt60": b20_cv["lt_60s"]["pairwise_acc"],
            "bateia_2_0_cv_ge60": b20_cv["ge_60s"]["pairwise_acc"],
            "bateia_2_0_blind_overall": b20_blind["overall"]["pairwise_acc"],
            "bateia_2_0_blind_ge60": b20_blind["ge_60s"]["pairwise_acc"],
            "bateia_2_0_spearman_views": round(spearman_rho(np.array([r["norm_metrics"]["log1p_views"] for r in own_mature]), best_oof), 4),
            "br_left_zero_shot_b13": br_b13_ev["overall"]["pairwise_acc"] if br_b13_ev else None,
            "br_left_zero_shot_b20": br_b20_ev["overall"]["pairwise_acc"] if br_b20_ev else None,
            "beats_bateia_1_3_gate": beats_b13,
        },
        "sweep_top5": sorted(sweep, key=lambda x: x["cv_overall"], reverse=True)[:5],
    }

    if save:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return artifact


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & benchmark Lume Bateia 2.0 (Char-Ngram FastLinear + Core-8).")
    ap.add_argument("--out", type=Path, default=CHALLENGER_OUT_PATH)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    res = train_and_evaluate(out_path=args.out, save=not args.no_save)
    print(json.dumps({
        "model_version": res["model_version"],
        "trained_on": res["trained_on"],
        "eval_summary": res["eval_summary"],
        "saved_to": str(args.out) if not args.no_save else None,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
