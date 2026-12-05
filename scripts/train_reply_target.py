#!/usr/bin/env python3
"""Train & evaluate the Prism Reply Target Scorer (L2 logistic probe, clip-grouped 5-fold CV).

Same small-N philosophy as Prism Oracle: a few dozen hand-built decision-time features, standardization fit
inside each training fold, strong L2, no text vocabulary (the artifact contains no comment text).

Reports, on out-of-fold predictions grouped by clip (no clip in both train and test):
  * ROC-AUC and PR-AUC (average precision) for >=1 and >=3 viewer replies;
  * baselines: current heuristic queue priority, likes-only, rule-category-only;
  * a text-only variant (no likes / ages / clip volume) to show signal beyond the visibility confound;
  * reply rates per predicted tier + anonymized example comments (stdout only);
  * standardized coefficients of the final model; the queue threshold chosen from OOF precision.

Usage: python3 scripts/train_reply_target.py [--no-write] [--examples 4]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from reply_target import (
    ALL_FEATURES,
    ARTIFACT_PATH,
    MODEL_VERSION,
    TEXT_FEATURES,
    load_rows,
)
from comments_db import CLIP_DB_PATH, COMMENTS_DB_PATH

LAMBDAS = (0.3, 1.0, 3.0, 10.0)
EMB_CACHE = Path(__file__).resolve().parent.parent / "data" / "reply_target_embeddings.npz"  # gitignored
HF_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def comment_embeddings(rows: list[dict[str, Any]], model_id: str = HF_MODEL) -> np.ndarray:
    """Frozen Qwen3-4B (4-bit) mean+last pooled comment embeddings, cached by comment_id (.venv + GPU)."""
    cache: dict[str, np.ndarray] = {}
    if EMB_CACHE.exists():
        npz = np.load(EMB_CACHE, allow_pickle=False)
        cache = {str(k): v for k, v in zip(npz["ids"], npz["emb"])}
    missing = [r for r in rows if r["comment_id"] not in cache]
    if missing:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        mdl = AutoModelForCausalLM.from_pretrained(
            model_id, device_map={"": 0},
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=torch.bfloat16))
        mdl.eval()
        for r in missing:
            text = f"Comentário de um espectador num corte de vídeo do TikTok: {r['text'][:400]}"
            ids = tok(text, return_tensors="pt", truncation=True, max_length=160).to(mdl.device)
            with torch.no_grad():
                h = mdl.model(**ids, use_cache=False).last_hidden_state[0].float()
            m, last = h.mean(0), h[-1]
            v = 0.5 * (m / (m.norm() + 1e-8) + last / (last.norm() + 1e-8))
            cache[r["comment_id"]] = (v / (v.norm() + 1e-8)).cpu().numpy().astype(np.float32)
        keys = sorted(cache)
        np.savez_compressed(EMB_CACHE, ids=np.array(keys), emb=np.stack([cache[k] for k in keys]))
    return np.stack([cache[r["comment_id"]] for r in rows])


def oof_predict_emb(X: np.ndarray, E: np.ndarray, y: np.ndarray, folds: np.ndarray, lam: float, k: int) -> np.ndarray:
    """Hand features + inside-fold PCA-k of embeddings (PCA fit on training fold only)."""
    out = np.zeros(len(y))
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        mu_e = E[tr].mean(0)
        _, _, vt = np.linalg.svd(E[tr] - mu_e, full_matrices=False)
        P = vt[:k].T
        Z = np.hstack([X, (E - mu_e) @ P])
        mu, sd = Z[tr].mean(0), Z[tr].std(0)
        sd[sd == 0] = 1.0
        w, b = fit_logreg((Z[tr] - mu) / sd, y[tr], lam)
        out[te] = 1.0 / (1.0 + np.exp(-np.clip(((Z[te] - mu) / sd) @ w + b, -30, 30)))
    return out
OLD_CATEGORY_WEIGHT = {"question": 1.0, "criticism": 0.85, "humor": 0.35, "opinion": 0.3, "praise": 0.15}


def fit_logreg(X: np.ndarray, y: np.ndarray, lam: float, iters: int = 60) -> tuple[np.ndarray, float]:
    """L2-penalized logistic regression via Newton-Raphson (intercept unpenalized)."""
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(d + 1)
    pen = np.full(d + 1, lam)
    pen[0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (p - y) + pen * w
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + np.diag(pen + 1e-9)
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return w[1:], float(w[0])


def auc(y: np.ndarray, s: np.ndarray) -> float | None:
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    i = 0
    r = np.arange(1, len(order) + 1, dtype=float)
    while i < len(allv):  # average ranks for ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        r[i:j + 1] = (i + j + 2) / 2.0
        i = j + 1
    ranks[order] = r
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def average_precision(y: np.ndarray, s: np.ndarray) -> float | None:
    if y.sum() == 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    yy = y[order]
    hits = np.cumsum(yy)
    prec = hits / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / yy.sum())


def group_folds(groups: list[str], k: int = 5) -> np.ndarray:
    """Deterministic clip-grouped fold ids (hash-shuffled groups, balanced by size)."""
    uniq = sorted(set(groups), key=lambda g: hashlib.sha1(g.encode()).hexdigest())
    sizes = {g: groups.count(g) for g in uniq}
    load = [0] * k
    gfold = {}
    for g in sorted(uniq, key=lambda g: -sizes[g]):
        f = int(np.argmin(load))
        gfold[g] = f
        load[f] += sizes[g]
    return np.array([gfold[g] for g in groups])


def oof_predict(X: np.ndarray, y: np.ndarray, folds: np.ndarray, lam: float) -> np.ndarray:
    out = np.zeros(len(y))
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1.0
        if y[tr].sum() == 0:
            out[te] = y[tr].mean()
            continue
        w, b = fit_logreg((X[tr] - mu) / sd, y[tr], lam)
        out[te] = 1.0 / (1.0 + np.exp(-np.clip(((X[te] - mu) / sd) @ w + b, -30, 30)))
    return out


def heuristic_priority(row: dict[str, Any]) -> float:
    """The pre-scorer queue priority (category weight x likes x recency), for comparison."""
    f = row["features"]
    age_h = math.expm1(f["log_comment_age_h"])
    recency = 1.0 / (1.0 + max(0.0, age_h) / 24.0)
    return OLD_CATEGORY_WEIGHT.get(row["category"], 0.3) * (1 + math.log1p(row["likes"])) * (0.5 + 0.5 * recency)


_NAME_VOCAB: dict[str, list[int]] = {}


def _build_name_vocab(texts: list[str]) -> None:
    """Counts capitalized vs lowercase uses of each word; words mostly written capitalized are treated as names."""
    _NAME_VOCAB.clear()
    for t in texts:
        for i, w in enumerate(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", t)):
            cnt = _NAME_VOCAB.setdefault(w.lower(), [0, 0])
            cnt[0 if w[0].isupper() else 1] += 1


def anonymize(text: str, n: int = 90) -> str:
    """Report-only anonymization: masks @handles, URLs and name-like capitalized words (anywhere)."""
    t = re.sub(r"@\S+", "@[user]", text.replace("\n", " / "))
    t = re.sub(r"https?://\S+", "[url]", t)

    def _mask(m: re.Match[str]) -> str:
        w = m.group(0)
        cap, low = _NAME_VOCAB.get(w.lower(), [1, 0])
        return "[Nome]" if cap > low else w

    t = re.sub(r"\b[A-ZÀ-Ö][a-zà-öø-ÿ]{2,}\b", _mask, t)
    return t[:n] + ("…" if len(t) > n else "")


def choose_threshold(y: np.ndarray, s: np.ndarray, target_precision: float, min_support: int = 15) -> float:
    """Lowest score cut whose OOF precision (P(>=1 reply) among comments above it) >= target_precision."""
    order = np.argsort(-s)
    best = float(s[order[0]]) if len(s) else 1.0
    hits = 0
    for i, idx in enumerate(order, 1):
        hits += y[idx]
        if i >= min_support and hits / i >= target_precision:
            best = float(s[idx])
    return round(best, 4)


def _metrics(y1: np.ndarray, y3: np.ndarray, s1: np.ndarray, s3: np.ndarray) -> dict[str, float]:
    top = np.argsort(-s1)[: max(1, int(round(0.1 * len(s1))))]
    return {"auc_ge1": round(auc(y1, s1) or 0, 4), "pr_auc_ge1": round(average_precision(y1, s1) or 0, 4),
            "auc_ge3": round(auc(y3, s3) or 0, 4), "pr_auc_ge3": round(average_precision(y3, s3) or 0, 4),
            "precision_top10pct": round(float(y1[top].mean()), 3)}


def _select_metric(m: dict[str, float]) -> float:
    """Selection = PR-AUC(>=1) + PR-AUC(>=3) on all eligible comments + PR-AUC(>=1) in the decision-time
    regime (comments with <=3 likes, like fresh comments at queue time)."""
    return m["pr_auc_ge1"] + m["pr_auc_ge3"] + m.get("low_likes_pr_auc_ge1", 0.0)


def _with_low_likes(m: dict[str, float], y1: np.ndarray, s1: np.ndarray, low: np.ndarray) -> dict[str, float]:
    m = dict(m)
    m["low_likes_auc_ge1"] = round(auc(y1[low], s1[low]) or 0, 4)
    m["low_likes_pr_auc_ge1"] = round(average_precision(y1[low], s1[low]) or 0, 4)
    return m


def train(db_path: Path = COMMENTS_DB_PATH, clip_db_path: Path = CLIP_DB_PATH, write: bool = True,
          artifact_path: Path = ARTIFACT_PATH, n_examples: int = 4, verbose: bool = True,
          embeddings: bool = False) -> dict[str, Any]:
    from reply_target import FEATURE_SETS, is_low_value

    all_rows = load_rows(db_path, clip_db_path, training=True)
    _build_name_vocab([r["text"] for r in all_rows])
    rows = [r for r in all_rows if is_low_value(r["text"], r["category"]) is None]  # queue filters these first
    if len(rows) < 40 or sum(r["y1"] for r in rows) < 10:
        return {"status": "insufficient_data", "n_eligible": len(rows), "positives": sum(r["y1"] for r in rows)}
    groups = [r["clip_id"] for r in rows]
    folds = group_folds(groups, k=5)
    y1 = np.array([r["y1"] for r in rows], dtype=float)
    y3 = np.array([r["y3"] for r in rows], dtype=float)
    ya1 = np.array([r["y1"] for r in all_rows], dtype=float)

    report: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "training_rows_untreated": len(all_rows), "eligible_pool_n": len(rows), "n_clips": len(set(groups)),
        "base_rate_ge1_all": round(float(ya1.mean()), 4), "base_rate_ge1_eligible": round(float(y1.mean()), 4),
        "base_rate_ge3_eligible": round(float(y3.mean()), 4),
        "low_value_filter_reply_rate": round(float(np.mean([r["y1"] for r in all_rows
                                                             if is_low_value(r["text"], r["category"])])), 4),
        "cv": "5-fold GroupKFold by clip_id on the eligible pool; scaler fit inside folds",
        "selection": "PR-AUC(>=1) + PR-AUC(>=3) + PR-AUC(>=1 | likes<=3); lambda grid per candidate "
                     "(mild selection optimism); gate vs current heuristic AND fitted likes_velocity",
        "note_raw_baselines": "raw-score baselines are not refit per fold, which favors them in pooled OOF ranking",
        "candidates": {}, "baselines": {},
    }
    low = np.array([r["likes"] <= 3 for r in rows])
    report["low_likes_regime"] = {"n": int(low.sum()), "positives_ge1": int(y1[low].sum())}
    oof: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    best_lam: dict[str, float] = {}
    for name, feats in FEATURE_SETS.items():
        X = np.array([[r["features"][f] for f in feats] for r in rows])
        grid = {}
        for lam in LAMBDAS + (30.0,):
            s1, s3 = oof_predict(X, y1, folds, lam), oof_predict(X, y3, folds, lam)
            grid[lam] = (_with_low_likes(_metrics(y1, y3, s1, s3), y1, s1, low), s1, s3)
        lam = max(grid, key=lambda l: _select_metric(grid[l][0]))
        best_lam[name] = lam
        oof[name] = (grid[lam][1], grid[lam][2])
        report["candidates"][name] = {**grid[lam][0], "lambda": lam, "n_features": len(feats)}
    if embeddings:  # experiment only: deployed scorer stays stdlib (no GPU at queue time)
        E = comment_embeddings(rows)
        X_txt = np.array([[r["features"][f] for f in TEXT_FEATURES] for r in rows])
        X_vis = np.array([[r["features"][f] for f in FEATURE_SETS["visibility_plus_conversation"]] for r in rows])
        for k in (8, 16):
            for nm, X in ((f"exp_text_plus_qwen3_pca{k}", X_txt), (f"exp_vis_conv_plus_qwen3_pca{k}", X_vis)):
                s1, s3 = oof_predict_emb(X, E, y1, folds, 10.0, k), oof_predict_emb(X, E, y3, folds, 10.0, k)
                report["candidates"][nm] = {**_metrics(y1, y3, s1, s3), "lambda": 10.0, "experiment_only": True}

    heur = np.array([heuristic_priority(r) for r in rows])
    likes = np.array([r["features"]["log_likes"] for r in rows])
    likes_pd = np.array([r["features"]["log_likes_per_day"] for r in rows])
    cats = sorted(set(r["category"] for r in rows))
    cat_oof = np.zeros(len(rows))
    for f in np.unique(folds):
        tr = folds != f
        rates = {}
        for c in cats:
            m = np.array([r["category"] == c for r in rows]) & tr
            rates[c] = float(y1[m].mean()) if m.sum() else float(y1[tr].mean())
        for i in np.where(folds == f)[0]:
            cat_oof[i] = rates[rows[i]["category"]]
    for name, sc in (("heuristic_priority_current_queue", heur), ("likes_only", likes),
                     ("likes_per_day_only", likes_pd), ("category_only", cat_oof)):
        report["baselines"][name] = _with_low_likes(_metrics(y1, y3, sc, sc), y1, sc, low)

    from reply_target import DEPLOYABLE_SETS

    deployable = [n for n in FEATURE_SETS if n in DEPLOYABLE_SETS]
    for n in FEATURE_SETS:
        report["candidates"][n]["deployable"] = n in DEPLOYABLE_SETS
    winner = max(deployable, key=lambda n: _select_metric(report["candidates"][n]))
    w_score = _select_metric(report["candidates"][winner])
    # Anti-regression gate: beat the current production heuristic (champion) and the fitted likes-velocity
    # model (a deployable 1-feature challenger). Lifetime-likes baselines are collection artifacts (reported only).
    gate = {"heuristic_priority_current_queue": round(_select_metric(report["baselines"]["heuristic_priority_current_queue"]), 4)}
    if winner != "likes_velocity":
        gate["likes_velocity_fitted"] = round(_select_metric(report["candidates"]["likes_velocity"]), 4)
    promoted = all(w_score > v for v in gate.values())
    report["selected"] = {"feature_set": winner, "selection_score": round(w_score, 4),
                          "baseline_selection_scores": gate, "promoted": promoted}

    s1 = oof[winner][0]
    order = np.argsort(-s1)
    n = len(rows)
    tier = {}
    for rank, idx in enumerate(order):
        tier[idx] = "A_top10" if rank < 0.1 * n else ("B_next20" if rank < 0.3 * n else "C_rest")
    report["tiers"] = {}
    for t in ("A_top10", "B_next20", "C_rest"):
        idxs = [i for i in order if tier[i] == t]
        report["tiers"][t] = {
            "n": len(idxs), "reply_rate_ge1": round(float(np.mean([y1[i] for i in idxs])), 3),
            "reply_rate_ge3": round(float(np.mean([y3[i] for i in idxs])), 3),
            "mean_viewer_replies": round(float(np.mean([rows[i]["viewer_replies"] for i in idxs])), 2),
            "score_range": [round(float(min(s1[i] for i in idxs)), 3), round(float(max(s1[i] for i in idxs)), 3)],
            "examples": [f"{anonymize(rows[i]['text'])} (cat={rows[i]['category']}, likes={rows[i]['likes']}, "
                         f"replies={rows[i]['viewer_replies']})"
                         for i in (idxs[:n_examples] if t != "C_rest" else idxs[-n_examples:])],
        }
    # Per-comment bar: a queued comment must itself be ~2x as likely as an average comment to get a reply
    # (marginal probability, not cumulative precision, so weak comments can't ride on strong ones).
    threshold = round(2.0 * float(ya1.mean()), 4)
    above = s1 >= threshold
    report["queue_threshold"] = {
        "min_score": threshold, "rule": "P(>=1 viewer reply in 72h) >= 2 x overall base rate",
        "cumulative_precision_cut_for_reference": choose_threshold(y1, s1, 0.35),
        "oof_share_of_eligible_passing": round(float(above.mean()), 3),
        "oof_reply_rate_passing": round(float(y1[above].mean()), 3) if above.any() else None,
        "oof_reply_rate_ge3_passing": round(float(y3[above].mean()), 3) if above.any() else None,
        "oof_reply_rate_rejected": round(float(y1[~above].mean()), 3) if (~above).any() else None,
    }

    feats = FEATURE_SETS[winner]
    X = np.array([[r["features"][f] for f in feats] for r in rows])
    lam = best_lam[winner]
    targets = {}
    for tname, y in (("y1", y1), ("y3", y3)):
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1.0
        w, b = fit_logreg((X - mu) / sd, y, lam)
        targets[tname] = {"intercept": round(b, 6), "coef": [round(float(x), 6) for x in w],
                          "mean": [round(float(x), 6) for x in mu], "std": [round(float(x), 6) for x in sd]}
    report["coefficients_y1_standardized"] = sorted(
        ({"feature": k, "std_coef": round(v, 3)} for k, v in zip(feats, targets["y1"]["coef"])),
        key=lambda d: -abs(d["std_coef"]))

    artifact = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": "viewer replies within 72h on own top-level comments (y1: >=1, y3: >=3); comments observed >=72h; clips with page/creator replies excluded",
        "eligible_pool": "low-value comments (praise/slogans, noise, <25 chars) filtered before scoring",
        "feature_set": winner, "features": feats, "lambda": lam, "targets": targets,
        "promoted": promoted, "queue_min_score": threshold,
        "cv_candidates": report["candidates"], "cv_baselines": report["baselines"],
        "tiers_oof": {k: {kk: vv for kk, vv in v.items() if kk != "examples"} for k, v in report["tiers"].items()},
        "n_eligible": len(rows), "n_clips": len(set(groups)),
        "base_rate_ge1_eligible": report["base_rate_ge1_eligible"],
    }
    if write:
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        report["artifact"] = str(artifact_path.name)
    return report


def main() -> int:
    p = argparse.ArgumentParser(description="Train the Prism Reply Target Scorer (clip-grouped CV).")
    p.add_argument("--db", type=Path, default=COMMENTS_DB_PATH)
    p.add_argument("--clip-db", type=Path, default=CLIP_DB_PATH)
    p.add_argument("--no-write", action="store_true", help="Evaluate only; do not overwrite the artifact.")
    p.add_argument("--examples", type=int, default=4)
    p.add_argument("--embeddings", action="store_true",
                   help="Also evaluate frozen Qwen3-4B embedding variants (.venv + GPU; experiment only).")
    args = p.parse_args()
    rep = train(args.db, args.clip_db, write=not args.no_write, n_examples=args.examples, embeddings=args.embeddings)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
