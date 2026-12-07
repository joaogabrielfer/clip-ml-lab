#!/usr/bin/env python3
"""Train & evaluate the Prism Reply Quality Ranker (clip-grouped 5-fold CV, L2 pairwise Bradley-Terry).

Combines two strictly clip-grouped signals (zero leakage; never evaluates on clips seen in training):
  1. Real PT-BR reply outcomes (`data/comments_telemetry.db`, own TikTok + external YouTube Shorts):
     within-video pairs of clean, non-toxic replies with decisive likes gap (`log1p(likes_hi) - log1p(likes_lo) >= 1.0`).
  2. Owner judgments (`data/clip_telemetry.db`, `human_judgments` for `reply_ab`):
     - decisive pairwise preferences (weighted by Prism Judge learned weight x latency),
     - gold owner rewrites (`action='edit'`) paired as preferred over the unedited AI candidates on the same comment,
     - `neither_good` items do not create false positives (they only help via edits / negative examples when paired).

Inference is pure stdlib (weights + scaler in `models/reply_ranker.json`, zero comment text stored).
Promotion gate: promoted only when clip-grouped OOF pairwise accuracy beats the heuristic baseline on BOTH
overall held-out pairs and owner-judgment pairs (when >= 5 owner pairs exist).

Usage:
  python3 scripts/train_reply_ranker.py [--no-write] [--embeddings]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from comments_db import (
    CLIP_DB_PATH,
    COMMENTS_DB_PATH,
    EMOJI_RE,
    LAUGH_RE,
    classify_comment,
    connect,
    fold,
    iso,
    utc_now,
)
from judge_db import export_rows
from judge_weights import CONFIG_PATH, load_config
from storage_guard import PROJECT_ROOT
from telemetry_db import connect_db
from train_reply_target import fit_logreg, group_folds

ARTIFACT_PATH = PROJECT_ROOT / "models" / "reply_ranker.json"
MODEL_VERSION = "prism-reply-ranker-1.0"
LAMBDAS = (0.5, 1.5, 5.0, 15.0)

CASUAL_PTBR_RE = re.compile(
    r"\b(oxe|oxi|u[eé]|n[eé]|pra|t[aá]|aonde|kkk+|p[oô]|mano|a[ií]|hein|viu|cara|tipo|bora|cad[eê]|q|vc|vcs)\b"
)
FORMAL_ROBOTIC_RE = re.compile(
    r"\b(espec[ií]fic[oa]|conclus[aã]o|perspectiva|discutir|menciona\w*|referindo|argumento|"
    r"fornecedores|interessa\w*|reflex[aã]o|relevante|abordar|apresenta\w*|destaca\w*|contexto do v[ií]deo)\b"
)
GENERIC_TEMPLATE_RE = re.compile(
    r"(^onde ele fala isso\b|^qual parte do v[ií]deo voc[eê]|^qual lado voc[eê] acha que ficou|"
    r"^qual n[uú]mero voc[eê] acha|^como voc[eê] chegou [aà] conclus[aã]o|^qual ponto espec[ií]fico|"
    r"^em qual parte do v[ií]deo ele|^qual parte voc[eê] acha que faltou)"
)

REPLY_FEATURES = [
    "len_ideal_bell",
    "log_chars",
    "too_long_gt95",
    "word_count_log",
    "lowercase_start",
    "no_final_period",
    "single_sentence",
    "has_question",
    "specific_question",
    "generic_template",
    "parent_topic_overlap",
    "parrots_parent",
    "casual_ptbr",
    "formal_robotic",
    "has_emoji",
    "has_laughter",
    "prov_x_specific_q",
    "humor_x_banter",
    "question_x_direct",
]


def _content_stems(text: str) -> set[str]:
    from reply_studio import content_words

    return {w[:5] for w in content_words(text)}


def _jaccard(a: str, b: str) -> float:
    sa = set(re.findall(r"\w+", fold(a)))
    sb = set(re.findall(r"\w+", fold(b)))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def extract_reply_features(reply: str, parent: str, parent_category: str | None = None) -> dict[str, float]:
    t = (reply or "").strip()
    p = (parent or "").strip()
    f = fold(t)
    n = len(t)
    words = t.split()
    sents = len([s for s in re.split(r"[.!?]+(?:\s+|$)", t) if s.strip()])
    cat = parent_category or classify_comment(p)["category"]

    p_stems = _content_stems(p)
    r_stems = _content_stems(t)
    overlap = len(p_stems & r_stems) / max(1, min(len(p_stems), len(r_stems))) if (p_stems and r_stems) else 0.0
    jac = _jaccard(t, p)

    has_q = float("?" in t)
    is_generic = float(bool(GENERIC_TEMPLATE_RE.search(f)))
    spec_q = float(has_q > 0 and is_generic == 0 and (overlap > 0 or (len(r_stems) >= 2 and n <= 85)))
    bell = math.exp(-((n - 52.0) / 38.0) ** 2)  # peaks around 30–75 chars
    casual = float(min(3, len(CASUAL_PTBR_RE.findall(t.lower()))))
    robotic = float(min(3, len(FORMAL_ROBOTIC_RE.findall(t.lower()))))
    has_laugh = float(bool(LAUGH_RE.search(f)))
    has_emoji = float(min(2, len(EMOJI_RE.findall(t))))

    return {
        "len_ideal_bell": round(bell, 4),
        "log_chars": math.log1p(n),
        "too_long_gt95": float(n > 95),
        "word_count_log": math.log1p(len(words)),
        "lowercase_start": float(bool(t) and t[0].islower()),
        "no_final_period": float(not t.endswith(".")),
        "single_sentence": float(sents <= 1),
        "has_question": has_q,
        "specific_question": spec_q,
        "generic_template": is_generic,
        "parent_topic_overlap": round(overlap, 4),
        "parrots_parent": round(jac, 4),
        "casual_ptbr": casual,
        "formal_robotic": robotic,
        "has_emoji": has_emoji,
        "has_laughter": has_laugh,
        "prov_x_specific_q": float(cat in ("provocation", "criticism") and spec_q > 0),
        "humor_x_banter": float(cat in ("humor", "side_taking_debate") and has_q == 0),
        "question_x_direct": float(cat == "question" and not is_generic),
    }


def score_reply_features(feats: dict[str, float], artifact: dict[str, Any]) -> float:
    z = float(artifact.get("intercept", 0.0))
    for name, mu, sd, w in zip(artifact["features"], artifact["mean"], artifact["std"], artifact["coef"]):
        z += float(w) * ((float(feats.get(name, 0.0)) - float(mu)) / (float(sd) or 1.0))
    return round(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z)))), 4)


def load_engagement_pairs(comments_db: Path = COMMENTS_DB_PATH, max_pairs_per_video: int = 30) -> list[dict[str, Any]]:
    """Within-video pairs of clean PT-BR replies with decisive likes gap (`log1p diff >= 1.0`)."""
    if not comments_db.exists():
        return []
    conn = connect(comments_db)
    rows = conn.execute(
        """
        SELECT r.comment_id, r.source_type, r.clip_id, r.remote_id, r.text AS reply, r.likes,
               p.text AS parent, p.category AS parent_cat
        FROM comments r
        JOIN comments p ON p.comment_id = r.parent_comment_id
        WHERE r.parent_comment_id IS NOT NULL
          AND length(trim(r.text)) BETWEEN 15 AND 150
          AND r.is_toxic = 0 AND p.is_toxic = 0
        """
    ).fetchall()
    conn.close()
    by_vid: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        d = dict(r)
        key = d["clip_id"] or d["remote_id"] or "unknown"
        by_vid.setdefault(key, []).append(d)

    pairs: list[dict[str, Any]] = []
    for vid, lst in sorted(by_vid.items()):
        hi = [x for x in lst if (x["likes"] or 0) >= 2]
        lo = [x for x in lst if (x["likes"] or 0) == 0]
        if not hi or not lo:
            continue
        hi.sort(key=lambda x: -(x["likes"] or 0))
        lo.sort(key=lambda x: hashlib.sha1(x["comment_id"].encode()).hexdigest())
        made = 0
        for a in hi:
            for b in lo:
                gap = math.log1p(a["likes"] or 0) - math.log1p(b["likes"] or 0)
                if gap < 1.0:
                    continue
                # Deterministic side orientation so labels are balanced 50/50
                flip = int(hashlib.sha1(f"{a['comment_id']}|{b['comment_id']}".encode()).hexdigest()[:2], 16) % 2
                ra, rb = (b, a) if flip else (a, b)
                y = 0.0 if flip else 1.0
                pairs.append({
                    "source": f"engagement_{ra['source_type']}",
                    "group_key": vid,
                    "parent_a": ra["parent"], "reply_a": ra["reply"], "cat_a": ra["parent_cat"],
                    "parent_b": rb["parent"], "reply_b": rb["reply"], "cat_b": rb["parent_cat"],
                    "y": y,
                    "weight": min(1.5, 0.4 + 0.25 * gap),
                })
                made += 1
                if made >= max_pairs_per_video:
                    break
            if made >= max_pairs_per_video:
                break
    return pairs


def load_owner_pairs(clip_db: Path = CLIP_DB_PATH, comments_db: Path = COMMENTS_DB_PATH) -> list[dict[str, Any]]:
    """Owner reply_ab preferences + gold edits paired against the rejected AI candidates on the same comment."""
    if not clip_db.exists():
        return []
    conn = connect_db(clip_db)
    cfg = load_config(CONFIG_PATH)
    rows = export_rows(conn, cfg, "reply_ab")
    conn.close()
    ctexts: dict[str, tuple[str, str]] = {}
    if comments_db.exists():
        cc = connect(comments_db)
        for r in cc.execute("SELECT comment_id, text, category FROM comments"):
            ctexts[r["comment_id"]] = (r["text"], r["category"])
        cc.close()

    pairs: list[dict[str, Any]] = []
    for r in rows:
        ref = r.get("ref") or {}
        cid = ref.get("comment_id")
        parent, cat = ctexts.get(cid, ("", None))
        texts = ref.get("texts") or {}
        w = float(r.get("weight") or 1.0)
        if w <= 0:
            continue
        grp = r.get("group_key") or ref.get("clip_id") or cid or "owner"
        if r["action"] == "judged" and r.get("choice") in ("a", "b") and texts.get("a") and texts.get("b"):
            pairs.append({
                "source": "owner_pref",
                "group_key": grp,
                "parent_a": parent, "reply_a": texts["a"], "cat_a": cat,
                "parent_b": parent, "reply_b": texts["b"], "cat_b": cat,
                "y": 1.0 if r["choice"] == "a" else 0.0,
                "weight": w * 2.5,  # owner preference on our exact task weighs more than generic viewer likes
            })
        elif r["action"] == "edit" and (r.get("edited_text") or "").strip():
            gold = r["edited_text"].strip()
            for side in ("a", "b"):
                cand = (texts.get(side) or "").strip()
                if not cand or fold(cand) == fold(gold):
                    continue
                flip = int(hashlib.sha1(f"{r['judgment_id']}|{side}".encode()).hexdigest()[:2], 16) % 2
                ra, rb = (cand, gold) if flip else (gold, cand)
                y = 0.0 if flip else 1.0
                pairs.append({
                    "source": "owner_edit",
                    "group_key": grp,
                    "parent_a": parent, "reply_a": ra, "cat_a": cat,
                    "parent_b": parent, "reply_b": rb, "cat_b": cat,
                    "y": y,
                    "weight": w * 3.5,  # gold rewrite is strongest clean signal
                })
    return pairs


def _fit_weighted_logreg(X: np.ndarray, y: np.ndarray, sample_w: np.ndarray, lam: float, iters: int = 60) -> tuple[np.ndarray, float]:
    """L2-penalized weighted Bradley-Terry logistic regression (symmetric pairwise difference -> zero intercept)."""
    _n, d = X.shape
    w = np.zeros(d)
    pen = np.full(d, lam)
    sw = sample_w / max(1e-9, float(sample_w.mean()))
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (sw * (p - y)) + pen * w
        H = (X * (sw * p * (1 - p))[:, None]).T @ X + np.diag(pen + 1e-9)
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return w, 0.0


def _pair_matrix(pairs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = []
    for p in pairs:
        fa = extract_reply_features(p["reply_a"], p["parent_a"], p["cat_a"])
        fb = extract_reply_features(p["reply_b"], p["parent_b"], p["cat_b"])
        rows.append([fa[k] - fb[k] for k in REPLY_FEATURES])
    X = np.array(rows, dtype=float)
    y = np.array([p["y"] for p in pairs], dtype=float)
    w = np.array([p["weight"] for p in pairs], dtype=float)
    return X, y, w


def _heuristic_pair_acc(pairs: list[dict[str, Any]]) -> float | None:
    from reply_studio import heuristic_score

    if not pairs:
        return None
    hits = 0.0
    for p in pairs:
        sa = heuristic_score(p["reply_a"], "concrete_question" if "?" in p["reply_a"] else "light_banter", "", p["parent_a"], p["cat_a"])
        sb = heuristic_score(p["reply_b"], "concrete_question" if "?" in p["reply_b"] else "light_banter", "", p["parent_b"], p["cat_b"])
        if sa == sb:
            hits += 0.5
        elif (sa > sb) == (p["y"] == 1.0):
            hits += 1.0
    return round(hits / len(pairs), 4)


def train(
    comments_db: Path = COMMENTS_DB_PATH,
    clip_db: Path = CLIP_DB_PATH,
    write: bool = True,
    artifact_path: Path = ARTIFACT_PATH,
) -> dict[str, Any]:
    eng_pairs = load_engagement_pairs(comments_db)
    owner_pairs = load_owner_pairs(clip_db, comments_db)
    all_pairs = eng_pairs + owner_pairs
    if len(all_pairs) < 20:
        return {"status": "insufficient_data", "n_pairs": len(all_pairs)}

    X, y, w = _pair_matrix(all_pairs)
    groups = [p["group_key"] for p in all_pairs]
    folds = group_folds(groups, k=5)
    is_owner = np.array([p["source"].startswith("owner_") for p in all_pairs], dtype=bool)
    is_eng = ~is_owner

    best_lam, best_score, best_oof = LAMBDAS[0], -1.0, np.zeros(len(y))
    for lam in LAMBDAS:
        oof = np.zeros(len(y))
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            sd = np.sqrt(np.mean(X[tr] ** 2, axis=0))
            sd[sd == 0] = 1.0
            coef, b = _fit_weighted_logreg(X[tr] / sd, y[tr], w[tr], lam)
            oof[te] = 1.0 / (1.0 + np.exp(-np.clip((X[te] / sd) @ coef + b, -30, 30)))
        eng_acc = float(np.mean((oof[is_eng] >= 0.5) == (y[is_eng] == 1.0))) if is_eng.any() else 0.5
        own_acc = float(np.mean((oof[is_owner] >= 0.5) == (y[is_owner] == 1.0))) if is_owner.any() else eng_acc
        combo = 0.5 * eng_acc + 0.5 * own_acc
        if combo > best_score:
            best_score, best_lam, best_oof = combo, lam, oof

    oof_all_acc = round(float(np.mean((best_oof >= 0.5) == (y == 1.0))), 4)
    oof_eng_acc = round(float(np.mean((best_oof[is_eng] >= 0.5) == (y[is_eng] == 1.0))), 4) if is_eng.any() else None
    oof_own_acc = round(float(np.mean((best_oof[is_owner] >= 0.5) == (y[is_owner] == 1.0))), 4) if is_owner.any() else None

    base_all = _heuristic_pair_acc(all_pairs)
    base_eng = _heuristic_pair_acc(eng_pairs)
    base_own = _heuristic_pair_acc(owner_pairs)

    promoted = bool(
        oof_all_acc > (base_all or 0.5)
        and (oof_eng_acc is None or oof_eng_acc >= (base_eng or 0.5))
        and (len(owner_pairs) < 5 or (oof_own_acc is not None and oof_own_acc >= (base_own or 0.5)))
    )

    # Fit final model on all pairs (using single-reply feature std for inference scaling)
    single_rows = []
    for p in all_pairs:
        fa = extract_reply_features(p["reply_a"], p["parent_a"], p["cat_a"])
        fb = extract_reply_features(p["reply_b"], p["parent_b"], p["cat_b"])
        single_rows.append([fa[k] for k in REPLY_FEATURES])
        single_rows.append([fb[k] for k in REPLY_FEATURES])
    S = np.array(single_rows, dtype=float)
    mu_s = S.mean(axis=0)
    sd_s = S.std(axis=0)
    sd_s[sd_s == 0] = 1.0
    # Pairwise difference on standardized single-reply features: (fa - mu)/sd - (fb - mu)/sd = (fa - fb)/sd
    coef, intercept = _fit_weighted_logreg(X / sd_s, y, w, best_lam)

    artifact = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": iso(utc_now()),
        "promoted": promoted,
        "l2_lambda": best_lam,
        "features": REPLY_FEATURES,
        "mean": [round(float(x), 6) for x in mu_s],
        "std": [round(float(x), 6) for x in sd_s],
        "coef": [round(float(x), 6) for x in coef],
        "intercept": round(float(intercept), 6),
        "metrics": {
            "n_pairs_total": len(all_pairs),
            "n_pairs_engagement": len(eng_pairs),
            "n_pairs_owner": len(owner_pairs),
            "n_groups": len(set(groups)),
            "oof_acc_all": oof_all_acc,
            "oof_acc_engagement": oof_eng_acc,
            "oof_acc_owner": oof_own_acc,
            "baseline_heuristic_all": base_all,
            "baseline_heuristic_engagement": base_eng,
            "baseline_heuristic_owner": base_own,
        },
        "top_weights": sorted(
            [{"feature": f, "coef": round(float(c), 4)} for f, c in zip(REPLY_FEATURES, coef)],
            key=lambda x: -abs(x["coef"]),
        ),
    }
    if write:
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return artifact


def main() -> int:
    p = argparse.ArgumentParser(description="Train clip-grouped Prism Reply Quality Ranker (stdlib-only artifact).")
    p.add_argument("--db", type=Path, default=COMMENTS_DB_PATH)
    p.add_argument("--clip-db", type=Path, default=CLIP_DB_PATH)
    p.add_argument("--out", type=Path, default=ARTIFACT_PATH)
    p.add_argument("--no-write", action="store_true")
    args = p.parse_args()
    res = train(args.db, args.clip_db, write=not args.no_write, artifact_path=args.out)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
