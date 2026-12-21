#!/usr/bin/env python3
"""PrismBench 1.0 — Frontier-Lab Unified Evaluation Harness & Leaderboard Generator.

Standardizes evaluation across the entire `Prism` model family under a single leak-free,
reproducible, contamination-locked protocol inspired by:
  - EVQA-SnapUGC (ICCV 2025 VQualA): composite `0.6 * SROCC + 0.4 * PLCC`
  - RewardBench 2 & PPE: stratified multi-slice accuracy, Brier & Expected Calibration Error (ECE)
  - KuaiRand & SMPD-Video: within-channel intra-duration-bucket contrast & longitudinal 1d/1w grading
  - PMDC & SURE: inter-model disagreement analysis for Prism Judge active learning

Six Canonical Tracks:
  1. `own_5fold_cv`             — Source-episode-grouped 5-Fold CV on mature primary-channel clips
  2. `own_blind_temporal`       — Untouched newest 25% source-disjoint temporal hold-out
  3. `unseen_external_creators` — Channel-disjoint held-out creators (>=3.2x & >=10x contrast)
  4. `prospective_live`         — Real pre-publication predictions graded at 1d (>=24h) & 1w (>=168h)
  5. `ecosystem_health`         — Prism Reply, Prism Cutter, Prism Quill & Prism Judge telemetry
  6. `ops_and_safety`           — Registry integrity, zero-media compliance, dataset SHA-256 manifest

Outputs (strictly sterilized — zero raw titles, handles, or personal paths):
  - `data/prismbench_manifest.json`       (local SHA-256 dataset & split fingerprint, gitignored)
  - `models/prismbench_leaderboard.json`  (tracked aggregate leaderboard + promotion-gate verdict)
  - `REPORTS/prismbench-leaderboard.md`   (tracked Markdown leaderboard synced on every run)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from storage_guard import PROJECT_ROOT, purge_forbidden_media
from train_ranker_v1 import (
    CORE_HOOK_8 as CORE_STYLOMETRY_8,
    FoldFeaturizer,
    build_view_pairs,
    fit_pairwise_logreg_l2,
    make_group_kfolds,
    ndcg_at_k,
    spearman_rho,
)
from train_ranker_v2 import V2_COMMENT_SPARK_11, build_composite_pairs

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "REPORTS"

MANIFEST_PATH = DATA_DIR / "prismbench_manifest.json"
LEADERBOARD_JSON = MODELS_DIR / "prismbench_leaderboard.json"
LEADERBOARD_MD = REPORTS_DIR / "prismbench-leaderboard.md"

BENCHMARK_VERSION = "PrismBench 2.1"

MODEL_VERSION_ALIASES = {
    "v2.0_fused_qwen3_4b_probe": "lume-farol-2.0",
    "prism-oracle-2.0": "lume-farol-2.0",
    "prism-oracle-2.1": "lume-farol-2.1",
    "prism-oracle-2.1-candidate": "lume-farol-2.1",
    "ranker_v2.2": "lume-bateia-1.2",
    "ranker_v2": "lume-bateia-1.2",
    "prism-sieve-1.2": "lume-bateia-1.2",
    "ranker_v1": "lume-bateia-1.0",
    "prism-sieve-1.0": "lume-bateia-1.0",
    "phase3_zeroshot_logit_qwen25_3b": "lume-quilate-1.0",
    "judge_v3_zeroshot": "lume-quilate-1.0",
    "prism-duel-1.0": "lume-quilate-1.0",
    "phase3_qlora_v1": "lume-quilate-1.0-qlora",
    "prism-duel-1.0-qlora": "lume-quilate-1.0-qlora",
}


# ---------------------------------------------------------------------------
# Pure statistical & calibration primitives (unit-tested in test_prism_bench)
# ---------------------------------------------------------------------------

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def pearson_r(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if len(y_true) < 3:
        return None
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_score, dtype=np.float64)
    yt = yt - yt.mean()
    ys = ys - ys.mean()
    denom = float(np.sqrt(np.sum(yt * yt) * np.sum(ys * ys)))
    if denom <= 1e-12:
        return 0.0
    return round(float(np.sum(yt * ys) / denom), 4)


def evqa_composite(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float | None]:
    """ICCV 2025 EVQA-SnapUGC standard score: 0.6 * SROCC + 0.4 * PLCC."""
    srocc = spearman_rho(np.asarray(y_true, dtype=np.float64), np.asarray(y_score, dtype=np.float64))
    plcc = pearson_r(np.asarray(y_true, dtype=np.float64), np.asarray(y_score, dtype=np.float64))
    comp = round(0.6 * srocc + 0.4 * plcc, 4) if (srocc is not None and plcc is not None) else None
    return {
        "srocc": round(float(srocc), 4) if srocc is not None else None,
        "plcc": plcc,
        "evqa_composite": comp,
    }


def brier_score(probs: list[float], labels: list[int]) -> float | None:
    if not probs or len(probs) != len(labels):
        return None
    return round(sum((float(p) - float(y)) ** 2 for p, y in zip(probs, labels)) / len(probs), 4)


def expected_calibration_error(probs: list[float], labels: list[int], n_bins: int = 10) -> float | None:
    """Standard equal-width Expected Calibration Error (ECE) over [0, 1]."""
    n = len(probs)
    if n == 0 or n != len(labels):
        return None
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idxs:
            continue
        avg_conf = sum(probs[i] for i in idxs) / len(idxs)
        avg_acc = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return round(float(ece), 4)


def bootstrap_ci(flags: list[float], n_boot: int = 1000, seed: int = 42) -> list[float] | None:
    if len(flags) < 10:
        return None
    rng = random.Random(seed)
    n = len(flags)
    vals = sorted(sum(flags[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(vals[int(0.025 * n_boot)], 4), round(vals[int(0.975 * n_boot)], 4)]


def cluster_bootstrap_ci(
    flags: list[float],
    cluster_ids: list[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> list[float] | None:
    """Episode-cluster bootstrap resampling independent source groups instead of correlated pairs."""
    if len(flags) < 10 or len(flags) != len(cluster_ids):
        return bootstrap_ci(flags, n_boot=n_boot, seed=seed)
    sums: dict[str, float] = defaultdict(float)
    cnts: dict[str, int] = defaultdict(int)
    for f, cid in zip(flags, cluster_ids):
        sums[cid] += float(f)
        cnts[cid] += 1
    clusters = [(sums[k], cnts[k]) for k in sorted(sums.keys())]
    if len(clusters) < 5:
        return bootstrap_ci(flags, n_boot=n_boot, seed=seed)
    m = len(clusters)
    rng = random.Random(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        num = 0.0
        den = 0
        for _ in range(m):
            s, c = clusters[rng.randrange(m)]
            num += s
            den += c
        if den > 0:
            vals.append(num / den)
    if len(vals) < 10:
        return None
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals))], 4)]


def compute_topk_selection_yield(
    views: list[float] | np.ndarray,
    scores: list[float] | np.ndarray,
    top_frac: float = 0.20,
) -> dict[str, Any]:
    """Decision-level Top-K slate metrics: NDCG@5, Top-20% median view lift & breakout recall."""
    n = len(views)
    if n < 5 or n != len(scores):
        return {
            "n_clips": n,
            "ndcg_5": None,
            "top20_k": 0,
            "top20_median_views": None,
            "all_median_views": None,
            "top20_median_view_lift": None,
            "breakout_recall_3k_top20": None,
            "breakout_recall_10k_top20": None,
        }
    v_arr = np.asarray(views, dtype=np.float64)
    s_arr = np.asarray(scores, dtype=np.float64)
    log_v = np.log1p(np.maximum(v_arr, 0.0))
    k = max(1, int(math.ceil(n * top_frac)))
    top_idx = np.argsort(-s_arr)[:k]
    all_med = float(np.median(v_arr))
    top_med = float(np.median(v_arr[top_idx]))
    lift = round(top_med / max(all_med, 1.0), 3)

    hits_3k = int(np.sum(v_arr >= 3000.0))
    hits_10k = int(np.sum(v_arr >= 10000.0))
    rec_3k = round(float(np.sum(v_arr[top_idx] >= 3000.0)) / hits_3k, 4) if hits_3k > 0 else None
    rec_10k = round(float(np.sum(v_arr[top_idx] >= 10000.0)) / hits_10k, 4) if hits_10k > 0 else None

    return {
        "n_clips": n,
        "ndcg_5": ndcg_at_k(log_v, s_arr, k=min(5, n)),
        "top20_k": k,
        "top20_median_views": int(round(top_med)),
        "all_median_views": int(round(all_med)),
        "top20_median_view_lift": lift,
        "breakout_recall_3k_top20": rec_3k,
        "breakout_recall_10k_top20": rec_10k,
    }


def compute_aurc(confidences: list[float], errors: list[float]) -> float | None:
    """Area Under Risk-Coverage Curve (lower is better; 0.0 = perfect selective routing)."""
    n = len(confidences)
    if n < 5 or n != len(errors):
        return None
    order = sorted(range(n), key=lambda i: confidences[i], reverse=True)
    cum_err = 0.0
    risks: list[float] = []
    for rank, idx in enumerate(order, start=1):
        cum_err += float(errors[idx])
        risks.append(cum_err / rank)
    return round(sum(risks) / n, 4)


def compute_conformal_metrics(
    y_true: np.ndarray | None = None,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
    nominal_coverage: float = 0.85,
) -> dict[str, Any]:
    if y_true is None or lower is None or upper is None or len(y_true) < 5:
        return {
            "emitted": False,
            "nominal_coverage": nominal_coverage,
            "empirical_coverage": None,
            "mean_width": None,
        }
    yt = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    covered = (yt >= lo) & (yt <= hi)
    return {
        "emitted": True,
        "nominal_coverage": nominal_coverage,
        "empirical_coverage": round(float(np.mean(covered)), 4),
        "mean_width": round(float(np.mean(hi - lo)), 4),
    }


def concordance_index(y_time: np.ndarray, y_score: np.ndarray) -> float | None:
    """Harrell's C-index (for uncensored survival / avg_watch_sec vs predicted score)."""
    n = len(y_time)
    if n < 5 or n != len(y_score):
        return None
    concordant = 0.0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            ti, tj = float(y_time[i]), float(y_time[j])
            if abs(ti - tj) <= 1e-6:
                continue
            total += 1
            si, sj = float(y_score[i]), float(y_score[j])
            if (ti > tj and si > sj) or (tj > ti and sj > si):
                concordant += 1.0
            elif abs(si - sj) <= 1e-9:
                concordant += 0.5
    return round(concordant / total, 4) if total > 0 else None


def fit_temperature_scale(diffs: np.ndarray, labels: np.ndarray) -> float:
    """Fits positive scalar temperature/slope beta for P = sigmoid(beta * diff) minimizing log-loss."""
    if len(diffs) < 10:
        return 1.0
    best_beta = 1.0
    best_loss = float("inf")
    d = np.asarray(diffs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    std = float(np.std(d))
    base_scale = 1.0 / std if std > 1e-8 else 1.0
    for mult in (0.15, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        beta = base_scale * mult
        p = np.clip(sigmoid(beta * d), 1e-6, 1.0 - 1e-6)
        loss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        if loss < best_loss:
            best_loss = loss
            best_beta = beta
    return float(best_beta)


def assert_zero_leakage(
    train_ids: set[str],
    test_ids: set[str],
    train_sources: set[str],
    test_sources: set[str],
) -> dict[str, int]:
    id_overlap = len(train_ids & test_ids)
    src_overlap = len(train_sources & test_sources)
    if id_overlap > 0 or src_overlap > 0:
        raise AssertionError(f"DATA LEAKAGE DETECTED: id_overlap={id_overlap}, source_overlap={src_overlap}")
    return {"id_overlap": id_overlap, "source_overlap": src_overlap}


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _source_key(r: dict[str, Any]) -> str:
    src = r.get("source") or {}
    return str(src.get("source_group") or src.get("source_id") or r.get("clip_id"))


def _canonical_model_id(raw: str | None) -> str:
    s = str(raw or "unknown").strip()
    return MODEL_VERSION_ALIASES.get(s, s)


# ---------------------------------------------------------------------------
# Unified pairwise evaluation helper (symmetric A/B calibration + EVQA score)
# ---------------------------------------------------------------------------

def evaluate_model_scores(
    records: list[dict[str, Any]],
    scores: np.ndarray,
    *,
    temp_beta: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    pairs = build_view_pairs(records, min_margin=1.10)
    rng = random.Random(seed)
    if temp_beta is None:
        std = float(np.std(scores)) if len(scores) > 1 else 1.0
        temp_beta = 0.75 / std if std > 1e-8 else 1.0

    # Symmetric randomized A/B sign assignment so ECE/Brier measure both classes [0, 1]
    def _bucket_stats(sub_pairs: list[tuple[int, int, float, str]]) -> dict[str, Any]:
        if not sub_pairs:
            return {"n_pairs": 0}
        flags: list[float] = []
        probs: list[float] = []
        labels: list[int] = []
        clusters: list[str] = []
        confs: list[float] = []
        for hi, lo, _, _ in sub_pairs:
            diff = float(scores[hi] - scores[lo])
            flip = rng.random() < 0.5
            if flip:
                p_a = float(sigmoid(np.array([-diff * temp_beta]))[0])
                y = 0
                ok = 1.0 if diff > 0 else (0.5 if diff == 0 else 0.0)
            else:
                p_a = float(sigmoid(np.array([diff * temp_beta]))[0])
                y = 1
                ok = 1.0 if diff > 0 else (0.5 if diff == 0 else 0.0)
            flags.append(ok)
            probs.append(p_a)
            labels.append(y)
            confs.append(abs(p_a - 0.5))
            # Cluster by lexicographically sorted episode pair so same-episode pairs resample together
            sa_id = _source_key(records[hi])
            sb_id = _source_key(records[lo])
            clusters.append(f"{min(sa_id, sb_id)}||{max(sa_id, sb_id)}")
        errs = [1.0 - f for f in flags]
        # Exploit slice = top 50% highest-confidence pairs
        med_conf = float(np.median(confs)) if confs else 0.0
        exp_flags = [f for f, c in zip(flags, confs) if c >= med_conf]
        return {
            "n_pairs": len(sub_pairs),
            "pairwise_acc": round(sum(flags) / len(flags), 4),
            "ci95": cluster_bootstrap_ci(flags, clusters, seed=seed),
            "ci95_pair_naive": bootstrap_ci(flags, seed=seed),
            "brier": brier_score(probs, labels),
            "ece": expected_calibration_error(probs, labels),
            "aurc": compute_aurc(confs, errs),
            "exploit_slice_acc": round(sum(exp_flags) / len(exp_flags), 4) if exp_flags else None,
        }

    lt60_pairs = [p for p in pairs if p[3] in ("lt_35s", "35s_59s")]
    ge60_pairs = [p for p in pairs if p[3] in ("60s_90s", "gt_90s")]

    y_log_views = np.array([float((r.get("norm_metrics") or {}).get("log1p_views") or 0.0) for r in records], dtype=np.float64)
    y_views_raw = np.array([float((r.get("latest_metrics") or {}).get("views") or 0.0) for r in records], dtype=np.float64)
    y_comments = np.array([float((r.get("latest_metrics") or {}).get("comments") or 0.0) for r in records], dtype=np.float64)
    topk_yield = compute_topk_selection_yield(y_views_raw, scores, top_frac=0.20)

    lt60_idx = [i for i, r in enumerate(records) if ((r.get("production") or {}).get("duration_bucket") or r.get("duration_bucket")) in ("lt_35s", "35s_59s")]
    ge60_idx = [i for i, r in enumerate(records) if ((r.get("production") or {}).get("duration_bucket") or r.get("duration_bucket")) in ("60s_90s", "gt_90s")]

    evqa_all = evqa_composite(y_log_views, scores)
    evqa_ge60 = evqa_composite(y_log_views[ge60_idx], scores[ge60_idx]) if len(ge60_idx) >= 3 else {"srocc": None, "plcc": None, "evqa_composite": None}
    rho_comments = spearman_rho(y_comments, scores)

    # Tier A/B/C OOF lift
    p40, p70 = float(np.percentile(scores, 40)), float(np.percentile(scores, 70))
    tiers: dict[str, Any] = {}
    for tname in ("A", "B", "C"):
        idxs = [
            i for i, s in enumerate(scores)
            if (tname == "A" and s >= p70) or (tname == "B" and p40 <= s < p70) or (tname == "C" and s < p40)
        ]
        vs = [int((records[i].get("latest_metrics") or {}).get("views") or 0) for i in idxs]
        cs = [int((records[i].get("latest_metrics") or {}).get("comments") or 0) for i in idxs]
        tiers[tname] = {
            "n_clips": len(idxs),
            "median_views": int(np.median(vs)) if vs else 0,
            "mean_views": int(round(float(np.mean(vs)))) if vs else 0,
            "mean_comments": round(float(np.mean(cs)), 1) if cs else 0.0,
            "hit_rate_ge_1k": round(sum(1 for v in vs if v >= 1000) / max(len(vs), 1), 4),
        }
    ab_views = [int((records[i].get("latest_metrics") or {}).get("views") or 0) for i, s in enumerate(scores) if s >= p40]
    c_views = [int((records[i].get("latest_metrics") or {}).get("views") or 0) for i, s in enumerate(scores) if s < p40]
    tier_ab_vs_c_lift = round((sum(ab_views) / max(len(ab_views), 1)) / max(sum(c_views) / max(len(c_views), 1), 1.0), 2)

    return {
        "n_clips": len(records),
        "n_lt60": len(lt60_idx),
        "n_ge60": len(ge60_idx),
        "overall": _bucket_stats(pairs),
        "lt_60s": {
            **_bucket_stats(lt60_pairs),
            "ndcg_10": ndcg_at_k(y_log_views[lt60_idx], scores[lt60_idx], k=10) if lt60_idx else None,
        },
        "ge_60s": {
            **_bucket_stats(ge60_pairs),
            "ndcg_10": ndcg_at_k(y_log_views[ge60_idx], scores[ge60_idx], k=10) if ge60_idx else None,
            **evqa_ge60,
        },
        "evqa_all": evqa_all,
        "spearman_comments": round(float(rho_comments), 4) if rho_comments is not None else None,
        "tier_ab_vs_c_view_lift": tier_ab_vs_c_lift,
        "topk_yield": topk_yield,
        "tiers": tiers,
    }


# ---------------------------------------------------------------------------
# Frozen embedding fold featurizer (strictly inside-fold PCA + z-scaling)
# ---------------------------------------------------------------------------

class InsideFoldProbeFeaturizer:
    def __init__(self, pca_k: int, use_sty: bool, use_emb: bool):
        self.pca_k = pca_k
        self.use_sty = use_sty
        self.use_emb = use_emb
        self.emb_mean: np.ndarray | None = None
        self.pca_comp: np.ndarray | None = None
        self.medians: np.ndarray | None = None
        self.means: np.ndarray | None = None
        self.stds: np.ndarray | None = None

    def _sty_mat(self, recs: list[dict[str, Any]]) -> np.ndarray:
        m = np.zeros((len(recs), len(V2_COMMENT_SPARK_11)), dtype=np.float64)
        for i, r in enumerate(recs):
            st = r.get("stylometry") or {}
            for j, fn in enumerate(V2_COMMENT_SPARK_11):
                v = st.get(fn)
                m[i, j] = np.nan if v is None else float(v)
        return m

    def fit(self, recs: list[dict[str, Any]], emb_map: dict[str, np.ndarray]) -> "InsideFoldProbeFeaturizer":
        parts = []
        if self.use_sty:
            s = self._sty_mat(recs)
            med = np.nanmedian(s, axis=0)
            self.medians = np.where(np.isnan(med), 0.0, med)
            for j in range(s.shape[1]):
                s[:, j] = np.where(np.isnan(s[:, j]), self.medians[j], s[:, j])
            parts.append(s)
        if self.use_emb and self.pca_k > 0:
            E = np.stack([emb_map[str(r["clip_id"])] for r in recs], axis=0).astype(np.float64)
            self.emb_mean = E.mean(axis=0)
            Ec = E - self.emb_mean
            _, _, vt = np.linalg.svd(Ec, full_matrices=False)
            self.pca_comp = vt[: min(self.pca_k, vt.shape[0])]
            parts.append(Ec @ self.pca_comp.T)
        X = np.hstack(parts)
        self.means = X.mean(axis=0)
        self.stds = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
        return self

    def transform(self, recs: list[dict[str, Any]], emb_map: dict[str, np.ndarray]) -> np.ndarray:
        parts = []
        if self.use_sty:
            s = self._sty_mat(recs)
            for j in range(s.shape[1]):
                s[:, j] = np.where(np.isnan(s[:, j]), self.medians[j], s[:, j])
            parts.append(s)
        if self.use_emb and self.pca_k > 0:
            E = np.stack([emb_map[str(r["clip_id"])] for r in recs], axis=0).astype(np.float64)
            parts.append((E - self.emb_mean) @ self.pca_comp.T)
        X = np.hstack(parts)
        return (X - self.means) / self.stds


def _fit_and_score_pairs(X: np.ndarray, pairs: list[tuple[int, int, float]], l2_reg: float) -> np.ndarray:
    if not pairs:
        return np.zeros(X.shape[1], dtype=np.float64)
    diffs = np.array([X[hi] - X[lo] for hi, lo, _ in pairs], dtype=np.float64)
    sw = np.array([max(float(w), 1e-3) for _, _, w in pairs], dtype=np.float64)
    return fit_pairwise_logreg_l2(diffs, sw, l2_reg=l2_reg)


def _load_own_mature() -> list[dict[str, Any]]:
    rows = _load_jsonl(DATA_DIR / "own_channel.jsonl")
    out = []
    for r in rows:
        lm = r.get("latest_metrics") or {}
        tr = ((r.get("text") or {}).get("transcript") or "").strip()
        if not tr or r.get("metrics_status") != "observed" or lm.get("views") is None:
            continue
        if lm.get("is_mature") is True or float(lm.get("age_hours_at_obs") or 0.0) >= 24.0:
            r = dict(r)
            r.setdefault("source", {})
            r["source"]["source_group"] = _source_key(r)
            r["duration_sec"] = float((r.get("production") or {}).get("duration_sec") or 0.0)
            r["duration_bucket"] = (r.get("production") or {}).get("duration_bucket") or "unknown"
            out.append(r)
    return out


def _load_external_transcribed() -> list[dict[str, Any]]:
    out = []
    for fn, plat in (("viral_public.jsonl", "youtube_pt"), ("viral_tiktok_public.jsonl", "tiktok_public"), ("viral_en_public.jsonl", "youtube_en")):
        for r in _load_jsonl(DATA_DIR / fn):
            tr = ((r.get("text") or {}).get("transcript") or "").strip()
            m = r.get("metrics") or {}
            views = int(m.get("views") or 0)
            if len(tr.split()) < 12 or views <= 0:
                continue
            ch = str(r.get("channel_handle") or r.get("channel") or r.get("uploader_id") or "").strip().lower()
            if not ch:
                continue
            r = dict(r)
            r["_channel"] = f"{plat}::{ch}"
            r["_views"] = views
            r["_comments"] = int(m.get("comments") or 0)
            r["_lang"] = ((r.get("text") or {}).get("language") or "pt")[:2].lower()
            out.append(r)
    return out


def _build_ext_pairs(ext_recs: list[dict[str, Any]], min_ratio: float, max_per_ch: int = 35, seed: int = 42) -> list[tuple[int, int, float]]:
    rng = random.Random(seed)
    by_cb: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, r in enumerate(ext_recs):
        by_cb[(r["_channel"], str(r.get("duration_bucket") or "unknown"))].append(idx)
    by_ch: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for (ch, _), idxs in by_cb.items():
        if len(idxs) < 2:
            continue
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                a, b = idxs[i], idxs[j]
                hi, lo = (a, b) if ext_recs[a]["_views"] >= ext_recs[b]["_views"] else (b, a)
                if ext_recs[hi]["_views"] < max(ext_recs[lo]["_views"], 1) * min_ratio:
                    continue
                t_hi = math.log1p(ext_recs[hi]["_views"]) + 0.20 * math.log1p(ext_recs[hi]["_comments"])
                t_lo = math.log1p(ext_recs[lo]["_views"]) + 0.20 * math.log1p(ext_recs[lo]["_comments"])
                if t_hi > t_lo + 0.5:
                    by_ch[ch].append((hi, lo, min(3.0, t_hi - t_lo)))
    out = []
    for ch, plist in sorted(by_ch.items()):
        rng.shuffle(plist)
        out.extend(plist[:max_per_ch])
    return out


# ---------------------------------------------------------------------------
# Track 2B (Walk-Forward Splits) & Track 2C (Studio Retention Multi-Objective)
# ---------------------------------------------------------------------------

def make_walk_forward_splits(
    records: list[dict[str, Any]],
    n_windows: int = 3,
    min_train_frac: float = 0.50,
) -> list[dict[str, Any]]:
    """Builds expanding-window chronological, strictly source-disjoint temporal CV splits."""
    ordered = sorted(records, key=lambda r: str(r.get("published_at") or ""))
    n = len(ordered)
    if n < 30 or n_windows < 1:
        return []
    start_idx = int(n * min_train_frac)
    step = max(1, (n - start_idx) // n_windows)
    splits: list[dict[str, Any]] = []
    for w in range(n_windows):
        va_lo = start_idx + w * step
        va_hi = n if w == n_windows - 1 else min(n, va_lo + step)
        if va_hi - va_lo < 5:
            continue
        va = ordered[va_lo:va_hi]
        va_src = {_source_key(r) for r in va}
        tr = [r for r in ordered[:va_lo] if _source_key(r) not in va_src]
        if len(tr) < 15:
            continue
        lc = assert_zero_leakage(
            {str(r["clip_id"]) for r in tr},
            {str(r["clip_id"]) for r in va},
            {_source_key(r) for r in tr},
            va_src,
        )
        splits.append({"window": w + 1, "train": tr, "val": va, "leak_check": lc})
    return splits


def make_matched_protocol(records: list[dict[str, Any]]) -> dict[str, Any]:
    """The one set of splits every matched model comparison uses: same clips, CV folds, WF windows and blind set."""
    recs = sorted(records, key=lambda r: (str(r.get("published_at") or r.get("folder") or r.get("clip_id")), str(r["clip_id"])))
    n = len(recs)
    folds = [([i for i in range(n) if i not in set(va)], va) for va in make_group_kfolds(recs, k=5)]
    n_test = max(20, int(round(n * 0.25)))
    test = recs[-n_test:]
    test_src = {_source_key(r) for r in test}
    train = [r for r in recs[:-n_test] if _source_key(r) not in test_src]
    leak = assert_zero_leakage(
        {str(r["clip_id"]) for r in train}, {str(r["clip_id"]) for r in test}, {_source_key(r) for r in train}, test_src,
    )
    return {
        "records": recs,
        "cv_folds": folds,
        "wf_splits": make_walk_forward_splits(recs, n_windows=3, min_train_frac=0.50),
        "blind": {"train": train, "val": test, "leak_check": leak},
    }


def paired_episode_bootstrap(
    recs: list[dict[str, Any]],
    scores_new: np.ndarray,
    scores_ref: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired episode-cluster bootstrap of `acc(new) - acc(ref)` in pp, overall and on `>=60s` pairs.

    Both models score the same pairs in every resample, so clip difficulty cancels. `p_signflip` is a two-sided permutation
    test that flips which model is which per episode, splitting each pair's difference evenly between its two episodes.
    """
    pairs = build_view_pairs(recs, min_margin=1.10)
    new, ref = np.asarray(scores_new, dtype=np.float64), np.asarray(scores_ref, dtype=np.float64)
    keys = [_source_key(r) for r in recs]
    names = {k: i for i, k in enumerate(sorted(set(keys)))}
    grp = np.array([names[k] for k in keys], dtype=int)
    hi_all = np.array([p[0] for p in pairs], dtype=int)
    lo_all = np.array([p[1] for p in pairs], dtype=int)
    ge60_mask = np.array([p[3] in ("60s_90s", "gt_90s") for p in pairs], dtype=bool)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(names), np.full(len(names), 1.0 / max(len(names), 1)), size=n_boot).astype(np.float64)
    signs = rng.choice((-1.0, 1.0), size=(n_boot, len(names)))

    def _win(s: np.ndarray, hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
        d = s[hi] - s[lo]
        return (d > 0).astype(np.float64) + 0.5 * (d == 0)

    out: dict[str, Any] = {"n_clips": len(recs), "n_episodes": len(names)}
    for label, mask in (("overall", np.ones(len(pairs), dtype=bool)), ("ge60", ge60_mask)):
        hi, lo = hi_all[mask], lo_all[mask]
        if hi.size == 0:
            out[label] = None
            continue
        w_new, w_ref = _win(new, hi, lo), _win(ref, hi, lo)
        diff = w_new - w_ref
        gh, gl = grp[hi], grp[lo]
        boots = []
        for c in counts:
            w = c[gh] * c[gl]
            tot = float(w.sum())
            if tot > 0:
                boots.append(float(w @ diff) / tot)
        arr = np.asarray(boots) * 100.0
        contrib = np.bincount(gh, 0.5 * diff, len(names)) + np.bincount(gl, 0.5 * diff, len(names))
        observed = abs(float(diff.sum()))
        out[label] = {
            "acc_new": round(float(w_new.mean()), 4),
            "acc_ref": round(float(w_ref.mean()), 4),
            "delta_pp": round(float(diff.mean()) * 100.0, 2),
            "ci95_pp": [round(float(v), 2) for v in np.percentile(arr, (2.5, 97.5))],
            "ci80_pp": [round(float(v), 2) for v in np.percentile(arr, (10.0, 90.0))],
            "p_new_beats_ref": round(float(np.mean(arr > 0.0)), 4),
            "p_signflip": round((1.0 + float(np.sum(np.abs(signs @ contrib) >= observed - 1e-9))) / (n_boot + 1.0), 4),
            "n_pairs": int(hi.size),
        }
    return out


def load_latest_studio_map(db_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Loads latest TikTok Studio retention & high-taste metrics per canonical clip_id & folder."""
    path = db_path or (DATA_DIR / "clip_telemetry.db")
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    conn = sqlite3.connect(str(path), timeout=30)
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.row_factory = sqlite3.Row
    try:
        folder_map = {str(r["clip_id"]): str(r["folder"] or "") for r in conn.execute("SELECT clip_id, folder FROM clips")}
        rows = conn.execute(
            """
            SELECT sa.clip_id, sa.views, sa.saves, sa.new_followers, sa.avg_watch_sec,
                   sa.completion_pct, sa.retention_2s_pct, sa.retention_5s_pct, sa.fyp_traffic_pct
            FROM studio_analytics sa
            INNER JOIN (
                SELECT clip_id, MAX(observed_date) AS mx FROM studio_analytics GROUP BY clip_id
            ) latest ON sa.clip_id = latest.clip_id AND sa.observed_date = latest.mx
            """
        ).fetchall()
        for r in rows:
            cid = str(r["clip_id"])
            entry = {
                "views": int(r["views"] or 0),
                "saves": int(r["saves"]) if r["saves"] is not None else None,
                "new_followers": int(r["new_followers"]) if r["new_followers"] is not None else None,
                "avg_watch_sec": float(r["avg_watch_sec"]) if r["avg_watch_sec"] is not None else None,
                "completion_pct": float(r["completion_pct"]) if r["completion_pct"] is not None else None,
                "retention_2s_pct": float(r["retention_2s_pct"]) if r["retention_2s_pct"] is not None else None,
                "retention_5s_pct": float(r["retention_5s_pct"]) if r["retention_5s_pct"] is not None else None,
                "fyp_traffic_pct": float(r["fyp_traffic_pct"]) if r["fyp_traffic_pct"] is not None else None,
            }
            out[cid] = entry
            fol = folder_map.get(cid)
            if fol:
                out.setdefault(fol, entry)
    except sqlite3.Error:
        pass
    finally:
        conn.close()
    return out


def eval_studio_retention_track(
    records: list[dict[str, Any]],
    scores: np.ndarray,
    studio_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Track 2C: Aligns model OOF scores directly with TikTok Studio ground truth."""
    def _lookup(rec: dict[str, Any]) -> dict[str, Any] | None:
        return studio_map.get(str(rec.get("clip_id") or "")) or studio_map.get(str(rec.get("folder") or ""))

    r5_x, r5_y = [], []
    comp_x, comp_y = [], []
    watch_x, watch_y = [], []
    taste_x, taste_y = [], []
    for rec, sc in zip(records, scores):
        st = _lookup(rec)
        if not st:
            continue
        sv = float(sc)
        if st.get("retention_5s_pct") is not None:
            r5_x.append(sv); r5_y.append(float(st["retention_5s_pct"]))
        if st.get("completion_pct") is not None:
            comp_x.append(sv); comp_y.append(float(st["completion_pct"]))
        if st.get("avg_watch_sec") is not None:
            watch_x.append(sv); watch_y.append(float(st["avg_watch_sec"]))
        if st.get("saves") is not None and st.get("new_followers") is not None and int(st.get("views") or 0) > 0:
            taste_x.append(sv)
            taste_y.append((math.log1p(int(st["saves"]) + 3 * int(st["new_followers"])), math.log1p(int(st["views"]))))

    # OLS-residualize log1p(saves + 3*new_followers) on log1p(views) to eliminate denominator coupling!
    taste_rho: float | None = None
    if len(taste_y) >= 5:
        sf_arr = np.asarray([p[0] for p in taste_y], dtype=np.float64)
        vw_arr = np.asarray([p[1] for p in taste_y], dtype=np.float64)
        vw_c = vw_arr - float(np.mean(vw_arr))
        denom = float(np.dot(vw_c, vw_c))
        slope = float(np.dot(vw_c, sf_arr - float(np.mean(sf_arr))) / denom) if denom > 1e-9 else 0.0
        intercept = float(np.mean(sf_arr)) - slope * float(np.mean(vw_arr))
        taste_resid = (sf_arr - (intercept + slope * vw_arr)).tolist()
        taste_rho = _safe_spearman(taste_x, taste_resid)

    return {
        "n_matched_studio": len(comp_x) or len(watch_x),
        "n_retention_5s": len(r5_x),
        "retention_5s_spearman": _safe_spearman(r5_x, r5_y),
        "completion_pct_spearman": _safe_spearman(comp_x, comp_y),
        "avg_watch_sec_spearman": _safe_spearman(watch_x, watch_y),
        "survival_c_index": concordance_index(np.asarray(watch_y), np.asarray(watch_x)) if len(watch_x) >= 5 else None,
        "high_taste_saves_follows_spearman": taste_rho,
    }


# ---------------------------------------------------------------------------
# Track 4: SQLite-Unified Matched Live Prospective 1d / 3d / 7d Evaluation
# ---------------------------------------------------------------------------

def _parse_iso_day(raw: str | None) -> float | None:
    if not raw:
        return None
    s = str(raw).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp() / 86400.0
    except ValueError:
        if len(s) >= 10:
            try:
                return datetime.fromisoformat(s[:10] + "T00:00:00+00:00").timestamp() / 86400.0
            except ValueError:
                return None
    return None


def _coarse_dur_bucket(dur_sec: float | None, bucket: str | None = None) -> str:
    if dur_sec is not None and dur_sec > 0:
        return "ge60" if float(dur_sec) >= 60.0 else "lt60"
    b = str(bucket or "")
    if b in ("60s_90s", "gt_90s", "ge60"):
        return "ge60"
    if b in ("lt_35s", "35s_59s", "lt60"):
        return "lt60"
    return "unknown"


def eval_prospective_live(
    db_path: Path | None = None,
    legacy_jsonl_path: Path | None = None,
    max_day_gap: float = 14.0,
) -> dict[str, Any]:
    """Reads live predictions from SQLite (single source of truth) with legacy JSONL backfill.

    Forms comparable prospective pairs strictly within same `channel_id`, same coarse
    duration bucket (`lt60` vs `ge60`), and within `±max_day_gap` publish days.
    """
    t_db = db_path or (DATA_DIR / "clip_telemetry.db")
    t_jsonl = legacy_jsonl_path or (DATA_DIR / "prediction_calibration_log.jsonl")
    records_by_key: dict[tuple[str, str], dict[str, Any]] = {}

    if t_db.exists():
        conn = sqlite3.connect(str(t_db), timeout=30)
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.row_factory = sqlite3.Row
        try:
            pcols = {r[1] for r in conn.execute("PRAGMA table_info(predictions)").fetchall()}
            ch_expr = "COALESCE(p.channel_id, c.channel_id, 'primary')" if "channel_id" in pcols else "COALESCE(c.channel_id, 'primary')"
            rows = conn.execute(
                f"""
                SELECT p.clip_id, p.model_version, {ch_expr} AS channel_id,
                       p.predicted_score_0_100, p.predicted_tier, p.predicted_at_utc,
                       p.d1_views, p.d1_comments, p.d1_error_pct,
                       p.w1_views, p.w1_comments, p.w1_error_pct,
                       c.duration_sec, c.duration_bucket, c.published_at,
                       dm3.views AS d3_views, dm3.comments AS d3_comments
                FROM predictions p
                LEFT JOIN clips c ON c.clip_id = p.clip_id
                LEFT JOIN (
                    SELECT clip_id, MAX(views) AS views, MAX(comments) AS comments
                    FROM daily_metrics
                    WHERE age_hours >= 60.0 AND age_hours <= 120.0
                    GROUP BY clip_id
                ) dm3 ON dm3.clip_id = p.clip_id
                """
            ).fetchall()
            for r in rows:
                cid = str(r["clip_id"])
                mid = _canonical_model_id(r["model_version"])
                if r["predicted_score_0_100"] is None:
                    continue
                d1 = (
                    {"views": int(r["d1_views"]), "comments": int(r["d1_comments"] or 0), "error_pct": r["d1_error_pct"]}
                    if r["d1_views"] is not None
                    else None
                )
                d3 = (
                    {"views": int(r["d3_views"]), "comments": int(r["d3_comments"] or 0), "error_pct": None}
                    if r["d3_views"] is not None
                    else None
                )
                w1 = (
                    {"views": int(r["w1_views"]), "comments": int(r["w1_comments"] or 0), "error_pct": r["w1_error_pct"]}
                    if r["w1_views"] is not None
                    else None
                )
                records_by_key[(cid, mid)] = {
                    "clip_id": cid,
                    "model_version": mid,
                    "channel_id": str(r["channel_id"] or "primary"),
                    "predicted_score_0_100": float(r["predicted_score_0_100"]),
                    "predicted_tier": r["predicted_tier"],
                    "predicted_at_utc": r["predicted_at_utc"],
                    "published_day": _parse_iso_day(r["published_at"] or r["predicted_at_utc"]),
                    "dur_group": _coarse_dur_bucket(r["duration_sec"], r["duration_bucket"]),
                    "source": "sqlite",
                    "outcomes": {"d1": d1, "d3": d3, "w1": w1},
                }
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    # Backfill ONLY historical keys missing from SQLite
    for r in _load_jsonl(t_jsonl):
        cid = str(r.get("clip_id") or "")
        mid = _canonical_model_id(r.get("model_version"))
        if not cid or (cid, mid) in records_by_key or r.get("predicted_score_0_100") is None:
            continue
        out_raw = r.get("outcomes") or {}
        records_by_key[(cid, mid)] = {
            "clip_id": cid,
            "model_version": mid,
            "channel_id": str(r.get("channel_id") or "primary"),
            "predicted_score_0_100": float(r["predicted_score_0_100"]),
            "predicted_tier": r.get("predicted_tier"),
            "predicted_at_utc": r.get("predicted_at_utc"),
            "published_day": _parse_iso_day(r.get("predicted_at_utc")),
            "dur_group": _coarse_dur_bucket(r.get("duration_sec"), r.get("duration_bucket")),
            "source": "legacy_jsonl",
            "outcomes": {"d1": out_raw.get("d1"), "d3": None, "w1": out_raw.get("w1")},
        }

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records_by_key.values():
        by_model[rec["model_version"]].append(rec)

    out: dict[str, Any] = {}
    for mid, mrows in sorted(by_model.items()):
        model_entry: dict[str, Any] = {
            "n_logged": len(mrows),
            "n_sqlite": sum(1 for r in mrows if r["source"] == "sqlite"),
            "n_legacy_jsonl": sum(1 for r in mrows if r["source"] == "legacy_jsonl"),
        }
        for win in ("d1", "d3", "w1"):
            graded = [r for r in mrows if (r.get("outcomes") or {}).get(win) is not None]
            if not graded:
                model_entry[win] = {"n_graded": 0}
                continue
            preds = np.array([float(r["predicted_score_0_100"]) for r in graded], dtype=np.float64)
            views = np.array([float(r["outcomes"][win]["views"]) for r in graded], dtype=np.float64)
            log_views = np.log1p(views)
            comments = np.array([float(r["outcomes"][win].get("comments") or 0.0) for r in graded], dtype=np.float64)
            abs_err = [
                abs(float(r["outcomes"][win]["error_pct"]))
                for r in graded
                if r["outcomes"][win].get("error_pct") is not None
            ]

            # Matched prospective pairs: same channel_id, same coarse duration bucket, ±14 publish days, >=2.0x views
            flags = []
            clusters = []
            for i in range(len(graded)):
                for j in range(i + 1, len(graded)):
                    ri, rj = graded[i], graded[j]
                    if ri["channel_id"] != rj["channel_id"]:
                        continue
                    if ri["dur_group"] != "unknown" and rj["dur_group"] != "unknown" and ri["dur_group"] != rj["dur_group"]:
                        continue
                    di, dj = ri.get("published_day"), rj.get("published_day")
                    if di is not None and dj is not None and abs(di - dj) > max_day_gap:
                        continue
                    vi, vj = views[i], views[j]
                    if max(vi, vj) < max(min(vi, vj), 1.0) * 2.0:
                        continue
                    hi, lo = (i, j) if vi > vj else (j, i)
                    flags.append(1.0 if preds[hi] > preds[lo] else (0.5 if preds[hi] == preds[lo] else 0.0))
                    clusters.append(ri["clip_id"])

            evqa = evqa_composite(log_views, preds)
            rho_c = spearman_rho(comments, preds)
            topk = compute_topk_selection_yield(views, preds, top_frac=0.20)
            tier_stats = {}
            for tier in ("A", "B", "C"):
                sub = [r for r in graded if r.get("predicted_tier") == tier]
                if sub:
                    sv = [int(r["outcomes"][win]["views"]) for r in sub]
                    sc = [int(r["outcomes"][win].get("comments") or 0) for r in sub]
                    tier_stats[tier] = {
                        "n": len(sub),
                        "median_views": int(np.median(sv)),
                        "mean_views": int(round(sum(sv) / len(sv))),
                        "mean_comments": round(sum(sc) / len(sc), 1),
                    }
            model_entry[win] = {
                "n_graded": len(graded),
                "pairwise_acc_2x": round(sum(flags) / len(flags), 4) if flags else None,
                "n_pairs_2x": len(flags),
                "ci95": cluster_bootstrap_ci(flags, clusters) if len(flags) >= 10 else None,
                **evqa,
                "spearman_comments": round(float(rho_c), 4) if rho_c is not None else None,
                "mae_percentile": round(sum(abs_err) / len(abs_err), 2) if abs_err else None,
                "topk_yield": topk,
                "by_tier": tier_stats,
            }
        out[mid] = model_entry
    return out


# ---------------------------------------------------------------------------
# Track 5: Ecosystem Health (Reply, Cutter, Quill, Judge)
# ---------------------------------------------------------------------------

def _safe_spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 5:
        return None
    r = spearman_rho(np.asarray(ys, dtype=np.float64), np.asarray(xs, dtype=np.float64))
    return None if r is None or not math.isfinite(r) else round(float(r), 4)


def eval_ecosystem_health(own_mature: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    reg = json.loads((MODELS_DIR / "registry.json").read_text(encoding="utf-8")) if (MODELS_DIR / "registry.json").exists() else {}
    out: dict[str, Any] = {}

    # 1. Lume Faisca 1.0 (Target Scorer + Reply Quality Ranker + Live Causal Experiment)
    reply_entry = next((m for m in reg.get("models", []) if m.get("id") in ("lume-faisca-1.0", "prism-reply-1.0")), {})
    ts_path = MODELS_DIR / "reply_target_scorer.json"
    rr_path = MODELS_DIR / "reply_ranker.json"
    ts_art = json.loads(ts_path.read_text(encoding="utf-8")) if ts_path.exists() else {}
    rr_art = json.loads(rr_path.read_text(encoding="utf-8")) if rr_path.exists() else {}

    ts_dt = (ts_art.get("cv_candidates") or {}).get("decision_time") or {}
    ts_base = (ts_art.get("cv_baselines") or {}).get("heuristic_priority_current_queue") or {}
    ts_summary = {
        "promoted": ts_art.get("promoted"),
        "trained_at_utc": ts_art.get("trained_at_utc"),
        "n_eligible": ts_art.get("n_eligible"),
        "n_clips": ts_art.get("n_clips"),
        "base_rate_ge1": ts_art.get("base_rate_ge1_eligible"),
        "queue_min_score": ts_art.get("queue_min_score"),
        "group_5fold_auc_ge1": ts_dt.get("auc_ge1") or (reply_entry.get("target_scorer") or {}).get("metrics", {}).get("group_5fold_auc_ge1"),
        "group_5fold_pr_auc_ge1": ts_dt.get("pr_auc_ge1"),
        "group_5fold_pr_auc_ge3": ts_dt.get("pr_auc_ge3"),
        "low_likes_auc_ge1": ts_dt.get("low_likes_auc_ge1"),
        "precision_top10pct": ts_dt.get("precision_top10pct"),
        "baseline_heuristic_auc_ge1": ts_base.get("auc_ge1"),
        "baseline_heuristic_pr_auc_ge3": ts_base.get("pr_auc_ge3"),
        "tiers_oof": ts_art.get("tiers_oof") or {},
    }
    rr_m = rr_art.get("metrics") or (reply_entry.get("reply_ranker") or {}).get("metrics") or {}
    rr_summary = {
        "promoted": rr_art.get("promoted"),
        "trained_at_utc": rr_art.get("trained_at_utc"),
        "l2_lambda": rr_art.get("l2_lambda"),
        **rr_m,
        "top_weights": (rr_art.get("top_weights") or [])[:6],
    }

    comments_stats: dict[str, Any] = {}
    cdb_path = DATA_DIR / "comments_telemetry.db"
    if cdb_path.exists():
        cc = sqlite3.connect(str(cdb_path))
        try:
            by_src = {str(r[0]): int(r[1]) for r in cc.execute("SELECT source_type, COUNT(*) FROM comments GROUP BY source_type")}
            exp_arms = {str(r[0]): int(r[1]) for r in cc.execute("SELECT treatment_group, COUNT(*) FROM comment_experiments GROUP BY treatment_group")}
            draft_st = {str(r[0]): int(r[1]) for r in cc.execute("SELECT status, COUNT(*) FROM reply_drafts GROUP BY status")}
            n_posted = int(cc.execute("SELECT COUNT(*) FROM our_replies").fetchone()[0])
            n_ext_ch = int(cc.execute("SELECT COUNT(*) FROM external_channels").fetchone()[0])
            n_ext_vid = int(cc.execute("SELECT COUNT(*) FROM harvested_videos").fetchone()[0])
            comments_stats = {
                "comments_total": sum(by_src.values()),
                "comments_by_source": by_src,
                "external_channels": n_ext_ch,
                "harvested_videos": n_ext_vid,
                "drafts_by_status": draft_st,
                "experiment_arms": exp_arms,
                "posted_replies": n_posted,
                "tau_hat_ready": exp_arms.get("treated", 0) >= 5 and exp_arms.get("control_holdout", 0) >= 5,
            }
        except sqlite3.Error:
            comments_stats = {}
        finally:
            cc.close()

    out["lume-faisca-1.0"] = {
        "target_scorer": ts_summary,
        "reply_ranker": rr_summary,
        "experiment": comments_stats,
    }

    # 2. Lume Lapida 1.2 (Grounding Gate, Farol 3.0 Lift & Latency Benchmark)
    lapida_entry = next(
        (m for m in reg.get("models", []) if m.get("id") in ("lume-lapida-1.2", "lume-lapida-1.1", "lume-lapida-1.0")),
        {},
    )
    lapida_metrics = dict(lapida_entry.get("metrics") or {})
    p2_path = MODELS_DIR / "phase2_benchmark.json"
    if p2_path.exists():
        p2 = json.loads(p2_path.read_text(encoding="utf-8"))
        lapida_metrics.setdefault("n_clips_tested", p2.get("n_clips_tested"))
        lapida_metrics.setdefault("total_variants_generated", p2.get("total_variants_generated"))
        lapida_metrics.setdefault("total_variants_passed_factual_gate", p2.get("total_variants_passed_factual_gate"))
        lapida_metrics.setdefault("factual_gate_pass_rate", p2.get("factual_gate_pass_rate"))
        lapida_metrics.setdefault("median_latency_sec", p2.get("median_latency_sec"))
        lapida_metrics.setdefault("mean_score_lift_vs_baseline", p2.get("mean_score_lift_vs_baseline"))
        lapida_metrics.setdefault("en_export_tested", len(p2.get("en_export_checks") or []))
    lapida_metrics.setdefault("llm_model", "Qwen3-4B-Instruct (worker)")
    out["lume-lapida-1.2"] = lapida_metrics

    # 3. Lume Talhe 1.1 (Data-Learned Post-Edit QA Audit + Live Correlation with Views)
    db_path = DATA_DIR / "clip_telemetry.db"
    views_by_id: dict[str, float] = {}
    comments_by_id: dict[str, float] = {}
    if own_mature:
        for r in own_mature:
            lm = r.get("latest_metrics") or {}
            v = float(lm.get("views") or r.get("views") or 0.0)
            c = float(lm.get("comments") or r.get("comments") or 0.0)
            if v > 0:
                lv, lc = math.log1p(v), math.log1p(c)
                for key in (str(r.get("clip_id") or ""), str(r.get("folder") or "")):
                    if key:
                        views_by_id[key] = lv
                        comments_by_id[key] = lc

    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        try:
            edit_rows = conn.execute(
                "SELECT clip_id, edit_status, edit_score_0_100, first_speech_delay_sec, "
                "overall_rms_db, visual_changes_per_min, longest_static_shot_sec FROM edit_metrics"
            ).fetchall()
            edit_total = len(edit_rows)
            by_status_acc: dict[str, list[float]] = defaultdict(list)
            scores_all, delays_all, rms_all, vpm_all, static_all = [], [], [], [], []
            mat_scores, mat_vpm, mat_delays, mat_views, mat_comms = [], [], [], [], []
            for cid, st, sc, delay, rms, vpm, stat in edit_rows:
                by_status_acc[str(st)].append(float(sc or 0.0))
                if sc is not None:
                    scores_all.append(float(sc))
                if delay is not None:
                    delays_all.append(float(delay))
                if rms is not None:
                    rms_all.append(float(rms))
                if vpm is not None:
                    vpm_all.append(float(vpm))
                if stat is not None:
                    static_all.append(float(stat))
                if str(cid) in views_by_id and sc is not None:
                    mat_scores.append(float(sc))
                    mat_vpm.append(float(vpm or 0.0))
                    mat_delays.append(float(delay or 0.0))
                    mat_views.append(views_by_id[str(cid)])
                    mat_comms.append(comments_by_id[str(cid)])

            out["lume-talhe-1.1"] = {
                "clips_audited": edit_total,
                "mature_matched": len(mat_views),
                "policy_learned": edit_total >= 30,
                "target_clips_for_1_1": 30,
                "progress_to_talhe_1_1_pct": round(min(100.0, 100.0 * edit_total / 30.0), 1),
                "median_edit_score": round(float(np.median(scores_all)), 1) if scores_all else None,
                "median_first_speech_delay_sec": round(float(np.median(delays_all)), 2) if delays_all else None,
                "median_rms_db": round(float(np.median(rms_all)), 1) if rms_all else None,
                "median_visual_changes_per_min": round(float(np.median(vpm_all)), 1) if vpm_all else None,
                "median_longest_static_shot_sec": round(float(np.median(static_all)), 1) if static_all else None,
                "spearman_score_vs_views": _safe_spearman(mat_scores, mat_views),
                "spearman_vpm_vs_views": _safe_spearman(mat_vpm, mat_views),
                "spearman_delay_vs_views": _safe_spearman(mat_delays, mat_views),
                "spearman_score_vs_comments": _safe_spearman(mat_scores, mat_comms),
                "by_status": {
                    st: {"n": len(vals), "mean_score": round(float(np.mean(vals)), 1)}
                    for st, vals in by_status_acc.items()
                },
            }
        except sqlite3.Error:
            out["lume-talhe-1.1"] = {"clips_audited": 0}

        # 4. Human Judging Loop (Live Trust Weights, Consistency & Bias)
        try:
            import judge_db as jdb
            from judge_weights import CONFIG_PATH as JUDGE_CFG_PATH, load_config as load_judge_cfg

            conn.row_factory = sqlite3.Row
            jcfg = load_judge_cfg(JUDGE_CFG_PATH)
            jst = jdb.stats(conn, jcfg)
            wv_count = conn.execute("SELECT COUNT(*) FROM judge_weight_versions").fetchone()[0]
            out["human_judging"] = {
                "total_active_judgments": int(jst.get("total", 0)),
                "today": int(jst.get("today", 0)),
                "daily_target": int(jst.get("daily_target", 50)),
                "streak_days": int(jst.get("streak_days", 0)),
                "weight_version": jst.get("weight_version"),
                "weight_versions": int(wv_count),
                "by_task": {t["task_type"]: int(t["n_total"]) for t in jst.get("tasks", [])},
                "tasks": [
                    {
                        "task_type": t["task_type"],
                        "label": t["label"],
                        "n_total": int(t["n_total"]),
                        "pool_open": int(t["pool_open"]),
                        "prior_weight": t["prior_weight"],
                        "weight_all": (t.get("weight") or {}).get("all", t["prior_weight"]),
                        "outcome_n": (t.get("outcome_accuracy") or {}).get("n", 0),
                        "outcome_raw": (t.get("outcome_accuracy") or {}).get("raw"),
                        "outcome_posterior": (t.get("outcome_accuracy") or {}).get("posterior"),
                        "outcome_ci": (t.get("outcome_accuracy") or {}).get("ci"),
                        "repeat_n": (t.get("consistency") or {}).get("n", 0),
                        "repeat_agreement": (t.get("consistency") or {}).get("agreement"),
                        "position_left_rate": (t.get("position_bias") or {}).get("left_rate"),
                        "median_latency_ms": (t.get("latency") or {}).get("median_ms"),
                    }
                    for t in jst.get("tasks", [])
                ],
            }
        except Exception:
            try:
                j_rows = conn.execute(
                    "SELECT task_type, COUNT(*) FROM human_judgments WHERE COALESCE(undone, 0) = 0 GROUP BY task_type"
                ).fetchall()
                wv_count = conn.execute("SELECT COUNT(*) FROM judge_weight_versions").fetchone()[0]
                out["human_judging"] = {
                    "total_active_judgments": sum(r[1] for r in j_rows),
                    "by_task": {str(r[0]): int(r[1]) for r in j_rows},
                    "weight_versions": int(wv_count),
                }
            except sqlite3.Error:
                out["human_judging"] = {"total_active_judgments": 0}

        # 5. Live Telemetry Store Summary + M1b-3 Companion Reality Metrics
        try:
            comp_real = _compute_companion_reality_metrics(conn, own_mature)
            out["lume-propose-1.0"] = comp_real.get("lume-propose-1.0", {})
            out["lume-veio-2.0"] = comp_real.get("lume-veio-2.0", {})
            if "lume-talhe-1.1" in out:
                out["lume-talhe-1.1"].update(comp_real.get("talhe_dropoff", {}))
            if "lume-lapida-1.2" in out:
                out["lume-lapida-1.2"].update(comp_real.get("lapida_reality", {}))
        except Exception:
            pass
        try:
            out["telemetry_store"] = {
                "clips": int(conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0]),
                "daily_metrics": int(conn.execute("SELECT COUNT(*) FROM daily_metrics").fetchone()[0]),
                "intraday_metrics": int(conn.execute("SELECT COUNT(*) FROM intraday_metrics").fetchone()[0]),
                "predictions": int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]),
                "edit_metrics": int(conn.execute("SELECT COUNT(*) FROM edit_metrics").fetchone()[0]),
            }
            for tbl, key in (("clip_backlog", "clip_backlog"), ("propose_discard_log", "propose_discards"), ("veio_discoveries", "veio_discoveries")):
                try:
                    out["telemetry_store"][key] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                except sqlite3.Error:
                    pass
        except sqlite3.Error:
            pass
        conn.close()
    return out


def eval_conformal_calibration(
    records: list[dict[str, Any]],
    preds: np.ndarray,
    intervals: list[tuple[float, float]] | np.ndarray | None = None,
    *,
    targets: np.ndarray | None = None,
    nominal_coverage: float = 0.85,
    exploit_threshold: float = 0.60,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluates split-conformal coverage & Exploit-slice pairwise accuracy on held-out records."""
    if intervals is None or len(intervals) == 0 or len(intervals) != len(records):
        return {
            "emitted": False,
            "nominal_coverage": nominal_coverage,
            "empirical_coverage": None,
            "mean_interval_width": None,
            "exploit_slice_coverage": None,
            "exploit_slice_acc": None,
            "label": "not emitted",
        }
    arr = np.asarray(intervals, dtype=np.float64)
    p_low = arr[:, 0]
    p_high = arr[:, 1]
    widths = np.maximum(0.0, p_high - p_low)

    if targets is None:
        raw_y = np.array([float((r.get("norm_metrics") or {}).get("bucket_percentile") or 0.5) for r in records], dtype=np.float64)
    else:
        raw_y = np.asarray(targets, dtype=np.float64)
    covered = (raw_y >= p_low) & (raw_y <= p_high)
    exploit_mask = p_low >= exploit_threshold
    exploit_idxs = [i for i, flag in enumerate(exploit_mask.tolist()) if flag]
    exploit_acc: float | None = None
    if len(exploit_idxs) >= 4:
        sub_recs = [records[i] for i in exploit_idxs]
        sub_sc = np.asarray([float(preds[i]) for i in exploit_idxs], dtype=np.float64)
        sub_pairs = build_view_pairs(sub_recs, min_margin=1.10)
        if sub_pairs:
            ok = sum(1.0 if sub_sc[hi] > sub_sc[lo] else (0.5 if sub_sc[hi] == sub_sc[lo] else 0.0) for hi, lo, _, _ in sub_pairs)
            exploit_acc = round(ok / len(sub_pairs), 4)
    return {
        "emitted": True,
        "nominal_coverage": nominal_coverage,
        "empirical_coverage": round(float(np.mean(covered)), 4),
        "mean_interval_width": round(float(np.mean(widths)), 4),
        "exploit_slice_coverage": round(float(np.mean(exploit_mask)), 4),
        "exploit_slice_acc": exploit_acc,
        "label": f"{float(np.mean(covered))*100:.1f}%",
    }


def _cosine_vec(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _compute_companion_reality_metrics(conn: sqlite3.Connection, own_mature: list[dict[str, Any]] | None) -> dict[str, Any]:
    """M1b-3: Real-outcome metrics for Propose, Veio, Talhe, and Lapida from existing SQLite tables."""
    res: dict[str, Any] = {}
    conn.row_factory = sqlite3.Row

    # Optional cached embeddings for intra-slate diversity
    emb_map: dict[str, np.ndarray] = {}
    emb_path = DATA_DIR / "qwen3_4b_embeddings.npz"
    if emb_path.exists():
        try:
            npz = np.load(emb_path, allow_pickle=False)
            emb_map = {str(c): v.astype(np.float32) for c, v in zip(npz["clip_ids"], npz["embeddings"])}
        except Exception:
            emb_map = {}

    # 1. Propose reality metrics
    try:
        bl_rows = conn.execute(
            "SELECT backlog_id, video_id, start_sec, end_sec, farol_score_0_100, farol_tier, claimed_clip_id FROM clip_backlog"
        ).fetchall()
        n_bl = len(bl_rows)
        tier_a_rate = round(sum(1 for r in bl_rows if float(r["farol_score_0_100"] or 0.0) >= 65.0) / n_bl, 4) if n_bl else None
        # Oracle Recall@5 on videos that have both backlog entries and matured published clips
        by_vid_bl: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for r in bl_rows:
            by_vid_bl[str(r["video_id"] or "")].append(r)
        mat_by_vid: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for r in own_mature or []:
            vid = str((r.get("source") or {}).get("source_id") or (r.get("source") or {}).get("source_group") or "")
            v = float((r.get("latest_metrics") or {}).get("views") or 0.0)
            cid = str(r.get("clip_id") or "")
            if vid and v > 0:
                mat_by_vid[vid].append((v, cid))
        rec_hits = 0
        rec_tot = 0
        cos_vals: list[float] = []
        for vid, brows in by_vid_bl.items():
            b_sorted = sorted(brows, key=lambda x: float(x["farol_score_0_100"] or 0.0), reverse=True)[:5]
            claimed_top5 = {str(x["claimed_clip_id"]) for x in b_sorted if x["claimed_clip_id"]}
            if vid in mat_by_vid and claimed_top5:
                top_real = [cid for _, cid in sorted(mat_by_vid[vid], reverse=True)[:5]]
                rec_tot += len(top_real)
                rec_hits += sum(1 for cid in top_real if cid in claimed_top5)
            # Pairwise intra-slate cosine across claimed clips with cached embeddings
            e_vecs = [emb_map[str(x["claimed_clip_id"])] for x in b_sorted if x["claimed_clip_id"] and str(x["claimed_clip_id"]) in emb_map]
            for i in range(len(e_vecs)):
                for j in range(i + 1, len(e_vecs)):
                    cos_vals.append(_cosine_vec(e_vecs[i], e_vecs[j]))
        # Also compute intra-slate cosine using proposed title token Jaccard fallback if no embeddings matched
        if not cos_vals and by_vid_bl:
            title_rows = conn.execute("SELECT video_id, proposed_title, farol_score_0_100 FROM clip_backlog").fetchall()
            t_by_vid: dict[str, list[tuple[float, set[str]]]] = defaultdict(list)
            for tr in title_rows:
                toks = {w.lower() for w in re.findall(r"[a-zà-ÿ0-9]{4,}", str(tr["proposed_title"] or ""))}
                if toks:
                    t_by_vid[str(tr["video_id"] or "")].append((float(tr["farol_score_0_100"] or 0.0), toks))
            for items in t_by_vid.values():
                top5 = [toks for _, toks in sorted(items, key=lambda x: x[0], reverse=True)[:5]]
                for i in range(len(top5)):
                    for j in range(i + 1, len(top5)):
                        u = len(top5[i] | top5[j])
                        if u > 0:
                            cos_vals.append(len(top5[i] & top5[j]) / u)
        res["lume-propose-1.0"] = {
            "backlog_total": n_bl,
            "tier_a_rate": tier_a_rate,
            "oracle_recall_at_5": round(rec_hits / rec_tot, 4) if rec_tot > 0 else None,
            "oracle_matched_clips": rec_tot,
            "mean_intra_slate_cosine": round(float(np.mean(cos_vals)), 4) if cos_vals else None,
        }
    except sqlite3.Error:
        res["lume-propose-1.0"] = {"backlog_total": 0, "tier_a_rate": None, "oracle_recall_at_5": None, "mean_intra_slate_cosine": None}

    # 2. Veio reality metrics
    try:
        v_rows = conn.execute(
            "SELECT video_id, duration_sec, veio_score, best_clip_views_1w, n_clips_published FROM veio_discoveries"
        ).fetchall()
        n_v = len(v_rows)
        tot_hrs = sum(max(0.0, float(r["duration_sec"] or 0.0)) for r in v_rows) / 3600.0
        tot_clips = sum(int(r["n_clips_published"] or 0) for r in v_rows)
        clips_per_hr = round(tot_clips / tot_hrs, 3) if tot_hrs > 0.1 else None
        # Positive-unlabeled top-20% hit rate (>=3x median matured clip view yield)
        all_yields = sorted(float(r["best_clip_views_1w"]) for r in v_rows if r["best_clip_views_1w"] is not None and float(r["best_clip_views_1w"]) > 0)
        med_y = float(np.median(all_yields)) if all_yields else 500.0
        scored_v = sorted([r for r in v_rows if r["veio_score"] is not None], key=lambda x: float(x["veio_score"] or 0.0), reverse=True)
        k20 = max(1, int(math.ceil(len(scored_v) * 0.20))) if scored_v else 0
        top20_v = scored_v[:k20]
        pu_hits = sum(1 for r in top20_v if r["best_clip_views_1w"] is not None and float(r["best_clip_views_1w"]) >= 3.0 * med_y)
        res["lume-veio-2.0"] = {
            "discoveries_total": n_v,
            "total_clips_published": tot_clips,
            "total_source_hours": round(tot_hrs, 1),
            "realized_clips_per_source_hour": clips_per_hr,
            "pu_top20_k": k20,
            "pu_top20_hit_rate": round(pu_hits / k20, 4) if k20 > 0 else None,
        }
    except sqlite3.Error:
        res["lume-veio-2.0"] = {"discoveries_total": 0, "realized_clips_per_source_hour": None, "pu_top20_hit_rate": None}

    # 3. Talhe early drop-off slope alignment vs Studio retention_curve_json
    dropoff_rho = None
    dropoff_n = 0
    try:
        rows_tc = conn.execute(
            """
            SELECT em.visual_changes_per_min, sa.retention_curve_json
            FROM edit_metrics em
            INNER JOIN (
                SELECT clip_id, retention_curve_json, MAX(observed_date) AS mx
                FROM studio_analytics WHERE retention_curve_json IS NOT NULL AND retention_curve_json != ''
                GROUP BY clip_id
            ) sa ON sa.clip_id = em.clip_id
            WHERE em.visual_changes_per_min IS NOT NULL
            """
        ).fetchall()
        xs, ys = [], []
        for r in rows_tc:
            try:
                curve = json.loads(str(r["retention_curve_json"]))
            except (TypeError, json.JSONDecodeError):
                continue
            pts = curve if isinstance(curve, list) else (curve.get("points") if isinstance(curve, dict) else [])
            if not isinstance(pts, list) or len(pts) < 3:
                continue
            vals: list[float] = []
            for p in pts[:8]:
                if isinstance(p, dict):
                    v = p.get("pct") if p.get("pct") is not None else p.get("retention_pct") if p.get("retention_pct") is not None else p.get("y")
                    if v is not None:
                        vals.append(float(v))
                elif isinstance(p, (int, float)):
                    vals.append(float(p))
            if len(vals) >= 3:
                # Steepest early drop (negative = steeper drop)
                max_drop = max(vals[i] - vals[i + 1] for i in range(len(vals) - 1))
                xs.append(float(r["visual_changes_per_min"]))
                ys.append(-max_drop)
        dropoff_n = len(xs)
        dropoff_rho = _safe_spearman(xs, ys)
    except sqlite3.Error:
        pass
    res["talhe_dropoff"] = {"dropoff_timestamp_rho": dropoff_rho, "n_matched": dropoff_n}

    # 4. Lapida human pref win rate & 5s hold delta
    human_pref_wr = None
    n_clip_ab = 0
    try:
        j_ab = conn.execute(
            "SELECT COUNT(*) FROM human_judgments WHERE task_type='clip_ab' AND COALESCE(undone, 0)=0"
        ).fetchone()
        n_clip_ab = int(j_ab[0]) if j_ab else 0
    except sqlite3.Error:
        pass
    res["lapida_reality"] = {
        "human_pref_win_rate": human_pref_wr,
        "n_clip_ab_judgments": n_clip_ab,
        "retention_5s_delta_vs_unrewritten": None,
        "n_matched": 0,
    }
    return res


# ---------------------------------------------------------------------------
# Track 6: Ops, Registry Integrity & Safety Guardrails
# ---------------------------------------------------------------------------

def eval_ops_and_safety() -> dict[str, Any]:
    reg_path = MODELS_DIR / "registry.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    missing_artifacts = []
    artifact_sizes_kb: dict[str, float] = {}
    for m in reg.get("models", []):
        art = m.get("artifact")
        if art and not str(art).endswith("/"):
            p = PROJECT_ROOT / art
            if p.exists():
                artifact_sizes_kb[m["id"]] = round(p.stat().st_size / 1024.0, 1)
            elif m.get("status") not in ("rejected_overfit",):
                missing_artifacts.append(art)

    cleanup = purge_forbidden_media(dry_run=True)
    return {
        "registry_models_count": len(reg.get("models", [])),
        "registry_tools_count": len(reg.get("tools", [])),
        "missing_active_artifacts": missing_artifacts,
        "artifact_sizes_kb": artifact_sizes_kb,
        "forbidden_media_found": int(cleanup.get("found_count", 0)),
    }


# ---------------------------------------------------------------------------
# Promotion Gate Evaluator
# ---------------------------------------------------------------------------

def evaluate_promotion_gates(
    champion: dict[str, Any],
    duration_baseline: dict[str, Any],
    blind_champion: dict[str, Any],
    leak_check: dict[str, int],
    ops: dict[str, Any],
    br_left_champion: dict[str, Any] | None = None,
    *,
    bateia_1_2_blind: dict[str, Any] | None = None,
    walk_forward_champion: dict[str, Any] | None = None,
    studio_champion: dict[str, Any] | None = None,
    conformal_champion: dict[str, Any] | None = None,
    champion_ref_topk_lift: float | None = None,
    strict_v2: bool = True,
    paired: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """PrismBench hardened promotion policy.

    Prevents promoting models that overfit CV at the expense of walk-forward blind temporal
    accuracy, calibration, Studio retention alignment, or Top-K breakout selection yield.

    With `paired` (`run_challenger_eval`: challenger vs champion on identical clips and splits), the absolute
    `>=60s` and generalization-gap cutoffs are replaced by paired ones, so an unusually hard newest month that hurts
    both models no longer decides the outcome. All other floors stay.
    """
    cv_acc = float(champion["overall"]["pairwise_acc"])
    dur_acc = float(duration_baseline["overall"]["pairwise_acc"])
    ge60_acc = float(champion["ge_60s"]["pairwise_acc"])
    ece = champion["overall"].get("ece")
    brier = champion["overall"].get("brier")
    blind_acc = float(blind_champion["overall"]["pairwise_acc"])
    blind_ge60 = (blind_champion.get("ge_60s") or {}).get("pairwise_acc")

    wf_fallback_used = walk_forward_champion is None
    if wf_fallback_used:
        wf_acc = blind_acc
    else:
        raw_wf = (walk_forward_champion.get("overall") or {}).get("pairwise_acc")
        if raw_wf is None:
            wf_fallback_used = True
            wf_acc = blind_acc
        else:
            wf_acc = float(raw_wf)
    gen_gap = cv_acc - wf_acc

    # Gate: beats Bateia 1.2 (non-inferiority -0.01) on walk-forward/blind, else beats duration by >=2pp
    if strict_v2 and wf_fallback_used:
        beats_bateia = False
    elif bateia_1_2_blind and (bateia_1_2_blind.get("overall") or {}).get("pairwise_acc") is not None:
        b12_acc = float(bateia_1_2_blind["overall"]["pairwise_acc"])
        beats_bateia = wf_acc >= (b12_acc - 0.01)
    else:
        beats_bateia = (cv_acc - dur_acc) >= 0.02

    # Gate: monetizable >=60s floor (CV >= 0.72 and Blind >= 0.75 in strict v2 when available)
    ge60_cv_floor = 0.72 if strict_v2 else 0.58
    ge60_ok = ge60_acc >= ge60_cv_floor
    if strict_v2 and blind_ge60 is not None:
        ge60_ok = ge60_ok and float(blind_ge60) >= 0.75

    # Gate: Top-K breakout lift non-regression
    champ_lift = (champion.get("topk_yield") or {}).get("top20_median_view_lift")
    if champ_lift is not None and champion_ref_topk_lift is not None:
        topk_ok = float(champ_lift) >= float(champion_ref_topk_lift) * 0.95
    elif champ_lift is not None:
        topk_ok = float(champ_lift) >= 1.5
    else:
        topk_ok = True

    # Gate: Studio retention alignment (Track 2C)
    if studio_champion and int(studio_champion.get("n_matched_studio") or 0) >= 20:
        r5 = studio_champion.get("retention_5s_spearman")
        comp = studio_champion.get("completion_pct_spearman")
        watch = studio_champion.get("avg_watch_sec_spearman")
        c_idx = studio_champion.get("survival_c_index")
        ret_rho = r5 if (r5 is not None and int(studio_champion.get("n_retention_5s") or 0) >= 20) else (watch if watch is not None else comp)
        studio_ok = (ret_rho is not None and float(ret_rho) >= 0.15) and (c_idx is None or float(c_idx) >= 0.55)
    else:
        studio_ok = True

    # Gate: Conformal coverage (when intervals are emitted)
    if conformal_champion and conformal_champion.get("emitted"):
        nom = float(conformal_champion.get("nominal_coverage") or 0.85)
        emp = float(conformal_champion.get("empirical_coverage") or 0.0)
        conf_ok = abs(emp - nom) <= 0.05
    else:
        conf_ok = True

    gates = {
        "zero_data_leakage": leak_check["id_overlap"] == 0 and leak_check["source_overlap"] == 0,
        "zero_retained_media": ops["forbidden_media_found"] == 0,
        "registry_artifacts_present": len(ops["missing_active_artifacts"]) == 0,
        "beats_duration_baseline_by_2pp": (cv_acc - dur_acc) >= 0.02,
        "beats_bateia_on_walkforward_blind": beats_bateia,
        "generalization_gap_ok": gen_gap <= 0.04,
        "monetizable_ge60_non_regression": ge60_ok,
        "calibration_ece_ok": ece is not None and float(ece) <= (0.05 if strict_v2 else 0.15),
        "calibration_brier_ok": brier is not None and float(brier) <= (0.22 if strict_v2 else 0.255),
        "topk_breakout_lift_non_regression": topk_ok,
        "studio_retention_alignment_ok": studio_ok,
        "conformal_coverage_ok": conf_ok,
    }
    if br_left_champion and br_left_champion.get("acc_3x") is not None:
        gates["unseen_br_left_generalization"] = float(br_left_champion["acc_3x"]) >= (0.62 if strict_v2 else 0.58)
    if paired is not None:
        del gates["generalization_gap_ok"], gates["monetizable_ge60_non_regression"]

        def _non_inferior(block: dict[str, Any] | None) -> bool:
            return bool(block) and block["delta_pp"] > 0.0 and block["ci80_pp"][0] >= -1.5

        wf_pair = paired.get("walk_forward") or {}
        cv_pair = (paired.get("cv") or {}).get("overall")
        gates["matched_cohort_recomputed"] = bool(paired.get("matched"))
        gates["wf_non_inferior_or_better"] = _non_inferior(wf_pair.get("overall"))
        gates["wf_ge60_non_inferior_or_better"] = _non_inferior(wf_pair.get("ge60"))
        gates["cv_gain_positive"] = bool(cv_pair) and cv_pair["delta_pp"] > 0.0
        ref_gap = paired.get("champion_gap")
        gates["generalization_gap_relative"] = ref_gap is not None and gen_gap <= max(0.04, float(ref_gap) + 0.01) + 1e-9
    return {
        "all_passed": all(gates.values()),
        "n_gates": len(gates),
        "n_passed": sum(1 for v in gates.values() if v),
        "generalization_gap_pp": round(gen_gap * 100.0, 2),
        "walk_forward_fallback_used": wf_fallback_used,
        "conformal_emitted": bool(conformal_champion and conformal_champion.get("emitted")),
        "gates": gates,
    }


# ---------------------------------------------------------------------------
# Markdown Leaderboard Renderer
# ---------------------------------------------------------------------------

def render_leaderboard_markdown(lb: dict[str, Any]) -> str:
    wf_warn = " · **WARNING: `walk_forward_fallback_used: true`**" if lb["promotion_gates"].get("walk_forward_fallback_used") else ""
    lines = [
        f"# {BENCHMARK_VERSION} — Official Multi-Track Leaderboard",
        "",
        f"**Generated:** `{lb['generated_at_utc']}` · **Active Champion:** `{lb['active_champion']}` · **Promotion Gates:** `{'ALL PASSED' if lb['promotion_gates']['all_passed'] else 'ACTION REQUIRED'}`{wf_warn}",
        "",
        "---",
        "",
        "## Track 1 & 2 — Primary Channel Ranking (5-Fold Source-Grouped CV & Blind Temporal Hold-out)",
        "",
        "| Model ID | 5-Fold CV Acc (95% CI) | CV `>=60s` | CV EVQA (`0.6·ρ+0.4·r`) | CV Comments `ρ` | CV ECE / Brier | Blind Temporal (`id/src overlap=0`) | Blind `>=60s` | Tier A/B vs C Lift |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    cv_map = lb["tracks"]["own_5fold_cv"]["models"]
    bt_map = lb["tracks"]["own_blind_temporal"]["models"]
    order = [
        "lume-farol-3.1",
        "lume-farol-3.0",
        "lume-farol-2.3",
        "lume-farol-2.2",
        "lume-farol-2.1",
        "lume-farol-2.0",
        "lume-farol-2.0-pca16",
        "lume-bateia-1.3",
        "lume-bateia-1.2",
        "lume-bateia-1.0",
        "baseline-duration-only",
        "lume-quilate-1.0",
        "lume-quilate-1.0-qlora",
    ]
    for mid in order:
        cv = cv_map.get(mid)
        bt = bt_map.get(mid)
        if not cv and not bt:
            continue
        if cv:
            ov = cv["overall"]
            ci = ov.get("ci95")
            ci_s = f"[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]" if ci else ""
            cv_str = f"**{ov['pairwise_acc']*100:.2f}%** {ci_s}" if mid == lb["active_champion"] else f"{ov['pairwise_acc']*100:.2f}% {ci_s}"
            ge60_str = f"{cv['ge_60s']['pairwise_acc']*100:.2f}%" if cv.get("ge_60s", {}).get("n_pairs") else "—"
            evqa_v = (cv.get("evqa_all") or {}).get("evqa_composite")
            evqa_str = f"{evqa_v:+.4f}" if evqa_v is not None else "—"
            rc = cv.get("spearman_comments")
            rc_str = f"{rc:+.4f}" if rc is not None else "—"
            cal_str = f"{ov.get('ece', '—')} / {ov.get('brier', '—')}"
            lift = cv.get("tier_ab_vs_c_view_lift")
            lift_str = f"{lift:.1f}×" if lift is not None else "—"
        else:
            cv_str = ge60_str = evqa_str = rc_str = cal_str = lift_str = "—"

        if bt:
            bov = bt["overall"]
            bt_str = f"**{bov['pairwise_acc']*100:.2f}%** (`n={bov['n_pairs']}`)" if mid == lb["active_champion"] else f"{bov['pairwise_acc']*100:.2f}% (`n={bov['n_pairs']}`)"
            bge = bt.get("ge_60s") or {}
            bge_str = f"{bge['pairwise_acc']*100:.2f}%" if bge.get("n_pairs") else "—"
        else:
            bt_str = bge_str = "—"

        lines.append(f"| `{mid}` | {cv_str} | {ge60_str} | {evqa_str} | {rc_str} | {cal_str} | {bt_str} | {bge_str} | {lift_str} |")

    # Track 2B & 2C: Walk-Forward Temporal CV & TikTok Studio Retention Alignment
    wf_map = (lb["tracks"].get("own_walk_forward_cv") or {}).get("models") or {}
    if wf_map:
        lines.extend([
            "",
            "## Track 2B — Expanding-Window Walk-Forward Temporal CV (Source-Disjoint)",
            "",
            "| Model ID | Pooled WF Acc (Cluster 95% CI) | WF `>=60s` | NDCG@5 | Top-20% Lift | Recall@Top-20% (`>=3k`) | AURC | Conformal (85%) | Exploit Acc |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for mid, wm in wf_map.items():
            ov = wm.get("overall") or {}
            ci = ov.get("ci95")
            ci_s = f"[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]" if ci else ""
            tk = wm.get("topk_yield") or {}
            r3 = f"{tk['breakout_recall_3k_top20']*100:.1f}%" if tk.get("breakout_recall_3k_top20") is not None else "—"
            ge = wm.get("ge_60s") or {}
            ge_s = f"{ge['pairwise_acc']*100:.2f}%" if ge.get("n_pairs") else "—"
            n5_s = f"{tk['ndcg_5']:.3f}" if tk.get("ndcg_5") is not None else "—"
            lf_s = f"{tk['top20_median_view_lift']:.2f}×" if tk.get("top20_median_view_lift") is not None else "—"
            cf = wm.get("conformal") or {}
            cf_s = cf.get("label") or "not emitted"
            ex_acc = cf.get("exploit_slice_acc") if cf.get("exploit_slice_acc") is not None else ov.get("exploit_slice_acc")
            ex_s = f"{ex_acc*100:.1f}%" if ex_acc is not None else "—"
            lines.append(f"| `{mid}` | {ov.get('pairwise_acc', 0)*100:.2f}% {ci_s} | {ge_s} | {n5_s} | {lf_s} | {r3} | {ov.get('aurc', '—')} | {cf_s} | {ex_s} |")

    st_map = (lb["tracks"].get("studio_retention_alignment") or {}).get("models") or {}
    if st_map:
        lines.extend([
            "",
            "## Track 2C — TikTok Studio Retention & High-Taste Multi-Objective Alignment",
            "",
            "| Model ID | Matched Clips | 5s Hold `ρ` | Completion `ρ` | Avg Watch `ρ` | Survival C-Index | Saves+Follows `ρ` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for mid, sm in st_map.items():
            lines.append(
                f"| `{mid}` | `{sm.get('n_matched_studio', 0)}` | `{sm.get('retention_5s_spearman', '—')}` | "
                f"`{sm.get('completion_pct_spearman', '—')}` | `{sm.get('avg_watch_sec_spearman', '—')}` | "
                f"`{sm.get('survival_c_index', '—')}` | `{sm.get('high_taste_saves_follows_spearman', '—')}` |"
            )

    # Track 3: Unseen external creators
    ext_map = lb["tracks"]["unseen_external_creators"]["models"]
    lines.extend([
        "",
        "## Track 3 — Channel-Disjoint Unseen External Creators",
        "",
        "| Model ID | All Pairs (`>=3.2×`) | High-Contrast (`>=10×`) | Brier | ECE |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for mid, em in ext_map.items():
        all_p = em.get("all_3x") or {}
        hi_p = em.get("high_contrast_10x") or {}
        a_s = f"{all_p['pairwise_acc']*100:.2f}% (`n={all_p['n_pairs']}`)" if all_p.get("n_pairs") else "—"
        h_s = f"{hi_p['pairwise_acc']*100:.2f}% (`n={hi_p['n_pairs']}`)" if hi_p.get("n_pairs") else "—"
        lines.append(f"| `{mid}` | {a_s} | {h_s} | {all_p.get('brier', '—')} | {all_p.get('ece', '—')} |")

    # Track 4: Live prospective 1d / 3d / 1w (SQLite-unified, matched channel+bucket+±14d)
    prosp = lb["tracks"]["prospective_live"]
    lines.extend([
        "",
        "## Track 4 — Live Prospective Matched Reality (`1d` / `3d` / `1w`, SQLite Unified)",
        "",
        "| Model ID | Logged (SQLite) | Locked `1d` | `1d` Matched Pairwise (`>=2×`) | `1d` EVQA | `1d` Top-20% Lift | Locked `3d` | Locked `1w` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for mid, pm in prosp.items():
        d1 = pm.get("d1") or {}
        d3 = pm.get("d3") or {}
        w1 = pm.get("w1") or {}
        p2x = f"{d1['pairwise_acc_2x']*100:.1f}% (`n={d1['n_pairs_2x']}`)" if d1.get("pairwise_acc_2x") is not None else "—"
        ev = f"{d1['evqa_composite']:+.4f}" if d1.get("evqa_composite") is not None else "—"
        lf = (d1.get("topk_yield") or {}).get("top20_median_view_lift")
        lf_s = f"{lf:.2f}×" if lf is not None else "—"
        lines.append(f"| `{mid}` | `{pm['n_logged']}` (`{pm.get('n_sqlite', pm['n_logged'])}`) | `{d1.get('n_graded', 0)}` | {p2x} | {ev} | {lf_s} | `{d3.get('n_graded', 0)}` | `{w1.get('n_graded', 0)}` |")

    # Track 5 & 6 summary
    eco = lb["tracks"]["ecosystem_health"]
    ops = lb["tracks"]["ops_and_safety"]
    gates = lb["promotion_gates"]["gates"]
    rep = eco.get("lume-faisca-1.0") or {}
    rts = rep.get("target_scorer") or {}
    rrk = rep.get("reply_ranker") or {}
    rexp = rep.get("experiment") or {}
    cut = eco.get("lume-talhe-1.1") or eco.get("lume-talhe-1.0") or {}
    qui = eco.get("lume-lapida-1.2") or eco.get("lume-lapida-1.0") or {}
    prp = eco.get("lume-propose-1.0") or {}
    vei = eco.get("lume-veio-2.0") or {}
    jdg = eco.get("human_judging") or {}

    lines.extend([
        "",
        "## Track 5 — Companion Models & Human Judging (`Faísca`, `Talhe`, `Lapida`, `Propose`, `Veio`, Judging)",
        "",
        "| Model / Component | Primary Metric | Baseline / Reference | Sample / Readiness | Status |",
        "| :--- | :--- | :--- | :--- | :---: |",
        f"| `lume-faisca-target-1.0` | AUC `≥1` = `{rts.get('group_5fold_auc_ge1', '—')}` · PR-AUC `≥3` = `{rts.get('group_5fold_pr_auc_ge3', '—')}` · Low-likes AUC = `{rts.get('low_likes_auc_ge1', '—')}` | Heuristic AUC `{rts.get('baseline_heuristic_auc_ge1', '—')}` / PR-AUC `≥3` `{rts.get('baseline_heuristic_pr_auc_ge3', '—')}` | `{rts.get('n_eligible', '—')}` comments / `{rts.get('n_clips', '—')}` clips | `{'PROMOTED' if rts.get('promoted') else 'FALLBACK'}` |",
        f"| `lume-faisca-ranker-1.0` | OOF All = `{rrk.get('oof_acc_all', '—')}` · Engagement = `{rrk.get('oof_acc_engagement', '—')}` · **Owner = `{rrk.get('oof_acc_owner', '—')}`** | Heuristic All `{rrk.get('baseline_heuristic_all', '—')}` / Owner `{rrk.get('baseline_heuristic_owner', '—')}` | `{rrk.get('n_pairs_total', '—')}` pairs (`{rrk.get('n_pairs_owner', 0)}` owner) | `{'PROMOTED' if rrk.get('promoted') else 'GATED'}` |",
        f"| `lume-talhe-1.1` | Median score = `{cut.get('median_edit_score', '—')}` · Dead air = `{cut.get('median_first_speech_delay_sec', '—')}s` · Drop-off `ρ` = `{cut.get('dropoff_timestamp_rho', '—')}` (`n={cut.get('n_matched', 0)}`) | `ρ(cuts/min, views)` = `{cut.get('spearman_vpm_vs_views', '—')}` · `ρ(score, comments)` = `{cut.get('spearman_score_vs_comments', '—')}` (`n={cut.get('mature_matched', 0)}`) | `{cut.get('clips_audited', 0)}` clips audited (learned policy) | `ACTIVE` |",
        f"| `lume-lapida-1.2` | Factual-overlap gate = `{(qui.get('factual_gate_pass_rate') or 0)*100:.1f}%` · Median latency = `{qui.get('median_latency_sec', '—')}s` · Human pref = `{qui.get('human_pref_win_rate', '—')}` | `Farol` lift = `+{qui.get('farol3_title_lift', 0.0)}` · 5s-hold Δ = `{qui.get('retention_5s_delta_vs_unrewritten', '—')}` (`n={qui.get('n_matched', 0)}`) | Warm `Qwen3-4B` worker (0 extra VRAM) | `ACTIVE` |",
        f"| `lume-propose-1.0` | Oracle Recall@5 = `{prp.get('oracle_recall_at_5', '—')}` · Tier-A rate = `{prp.get('tier_a_rate', '—')}` · Intra-slate cos = `{prp.get('mean_intra_slate_cosine', '—')}` | Backlog total = `{prp.get('backlog_total', 0)}` | Oracle matched clips = `{prp.get('oracle_matched_clips', 0)}` | `ACTIVE` |",
        f"| `lume-veio-2.0` | Clips/src-hr = `{vei.get('realized_clips_per_source_hour', '—')}` · PU Top-20% hit rate = `{vei.get('pu_top20_hit_rate', '—')}` | Published clips = `{vei.get('total_clips_published', 0)}` / `{vei.get('total_source_hours', 0)}`h | `{vei.get('discoveries_total', 0)}` discoveries tracked | `ACTIVE` |",
        f"| `human_judging` | Active judgments = `{jdg.get('total_active_judgments', 0)}` · Weight ver = `{jdg.get('weight_version', '—')}` (`{jdg.get('weight_versions', 0)}` versions) | Tasks: `{jdg.get('by_task', {})}` | Faísca exp arms: `{rexp.get('experiment_arms', {})}` | `ACTIVE` |",
        "",
        "## Track 6 — Ops, Safety & Promotion Gates",
        "",
        f"* **Safety & Integrity:** Registry models = `{ops['registry_models_count']}` · Missing artifacts = `{len(ops['missing_active_artifacts'])}` · Residual media = `{ops['forbidden_media_found']}`.",
        "",
        "### Promotion Gate Checklist",
        "",
    ])
    for gname, ok in gates.items():
        lines.append(f"- [{'x' if ok else ' '}] `{gname}`")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def run_prismbench(seed: int = 42, save_outputs: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    own_mature = _load_own_mature()
    ext_all = _load_external_transcribed()

    # Load cached Qwen3-4B embeddings if available
    emb_map: dict[str, np.ndarray] = {}
    emb_path = DATA_DIR / "qwen3_4b_embeddings.npz"
    if emb_path.exists():
        npz = np.load(emb_path, allow_pickle=False)
        for cid, vec in zip(npz["clip_ids"], npz["embeddings"]):
            emb_map[str(cid)] = vec.astype(np.float32)

    # Channel-disjoint unseen external split matching phase3_val_external_pairs.jsonl
    val_pairs_jsonl = _load_jsonl(DATA_DIR / "phase3_val_external_pairs.jsonl")
    val_channels = {r["channel"] for r in val_pairs_jsonl}
    ext_train = [r for r in ext_all if r["_channel"] not in val_channels]
    ext_val = [r for r in ext_all if r["_channel"] in val_channels]
    ext_train_pt = [r for r in ext_train if r["_lang"] == "pt"]

    # Source-disjoint temporal split on primary channel (newest 25% frozen blind)
    own_sorted = sorted(own_mature, key=lambda r: str(r.get("published_at") or ""))
    split_idx = int(len(own_sorted) * 0.75)
    own_test = own_sorted[split_idx:]
    test_sources = {_source_key(r) for r in own_test}
    own_train_temp = [r for r in own_sorted[:split_idx] if _source_key(r) not in test_sources]

    leak_check = assert_zero_leakage(
        {str(r["clip_id"]) for r in own_train_temp},
        {str(r["clip_id"]) for r in own_test},
        {_source_key(r) for r in own_train_temp},
        test_sources,
    )

    # Dataset SHA-256 manifest
    manifest = {
        "benchmark_version": BENCHMARK_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "dataset_sha256": {
            fn: sha256_file(DATA_DIR / fn)
            for fn in ("own_channel.jsonl", "viral_public.jsonl", "viral_tiktok_public.jsonl", "viral_en_public.jsonl", "qwen3_4b_embeddings.npz")
        },
        "splits": {
            "own_mature_n": len(own_mature),
            "own_with_qwen3_emb_n": sum(1 for r in own_mature if str(r["clip_id"]) in emb_map),
            "own_train_temporal_n": len(own_train_temp),
            "own_blind_temporal_n": len(own_test),
            "ext_transcribed_n": len(ext_all),
            "ext_val_channels_n": len(val_channels),
            "leak_check": leak_check,
        },
    }

    # --- Track 1 (5-Fold Source-Grouped CV) & Track 2 (Blind Temporal Hold-out) ---
    folds = make_group_kfolds(own_mature, k=5)
    cv_models: dict[str, Any] = {}
    blind_models: dict[str, Any] = {}
    ext_models: dict[str, Any] = {}

    # 1. Baseline: Duration-Only
    dur_scores_all = np.array([-float(r["duration_sec"]) for r in own_mature], dtype=np.float64)
    cv_models["baseline-duration-only"] = evaluate_model_scores(own_mature, dur_scores_all, seed=seed)
    dur_scores_test = np.array([-float(r["duration_sec"]) for r in own_test], dtype=np.float64)
    blind_models["baseline-duration-only"] = evaluate_model_scores(own_test, dur_scores_test, seed=seed)

    # 2. Prism Sieve 1.0 (Core-8 + duration, Track A only)
    oof_s10 = np.zeros(len(own_mature), dtype=np.float64)
    for val_idx in folds:
        val_set = set(val_idx)
        tr = [own_mature[i] for i in range(len(own_mature)) if i not in val_set]
        va = [own_mature[i] for i in val_idx]
        fe = FoldFeaturizer(CORE_STYLOMETRY_8, include_duration=True, use_tfidf=False).fit(tr)
        pairs = build_view_pairs(tr, min_margin=1.10)
        X_tr = fe.transform(tr)
        w = _fit_and_score_pairs(X_tr, [(hi, lo, m) for hi, lo, m, _ in pairs], l2_reg=15.0)
        oof_s10[val_idx] = fe.transform(va) @ w
    cv_models["lume-bateia-1.0"] = evaluate_model_scores(own_mature, oof_s10, seed=seed)

    fe_s10_t = FoldFeaturizer(CORE_STYLOMETRY_8, include_duration=True, use_tfidf=False).fit(own_train_temp)
    w_s10_t = _fit_and_score_pairs(fe_s10_t.transform(own_train_temp), [(hi, lo, m) for hi, lo, m, _ in build_view_pairs(own_train_temp)], l2_reg=15.0)
    blind_models["lume-bateia-1.0"] = evaluate_model_scores(own_test, fe_s10_t.transform(own_test) @ w_s10_t, seed=seed)

    # 3. Prism Sieve 1.2 (Stylometry-11 + PT-BR within-channel transfer)
    ext_pairs_pt_3x = _build_ext_pairs(ext_train_pt, min_ratio=3.2, max_per_ch=45, seed=seed)
    oof_s12 = np.zeros(len(own_mature), dtype=np.float64)
    for val_idx in folds:
        val_set = set(val_idx)
        tr = [own_mature[i] for i in range(len(own_mature)) if i not in val_set]
        va = [own_mature[i] for i in val_idx]
        fe = FoldFeaturizer(V2_COMMENT_SPARK_11, include_duration=True, use_tfidf=False).fit(tr)
        X_tr = fe.transform(tr)
        X_ext = fe.transform(ext_train_pt)
        own_p = [(hi, lo, m) for hi, lo, m, _ in build_composite_pairs(tr, comment_weight=0.20)]
        off = len(tr)
        comb_p = own_p + [(hi + off, lo + off, m * 0.20) for hi, lo, m in ext_pairs_pt_3x]
        w = _fit_and_score_pairs(np.vstack([X_tr, X_ext]), comb_p, l2_reg=15.0)
        oof_s12[val_idx] = fe.transform(va) @ w
    cv_models["lume-bateia-1.2"] = evaluate_model_scores(own_mature, oof_s12, seed=seed)

    fe_s12_t = FoldFeaturizer(V2_COMMENT_SPARK_11, include_duration=True, use_tfidf=False).fit(own_train_temp)
    X_own_t = fe_s12_t.transform(own_train_temp)
    X_ext_t = fe_s12_t.transform(ext_train_pt)
    off_t = len(own_train_temp)
    w_s12_t = _fit_and_score_pairs(
        np.vstack([X_own_t, X_ext_t]),
        [(hi, lo, m) for hi, lo, m, _ in build_composite_pairs(own_train_temp, comment_weight=0.20)]
        + [(hi + off_t, lo + off_t, m * 0.20) for hi, lo, m in ext_pairs_pt_3x],
        l2_reg=15.0,
    )
    blind_models["lume-bateia-1.2"] = evaluate_model_scores(own_test, fe_s12_t.transform(own_test) @ w_s12_t, seed=seed)

    # Helper to evaluate external unseen creator pairs (>=3.2x and >=10x)
    def _eval_unseen_ext(score_by_id: dict[str, float]) -> dict[str, Any]:
        all_flags, all_probs, all_labels = [], [], []
        hi_flags, hi_probs, hi_labels = [], [], []
        vals = list(score_by_id.values())
        std = float(np.std(vals)) if len(vals) > 1 else 1.0
        beta = 0.75 / std if std > 1e-8 else 1.0
        for row in val_pairs_jsonl:
            sa = score_by_id.get(str(row["clip_a_id"]))
            sb = score_by_id.get(str(row["clip_b_id"]))
            if sa is None or sb is None:
                continue
            p_a = float(sigmoid(np.array([(sa - sb) * beta]))[0])
            y = 1 if row["winner"] == "A" else 0
            ok = 1.0 if ((p_a >= 0.5 and y == 1) or (p_a < 0.5 and y == 0)) else 0.0
            all_flags.append(ok); all_probs.append(p_a); all_labels.append(y)
            if float(row.get("view_ratio") or 0.0) >= 10.0:
                hi_flags.append(ok); hi_probs.append(p_a); hi_labels.append(y)
        return {
            "all_3x": {
                "n_pairs": len(all_flags),
                "pairwise_acc": round(sum(all_flags) / len(all_flags), 4) if all_flags else None,
                "ci95": bootstrap_ci(all_flags, seed=seed),
                "brier": brier_score(all_probs, all_labels),
                "ece": expected_calibration_error(all_probs, all_labels),
            },
            "high_contrast_10x": {
                "n_pairs": len(hi_flags),
                "pairwise_acc": round(sum(hi_flags) / len(hi_flags), 4) if hi_flags else None,
                "ci95": bootstrap_ci(hi_flags, seed=seed),
                "brier": brier_score(hi_probs, hi_labels),
                "ece": expected_calibration_error(hi_probs, hi_labels),
            },
        }

    ext_val_s12_scores = fe_s12_t.transform(ext_val) @ w_s12_t
    ext_models["lume-bateia-1.2"] = _eval_unseen_ext({str(r["clip_id"]): float(s) for r, s in zip(ext_val, ext_val_s12_scores)})

    # 4. Prism Oracle 2.0 (Fused Stylometry-11 + Frozen Qwen3-4B PCA-24) & Pure PCA-16 Specialist
    own_emb = [r for r in own_mature if str(r["clip_id"]) in emb_map]
    ext_train_emb = [r for r in ext_train if str(r["clip_id"]) in emb_map]
    ext_val_emb = [r for r in ext_val if str(r["clip_id"]) in emb_map]

    if len(own_emb) >= 40:
        folds_emb = make_group_kfolds(own_emb, k=5)
        own_emb_sorted = sorted(own_emb, key=lambda r: str(r.get("published_at") or ""))
        sp_e = int(len(own_emb_sorted) * 0.75)
        own_emb_test = own_emb_sorted[sp_e:]
        ts_e = {_source_key(r) for r in own_emb_test}
        own_emb_train = [r for r in own_emb_sorted[:sp_e] if _source_key(r) not in ts_e]
        assert_zero_leakage(
            {str(r["clip_id"]) for r in own_emb_train},
            {str(r["clip_id"]) for r in own_emb_test},
            {_source_key(r) for r in own_emb_train},
            ts_e,
        )
        ext_pairs_3x_emb = _build_ext_pairs(ext_train_emb, min_ratio=3.2, max_per_ch=35, seed=seed)

        for mid, pca_k, use_sty, use_ext, l2_reg, aux_w in (
            ("lume-farol-2.0", 24, True, True, 45.0, 0.30),
            ("lume-farol-2.0-pca16", 16, False, False, 40.0, 0.0),
        ):
            oof = np.zeros(len(own_emb), dtype=np.float64)
            for val_idx in folds_emb:
                val_set = set(val_idx)
                tr = [own_emb[i] for i in range(len(own_emb)) if i not in val_set]
                va = [own_emb[i] for i in val_idx]
                pool = tr + ext_train_emb if use_ext else tr
                fe = InsideFoldProbeFeaturizer(pca_k=pca_k, use_sty=use_sty, use_emb=True).fit(pool, emb_map)
                X_tr = fe.transform(tr, emb_map)
                own_p = [(hi, lo, m) for hi, lo, m, _ in build_composite_pairs(tr, comment_weight=0.20)]
                if use_ext and ext_pairs_3x_emb:
                    X_ex = fe.transform(ext_train_emb, emb_map)
                    off = len(tr)
                    w = _fit_and_score_pairs(
                        np.vstack([X_tr, X_ex]),
                        own_p + [(hi + off, lo + off, m * aux_w) for hi, lo, m in ext_pairs_3x_emb],
                        l2_reg=l2_reg,
                    )
                else:
                    w = _fit_and_score_pairs(X_tr, own_p, l2_reg=l2_reg)
                oof[val_idx] = fe.transform(va, emb_map) @ w
            cv_models[mid] = evaluate_model_scores(own_emb, oof, seed=seed)

            pool_t = own_emb_train + ext_train_emb if use_ext else own_emb_train
            fe_t = InsideFoldProbeFeaturizer(pca_k=pca_k, use_sty=use_sty, use_emb=True).fit(pool_t, emb_map)
            X_own_et = fe_t.transform(own_emb_train, emb_map)
            own_pt = [(hi, lo, m) for hi, lo, m, _ in build_composite_pairs(own_emb_train, comment_weight=0.20)]
            if use_ext and ext_pairs_3x_emb:
                X_ex_t = fe_t.transform(ext_train_emb, emb_map)
                off_et = len(own_emb_train)
                w_et = _fit_and_score_pairs(
                    np.vstack([X_own_et, X_ex_t]),
                    own_pt + [(hi + off_et, lo + off_et, m * aux_w) for hi, lo, m in ext_pairs_3x_emb],
                    l2_reg=l2_reg,
                )
            else:
                w_et = _fit_and_score_pairs(X_own_et, own_pt, l2_reg=l2_reg)

            blind_models[mid] = evaluate_model_scores(own_emb_test, fe_t.transform(own_emb_test, emb_map) @ w_et, seed=seed)
            ext_val_s = fe_t.transform(ext_val_emb, emb_map) @ w_et
            ext_models[mid] = _eval_unseen_ext({str(r["clip_id"]): float(s) for r, s in zip(ext_val_emb, ext_val_s)})

        # 4b. Prism Oracle 2.1 Candidate: PCA-16 + Stylometry-11 + >=10x High-Contrast Transfer + Core-8 Sieve Hybrid
        ext_pairs_10x_emb = _build_ext_pairs(ext_train_emb, min_ratio=10.0, max_per_ch=25, seed=seed)
        oof_21 = np.zeros(len(own_emb), dtype=np.float64)
        for val_idx in folds_emb:
            val_set = set(val_idx)
            tr = [own_emb[i] for i in range(len(own_emb)) if i not in val_set]
            va = [own_emb[i] for i in val_idx]
            fe_p = InsideFoldProbeFeaturizer(pca_k=16, use_sty=True, use_emb=True).fit(tr + ext_train_emb, emb_map)
            X_tr_p = fe_p.transform(tr, emb_map)
            own_p = [(hi, lo, m) for hi, lo, m, _ in build_composite_pairs(tr, comment_weight=0.20)]
            if ext_pairs_10x_emb:
                X_ex_p = fe_p.transform(ext_train_emb, emb_map)
                off = len(tr)
                w_p = _fit_and_score_pairs(
                    np.vstack([X_tr_p, X_ex_p]),
                    own_p + [(hi + off, lo + off, m * 0.25) for hi, lo, m in ext_pairs_10x_emb],
                    l2_reg=45.0,
                )
            else:
                w_p = _fit_and_score_pairs(X_tr_p, own_p, l2_reg=45.0)
            s_probe_tr = X_tr_p @ w_p
            s_probe_va = fe_p.transform(va, emb_map) @ w_p

            fe_c = FoldFeaturizer(CORE_STYLOMETRY_8, include_duration=True, use_tfidf=False).fit(tr)
            X_tr_c = fe_c.transform(tr)
            w_c = _fit_and_score_pairs(X_tr_c, [(hi, lo, m) for hi, lo, m, _ in build_view_pairs(tr, min_margin=1.10)], l2_reg=15.0)
            s_sieve_tr = X_tr_c @ w_c
            s_sieve_va = fe_c.transform(va) @ w_c

            # Z-standardize each component strictly on the training fold before blending
            zp = (s_probe_va - float(np.mean(s_probe_tr))) / max(float(np.std(s_probe_tr)), 1e-6)
            zs = (s_sieve_va - float(np.mean(s_sieve_tr))) / max(float(np.std(s_sieve_tr)), 1e-6)
            oof_21[val_idx] = 0.60 * zp + 0.40 * zs
        cv_models["lume-farol-2.1"] = evaluate_model_scores(own_emb, oof_21, seed=seed)

        fe_p_t = InsideFoldProbeFeaturizer(pca_k=16, use_sty=True, use_emb=True).fit(own_emb_train + ext_train_emb, emb_map)
        X_own_pt = fe_p_t.transform(own_emb_train, emb_map)
        own_p_t = [(hi, lo, m) for hi, lo, m, _ in build_composite_pairs(own_emb_train, comment_weight=0.20)]
        if ext_pairs_10x_emb:
            X_ex_pt = fe_p_t.transform(ext_train_emb, emb_map)
            off_pt = len(own_emb_train)
            w_pt = _fit_and_score_pairs(
                np.vstack([X_own_pt, X_ex_pt]),
                own_p_t + [(hi + off_pt, lo + off_pt, m * 0.25) for hi, lo, m in ext_pairs_10x_emb],
                l2_reg=45.0,
            )
        else:
            w_pt = _fit_and_score_pairs(X_own_pt, own_p_t, l2_reg=45.0)
        sp_tr = X_own_pt @ w_pt
        sp_te = fe_p_t.transform(own_emb_test, emb_map) @ w_pt
        sp_ex = fe_p_t.transform(ext_val_emb, emb_map) @ w_pt

        fe_c_t = FoldFeaturizer(CORE_STYLOMETRY_8, include_duration=True, use_tfidf=False).fit(own_emb_train)
        X_own_ct = fe_c_t.transform(own_emb_train)
        w_ct = _fit_and_score_pairs(X_own_ct, [(hi, lo, m) for hi, lo, m, _ in build_view_pairs(own_emb_train, min_margin=1.10)], l2_reg=15.0)
        sc_tr = X_own_ct @ w_ct
        sc_te = fe_c_t.transform(own_emb_test) @ w_ct
        sc_ex = fe_c_t.transform(ext_val_emb) @ w_ct

        zp_te = (sp_te - float(np.mean(sp_tr))) / max(float(np.std(sp_tr)), 1e-6)
        zs_te = (sc_te - float(np.mean(sc_tr))) / max(float(np.std(sc_tr)), 1e-6)
        blind_models["lume-farol-2.1"] = evaluate_model_scores(own_emb_test, 0.60 * zp_te + 0.40 * zs_te, seed=seed)

        zp_ex = (sp_ex - float(np.mean(sp_tr))) / max(float(np.std(sp_tr)), 1e-6)
        zs_ex = (sc_ex - float(np.mean(sc_tr))) / max(float(np.std(sc_tr)), 1e-6)
        ext_models["lume-farol-2.1"] = _eval_unseen_ext({
            str(r["clip_id"]): float(s) for r, s in zip(ext_val_emb, 0.60 * zp_ex + 0.40 * zs_ex)
        })

        # 4c. Lume Farol 2.2 Champion (Dual-Embedding Opening-5s Hook PCA-6 + Tension + Tri-Branch Ensemble)
        hook_emb_path = DATA_DIR / "qwen3_4b_hook_embeddings.npz"
        if hook_emb_path.exists():
            from train_lume_farol_2_2 import _fit_tri_branch, _predict_tri_branch

            hnpz = np.load(hook_emb_path, allow_pickle=False)
            hook_map = {str(c): v.astype(np.float32) for c, v in zip(hnpz["clip_ids"], hnpz["embeddings"])}
            if all(str(r["clip_id"]) in hook_map for r in own_emb):
                oof_22 = np.zeros(len(own_emb), dtype=np.float64)
                for val_idx in folds_emb:
                    vset = set(val_idx)
                    tr = [own_emb[i] for i in range(len(own_emb)) if i not in vset]
                    va = [own_emb[i] for i in val_idx]
                    st_f = _fit_tri_branch(tr, ext_train_emb, emb_map, hook_map, ext_pairs_10x_emb)
                    oof_22[val_idx] = _predict_tri_branch(st_f, va, emb_map, hook_map)
                cv_models["lume-farol-2.2"] = evaluate_model_scores(own_emb, oof_22, seed=seed)

                st_b = _fit_tri_branch(own_emb_train, ext_train_emb, emb_map, hook_map, ext_pairs_10x_emb)
                blind_models["lume-farol-2.2"] = evaluate_model_scores(
                    own_emb_test, _predict_tri_branch(st_b, own_emb_test, emb_map, hook_map), seed=seed
                )
                ext_s_22 = _predict_tri_branch(st_b, ext_val_emb, emb_map, hook_map)
                ext_models["lume-farol-2.2"] = _eval_unseen_ext({str(r["clip_id"]): float(s) for r, s in zip(ext_val_emb, ext_s_22)})

                # 4d. Lume Farol 2.3 & 4e. Lume Farol 3.0 (Multi-Teacher Cloud-Distilled Local 4B)
                t_slugs = ["qwen4-35b-a3b", "qwen3-embedding-8b"]
                t_paths = [(DATA_DIR / f"cloud_{s}_embeddings.npz", DATA_DIR / f"cloud_{s}_hook_embeddings.npz") for s in t_slugs]
                if all(fp.exists() and hp.exists() for fp, hp in t_paths):
                    from eval_cloud_teacher import _fit_distilled_local_student, _prepare_local_fold_cache
                    from train_lume_farol_2_3 import DEFAULT_ALPHA, _load_npz
                    from train_lume_farol_3_0 import (
                        DEFAULT_ALPHA as ALPHA_3_0,
                        committee_teacher_scores_fast,
                        fit_farol_3_0_state,
                        load_beats_cache,
                        load_rubric_cache,
                        predict_farol_3_0_branches,
                    )

                    t_maps = {s: (_load_npz(fp), _load_npz(hp)) for s, (fp, hp) in zip(t_slugs, t_paths)}
                    br_left_models: dict[str, Any] = {}
                    n_br_left_channels = 0
                    # Cloud teacher maps work even when newer matured clips arrive after cloud extraction
                    has_min_cloud = sum(
                        1 for r in own_emb if all(str(r["clip_id"]) in e and str(r["clip_id"]) in h for e, h in t_maps.values())
                    ) >= 60
                    if has_min_cloud:
                        import train_lume_farol_3_0 as tf30
                        from train_lume_farol_3_1 import (
                            DEFAULT_ALPHA as ALPHA_3_1,
                            DEFAULT_MARGIN_TEMP as MARGIN_TEMP_3_1,
                            build_br_within_channel_pairs,
                            eval_br_channel_disjoint,
                            fast_pca_top_k_rsvd,
                            fit_farol_3_1_state,
                            load_br_left_corpus,
                            load_studio_signals,
                            make_channel_kfolds,
                            predict_farol_3_1_branches,
                        )
                        tf30.fast_pca_top_k = fast_pca_top_k_rsvd

                        t_ext: dict[str, tuple[list[dict[str, Any]], list[tuple[int, int, float]]]] = {}
                        for s, (e, _) in t_maps.items():
                            et = [r for r in ext_train if str(r["clip_id"]) in e]
                            t_ext[s] = (et, _build_ext_pairs(et, min_ratio=10.0, max_per_ch=25, seed=seed))

                        def _comm_for(tr_recs: list[dict[str, Any]]) -> tuple[np.ndarray, dict[str, float]]:
                            tr_c = [
                                r for r in tr_recs
                                if all(str(r["clip_id"]) in e and str(r["clip_id"]) in h for e, h in t_maps.values())
                            ]
                            if len(tr_c) < 30:
                                return np.zeros(len(tr_recs), dtype=np.float64), {}
                            sc = committee_teacher_scores_fast(tr_c, t_maps, t_ext)
                            cmap = {str(r["clip_id"]): float(v) for r, v in zip(tr_c, sc)}
                            arr = np.array([cmap.get(str(r["clip_id"]), 0.0) for r in tr_recs], dtype=np.float64)
                            return arr, cmap

                        comm_folds: list[np.ndarray] = []
                        comm_fold_maps: list[dict[str, float]] = []
                        oof_23 = np.zeros(len(own_emb), dtype=np.float64)
                        for val_idx in folds_emb:
                            vset = set(val_idx)
                            tr = [own_emb[i] for i in range(len(own_emb)) if i not in vset]
                            va = [own_emb[i] for i in val_idx]
                            comm_tr, comm_map = _comm_for(tr)
                            comm_folds.append(comm_tr)
                            comm_fold_maps.append(comm_map)
                            fc = _prepare_local_fold_cache(tr, ext_train_emb, emb_map, hook_map)
                            st_23 = _fit_distilled_local_student(
                                tr, ext_train_emb, emb_map, hook_map, comm_tr, ext_pairs_10x_emb,
                                alpha=DEFAULT_ALPHA, fold_cache=fc,
                            )
                            oof_23[val_idx] = _predict_tri_branch(st_23, va, emb_map, hook_map)
                        cv_models["lume-farol-2.3"] = evaluate_model_scores(own_emb, oof_23, seed=seed)

                        comm_b, comm_b_map = _comm_for(own_emb_train)
                        fc_b = _prepare_local_fold_cache(own_emb_train, ext_train_emb, emb_map, hook_map)
                        st_23_b = _fit_distilled_local_student(
                            own_emb_train, ext_train_emb, emb_map, hook_map, comm_b, ext_pairs_10x_emb,
                            alpha=DEFAULT_ALPHA, fold_cache=fc_b,
                        )
                        blind_models["lume-farol-2.3"] = evaluate_model_scores(
                            own_emb_test, _predict_tri_branch(st_23_b, own_emb_test, emb_map, hook_map), seed=seed
                        )
                        ext_s_23 = _predict_tri_branch(st_23_b, ext_val_emb, emb_map, hook_map)
                        ext_models["lume-farol-2.3"] = _eval_unseen_ext({
                            str(r["clip_id"]): float(s) for r, s in zip(ext_val_emb, ext_s_23)
                        })

                        # 4e. Lume Farol 3.0 & 4f. Lume Farol 3.1 Champion (7-Branch Channel-Conditioned + TikTok Studio FYP Gate)
                        beats_path = DATA_DIR / "qwen3_4b_beats_embeddings.npz"
                        rubric_path = DATA_DIR / "qwen3_4b_rubric_features.json"
                        if beats_path.exists() and rubric_path.exists():
                            mid_map, pay_map = load_beats_cache(beats_path)
                            rubric_map = load_rubric_cache(rubric_path)
                            if all(
                                str(r["clip_id"]) in mid_map
                                and str(r["clip_id"]) in pay_map
                                and str(r["clip_id"]) in rubric_map
                                for r in own_emb
                            ):
                                oof_30 = np.zeros(len(own_emb), dtype=np.float64)
                                for k_f, val_idx in enumerate(folds_emb):
                                    vset = set(val_idx)
                                    tr = [own_emb[i] for i in range(len(own_emb)) if i not in vset]
                                    va = [own_emb[i] for i in val_idx]
                                    st_30 = fit_farol_3_0_state(
                                        tr, ext_train_emb, emb_map, hook_map, mid_map, pay_map, rubric_map,
                                        comm_folds[k_f], ext_pairs_10x_emb, alpha=ALPHA_3_0,
                                    )
                                    oof_30[val_idx], _ = predict_farol_3_0_branches(
                                        st_30, va, emb_map, hook_map, mid_map, pay_map, rubric_map
                                    )
                                cv_models["lume-farol-3.0"] = evaluate_model_scores(own_emb, oof_30, seed=seed)

                                st_30_b = fit_farol_3_0_state(
                                    own_emb_train, ext_train_emb, emb_map, hook_map, mid_map, pay_map, rubric_map,
                                    comm_b, ext_pairs_10x_emb, alpha=ALPHA_3_0,
                                )
                                bt_s_30, _ = predict_farol_3_0_branches(
                                    st_30_b, own_emb_test, emb_map, hook_map, mid_map, pay_map, rubric_map
                                )
                                blind_models["lume-farol-3.0"] = evaluate_model_scores(own_emb_test, bt_s_30, seed=seed)
                                ext_s_30, _ = predict_farol_3_0_branches(st_30_b, ext_val_emb, emb_map, hook_map)
                                ext_models["lume-farol-3.0"] = _eval_unseen_ext({
                                    str(r["clip_id"]): float(s) for r, s in zip(ext_val_emb, ext_s_30)
                                })

                                # 4f. Lume Farol 3.1 Champion (Noise-Robust TikTok Studio FYP Gate + BR Radical Left Cross-Creator Specialist)
                                studio_sig = load_studio_signals()
                                br_recs, br_full, br_hook, br_mid, br_pay, br_rub = load_br_left_corpus()
                                if studio_sig and br_recs:
                                    all_emb = {**emb_map, **br_full}
                                    all_hook = {**hook_map, **br_hook}
                                    all_mid = {**mid_map, **br_mid}
                                    all_pay = {**pay_map, **br_pay}
                                    all_rub = {**rubric_map, **br_rub}
                                    br_pairs_full = build_br_within_channel_pairs(br_recs, min_ratio=6.0, max_per_ch=35, seed=seed)
                                    n_br_left_channels = len({r["_channel"] for r in br_recs})

                                    oof_31 = np.zeros(len(own_emb), dtype=np.float64)
                                    for k_f, val_idx in enumerate(folds_emb):
                                        vset = set(val_idx)
                                        tr = [own_emb[i] for i in range(len(own_emb)) if i not in vset]
                                        va = [own_emb[i] for i in val_idx]
                                        st_31 = fit_farol_3_1_state(
                                            tr, ext_train_emb, ext_pairs_10x_emb, br_recs, br_pairs_full,
                                            all_emb, all_hook, all_mid, all_pay, all_rub,
                                            studio_sig, comm_fold_maps[k_f], alpha=ALPHA_3_1, margin_temp=MARGIN_TEMP_3_1,
                                        )
                                        oof_31[val_idx], _ = predict_farol_3_1_branches(
                                            st_31, va, all_emb, all_hook, all_mid, all_pay, all_rub, profile="primary"
                                        )
                                    cv_models["lume-farol-3.1"] = evaluate_model_scores(own_emb, oof_31, seed=seed)

                                    st_31_b = fit_farol_3_1_state(
                                        own_emb_train, ext_train_emb, ext_pairs_10x_emb, br_recs, br_pairs_full,
                                        all_emb, all_hook, all_mid, all_pay, all_rub,
                                        studio_sig, comm_b_map, alpha=ALPHA_3_1, margin_temp=MARGIN_TEMP_3_1,
                                    )
                                    bt_s_31, _ = predict_farol_3_1_branches(
                                        st_31_b, own_emb_test, all_emb, all_hook, all_mid, all_pay, all_rub, profile="primary"
                                    )
                                    blind_models["lume-farol-3.1"] = evaluate_model_scores(own_emb_test, bt_s_31, seed=seed)
                                    ext_s_31, _ = predict_farol_3_1_branches(
                                        st_31_b, ext_val_emb, all_emb, all_hook, profile="cross_creator"
                                    )
                                    ext_models["lume-farol-3.1"] = _eval_unseen_ext({
                                        str(r["clip_id"]): float(s) for r, s in zip(ext_val_emb, ext_s_31)
                                    })

                                    # Track 3B: Permanent Channel-Disjoint 5-Fold Unseen BR Radical Left Benchmark
                                    comm_full_arr, comm_full_map = _comm_for(own_emb)
                                    st_30_full = fit_farol_3_0_state(
                                        own_emb, ext_train_emb, emb_map, hook_map, mid_map, pay_map, rubric_map,
                                        comm_full_arr, ext_pairs_10x_emb, alpha=ALPHA_3_0,
                                    )
                                    br_s_30, _ = predict_farol_3_0_branches(
                                        st_30_full, br_recs, all_emb, all_hook, all_mid, all_pay, all_rub
                                    )
                                    br_left_models["lume-farol-3.0"] = eval_br_channel_disjoint(br_recs, br_s_30, min_ratio=3.0)

                                    br_folds = make_channel_kfolds(br_recs, k=5)
                                    br_oof_31 = np.zeros(len(br_recs), dtype=np.float64)
                                    for b_vi in br_folds:
                                        b_vs = set(b_vi)
                                        tr_b = [br_recs[i] for i in range(len(br_recs)) if i not in b_vs]
                                        va_b = [br_recs[i] for i in b_vi]
                                        tp_b = build_br_within_channel_pairs(tr_b, min_ratio=6.0, max_per_ch=35, seed=seed)
                                        st_31_br = fit_farol_3_1_state(
                                            own_emb, ext_train_emb, ext_pairs_10x_emb, tr_b, tp_b,
                                            all_emb, all_hook, all_mid, all_pay, all_rub,
                                            studio_sig, comm_full_map, alpha=ALPHA_3_1, margin_temp=MARGIN_TEMP_3_1,
                                        )
                                        br_oof_31[b_vi], _ = predict_farol_3_1_branches(
                                            st_31_br, va_b, all_emb, all_hook, all_mid, all_pay, all_rub, profile="cross_creator"
                                        )
                                    br_left_models["lume-farol-3.1"] = eval_br_channel_disjoint(br_recs, br_oof_31, min_ratio=3.0)

    # 5. Historical reference entries from cached LLM evals (Lume Quilate 1.0 & rejected QLoRA)
    p3_eval_path = MODELS_DIR / "phase3_qlora_eval.json"
    if p3_eval_path.exists():
        p3 = json.loads(p3_eval_path.read_text(encoding="utf-8"))
        zs = p3.get("zeroshot_base_llm") or {}
        if zs.get("blind_own_test"):
            blind_models["lume-quilate-1.0"] = zs["blind_own_test"]
        if zs.get("val_external"):
            ext_models["lume-quilate-1.0"] = {"all_3x": zs["val_external"].get("overall") or {}, "high_contrast_10x": {}}
        hist = p3.get("training_history") or []
        if hist:
            ep2 = hist[-1]
            if ep2.get("blind_own_test"):
                blind_models["lume-quilate-1.0-qlora"] = ep2["blind_own_test"]
            if ep2.get("val_external"):
                ext_models["lume-quilate-1.0-qlora"] = {"all_3x": ep2["val_external"].get("overall") or {}, "high_contrast_10x": {}}

    # Track 2B (Walk-Forward Temporal CV on core baselines) & Track 2C (Studio Retention Ground Truth)
    studio_map = load_latest_studio_map()
    wf_splits = make_walk_forward_splits(own_mature, n_windows=3, min_train_frac=0.50)
    walk_forward_models: dict[str, Any] = {}
    studio_track: dict[str, Any] = {}
    if wf_splits:
        # 1) Duration baseline
        wf_d_recs, wf_d_sc = [], []
        for sp in wf_splits:
            va = sp["val"]
            wf_d_recs.extend(va)
            wf_d_sc.extend([-float(r["duration_sec"]) for r in va])
        ev_d = evaluate_model_scores(wf_d_recs, np.asarray(wf_d_sc, dtype=np.float64), seed=seed)
        ev_d["n_windows"] = len(wf_splits)
        ev_d["conformal"] = eval_conformal_calibration(wf_d_recs, np.asarray(wf_d_sc, dtype=np.float64), None)
        walk_forward_models["baseline-duration-only"] = ev_d

        # 2) Bateia 1.2 (walk-forward benchmark anchor!)
        wf_b12_recs, wf_b12_sc = [], []
        for sp in wf_splits:
            tr, va = sp["train"], sp["val"]
            fe_w = FoldFeaturizer(V2_COMMENT_SPARK_11, include_duration=True, use_tfidf=False).fit(tr)
            X_tr_w = fe_w.transform(tr)
            X_ex_w = fe_w.transform(ext_train_pt)
            off_w = len(tr)
            w_w = _fit_and_score_pairs(
                np.vstack([X_tr_w, X_ex_w]),
                [(hi, lo, m) for hi, lo, m, _ in build_composite_pairs(tr, comment_weight=0.20)]
                + [(hi + off_w, lo + off_w, m * 0.20) for hi, lo, m in ext_pairs_pt_3x],
                l2_reg=15.0,
            )
            preds_w = fe_w.transform(va) @ w_w
            wf_b12_recs.extend(va)
            wf_b12_sc.extend(preds_w.tolist())
        ev_b12 = evaluate_model_scores(wf_b12_recs, np.asarray(wf_b12_sc, dtype=np.float64), seed=seed)
        ev_b12["n_windows"] = len(wf_splits)
        ev_b12["conformal"] = eval_conformal_calibration(wf_b12_recs, np.asarray(wf_b12_sc, dtype=np.float64), None)
        walk_forward_models["lume-bateia-1.2"] = ev_b12

        # 3) M1b-1: Real 3-window Walk-Forward CV for Farol 3.0 & Farol 3.1 (zero silent fallback!)
        if "oof_30" in locals() and len(own_emb) >= 40:
            wf_emb_splits = make_walk_forward_splits(own_emb, n_windows=3, min_train_frac=0.50)
            if wf_emb_splits:
                wf_30_recs, wf_30_sc = [], []
                wf_31_recs, wf_31_sc = [], []
                has_31_wf = (
                    "oof_31" in locals()
                    and "br_recs" in locals()
                    and "studio_sig" in locals()
                    and bool(locals().get("studio_sig"))
                )
                for sp in wf_emb_splits:
                    tr_w, va_w = sp["train"], sp["val"]
                    comm_w_arr, comm_w_map = _comm_for(tr_w)
                    st_30_w = fit_farol_3_0_state(
                        tr_w, ext_train_emb, emb_map, hook_map, mid_map, pay_map, rubric_map,
                        comm_w_arr, ext_pairs_10x_emb, alpha=ALPHA_3_0,
                    )
                    s30_w, _ = predict_farol_3_0_branches(st_30_w, va_w, emb_map, hook_map, mid_map, pay_map, rubric_map)
                    wf_30_recs.extend(va_w)
                    wf_30_sc.extend(s30_w.tolist())

                    if has_31_wf:
                        st_31_w = fit_farol_3_1_state(
                            tr_w, ext_train_emb, ext_pairs_10x_emb,
                            locals()["br_recs"], locals()["br_pairs_full"],
                            locals()["all_emb"], locals()["all_hook"], locals()["all_mid"],
                            locals()["all_pay"], locals()["all_rub"],
                            locals()["studio_sig"], comm_w_map,
                            alpha=ALPHA_3_1, margin_temp=MARGIN_TEMP_3_1,
                        )
                        s31_w, _ = predict_farol_3_1_branches(
                            st_31_w, va_w, locals()["all_emb"], locals()["all_hook"],
                            locals()["all_mid"], locals()["all_pay"], locals()["all_rub"],
                            profile="primary",
                        )
                        wf_31_recs.extend(va_w)
                        wf_31_sc.extend(s31_w.tolist())

                ev_30 = evaluate_model_scores(wf_30_recs, np.asarray(wf_30_sc, dtype=np.float64), seed=seed)
                ev_30["n_windows"] = len(wf_emb_splits)
                ev_30["conformal"] = eval_conformal_calibration(wf_30_recs, np.asarray(wf_30_sc, dtype=np.float64), None)
                walk_forward_models["lume-farol-3.0"] = ev_30

                if wf_31_recs:
                    ev_31 = evaluate_model_scores(wf_31_recs, np.asarray(wf_31_sc, dtype=np.float64), seed=seed)
                    ev_31["n_windows"] = len(wf_emb_splits)
                    ev_31["conformal"] = eval_conformal_calibration(wf_31_recs, np.asarray(wf_31_sc, dtype=np.float64), None)
                    walk_forward_models["lume-farol-3.1"] = ev_31

    if studio_map:
        studio_track["baseline-duration-only"] = eval_studio_retention_track(own_mature, dur_scores_all, studio_map)
        studio_track["lume-bateia-1.0"] = eval_studio_retention_track(own_mature, oof_s10, studio_map)
        studio_track["lume-bateia-1.2"] = eval_studio_retention_track(own_mature, oof_s12, studio_map)
        if "oof_31" in locals():
            studio_track["lume-farol-3.1"] = eval_studio_retention_track(own_emb, locals()["oof_31"], studio_map)
        if "oof_30" in locals():
            studio_track["lume-farol-3.0"] = eval_studio_retention_track(own_emb, locals()["oof_30"], studio_map)

    # Track 4, 5, 6
    prospective = eval_prospective_live()
    ecosystem = eval_ecosystem_health(own_mature=own_mature)
    ops = eval_ops_and_safety()

    active_champion = (
        "lume-farol-3.1"
        if "lume-farol-3.1" in cv_models
        else (
            "lume-farol-3.0"
            if "lume-farol-3.0" in cv_models
            else (
                "lume-farol-2.3"
                if "lume-farol-2.3" in cv_models
                else (
                    "lume-farol-2.2"
                    if "lume-farol-2.2" in cv_models
                    else ("lume-farol-2.1" if "lume-farol-2.1" in cv_models else "lume-bateia-1.2")
                )
            )
        )
    )
    br_left_models_final = locals().get("br_left_models") or {}
    n_br_left_ch_final = int(locals().get("n_br_left_channels") or 0)
    wf_champ = walk_forward_models.get(active_champion)
    conf_champ = (wf_champ or {}).get("conformal") if wf_champ else None
    gates = evaluate_promotion_gates(
        cv_models[active_champion],
        cv_models["baseline-duration-only"],
        blind_models[active_champion],
        leak_check,
        ops,
        br_left_champion=br_left_models_final.get(active_champion),
        bateia_1_2_blind=walk_forward_models.get("lume-bateia-1.2") or blind_models.get("lume-bateia-1.2"),
        walk_forward_champion=wf_champ,
        studio_champion=studio_track.get(active_champion),
        conformal_champion=conf_champ,
        strict_v2=True,
    )

    leaderboard = {
        "benchmark_version": BENCHMARK_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "active_champion": active_champion,
        "dataset_summary": manifest["splits"],
        "dataset_sha256": manifest["dataset_sha256"],
        "promotion_gates": gates,
        "tracks": {
            "own_5fold_cv": {"models": cv_models},
            "own_blind_temporal": {"leak_check": leak_check, "models": blind_models},
            "own_walk_forward_cv": {"n_windows": len(wf_splits), "models": walk_forward_models},
            "studio_retention_alignment": {"n_studio_clips": len(studio_map), "models": studio_track},
            "unseen_external_creators": {"n_channels": len(val_channels), "models": ext_models},
            "unseen_br_left_creators": {"n_channels": n_br_left_ch_final, "models": br_left_models_final},
            "prospective_live": prospective,
            "ecosystem_health": ecosystem,
            "ops_and_safety": ops,
        },
    }

    if save_outputs:
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        LEADERBOARD_JSON.write_text(json.dumps(leaderboard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        md_text = render_leaderboard_markdown(leaderboard)
        LEADERBOARD_MD.write_text(md_text, encoding="utf-8")
        # Archive timestamped immutable snapshot for milestone-over-milestone comparison
        hist_dir = REPORTS_DIR / "history"
        hist_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        slug = re.sub(r"[^a-z0-9]+", "", BENCHMARK_VERSION.lower()) or "prismbench"
        (hist_dir / f"{slug}-{stamp}.md").write_text(md_text, encoding="utf-8")
        (hist_dir / f"{slug}-{stamp}.json").write_text(json.dumps(leaderboard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return leaderboard


def _matched_comparison(raw: dict[str, Any], seed: int) -> dict[str, Any]:
    """Champion and baselines rescored on the challenger's clips, folds and windows, with paired bootstrap deltas."""
    from champion_matched_eval import matched_reference_scores

    by_id = {str(r["clip_id"]): r for r in _load_own_mature()}
    unknown = [c for c in raw["cv_clip_ids"] if c not in by_id]
    if unknown:
        raise ValueError(f"{len(unknown)} challenger clips are no longer in own_channel.jsonl; retrain the challenger")
    protocol = make_matched_protocol([by_id[c] for c in raw["cv_clip_ids"]])
    recs = {
        "cv": protocol["records"],
        "wf": [r for sp in protocol["wf_splits"] for r in sp["val"]],
        "blind": protocol["blind"]["val"],
    }
    challenger = {}
    for split, rows in recs.items():
        if [str(r["clip_id"]) for r in rows] != list(raw.get(f"{split}_clip_ids") or []):
            raise ValueError(f"challenger `{split}` clips differ from the matched protocol; retrain it with the current trainer")
        challenger[split] = np.asarray(raw[f"{split}_scores"], dtype=np.float64)
    ref = matched_reference_scores(protocol, seed=seed)
    champion = ref["lume-farol-3.1"]
    studio = load_latest_studio_map()

    def _evals(sc: dict[str, np.ndarray]) -> dict[str, Any]:
        return {
            "cv": evaluate_model_scores(recs["cv"], sc["cv"], seed=seed),
            "walk_forward": evaluate_model_scores(recs["wf"], sc["wf"], seed=seed),
            "blind": evaluate_model_scores(recs["blind"], sc["blind"], seed=seed),
            "studio": eval_studio_retention_track(recs["cv"], sc["cv"], studio),
        }

    champ_ev = _evals(champion)
    windows, start = [], 0
    for sp in protocol["wf_splits"]:
        cut = slice(start, start + len(sp["val"]))
        start = cut.stop
        days = [str(r.get("published_at") or "")[:10] for r in sp["val"]]
        windows.append({
            "window": sp["window"],
            "n_train": len(sp["train"]),
            "from": days[0],
            "to": days[-1],
            "log_views_sd": round(float(np.std([r["norm_metrics"]["log1p_views"] for r in sp["val"]])), 3),
            **(paired_episode_bootstrap(sp["val"], challenger["wf"][cut], champion["wf"][cut], seed=seed)["overall"] or {}),
        })
    return {
        "leak_check": protocol["blind"]["leak_check"],
        "challenger": _evals(challenger),
        "champion": champ_ev,
        "bateia_walk_forward": evaluate_model_scores(recs["wf"], ref["lume-bateia-1.2"]["wf"], seed=seed),
        "duration_cv": evaluate_model_scores(recs["cv"], ref["baseline-duration-only"]["cv"], seed=seed),
        "paired": {
            "matched": True,
            "n_clips": len(recs["cv"]),
            "champion_gap": champ_ev["cv"]["overall"]["pairwise_acc"] - champ_ev["walk_forward"]["overall"]["pairwise_acc"],
            "cv": paired_episode_bootstrap(recs["cv"], challenger["cv"], champion["cv"], seed=seed),
            "walk_forward": paired_episode_bootstrap(recs["wf"], challenger["wf"], champion["wf"], seed=seed),
            "blind": paired_episode_bootstrap(recs["blind"], challenger["blind"], champion["blind"], seed=seed),
            "walk_forward_windows": windows,
        },
    }


def run_challenger_eval(
    challenger_path: Path,
    *,
    challenger_id: str | None = None,
    seed: int = 42,
    save_report: bool = True,
) -> dict[str, Any]:
    """Evaluates a staged challenger against the active Champion on identical clips, folds and windows.

    Both sides are recomputed from raw scores (`recomputed_from_raw`). A challenger without raw predictions, or one the
    champion cannot be matched to, still gets a report but can never pass the gates.
    """
    if not challenger_path.exists():
        raise FileNotFoundError(f"Challenger artifact not found: {challenger_path}")
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from lume_core.artifacts import load_model_artifact

    art = load_model_artifact(challenger_path)
    mid = challenger_id or str(art.get("model_version") or challenger_path.stem)
    if challenger_id is None and art.get("revision"):
        mid = f"{mid} (rev {art['revision']})"
    ref_id = "lume-farol-3.1"
    ref_lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8")) if LEADERBOARD_JSON.exists() else {}
    ref_br = ((ref_lb.get("tracks") or {}).get("unseen_br_left_creators") or {}).get("models", {}).get(ref_id, {})

    ch_metrics = dict(art.get("prismbench_metrics") or art.get("eval_metrics") or art.get("metrics") or {})
    raw = art.get("raw_eval_predictions") or {}
    matched: dict[str, Any] | None = None
    match_error: str | None = None
    if raw.get("cv_clip_ids") and raw.get("cv_scores"):
        try:
            matched = _matched_comparison(raw, seed)
        except (ValueError, RuntimeError) as exc:
            match_error = str(exc)
    else:
        match_error = "challenger artifact has no raw_eval_predictions"

    paired: dict[str, Any] = {"matched": False, "error": match_error}
    ref_metrics: dict[str, Any] = {}
    gate_kwargs: dict[str, Any] = {}
    duration_cv: dict[str, Any] = {"overall": {"pairwise_acc": 0.50}}
    if matched:
        ch_metrics.update(matched["challenger"])
        ch_metrics["leak_check"] = matched["leak_check"]
        paired, ref_metrics, duration_cv = matched["paired"], matched["champion"], matched["duration_cv"]
        gate_kwargs = {
            "bateia_1_2_blind": matched["bateia_walk_forward"],
            "champion_ref_topk_lift": (ref_metrics["cv"].get("topk_yield") or {}).get("top20_median_view_lift"),
        }

    def _dig(d: dict[str, Any] | None, *keys: str) -> Any:
        for k in keys:
            d = (d or {}).get(k)
        return d

    out: dict[str, Any] = {
        "benchmark_version": BENCHMARK_VERSION,
        "challenger_id": mid,
        "challenger_path": str(challenger_path),
        "reference_champion": ref_id,
        "recomputed_from_raw": matched is not None,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "paired_deltas": paired,
        "challenger_metrics": ch_metrics,
        "reference_metrics": {
            "cv_acc": _dig(ref_metrics, "cv", "overall", "pairwise_acc"),
            "wf_acc": _dig(ref_metrics, "walk_forward", "overall", "pairwise_acc"),
            "blind_acc": _dig(ref_metrics, "blind", "overall", "pairwise_acc"),
            "studio_5s_rho": _dig(ref_metrics, "studio", "retention_5s_spearman"),
            "studio_c_index": _dig(ref_metrics, "studio", "survival_c_index"),
            "saves_follows_rho": _dig(ref_metrics, "studio", "high_taste_saves_follows_spearman"),
            "br_left_3x": ref_br.get("acc_3x"),
        },
    }

    if isinstance(ch_metrics.get("cv"), dict) and isinstance(ch_metrics.get("blind"), dict):
        gate_args = (ch_metrics["cv"], duration_cv, ch_metrics["blind"], ch_metrics.get("leak_check") or {"id_overlap": 0, "source_overlap": 0}, eval_ops_and_safety())
        gate_kwargs |= {
            "br_left_champion": ch_metrics.get("br_left"),
            "walk_forward_champion": ch_metrics.get("walk_forward"),
            "studio_champion": ch_metrics.get("studio"),
            "conformal_champion": ch_metrics.get("conformal"),
            "strict_v2": True,
        }
        out["promotion_gates"] = evaluate_promotion_gates(*gate_args, paired=paired, **gate_kwargs)
        out["legacy_absolute_gates"] = evaluate_promotion_gates(*gate_args, **gate_kwargs)
    else:
        out["promotion_gates"] = {"all_passed": False, "n_gates": 0, "n_passed": 0, "note": "challenger artifact missing embedded prismbench_metrics.{cv,blind}"}

    if save_report:
        slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", mid).strip("_")
        report_path = REPORTS_DIR / f"challenger_eval_{slug}.md"
        out["report_path"] = str(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(_render_challenger_report(out, ref_metrics, challenger_path.name), encoding="utf-8")
    return out


def _render_challenger_report(out: dict[str, Any], ref: dict[str, Any], artifact_name: str) -> str:
    def _fmt(v: Any) -> str:
        return f"{v:.4f}" if isinstance(v, float) else (str(v) if v is not None else "—")

    ch, paired, gates = out["challenger_metrics"], out["paired_deltas"], out["promotion_gates"]
    lines = [
        f"# Challenger Evaluation — `{out['challenger_id']}` vs `{out['reference_champion']}`",
        "",
        f"**Generated:** `{out['generated_at_utc']}` · **PrismBench:** `{out['benchmark_version']}` · **Artifact:** `{artifact_name}`"
        f" · **Gates:** `{'PASS' if gates.get('all_passed') else 'FAIL'}` ({gates.get('n_passed')}/{gates.get('n_gates')})",
        "",
    ]
    if paired.get("matched"):
        lines += [
            f"Both models were scored on the same `{paired['n_clips']}` clips, folds and windows. Deltas are challenger minus champion, "
            "with episode-cluster bootstrap intervals (2,000 resamples).",
            "",
            "| Split | Clips | Pairs | Champion | Challenger | Δ (pp) | 80% CI | 95% CI | P(better) | Sign-flip p |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |",
        ]
        for split in ("cv", "walk_forward", "blind"):
            for label in ("overall", "ge60"):
                d = paired[split].get(label)
                if d:
                    lines.append(
                        f"| {split} (`n={paired[split]['n_clips']}`) | {label} | {d['n_pairs']} | {d['acc_ref']:.4f} | {d['acc_new']:.4f} | {d['delta_pp']:+.2f} | {d['ci80_pp']} | {d['ci95_pp']} | {d['p_new_beats_ref']} | {d['p_signflip']} |"
                    )
        lines += [
            "",
            "### Walk-forward by window",
            "",
            "A gain that lives in one window is a regime effect, not a general one. A small spread of log views means few comparable pairs.",
            "",
            "| Window | Validation dates | Train clips | SD log views | Pairs | Champion | Challenger | Δ (pp) | 95% CI |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
        for w in paired["walk_forward_windows"]:
            if "delta_pp" in w:
                lines.append(f"| {w['window']} | {w['from']} → {w['to']} | {w['n_train']} | {w['log_views_sd']} | {w['n_pairs']} | {w['acc_ref']:.4f} | {w['acc_new']:.4f} | {w['delta_pp']:+.2f} | {w['ci95_pp']} |")
    else:
        lines.append(f"**No matched comparison:** {paired.get('error')}")
    lines += [
        "",
        "| Other metric | Champion | Challenger |",
        "| :--- | :---: | :---: |",
        f"| CV ECE / Brier | `{_fmt(((ref.get('cv') or {}).get('overall') or {}).get('ece'))}` / `{_fmt(((ref.get('cv') or {}).get('overall') or {}).get('brier'))}` | `{_fmt(((ch.get('cv') or {}).get('overall') or {}).get('ece'))}` / `{_fmt(((ch.get('cv') or {}).get('overall') or {}).get('brier'))}` |",
        f"| CV top-20% view lift | `{_fmt(((ref.get('cv') or {}).get('topk_yield') or {}).get('top20_median_view_lift'))}` | `{_fmt(((ch.get('cv') or {}).get('topk_yield') or {}).get('top20_median_view_lift'))}` |",
    ]
    for label, key in (("Studio 5s hold `ρ`", "retention_5s_spearman"), ("Survival C-index", "survival_c_index"), ("Saves+follows `ρ`", "high_taste_saves_follows_spearman")):
        lines.append(f"| {label} | `{_fmt((ref.get('studio') or {}).get(key))}` | `{_fmt((ch.get('studio') or {}).get(key))}` |")
    lines += [f"| Unseen BR-Left `3×` | `{_fmt(out['reference_metrics']['br_left_3x'])}` | `{_fmt((ch.get('br_left') or {}).get('acc_3x'))}` |", ""]
    for title, key in (("Promotion gates", "promotion_gates"), ("Previous absolute gates (for reference)", "legacy_absolute_gates")):
        block = (out.get(key) or {}).get("gates")
        if block:
            lines += [f"### {title}", "", *(f"- [{'x' if ok else ' '}] `{g}`" for g, ok in block.items()), ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PrismBench 2.1 unified multi-track evaluation suite.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-save", action="store_true", help="Print JSON summary without overwriting leaderboard files.")
    parser.add_argument("--verify-gates", action="store_true", help="Exit non-zero if any promotion gate fails.")
    parser.add_argument("--challenger", type=Path, default=None, help="Optional staged challenger JSON to evaluate side-by-side against active Champion.")
    parser.add_argument("--challenger-id", type=str, default=None, help="Optional model ID override for --challenger.")
    parser.add_argument("--sync-readme", action="store_true", help="Auto-sync README.md tables from registry.json & leaderboard.json.")
    args = parser.parse_args()

    if args.challenger is not None:
        res = run_challenger_eval(args.challenger, challenger_id=args.challenger_id, seed=args.seed, save_report=not args.no_save)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if args.verify_gates and not (res.get("promotion_gates") or {}).get("all_passed"):
            return 2
        return 0

    lb = run_prismbench(seed=args.seed, save_outputs=not args.no_save)
    if args.sync_readme and not args.no_save:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from lume_core.readme_sync import sync_readme

        sync_readme(write=True)
    compact = {
        "benchmark_version": lb["benchmark_version"],
        "elapsed_sec": lb["elapsed_sec"],
        "active_champion": lb["active_champion"],
        "dataset_summary": lb["dataset_summary"],
        "promotion_gates": lb["promotion_gates"],
        "cv_headline": {
            k: {
                "acc": v["overall"]["pairwise_acc"],
                "ge60": v["ge_60s"]["pairwise_acc"],
                "evqa": (v.get("evqa_all") or {}).get("evqa_composite"),
                "ece": v["overall"].get("ece"),
                "lift": v.get("tier_ab_vs_c_view_lift"),
            }
            for k, v in lb["tracks"]["own_5fold_cv"]["models"].items()
        },
        "blind_headline": {
            k: {"acc": v["overall"]["pairwise_acc"], "ge60": (v.get("ge_60s") or {}).get("pairwise_acc")}
            for k, v in lb["tracks"]["own_blind_temporal"]["models"].items()
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    if args.verify_gates and not lb["promotion_gates"]["all_passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
