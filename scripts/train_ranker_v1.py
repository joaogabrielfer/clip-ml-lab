#!/usr/bin/env python3
"""Treino e validação honesta do Ranker v1 (Fase 1) — Python + NumPy puro (<1 MB em disco).

Achado metodológico incorporado (ver REPORTS/02-ranker-v1-benchmark.md):
- Em vídeos maduros do TikTok (>= 24h), a curva de views já satura nas primeiras 24–72h.
  Usar views_per_day_adj com alpha=0.65 super-penalizou posts de 10–20 dias (Spearman idade vs vpd = -0.151),
  induzindo viés de recência/lote. Por isso, o alvo principal de pares maduros (>=24h) usa log1p(views)
  dentro do mesmo duration_bucket (margem >= 1.10, ~3x em views reais).

Validação sem vazamento:
  1) 5-fold GroupKFold agrupado por source_group (episódio-fonte nunca cruza treino/teste).
  2) Temporal Hold-out estritamente source-disjoint nos 25% mais recentes (nunca usado na seleção).
  3) Comparação contra 3 baselines: Aleatório, Só Duração (-duration_sec) e Só Origem/Produção.
  4) Métricas intra-estrato (<60s e >=60s): Pairwise Accuracy (+ IC 95% bootstrap 1000x),
     Spearman rho, NDCG@5, NDCG@10 e Brier Score.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from storage_guard import PROJECT_ROOT, assert_storage_ok
from stylometry import STOPWORDS_PT

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OWN_PATH = DATA_DIR / "own_channel.jsonl"
VIRAL_PATH = DATA_DIR / "viral_public.jsonl"

# 8 sinais centrais de gancho, clareza e concretude (ARCHITECTURE.md / Relatório 01 — sem confundidores de lote)
CORE_HOOK_8 = [
    "avg_word_len",
    "dry_jargon_hits",
    "pop_culture_hits",
    "first_5s_word_count",
    "has_question_first_5s",
    "starts_with_filler",
    "has_number_first_5s",
    "has_money_ref",
]

ALL_STYLOMETRY_32 = [
    "word_count",
    "words_per_sec",
    "avg_word_len",
    "lexical_diversity_ttr",
    "sentence_count",
    "avg_words_per_sentence",
    "question_count",
    "exclamation_count",
    "first_3s_word_count",
    "first_5s_word_count",
    "first_cue_start_sec",
    "speech_density_ratio",
    "starts_with_filler",
    "starts_with_question",
    "has_question_first_5s",
    "has_direct_quote_title",
    "has_direct_quote_hook",
    "starts_with_first_person",
    "starts_with_second_person",
    "has_number_first_5s",
    "has_money_ref",
    "everyday_concrete_hits",
    "pop_culture_hits",
    "dry_jargon_hits",
    "title_word_count",
    "title_char_len",
    "title_all_caps_ratio",
    "title_has_question",
    "title_has_contrast_marker",
    "title_transcript_overlap",
    "caption_char_len",
    "hashtag_count",
]

TOKEN_RE = re.compile(r"[a-zà-öø-ÿ0-9]{2,}", re.I)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def tokenize_pt(text: str) -> list[str]:
    toks = [t.lower() for t in TOKEN_RE.findall(text or "")]
    toks = [t for t in toks if t not in STOPWORDS_PT and not t.isdigit()]
    bigrams = [f"{toks[i]}_{toks[i+1]}" for i in range(len(toks) - 1)]
    return toks + bigrams


def clip_text_for_tfidf(rec: dict) -> str:
    txt = rec.get("text") or {}
    title = txt.get("title") or ""
    f5 = txt.get("first_5s_text") or ""
    trans = txt.get("transcript") or ""
    return f"{title} {title} {f5} {trans}"


def extract_raw_features(rec: dict, feature_list: list[str], include_duration: bool = False) -> list[float]:
    styl = rec.get("stylometry") or {}
    row: list[float] = []
    for k in feature_list:
        v = styl.get(k)
        if v is None:
            row.append(float("nan"))
        elif isinstance(v, bool):
            row.append(1.0 if v else 0.0)
        else:
            row.append(float(v))
    if include_duration:
        dur = (rec.get("production") or {}).get("duration_sec")
        if dur is None:
            dur = rec.get("duration_sec")
        row.append(float(dur) if dur is not None else float("nan"))
    return row


class FoldFeaturizer:
    """Ajusta imputação, z-score e TF-IDF exclusivamente no conjunto de treino."""

    def __init__(
        self,
        stylometry_features: list[str],
        use_tfidf: bool = False,
        max_tfidf: int = 100,
        min_df: int = 3,
        include_duration: bool = False,
    ):
        self.stylometry_features = list(stylometry_features)
        self.use_tfidf = use_tfidf
        self.max_tfidf = max_tfidf
        self.min_df = min_df
        self.include_duration = include_duration
        self.medians: np.ndarray | None = None
        self.means: np.ndarray | None = None
        self.stds: np.ndarray | None = None
        self.vocab: list[str] = []
        self.idf: np.ndarray = np.array([], dtype=np.float64)
        self.feature_names: list[str] = []

    def fit(self, records: list[dict]) -> "FoldFeaturizer":
        raw = np.array(
            [extract_raw_features(r, self.stylometry_features, self.include_duration) for r in records],
            dtype=np.float64,
        )
        n_styl = raw.shape[1]
        medians = np.zeros(n_styl, dtype=np.float64)
        for j in range(n_styl):
            col = raw[:, j]
            valid = col[~np.isnan(col)]
            medians[j] = float(np.median(valid)) if len(valid) > 0 else 0.0
            col[np.isnan(col)] = medians[j]
        means = raw.mean(axis=0)
        stds = raw.std(axis=0)
        stds[stds < 1e-6] = 1.0
        self.medians = medians
        self.means = means
        self.stds = stds

        base_names = list(self.stylometry_features) + (["duration_sec"] if self.include_duration else [])
        self.vocab = []
        self.idf = np.array([], dtype=np.float64)

        if self.use_tfidf and len(records) >= self.min_df:
            df_counts: Counter[str] = Counter()
            for r in records:
                for t in set(tokenize_pt(clip_text_for_tfidf(r))):
                    df_counts[t] += 1
            n_docs = len(records)
            max_df = max(int(0.85 * n_docs), self.min_df)
            eligible = [(tok, df) for tok, df in df_counts.items() if self.min_df <= df <= max_df]
            eligible.sort(key=lambda kv: (-kv[1], kv[0]))
            eligible = eligible[: self.max_tfidf]
            self.vocab = [tok for tok, _ in eligible]
            self.idf = np.array([math.log((1.0 + n_docs) / (1.0 + df)) + 1.0 for _, df in eligible], dtype=np.float64)

        self.feature_names = base_names + [f"tfidf:{t}" for t in self.vocab]
        return self

    def transform(self, records: list[dict]) -> np.ndarray:
        assert self.medians is not None and self.means is not None and self.stds is not None
        raw = np.array(
            [extract_raw_features(r, self.stylometry_features, self.include_duration) for r in records],
            dtype=np.float64,
        )
        for j in range(raw.shape[1]):
            col = raw[:, j]
            col[np.isnan(col)] = self.medians[j]
        styl_z = np.clip((raw - self.means) / self.stds, -4.0, 4.0)

        if not self.use_tfidf or not self.vocab:
            return styl_z

        tok_to_idx = {t: i for i, t in enumerate(self.vocab)}
        mat = np.zeros((len(records), len(self.vocab)), dtype=np.float64)
        for i, r in enumerate(records):
            counts = Counter(t for t in tokenize_pt(clip_text_for_tfidf(r)) if t in tok_to_idx)
            if not counts:
                continue
            for t, c in counts.items():
                j = tok_to_idx[t]
                mat[i, j] = (1.0 + math.log(c)) * self.idf[j]
            norm = np.linalg.norm(mat[i])
            if norm > 1e-8:
                mat[i] /= norm
        return np.hstack([styl_z, mat * 2.0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "use_tfidf": self.use_tfidf,
            "max_tfidf": self.max_tfidf,
            "min_df": self.min_df,
            "include_duration": self.include_duration,
            "stylometry_features": list(self.stylometry_features),
            "medians": self.medians.tolist() if self.medians is not None else [],
            "means": self.means.tolist() if self.means is not None else [],
            "stds": self.stds.tolist() if self.stds is not None else [],
            "vocab": self.vocab,
            "idf": self.idf.tolist(),
            "feature_names": self.feature_names,
        }


def build_view_pairs(records: list[dict], min_margin: float = 1.10) -> list[tuple[int, int, float, str]]:
    """Gera pares intra-estrato comparáveis sobre log1p(views) para clipes maduros (>=3x views)."""
    by_bkt: dict[str, list[int]] = {}
    for idx, r in enumerate(records):
        bkt = (r.get("production") or {}).get("duration_bucket") or r.get("duration_bucket")
        if bkt:
            by_bkt.setdefault(bkt, []).append(idx)

    pairs: list[tuple[int, int, float, str]] = []
    for bkt, idxs in by_bkt.items():
        idxs.sort(key=lambda i: records[i]["norm_metrics"]["log1p_views"], reverse=True)
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                i_hi, i_lo = idxs[a], idxs[b]
                margin = records[i_hi]["norm_metrics"]["log1p_views"] - records[i_lo]["norm_metrics"]["log1p_views"]
                if margin >= min_margin:
                    pairs.append((i_hi, i_lo, margin, bkt))
    return pairs


def fit_pairwise_logreg_l2(
    X_diff: np.ndarray,
    sample_weights: np.ndarray,
    l2_reg: float = 10.0,
    max_iter: int = 25,
    tol: float = 1e-6,
) -> np.ndarray:
    """Regressão logística pairwise regularizada (L2, b=0) via IRLS/Newton-Raphson."""
    n, d = X_diff.shape
    if n == 0:
        return np.zeros(d, dtype=np.float64)
    w = np.zeros(d, dtype=np.float64)
    sw = sample_weights / max(float(sample_weights.sum()), 1e-12) * n

    for _ in range(max_iter):
        z = np.clip(X_diff @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = -(X_diff.T @ (sw * (1.0 - p))) / n + l2_reg * w
        s = sw * p * (1.0 - p)
        H = (X_diff.T * s) @ X_diff / n
        H[np.diag_indices(d)] += l2_reg + 1e-6
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        w_new = w - step
        if float(np.linalg.norm(step)) < tol:
            w = w_new
            break
        w = w_new
    return w


def spearman_rho(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    n = len(y_true)
    if n < 3:
        return None

    def rankdata(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_r
            i = j + 1
        return ranks

    rt = rankdata(y_true)
    rs = rankdata(y_score)
    rt -= rt.mean()
    rs -= rs.mean()
    denom = float(np.linalg.norm(rt) * np.linalg.norm(rs))
    return round(float((rt @ rs) / denom), 4) if denom > 1e-12 else 0.0


def ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float | None:
    """NDCG@K com ganho linear sobre log1p(views) deslocado pelo mínimo (já em escala log)."""
    n = len(y_true)
    if n < 2:
        return None
    kk = min(k, n)
    rel = np.maximum(0.0, y_true - float(np.min(y_true)))
    if float(np.max(rel)) < 1e-12:
        return None
    pred_order = np.argsort(-y_score, kind="mergesort")[:kk]
    ideal_order = np.argsort(-rel, kind="mergesort")[:kk]
    discounts = 1.0 / np.log2(np.arange(2, kk + 2, dtype=np.float64))
    dcg = float(np.sum(rel[pred_order] * discounts))
    idcg = float(np.sum(rel[ideal_order] * discounts))
    return round(dcg / idcg, 4) if idcg > 1e-12 else None


def bootstrap_ci_accuracy(correct_vals: list[float], n_boot: int = 1000, seed: int = 42) -> list[float] | None:
    if len(correct_vals) < 5:
        return None
    rng = np.random.default_rng(seed)
    arr = np.array(correct_vals, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def evaluate_scores(records: list[dict], scores: np.ndarray, label_pairs: list[tuple[int, int, float, str]]) -> dict[str, Any]:
    y_true = np.array([r["norm_metrics"]["log1p_views"] for r in records], dtype=np.float64)
    durs = np.array([r["production"]["duration_sec"] for r in records], dtype=np.float64)

    def eval_pair_subset(pairs_sub: list[tuple[int, int, float, str]]) -> dict[str, Any]:
        if not pairs_sub:
            return {"n_pairs": 0, "pairwise_acc": None, "ci95": None, "brier": None}
        correct: list[float] = []
        briers: list[float] = []
        for i_hi, i_lo, _, _ in pairs_sub:
            diff = float(scores[i_hi] - scores[i_lo])
            if abs(diff) < 1e-12:
                correct.append(0.5)
            else:
                correct.append(1.0 if diff > 0 else 0.0)
            prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, diff))))
            briers.append((1.0 - prob) ** 2)
        return {
            "n_pairs": len(pairs_sub),
            "pairwise_acc": round(float(np.mean(correct)), 4),
            "ci95": bootstrap_ci_accuracy(correct),
            "brier": round(float(np.mean(briers)), 4),
        }

    pairs_lt60 = [p for p in label_pairs if p[3] in ("lt_35s", "35s_59s")]
    pairs_ge60 = [p for p in label_pairs if p[3] in ("60s_90s", "gt_90s")]
    idx_lt60 = np.where(durs < 60.0)[0]
    idx_ge60 = np.where(durs >= 60.0)[0]

    return {
        "n_clips": len(records),
        "n_lt60": int(len(idx_lt60)),
        "n_ge60": int(len(idx_ge60)),
        "overall": eval_pair_subset(label_pairs),
        "lt_60s": {
            **eval_pair_subset(pairs_lt60),
            "spearman": spearman_rho(y_true[idx_lt60], scores[idx_lt60]),
            "ndcg_5": ndcg_at_k(y_true[idx_lt60], scores[idx_lt60], 5),
            "ndcg_10": ndcg_at_k(y_true[idx_lt60], scores[idx_lt60], 10),
        },
        "ge_60s": {
            **eval_pair_subset(pairs_ge60),
            "spearman": spearman_rho(y_true[idx_ge60], scores[idx_ge60]),
            "ndcg_5": ndcg_at_k(y_true[idx_ge60], scores[idx_ge60], 5),
            "ndcg_10": ndcg_at_k(y_true[idx_ge60], scores[idx_ge60], 10),
        },
    }


def make_group_kfolds(records: list[dict], k: int = 5) -> list[list[int]]:
    by_grp: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        grp = (r.get("source") or {}).get("source_group") or r["folder"]
        by_grp.setdefault(grp, []).append(i)
    groups = sorted(by_grp.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    folds: list[list[int]] = [[] for _ in range(k)]
    for _, idxs in groups:
        smallest = min(range(k), key=lambda f: len(folds[f]))
        folds[smallest].extend(idxs)
    return [sorted(f) for f in folds]


def fit_origin_baseline_scores(train_recs: list[dict], eval_recs: list[dict]) -> np.ndarray:
    """Baseline 2 (Só Metadado de Origem/Produção): usa duration_bucket + pillar + layout."""
    global_mean = float(np.mean([r["norm_metrics"]["log1p_views"] for r in train_recs]))
    prior_strength = 5.0

    def key_fn(r: dict) -> tuple[str, str, str]:
        p = r.get("production") or {}
        return (str(p.get("duration_bucket")), str(p.get("pillar") or "none"), str(p.get("layout") or "none"))

    sums: dict[tuple[str, str, str], float] = {}
    cnts: dict[tuple[str, str, str], int] = {}
    for r in train_recs:
        k = key_fn(r)
        sums[k] = sums.get(k, 0.0) + r["norm_metrics"]["log1p_views"]
        cnts[k] = cnts.get(k, 0) + 1

    return np.array(
        [(sums.get(key_fn(r), 0.0) + prior_strength * global_mean) / (cnts.get(key_fn(r), 0) + prior_strength) for r in eval_recs],
        dtype=np.float64,
    )


def train_and_score_fold(
    train_own: list[dict],
    eval_own: list[dict],
    aux_viral: list[dict] | None,
    stylometry_features: list[str],
    use_tfidf: bool,
    include_duration: bool,
    l2_reg: float,
    aux_weight: float = 0.0,
) -> tuple[np.ndarray, FoldFeaturizer, np.ndarray]:
    feat = FoldFeaturizer(
        stylometry_features=stylometry_features,
        use_tfidf=use_tfidf,
        max_tfidf=100,
        min_df=3,
        include_duration=include_duration,
    ).fit(train_own)
    X_own_tr = feat.transform(train_own)
    X_own_ev = feat.transform(eval_own)

    own_pairs = build_view_pairs(train_own, min_margin=1.10)
    diffs = [X_own_tr[a] - X_own_tr[b] for a, b, _, _ in own_pairs]
    weights = [min(margin, 3.0) for _, _, margin, _ in own_pairs]

    if aux_viral and aux_weight > 0:
        X_aux = feat.transform(aux_viral)
        aux_pairs = build_view_pairs(aux_viral, min_margin=1.50)
        own_w_sum = sum(weights) if weights else 1.0
        raw_aux_w = [min(margin, 3.0) for _, _, margin, _ in aux_pairs]
        scale = (aux_weight * own_w_sum) / max(sum(raw_aux_w), 1.0)
        for (a, b, _, _), rw in zip(aux_pairs, raw_aux_w):
            diffs.append(X_aux[a] - X_aux[b])
            weights.append(rw * scale)

    X_diff = np.vstack(diffs) if diffs else np.zeros((0, X_own_tr.shape[1]), dtype=np.float64)
    w = fit_pairwise_logreg_l2(X_diff, np.array(weights, dtype=np.float64), l2_reg=l2_reg)
    return X_own_ev @ w, feat, w


def run_group_cv(
    records: list[dict],
    folds: list[list[int]],
    aux_viral: list[dict] | None,
    stylometry_features: list[str],
    use_tfidf: bool,
    include_duration: bool,
    l2_reg: float,
    aux_weight: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    oof_scores = np.zeros(len(records), dtype=np.float64)
    for val_idxs in folds:
        val_set = set(val_idxs)
        tr_recs = [records[i] for i in range(len(records)) if i not in val_set]
        va_recs = [records[i] for i in val_idxs]
        preds, _, _ = train_and_score_fold(
            tr_recs, va_recs, aux_viral,
            stylometry_features=stylometry_features,
            use_tfidf=use_tfidf,
            include_duration=include_duration,
            l2_reg=l2_reg,
            aux_weight=aux_weight,
        )
        for pos, idx in enumerate(val_idxs):
            oof_scores[idx] = preds[pos]

    all_pairs = build_view_pairs(records, min_margin=1.10)
    fold_of = {i: fi for fi, idxs in enumerate(folds) for i in idxs}
    in_fold_pairs = [p for p in all_pairs if fold_of[p[0]] == fold_of[p[1]]]

    res = evaluate_scores(records, oof_scores, all_pairs)
    res["within_val_fold_only"] = evaluate_scores(records, oof_scores, in_fold_pairs)["overall"]
    return oof_scores, res


def main() -> None:
    assert_storage_ok()
    own_all = load_jsonl(OWN_PATH)
    viral_all = load_jsonl(VIRAL_PATH)

    own_mature = [
        r for r in own_all
        if r.get("metrics_status") == "observed"
        and (r.get("latest_metrics") or {}).get("is_mature")
        and (r.get("norm_metrics") or {}).get("log1p_views") is not None
        and r.get("production", {}).get("duration_sec") is not None
    ]
    own_mature.sort(key=lambda r: (r.get("published_at") or "", r["clip_id"]))

    viral_tr_mature = [
        r for r in viral_all
        if (r.get("age_hours_at_collection") or 0) >= 48.0
        and (r.get("norm_metrics") or {}).get("log1p_views") is not None
        and (r.get("stylometry") or {}).get("has_transcript")
    ]

    folds = make_group_kfolds(own_mature, k=5)
    all_own_pairs = build_view_pairs(own_mature, min_margin=1.10)

    # Baselines no 5-Fold GroupKFold
    dur_scores_all = np.array([-r["production"]["duration_sec"] for r in own_mature], dtype=np.float64)
    baseline_dur_cv = evaluate_scores(own_mature, dur_scores_all, all_own_pairs)

    origin_oof = np.zeros(len(own_mature), dtype=np.float64)
    for val_idxs in folds:
        val_set = set(val_idxs)
        tr = [own_mature[i] for i in range(len(own_mature)) if i not in val_set]
        va = [own_mature[i] for i in val_idxs]
        preds = fit_origin_baseline_scores(tr, va)
        for pos, idx in enumerate(val_idxs):
            origin_oof[idx] = preds[pos]
    baseline_origin_cv = evaluate_scores(own_mature, origin_oof, all_own_pairs)

    configs = [
        ("core8_hook_clarity_no_dur", CORE_HOOK_8, False, False, 10.0, 0.0),
        ("core8_hook_clarity_plus_dur", CORE_HOOK_8, False, True, 10.0, 0.0),
        ("core8_tfidf_no_dur", CORE_HOOK_8, True, False, 20.0, 0.0),
        ("core8_plus_auxB25_no_dur", CORE_HOOK_8, False, False, 15.0, 0.25),
        ("all32_stylometry_no_dur", ALL_STYLOMETRY_32, False, False, 15.0, 0.0),
    ]

    cv_results: dict[str, Any] = {
        "baseline_random": {"overall": {"pairwise_acc": 0.5}},
        "baseline_duration_only": baseline_dur_cv,
        "baseline_origin_only": baseline_origin_cv,
    }
    for name, feats, use_tfidf, inc_dur, l2, aux_w in configs:
        _, res = run_group_cv(
            own_mature, folds, viral_tr_mature if aux_w > 0 else None,
            stylometry_features=feats, use_tfidf=use_tfidf, include_duration=inc_dur, l2_reg=l2, aux_weight=aux_w,
        )
        cv_results[name] = res

    # Seleção estritamente pelo 5-Fold GroupKFold CV (sem tocar no temporal hold-out!)
    best_name = max(
        [c[0] for c in configs],
        key=lambda n: (
            cv_results[n]["overall"]["pairwise_acc"] or 0.0,
            cv_results[n]["ge_60s"]["spearman"] or 0.0,
        ),
    )
    best_cfg = next(c for c in configs if c[0] == best_name)

    # Split 2: Temporal Hold-out estritamente source-disjoint (25% mais recentes congelados)
    split_idx = int(round(len(own_mature) * 0.75))
    temp_train_all = own_mature[:split_idx]
    temp_test = own_mature[split_idx:]
    test_groups = {(r.get("source") or {}).get("source_group") or r["folder"] for r in temp_test}
    temp_train_disjoint = [
        r for r in temp_train_all
        if ((r.get("source") or {}).get("source_group") or r["folder"]) not in test_groups
    ]
    temp_test_pairs = build_view_pairs(temp_test, min_margin=1.10)

    dur_temp_scores = np.array([-r["production"]["duration_sec"] for r in temp_test], dtype=np.float64)
    origin_temp_scores = fit_origin_baseline_scores(temp_train_disjoint, temp_test)

    temporal_results: dict[str, Any] = {
        "split_info": {
            "train_all_n": len(temp_train_all),
            "train_source_disjoint_n": len(temp_train_disjoint),
            "test_n": len(temp_test),
            "test_date_range": [temp_test[0].get("published_at"), temp_test[-1].get("published_at")],
            "test_pairs_n": len(temp_test_pairs),
        },
        "baseline_duration_only": evaluate_scores(temp_test, dur_temp_scores, temp_test_pairs),
        "baseline_origin_only": evaluate_scores(temp_test, origin_temp_scores, temp_test_pairs),
    }

    for name, feats, use_tfidf, inc_dur, l2, aux_w in configs:
        preds_disj, _, _ = train_and_score_fold(
            temp_train_disjoint, temp_test, viral_tr_mature if aux_w > 0 else None,
            stylometry_features=feats, use_tfidf=use_tfidf, include_duration=inc_dur, l2_reg=l2, aux_weight=aux_w,
        )
        temporal_results[name] = evaluate_scores(temp_test, preds_disj, temp_test_pairs)

    # Treina artefato final leve em 100% dos dados maduros usando o modelo vencedor no CV
    _, best_feats, best_use_tfidf, best_inc_dur, best_l2, best_aux_w = best_cfg
    best_oof, _ = run_group_cv(
        own_mature, folds, viral_tr_mature if best_aux_w > 0 else None,
        stylometry_features=best_feats, use_tfidf=best_use_tfidf, include_duration=best_inc_dur,
        l2_reg=best_l2, aux_weight=best_aux_w,
    )
    _, final_feat, final_w = train_and_score_fold(
        own_mature, own_mature[:1], viral_tr_mature if best_aux_w > 0 else None,
        stylometry_features=best_feats, use_tfidf=best_use_tfidf, include_duration=best_inc_dur,
        l2_reg=best_l2, aux_weight=best_aux_w,
    )

    # Calibração empírica estritamente fora da amostra (OOF) -> viral_score 0..100 + Tiers A/B/C
    oof_sorted = sorted(round(float(x), 6) for x in best_oof.tolist())
    p40 = float(np.percentile(best_oof, 40))
    p70 = float(np.percentile(best_oof, 70))

    tier_oof_stats: dict[str, Any] = {}
    for t_name, mask in [
        ("A", best_oof >= p70),
        ("B", (best_oof >= p40) & (best_oof < p70)),
        ("C", best_oof < p40),
    ]:
        idxs = np.where(mask)[0]
        vs = [own_mature[i]["latest_metrics"]["views"] for i in idxs]
        tier_oof_stats[t_name] = {
            "n_clips": int(len(vs)),
            "median_views": int(round(float(np.median(vs)))) if vs else 0,
            "mean_views": int(round(float(np.mean(vs)))) if vs else 0,
            "hit_rate_ge_1k": round(sum(1 for v in vs if v >= 1000) / max(len(vs), 1), 4),
        }

    named_w = sorted(zip(final_feat.feature_names, final_w.tolist()), key=lambda kv: kv[1], reverse=True)
    styl_w = [(k, round(v, 4)) for k, v in named_w if not k.startswith("tfidf:")]
    tfidf_w = [(k.replace("tfidf:", ""), round(v, 4)) for k, v in named_w if k.startswith("tfidf:")]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_artifact = {
        "model_version": "ranker_v1.1",
        "target_definition": "log1p(views) intra-duration_bucket on mature (>=24h) clips",
        "selected_config": {
            "name": best_name,
            "stylometry_features": best_feats,
            "use_tfidf": best_use_tfidf,
            "include_duration": best_inc_dur,
            "l2_reg": best_l2,
            "aux_weight": best_aux_w,
        },
        "trained_on": {
            "own_mature_clips": len(own_mature),
            "own_pairs": len(all_own_pairs),
            "viral_aux_clips_with_transcript": len(viral_tr_mature) if best_aux_w > 0 else 0,
            "trained_at": datetime.now().isoformat(),
        },
        "featurizer": final_feat.to_dict(),
        "weights": [round(float(x), 6) for x in final_w.tolist()],
        "calibration": {
            "oof_sorted_scores": oof_sorted,
            "tier_a_min_raw": round(p70, 6),
            "tier_b_min_raw": round(p40, 6),
            "tier_a_min_pct": 70.0,
            "tier_b_min_pct": 40.0,
            "tier_oof_stats": tier_oof_stats,
        },
        "feature_weights_ranked": styl_w,
        "top_tfidf_positive": tfidf_w[:10],
        "top_tfidf_negative": tfidf_w[-10:][::-1],
    }
    model_path = MODELS_DIR / "ranker_v1.json"
    model_path.write_text(json.dumps(model_artifact, indent=2, ensure_ascii=False), encoding="utf-8")

    eval_payload = {
        "dataset": {
            "own_mature_n": len(own_mature),
            "own_unique_source_groups": len({(r.get("source") or {}).get("source_group") or r["folder"] for r in own_mature}),
            "own_view_pairs_n": len(all_own_pairs),
            "viral_total_n": len(viral_all),
            "viral_with_transcript_mature_n": len(viral_tr_mature),
        },
        "selected_model": best_name,
        "tier_oof_stats": tier_oof_stats,
        "group_5fold_cv": cv_results,
        "temporal_holdout_source_disjoint": temporal_results,
        "feature_weights_ranked": styl_w,
        "model_artifact_path": "models/ranker_v1.json",
        "model_artifact_kb": round(model_path.stat().st_size / 1024.0, 2),
    }
    eval_path = MODELS_DIR / "ranker_v1_eval.json"
    eval_path.write_text(json.dumps(eval_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(eval_payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
