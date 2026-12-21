#!/usr/bin/env python3
"""Scores the active champion (`Lume Farol 3.1`) and the simple baselines on a challenger's exact clips and splits.

`prism_bench.py --challenger` used to compare a challenger's metrics with the frozen leaderboard, which was computed on fewer
clips. Here the champion recipe is refitted inside every fold and window of `make_matched_protocol`, with the same external
publish-date cutoff the challenger obeys, and the raw scores are returned for paired tests. Nothing under `models/` changes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

import prism_bench as pb
from story_arc_dedup import parse_publish_epoch_days
from train_ranker_v1 import FoldFeaturizer
from train_ranker_v2 import V2_COMMENT_SPARK_11, build_composite_pairs

CACHE_PATH = pb.DATA_DIR / "prism_champion_matched.json"
TEACHER_SLUGS = ("qwen4-35b-a3b", "qwen3-embedding-8b")
FEATURE_FILES = (
    "qwen3_4b_embeddings.npz", "qwen3_4b_hook_embeddings.npz", "qwen3_4b_beats_embeddings.npz", "qwen3_4b_rubric_features.json",
    "br_left_qwen3_4b_features.npz", "viral_br_left_public.jsonl", "viral_public.jsonl", "viral_tiktok_public.jsonl", "viral_en_public.jsonl",
    *(f"cloud_{s}{h}_embeddings.npz" for s in TEACHER_SLUGS for h in ("", "_hook")),
)
CODE_FILES = ("train_lume_farol_3_1.py", "train_lume_farol_3_0.py", "champion_matched_eval.py")


class MissingChampionFeatures(RuntimeError):
    """The champion cannot be scored on every challenger clip, so no matched comparison exists."""


def _day(r: dict[str, Any]) -> float | None:
    return parse_publish_epoch_days({"published_at": r.get("published_at")})


def _cutoff_day(train: list[dict[str, Any]]) -> float:
    return max(d for d in map(_day, train) if d is not None)


def _until(recs: list[dict[str, Any]], cutoff: float | None) -> list[dict[str, Any]]:
    return recs if cutoff is None else [r for r in recs if (d := _day(r)) is not None and d <= cutoff]


def _cache_key(protocol: dict[str, Any], studio: dict[str, Any], seed: int) -> str:
    h = hashlib.sha256()
    for r in protocol["records"]:
        lm = r.get("latest_metrics") or {}
        h.update(f"{r['clip_id']}|{r.get('published_at')}|{lm.get('views')}|{lm.get('comments')}\n".encode())
    h.update(json.dumps(studio, sort_keys=True, default=str).encode())
    h.update(str(seed).encode())
    for path in [pb.DATA_DIR / f for f in FEATURE_FILES] + [Path(__file__).with_name(f) for f in CODE_FILES]:
        h.update(f"{path.name}:{pb.sha256_file(path) if path.exists() else 'missing'}\n".encode())
    return h.hexdigest()


def _run_protocol(protocol: dict[str, Any], fit_predict: Any) -> dict[str, np.ndarray]:
    """Runs `fit_predict(train, val, cutoff_day)` over the CV folds, WF windows and blind split."""
    recs = protocol["records"]
    cv = np.zeros(len(recs), dtype=np.float64)
    for tr_i, va_i in protocol["cv_folds"]:
        cv[va_i] = fit_predict([recs[i] for i in tr_i], [recs[i] for i in va_i], None)
    wf = [fit_predict(sp["train"], sp["val"], _cutoff_day(sp["train"])) for sp in protocol["wf_splits"]]
    bl = protocol["blind"]
    return {"cv": cv, "wf": np.concatenate(wf), "blind": np.asarray(fit_predict(bl["train"], bl["val"], _cutoff_day(bl["train"])))}


def _external_train() -> list[dict[str, Any]]:
    held_out = {r["channel"] for r in pb._load_jsonl(pb.DATA_DIR / "phase3_val_external_pairs.jsonl")}
    return [r for r in pb._load_external_transcribed() if r["_channel"] not in held_out]


def _farol_3_1_scorer(protocol: dict[str, Any], studio: dict[str, Any], seed: int) -> Any:
    import train_lume_farol_3_0 as tf30
    from train_lume_farol_2_3 import _load_npz
    from train_lume_farol_3_1 import (
        build_br_within_channel_pairs,
        fast_pca_top_k_rsvd,
        fit_farol_3_1_state,
        load_br_left_corpus,
        predict_farol_3_1_branches,
    )

    tf30.fast_pca_top_k = fast_pca_top_k_rsvd
    maps: list[dict[str, Any]] = [_load_npz(pb.DATA_DIR / "qwen3_4b_embeddings.npz"), _load_npz(pb.DATA_DIR / "qwen3_4b_hook_embeddings.npz")]
    maps += list(tf30.load_beats_cache(pb.DATA_DIR / "qwen3_4b_beats_embeddings.npz"))
    maps.append(tf30.load_rubric_cache(pb.DATA_DIR / "qwen3_4b_rubric_features.json"))
    missing = [str(r["clip_id"]) for r in protocol["records"] if any(str(r["clip_id"]) not in m for m in maps)]
    if missing:
        raise MissingChampionFeatures(
            f"{len(missing)} of {len(protocol['records'])} clips have no Farol 3.1 features. Run: .venv/bin/python scripts/extract_farol3_features.py"
        )
    ext_all = [r for r in _external_train() if str(r["clip_id"]) in maps[0]]
    br_all, *br_maps = load_br_left_corpus()
    br_dates = {str(r.get("clip_id")): r.get("published_at") for r in pb._load_jsonl(pb.DATA_DIR / "viral_br_left_public.jsonl")}
    br_all = [{**r, "published_at": br_dates.get(str(r["clip_id"]))} for r in br_all]
    maps = [{**own_m, **br_m} for own_m, br_m in zip(maps, br_maps)]
    teachers = {s: (_load_npz(pb.DATA_DIR / f"cloud_{s}_embeddings.npz"), _load_npz(pb.DATA_DIR / f"cloud_{s}_hook_embeddings.npz")) for s in TEACHER_SLUGS}
    contexts: dict[tuple[int, int], dict[str, Any]] = {}

    def _context(cutoff: float | None) -> dict[str, Any]:
        ext, br = _until(ext_all, cutoff), _until(br_all, cutoff)
        key = (len(ext), len(br))
        if key not in contexts:
            t_ext = {}
            for s, (e, _) in teachers.items():
                et = [r for r in ext if str(r["clip_id"]) in e]
                t_ext[s] = (et, pb._build_ext_pairs(et, min_ratio=10.0, max_per_ch=25, seed=seed))
            contexts[key] = {
                "ext": ext,
                "ext_pairs": pb._build_ext_pairs(ext, min_ratio=10.0, max_per_ch=25, seed=seed),
                "br": br,
                "br_pairs": build_br_within_channel_pairs(br, min_ratio=6.0, max_per_ch=35, seed=seed),
                "t_ext": t_ext,
            }
        return contexts[key]

    def fit_predict(train: list[dict[str, Any]], val: list[dict[str, Any]], cutoff: float | None) -> np.ndarray:
        ctx = _context(cutoff)
        covered = [r for r in train if all(str(r["clip_id"]) in e and str(r["clip_id"]) in h for e, h in teachers.values())]
        committee: dict[str, float] = {}
        if len(covered) >= 30:
            sc = tf30.committee_teacher_scores_fast(covered, teachers, ctx["t_ext"])
            committee = {str(r["clip_id"]): float(v) for r, v in zip(covered, sc)}
        state = fit_farol_3_1_state(train, ctx["ext"], ctx["ext_pairs"], ctx["br"], ctx["br_pairs"], *maps, studio, committee)
        return np.asarray(predict_farol_3_1_branches(state, val, *maps, profile="primary")[0], dtype=np.float64)

    return fit_predict


def _bateia_1_2_scorer(seed: int) -> Any:
    ext_all = [r for r in _external_train() if r["_lang"] == "pt"]

    def fit_predict(train: list[dict[str, Any]], val: list[dict[str, Any]], cutoff: float | None) -> np.ndarray:
        ext = _until(ext_all, cutoff)
        ext_pairs = pb._build_ext_pairs(ext, min_ratio=3.2, max_per_ch=45, seed=seed)
        fe = FoldFeaturizer(V2_COMMENT_SPARK_11, include_duration=True, use_tfidf=False).fit(train)
        off = len(train)
        w = pb._fit_and_score_pairs(
            np.vstack([fe.transform(train), fe.transform(ext)]),
            [(hi, lo, m) for hi, lo, m, _ in build_composite_pairs(train, comment_weight=0.20)]
            + [(hi + off, lo + off, m * 0.20) for hi, lo, m in ext_pairs],
            l2_reg=15.0,
        )
        return fe.transform(val) @ w

    return fit_predict


def matched_reference_scores(protocol: dict[str, Any], *, seed: int = 42, use_cache: bool = True) -> dict[str, dict[str, np.ndarray]]:
    """`{model_id: {"cv" | "wf" | "blind": scores}}` in protocol order, for the champion, `Bateia 1.2` and duration only."""
    from train_lume_farol_3_1 import load_studio_signals

    studio = load_studio_signals()
    key = _cache_key(protocol, studio, seed)
    if use_cache and CACHE_PATH.exists():
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        if cached.get("key") == key:
            return {m: {k: np.asarray(v, dtype=np.float64) for k, v in d.items()} for m, d in cached["scores"].items()}
    scores = {
        "lume-farol-3.1": _run_protocol(protocol, _farol_3_1_scorer(protocol, studio, seed)),
        "lume-bateia-1.2": _run_protocol(protocol, _bateia_1_2_scorer(seed)),
        "baseline-duration-only": _run_protocol(protocol, lambda _tr, va, _c: np.array([-float(r["duration_sec"]) for r in va])),
    }
    CACHE_PATH.write_text(json.dumps({"key": key, "scores": {m: {k: v.tolist() for k, v in d.items()} for m, d in scores.items()}}), encoding="utf-8")
    return scores
