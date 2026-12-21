#!/usr/bin/env python3
"""Does pre-edit vocal delivery add ranking signal on top of Lume Farol? (Stage-1 fusion gate)

Fits a small ridge on `SOURCE_PROSODY_FEATURES` against what Farol's out-of-fold score leaves unexplained, with
episode-grouped folds and Block-LOO regularization, then checks three things before any weight is allowed:

  1. pairwise accuracy of `0.9 * Farol + 0.1 * prosody` vs Farol alone, episode-cluster bootstrap CI;
  2. a permutation null (prosody rows shuffled across clips);
  3. how much of each feature is just the episode's recording chain (between-episode variance share).

The fusion weight is fixed in advance rather than swept: sweeping it on a few hundred clips manufactures gains.

Usage: python3 scripts/source_prosody.py --backfill-own && python3 scripts/evaluate_source_prosody.py
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from prism_bench import DATA_DIR, PROJECT_ROOT, REPORTS_DIR, _load_own_mature
from source_prosody import SOURCE_PROSODY_FEATURES, _key, load_source_prosody, own_clip_windows
from train_lume_farol_4_0 import (
    _bucket_zscore,
    _denoised_viral_target,
    _episode_group,
    _fast_pairwise_acc,
    _fast_spearman,
    _fit_std_ridge_loo,
    _load_studio_with_curves,
    _predict_std_ridge,
)
from train_lume_farol_4_0_distilled import episode_cluster_bootstrap_delta
from train_ranker_v1 import build_view_pairs, make_group_kfolds

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from lume_core.artifacts import load_model_artifact

FUSION_WEIGHT = 0.10
MIN_CLIPS = 100
DEFAULT_ARTIFACT = DATA_DIR / "challengers" / "lume_farol_4_0.json"
DEFAULT_REPORT = REPORTS_DIR / "source_prosody_ablation.md"


def _z(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / max(float(v.std()), 1e-9)


def _demean_by(v: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = v.astype(np.float64).copy()
    for g in np.unique(groups):
        out[groups == g] -= out[groups == g].mean()
    return out


def residual_oof(
    recs: list[dict[str, Any]], x: np.ndarray, y: np.ndarray, base: np.ndarray, groups: np.ndarray
) -> np.ndarray:
    """Episode-grouped out-of-fold prosody prediction of `y` minus its linear fit on `base`."""
    out = np.zeros(len(recs), dtype=np.float64)
    for va in make_group_kfolds(recs, k=5):
        tr = np.setdiff1d(np.arange(len(recs)), va)
        resid = y[tr] - np.polyval(np.polyfit(base[tr], y[tr], 1), base[tr])
        head = _fit_std_ridge_loo(x[tr], resid, lambdas=(30.0, 80.0, 200.0, 500.0), groups=list(groups[tr]))
        loo = head["loo_preds"]
        out[va] = (_predict_std_ridge(head, x[va]) - loo.mean()) / max(float(loo.std()), 1e-9)
    return out


def evaluate(artifact_path: Path, n_perm: int = 200, seed: int = 42) -> dict[str, Any]:
    raw = load_model_artifact(artifact_path)["raw_eval_predictions"]
    farol = dict(zip(raw["cv_clip_ids"], raw["cv_scores"]))
    own = [r for r in _load_own_mature() if str(r["clip_id"]) in farol]
    windows, cache = own_clip_windows(own), load_source_prosody()
    studio = _load_studio_with_curves()
    target = _bucket_zscore(own, _denoised_viral_target(own, studio))

    recs, rows, y_l, r5_l = [], [], [], []
    for r, t in zip(own, target):
        w = windows.get(str(r["clip_id"]))
        f = cache.get(_key(w[0], w[2], w[3])) if w else None
        if not f:
            continue
        st = studio.get(str(r["clip_id"])) or studio.get(str(r.get("folder") or "")) or {}
        recs.append(r)
        rows.append([np.nan if f.get(k) is None else float(f[k]) for k in SOURCE_PROSODY_FEATURES])
        y_l.append(float(t))
        r5_l.append(np.nan if st.get("retention_5s_pct") is None else float(st["retention_5s_pct"]))
    if len(recs) < MIN_CLIPS:
        raise SystemExit(f"Need >= {MIN_CLIPS} measured clips, have {len(recs)}. Run source_prosody.py --backfill-own.")

    x, y, r5 = np.asarray(rows), np.asarray(y_l), np.asarray(r5_l)
    base = _z(np.array([float(farol[str(r["clip_id"])]) for r in recs]))
    groups = np.array([_episode_group(r) for r in recs])

    features = []
    for j, name in enumerate(SOURCE_PROSODY_FEATURES):
        ok = np.isfinite(x[:, j])
        v, yy, g = x[ok, j], y[ok], groups[ok]
        within = _demean_by(v, g)
        has5 = ok & np.isfinite(r5)
        features.append({
            "name": name,
            "rho_views": _fast_spearman(v, yy),
            "rho_views_within_episode": _fast_spearman(within, _demean_by(yy, g)),
            "episode_variance_share": 1.0 - float(within.var() / max(v.var(), 1e-12)),
            "rho_hold_5s": _fast_spearman(x[has5, j], r5[has5]),
        })

    pairs = build_view_pairs(recs, min_margin=1.10)

    def _fused(xm: np.ndarray) -> np.ndarray:
        return (1.0 - FUSION_WEIGHT) * base + FUSION_WEIGHT * residual_oof(recs, xm, y, base, groups)

    fused = _fused(x)
    boot = episode_cluster_bootstrap_delta(recs, fused, base, n_boot=1000, seed=seed)
    obs = _fast_pairwise_acc(pairs, fused)[0]
    rng = np.random.default_rng(seed)
    null = np.array([_fast_pairwise_acc(pairs, _fused(x[rng.permutation(len(recs))]))[0] for _ in range(n_perm)])
    p_perm = float((1 + np.sum(null >= obs)) / (1 + n_perm))
    return {
        "n_clips": len(recs),
        "n_episodes": int(np.unique(groups).size),
        "n_hold_5s": int(np.isfinite(r5).sum()),
        "features": features,
        "bootstrap": boot,
        "permutation_p": p_perm,
        "fuse": bool(boot["ci95_pp"][0] > 0.0 and p_perm < 0.05),
    }


def render(res: dict[str, Any], artifact_name: str) -> str:
    b = res["bootstrap"]
    verdict = (
        "**PASS** — prosody may enter Stage-1 fusion."
        if res["fuse"]
        else "**NOT FUSED** — no measurable gain over Farol; the features stay measured but carry zero weight."
    )
    lines = [
        "# Pre-Edit Source Prosody — Stage-1 Fusion Gate",
        "",
        f"**Generated:** `{datetime.now(timezone.utc).isoformat(timespec='seconds')}` · **Base score:** `{artifact_name}` "
        f"out-of-fold · **Data:** `{res['n_clips']}` clips / `{res['n_episodes']}` episodes, `{res['n_hold_5s']}` with 5s hold",
        "",
        f"Verdict: {verdict}",
        "",
        f"- Farol alone `{b['acc_ref']:.4f}` → with prosody (`w={FUSION_WEIGHT}`) `{b['acc_new']:.4f}`: "
        f"`{b['delta_pp']:+.2f} pp`, episode-cluster 95% CI `{b['ci95_pp']}`",
        f"- Permutation test: `p = {res['permutation_p']:.2f}`",
        "- Gate: bootstrap CI lower bound `> 0` **and** permutation `p < 0.05`, at a fusion weight fixed in advance.",
        "",
        "| Feature | ρ views | ρ views within episode | Variance explained by episode | ρ 5s hold |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for f in res["features"]:
        lines.append(
            f"| `{f['name']}` | `{f['rho_views']:+.3f}` | `{f['rho_views_within_episode']:+.3f}` | "
            f"`{f['episode_variance_share']:.0%}` | `{f['rho_hold_5s']:+.3f}` |"
        )
    lines += [
        "",
        "A feature whose signal vanishes within an episode is describing the recording chain (microphone, compressor, "
        "live vs studio), not the delivery of the moment being cut.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate pre-edit prosody against Farol out-of-fold scores.")
    ap.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--permutations", type=int, default=200)
    args = ap.parse_args()
    text = render(evaluate(args.artifact, args.permutations), args.artifact.name)
    args.report.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
