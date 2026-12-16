#!/usr/bin/env python3
"""1-day (24h) and 1-week (168h) predicted-vs-actual outcome calibration tracker.

Logs pre-publication model predictions (from Ranker v2 or Phase 3 QLoRA Judge) to
`data/prediction_calibration_log.jsonl`, then automatically grades them against observed
channel outcomes in `data/own_channel.jsonl` once clips pass the 1-day (`>=24h`) and
1-week (`>=168h`) maturity windows.

High-surprise residuals (`|actual_percentile - predicted_score| >= 30`) are surfaced
explicitly so subsequent QLoRA retraining rounds learn from real-world surprises.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from storage_guard import PROJECT_ROOT
from stylometry import duration_bucket

DATA_DIR = PROJECT_ROOT / "data"
OWN_PATH = DATA_DIR / "own_channel.jsonl"
CAL_LOG_PATH = DATA_DIR / "prediction_calibration_log.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "REPORTS" / "prediction_calibration_summary.json"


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


def _save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None

    def _ranks(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return 0.0
    return round(num / (dx * dy), 4)


def log_prediction(
    *,
    clip_id: str,
    model_version: str,
    predicted_score_0_100: float,
    predicted_tier: str,
    title: str = "",
    duration_sec: float = 0.0,
    predicted_comment_spark: float | None = None,
    folder: str = "",
    remote_id: str = "",
    notes: str = "",
) -> dict[str, Any]:
    rows = _load_jsonl(CAL_LOG_PATH)
    key = (clip_id, model_version)
    existing = {(r.get("clip_id"), r.get("model_version")): idx for idx, r in enumerate(rows)}
    rec = {
        "clip_id": clip_id,
        "folder": folder or clip_id,
        "remote_id": remote_id,
        "title": title,
        "duration_sec": round(float(duration_sec or 0.0), 2),
        "duration_bucket": duration_bucket(duration_sec) if duration_sec else "unknown",
        "model_version": model_version,
        "predicted_score_0_100": round(float(predicted_score_0_100), 2),
        "predicted_tier": predicted_tier,
        "predicted_comment_spark": round(float(predicted_comment_spark), 2) if predicted_comment_spark is not None else None,
        "predicted_at_utc": datetime.now(timezone.utc).isoformat(),
        "notes": notes,
        "outcomes": {"d1": None, "w1": None},
    }
    if key in existing:
        # Preserve already-locked outcomes if re-logging
        old_outcomes = rows[existing[key]].get("outcomes") or {"d1": None, "w1": None}
        rec["outcomes"] = old_outcomes
        rows[existing[key]] = rec
    else:
        rows.append(rec)
    _save_jsonl(CAL_LOG_PATH, rows)
    return rec


def grade_predictions() -> dict[str, Any]:
    own_rows = _load_jsonl(OWN_PATH)
    log_rows = _load_jsonl(CAL_LOG_PATH)

    by_key: dict[str, dict[str, Any]] = {}
    mature_views_by_bucket: dict[str, list[int]] = {}
    for r in own_rows:
        for k in (r.get("clip_id"), r.get("folder"), r.get("remote_id")):
            if k:
                by_key[str(k)] = r
        lm = r.get("latest_metrics") or {}
        if r.get("metrics_status") == "observed" and lm.get("views") is not None:
            age_h = float(lm.get("age_hours_at_obs") or 0.0)
            if lm.get("is_mature") or age_h >= 24.0:
                b = (r.get("production") or {}).get("duration_bucket") or "unknown"
                mature_views_by_bucket.setdefault(b, []).append(int(lm["views"]))

    def _bucket_pct(bucket: str, views: int) -> float:
        arr = mature_views_by_bucket.get(bucket) or [v for vs in mature_views_by_bucket.values() for v in vs]
        if not arr:
            return 50.0
        below = sum(1 for v in arr if v <= views)
        return round(100.0 * below / len(arr), 2)

    newly_graded_d1 = 0
    newly_graded_w1 = 0
    now_iso = datetime.now(timezone.utc).isoformat()

    for rec in log_rows:
        match = (
            by_key.get(str(rec.get("clip_id") or ""))
            or by_key.get(str(rec.get("folder") or ""))
            or by_key.get(str(rec.get("remote_id") or ""))
        )
        if not match:
            continue
        lm = match.get("latest_metrics") or {}
        if match.get("metrics_status") != "observed" or lm.get("views") is None:
            continue
        age_h = float(lm.get("age_hours_at_obs") or 0.0)
        views = int(lm.get("views") or 0)
        comments = int(lm.get("comments") or 0)
        likes = int(lm.get("likes") or 0)
        shares = int(lm.get("shares") or 0)
        bucket = (match.get("production") or {}).get("duration_bucket") or rec.get("duration_bucket") or "unknown"
        actual_pct = _bucket_pct(bucket, views)
        pred_score = float(rec.get("predicted_score_0_100") or 50.0)

        outcomes = rec.setdefault("outcomes", {"d1": None, "w1": None})
        if outcomes.get("d1") is None and age_h >= 24.0:
            outcomes["d1"] = {
                "graded_at_utc": now_iso,
                "age_hours_at_obs": round(age_h, 2),
                "views": views,
                "comments": comments,
                "likes": likes,
                "shares": shares,
                "actual_bucket_pct": actual_pct,
                "error_pct": round(actual_pct - pred_score, 2),
                "hit_ge_1k": views >= 1000,
            }
            newly_graded_d1 += 1

        if outcomes.get("w1") is None and age_h >= 168.0:
            d1_views = (outcomes.get("d1") or {}).get("views")
            growth = round(views / max(int(d1_views), 1), 3) if d1_views is not None else None
            outcomes["w1"] = {
                "graded_at_utc": now_iso,
                "age_hours_at_obs": round(age_h, 2),
                "views": views,
                "comments": comments,
                "likes": likes,
                "shares": shares,
                "actual_bucket_pct": actual_pct,
                "error_pct": round(actual_pct - pred_score, 2),
                "hit_ge_1k": views >= 1000,
                "growth_1d_to_1w": growth,
            }
            newly_graded_w1 += 1

    _save_jsonl(CAL_LOG_PATH, log_rows)

    def _window_stats(window: str) -> dict[str, Any]:
        graded = [r for r in log_rows if (r.get("outcomes") or {}).get(window) is not None]
        if not graded:
            return {"n_graded": 0}
        preds = [float(r["predicted_score_0_100"]) for r in graded]
        actual_views = [float(r["outcomes"][window]["views"]) for r in graded]
        actual_comments = [float(r["outcomes"][window]["comments"]) for r in graded]
        abs_errs = [abs(float(r["outcomes"][window]["error_pct"])) for r in graded]
        by_tier: dict[str, dict[str, Any]] = {}
        for tier in ("A", "B", "C"):
            sub = [r for r in graded if r.get("predicted_tier") == tier]
            if not sub:
                continue
            vs = [int(r["outcomes"][window]["views"]) for r in sub]
            cs = [int(r["outcomes"][window]["comments"]) for r in sub]
            by_tier[tier] = {
                "n": len(sub),
                "median_views": round(statistics.median(vs), 1),
                "mean_views": round(sum(vs) / len(vs), 1),
                "mean_comments": round(sum(cs) / len(cs), 2),
                "hit_rate_ge_1k": round(sum(1 for v in vs if v >= 1000) / len(vs), 4),
            }
        surprises = sorted(
            [
                {
                    "clip_id": r["clip_id"],
                    "model_version": r["model_version"],
                    "pred": r["predicted_score_0_100"],
                    "actual_pct": r["outcomes"][window]["actual_bucket_pct"],
                    "views": r["outcomes"][window]["views"],
                    "comments": r["outcomes"][window]["comments"],
                    "error_pct": r["outcomes"][window]["error_pct"],
                }
                for r in graded
                if abs(float(r["outcomes"][window]["error_pct"])) >= 30.0
            ],
            key=lambda x: abs(x["error_pct"]),
            reverse=True,
        )[:15]
        return {
            "n_graded": len(graded),
            "spearman_views": _spearman(preds, actual_views),
            "spearman_comments": _spearman(preds, actual_comments),
            "mae_percentile": round(sum(abs_errs) / len(abs_errs), 2),
            "by_tier": by_tier,
            "top_surprises_for_retraining": surprises,
        }

    summary = {
        "graded_at_utc": now_iso,
        "total_logged": len(log_rows),
        "newly_graded_d1": newly_graded_d1,
        "newly_graded_w1": newly_graded_w1,
        "window_1d": _window_stats("d1"),
        "window_1w": _window_stats("w1"),
    }
    try:
        from telemetry_db import grade_sqlite_predictions

        summary["sqlite_multichannel_grade"] = grade_sqlite_predictions()
    except Exception:
        pass
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Log and grade 1-day / 1-week model predictions.")
    parser.add_argument("--grade", action="store_true", help="Grade all logged predictions against observed channel outcomes.")
    parser.add_argument("--log", action="store_true", help="Log a new pre-publication prediction.")
    parser.add_argument("--clip-id", type=str, default="")
    parser.add_argument("--model-version", type=str, default="phase3_qlora_v1")
    parser.add_argument("--score", type=float, default=50.0)
    parser.add_argument("--tier", type=str, default="B")
    parser.add_argument("--comment-spark", type=float, default=None)
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--folder", type=str, default="")
    parser.add_argument("--remote-id", type=str, default="")
    args = parser.parse_args()

    if args.log:
        if not args.clip_id:
            raise SystemExit("--clip-id is required with --log")
        rec = log_prediction(
            clip_id=args.clip_id,
            model_version=args.model_version,
            predicted_score_0_100=args.score,
            predicted_tier=args.tier,
            predicted_comment_spark=args.comment_spark,
            title=args.title,
            duration_sec=args.duration,
            folder=args.folder,
            remote_id=args.remote_id,
        )
        print(json.dumps(rec, ensure_ascii=False, indent=2))
        return 0

    summary = grade_predictions()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
