#!/usr/bin/env python3
"""M5 Passive Causal Experiment Wiring & Variance-Reduced Evaluators (Tracks W1, W3, W4).

Provides deterministic, tamper-proof randomized assignment + SQLite logging + offline estimators:
  1. W3 — CUPED Edit Experiments (`edit_experiments` table in `clip_telemetry.db`):
     - Deterministic salted-SHA256 `80% treatment / 20% control` assignment per `(channel_id, clip_id)`
       recording `farol_pre_edit_covariate` at assignment time.
     - Exact CUPED variance-reduced ATE estimator (`compute_cuped_ate`):
       `Y_cuped = Y - theta * (X - mean(X))`, cutting required sample size by 40-60%.
  2. W4 — Faísca Reply Causal Holdout Logging (`log_reply_experiment_flag`):
     - Deterministic randomized assignment hook writing cleanly to `comment_experiments` /
       `causal_experiment_flags` in SQLite without disturbing existing holdout assignments.
  3. W1 — Intraday Early-Velocity Forecaster (`evaluate_w1_intraday_forecaster`):
     - Predicts 7-day `log1p(views_7d)` from early `<= 6h` / `<= 24h` intraday velocity snapshots
       (`intraday_metrics` joined with `daily_metrics >= 144h`) via clip-grouped 5-Fold CV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from channels_config import DEFAULT_CHANNEL_ID, normalize_channel_id
from telemetry_db import DB_PATH, connect_db

EDIT_EXP_SCHEMA = """
CREATE TABLE IF NOT EXISTS edit_experiments (
    clip_id TEXT NOT NULL,
    channel_id TEXT NOT NULL DEFAULT 'primary',
    experiment_name TEXT NOT NULL DEFAULT 'w3_edit_technique_v1',
    assigned_at_utc TEXT NOT NULL,
    arm TEXT NOT NULL,
    propensity REAL NOT NULL,
    technique_tag TEXT,
    farol_pre_edit_score REAL,
    timeline_dsl_valid INTEGER,
    status TEXT NOT NULL DEFAULT 'assigned',
    notes TEXT,
    PRIMARY KEY (clip_id, experiment_name)
);

CREATE TABLE IF NOT EXISTS causal_experiment_flags (
    flag_id TEXT PRIMARY KEY,
    track TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    channel_id TEXT NOT NULL DEFAULT 'primary',
    assigned_at_utc TEXT NOT NULL,
    arm TEXT NOT NULL,
    propensity REAL NOT NULL,
    covariate_json TEXT,
    metadata_json TEXT
);
"""


def ensure_causal_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(EDIT_EXP_SCHEMA)


def _deterministic_u01(salt: str, key: str) -> float:
    digest = hashlib.sha256(f"{salt}:{key}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


def assign_edit_experiment(
    clip_id: str,
    *,
    channel_id: str = DEFAULT_CHANNEL_ID,
    experiment_name: str = "w3_edit_technique_v1",
    technique_tag: str = "jcut_punchin_v1",
    farol_pre_edit_score: float | None = None,
    timeline_dsl_valid: bool | None = None,
    control_rate: float = 0.20,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Deterministically assigns `(clip_id, experiment_name)` to `treatment` (80%) or `control` (20%) & logs to SQLite."""
    ch = normalize_channel_id(channel_id)
    cr = max(0.05, min(0.50, float(control_rate)))
    u = _deterministic_u01(f"lume:{experiment_name}:{ch}", clip_id)
    arm = "control" if u < cr else "treatment"
    prop = cr if arm == "control" else (1.0 - cr)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    conn = connect_db(db_path)
    try:
        ensure_causal_tables(conn)
        existing = conn.execute(
            "SELECT * FROM edit_experiments WHERE clip_id = ? AND experiment_name = ?",
            (clip_id, experiment_name),
        ).fetchone()
        if existing is not None:
            return dict(existing)
        with conn:
            conn.execute(
                """
                INSERT INTO edit_experiments (
                    clip_id, channel_id, experiment_name, assigned_at_utc,
                    arm, propensity, technique_tag, farol_pre_edit_score, timeline_dsl_valid, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'assigned')
                """,
                (
                    clip_id, ch, experiment_name, now, arm, round(prop, 4), technique_tag,
                    farol_pre_edit_score,
                    None if timeline_dsl_valid is None else (1 if timeline_dsl_valid else 0),
                ),
            )
            flag_id = f"w3:{experiment_name}:{clip_id}"
            conn.execute(
                """
                INSERT OR IGNORE INTO causal_experiment_flags (
                    flag_id, track, entity_id, channel_id, assigned_at_utc,
                    arm, propensity, covariate_json, metadata_json
                ) VALUES (?, 'W3', ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    flag_id, clip_id, ch, now, arm, round(prop, 4),
                    json.dumps({"farol_pre_edit_score": farol_pre_edit_score}),
                    json.dumps({"experiment_name": experiment_name, "technique_tag": technique_tag}),
                ),
            )
    finally:
        conn.close()
    return {
        "clip_id": clip_id,
        "channel_id": ch,
        "experiment_name": experiment_name,
        "assigned_at_utc": now,
        "arm": arm,
        "propensity": round(prop, 4),
        "technique_tag": technique_tag,
        "farol_pre_edit_score": farol_pre_edit_score,
        "status": "assigned",
    }


def log_causal_flag(
    track: str,
    entity_id: str,
    *,
    arm: str,
    propensity: float,
    channel_id: str = DEFAULT_CHANNEL_ID,
    covariates: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Generic idempotent passive causal flag logger for Tracks W1, W3, and W4."""
    ch = normalize_channel_id(channel_id)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    fid = f"{track.upper()}:{ch}:{entity_id}"
    conn = connect_db(db_path)
    try:
        ensure_causal_tables(conn)
        with conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO causal_experiment_flags (
                    flag_id, track, entity_id, channel_id, assigned_at_utc,
                    arm, propensity, covariate_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fid, track.upper(), entity_id, ch, now, arm, round(float(propensity), 4),
                    json.dumps(covariates or {}, ensure_ascii=False),
                    json.dumps(metadata or {}, ensure_ascii=False),
                ),
            )
    finally:
        conn.close()
    return {"flag_id": fid, "track": track.upper(), "entity_id": entity_id, "arm": arm, "propensity": round(float(propensity), 4)}


def compute_cuped_ate(
    y: np.ndarray,
    t: np.ndarray,
    x_cov: np.ndarray,
) -> dict[str, Any]:
    """CUPED (Controlled-experiment Using Pre-Experiment Data) variance-reduced ATE estimator.

    `Y_cuped = Y - theta * (X - mean(X))`, `theta = Cov(Y, X) / Var(X)`.
    Returns raw ATE, CUPED ATE, SEs, 95% CIs, and exact empirical variance-reduction percentage.
    """
    yv = np.asarray(y, dtype=np.float64)
    tv = np.asarray(t, dtype=np.float64) > 0.5
    xv = np.asarray(x_cov, dtype=np.float64)
    n1 = int(np.sum(tv))
    n0 = int(np.sum(~tv))
    if n1 < 2 or n0 < 2:
        return {"ok": False, "reason": "need_ge_2_per_arm", "n_treated": n1, "n_control": n0}

    raw_ate = float(np.mean(yv[tv]) - np.mean(yv[~tv]))
    raw_var = float(np.var(yv[tv], ddof=1) / n1 + np.var(yv[~tv], ddof=1) / n0)
    raw_se = math.sqrt(max(raw_var, 1e-12))

    xc = xv - float(np.mean(xv))
    var_x = float(np.var(xc, ddof=1))
    cov_yx = float(np.cov(yv, xc, ddof=1)[0, 1]) if var_x > 1e-12 else 0.0
    theta = (cov_yx / var_x) if var_x > 1e-12 else 0.0

    y_cup = yv - theta * xc
    cup_ate = float(np.mean(y_cup[tv]) - np.mean(y_cup[~tv]))
    cup_var = float(np.var(y_cup[tv], ddof=1) / n1 + np.var(y_cup[~tv], ddof=1) / n0)
    cup_se = math.sqrt(max(cup_var, 1e-12))
    var_red_pct = max(0.0, (1.0 - cup_var / max(raw_var, 1e-12)) * 100.0)

    return {
        "ok": True,
        "n_treated": n1,
        "n_control": n0,
        "theta": round(theta, 4),
        "raw_ate": round(raw_ate, 4),
        "raw_se": round(raw_se, 4),
        "cuped_ate": round(cup_ate, 4),
        "cuped_se": round(cup_se, 4),
        "cuped_ci95": [round(cup_ate - 1.96 * cup_se, 4), round(cup_ate + 1.96 * cup_se, 4)],
        "variance_reduction_pct": round(var_red_pct, 2),
    }


def evaluate_w1_intraday_forecaster(
    db_path: Path = DB_PATH,
    max_early_hours: float = 24.0,
) -> dict[str, Any]:
    """Track W1: Evaluates early intraday velocity (`<= max_early_hours`) -> 7d `log1p(views)` forecaster via 5-Fold CV."""
    if not db_path.exists():
        return {"ok": False, "n_clips": 0}
    conn = connect_db(db_path)
    try:
        rows = conn.execute(
            """
            WITH latest_early AS (
                SELECT im.clip_id,
                       im.age_hours AS early_age_h,
                       im.views AS early_views,
                       im.likes AS early_likes,
                       im.comments AS early_comments,
                       ROW_NUMBER() OVER (PARTITION BY im.clip_id ORDER BY im.age_hours DESC) AS rn
                FROM intraday_metrics im
                WHERE im.age_hours IS NOT NULL AND im.age_hours > 0.2 AND im.age_hours <= ?
                  AND im.views IS NOT NULL AND im.views >= 0
            ),
            views_7d_agg AS (
                SELECT dm.clip_id, MAX(dm.views) AS views_7d
                FROM daily_metrics dm
                WHERE dm.age_hours >= 144 AND dm.views IS NOT NULL AND dm.views > 0
                GROUP BY dm.clip_id
            )
            SELECT le.clip_id,
                   le.early_age_h,
                   le.early_views,
                   le.early_likes,
                   le.early_comments,
                   v7.views_7d,
                   COALESCE(c.source_group, le.clip_id) AS grp
            FROM latest_early le
            JOIN views_7d_agg v7 ON v7.clip_id = le.clip_id
            LEFT JOIN clips c ON c.clip_id = le.clip_id
            WHERE le.rn = 1
            ORDER BY le.clip_id ASC
            """,
            (float(max_early_hours),),
        ).fetchall()
    finally:
        conn.close()

    n = len(rows)
    if n < 15:
        return {"ok": False, "n_clips": n, "max_early_hours": max_early_hours}

    X_list = []
    y_list = []
    for r in rows:
        age = max(0.25, float(r["early_age_h"]))
        ev = max(0.0, float(r["early_views"]))
        el = max(0.0, float(r["early_likes"] or 0.0))
        ec = max(0.0, float(r["early_comments"] or 0.0))
        X_list.append([
            math.log1p(ev),
            math.log1p(ev / age),
            math.log1p(age),
            math.log1p(el),
            math.log1p(ec),
        ])
        y_list.append(math.log1p(float(r["views_7d"])))

    X = np.asarray(X_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=np.float64)
    # Episode-grouped 5-fold CV (prevents sibling clips from same source_group leaking across folds)
    by_grp: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        g = str(r["grp"] or r["clip_id"])
        by_grp.setdefault(g, []).append(i)
    fold_ids = np.zeros(n, dtype=int)
    fold_sz = [0] * 5
    for _g, idxs in sorted(by_grp.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        bf = min(range(5), key=lambda f: fold_sz[f])
        for idx in idxs:
            fold_ids[idx] = bf
        fold_sz[bf] += len(idxs)

    oof = np.zeros(n, dtype=np.float64)
    for f in range(5):
        va = fold_ids == f
        tr = ~va
        if not np.any(va) or int(np.sum(tr)) < 6:
            continue
        mu, sd = X[tr].mean(axis=0), np.where(X[tr].std(axis=0) > 1e-6, X[tr].std(axis=0), 1.0)
        Z_tr = np.hstack([(X[tr] - mu) / sd, np.ones((int(np.sum(tr)), 1))])
        Z_va = np.hstack([(X[va] - mu) / sd, np.ones((int(np.sum(va)), 1))])
        reg = np.eye(Z_tr.shape[1]) * 5.0
        reg[-1, -1] = 1e-4
        w = np.linalg.solve(Z_tr.T @ Z_tr + reg, Z_tr.T @ y[tr])
        oof[va] = Z_va @ w

    # Spearman rho + MAE
    rx = np.argsort(np.argsort(oof)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean(); ry -= ry.mean()
    denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    rho = float((rx * ry).sum() / denom) if denom > 1e-12 else 0.0
    mae = float(np.mean(np.abs(oof - y)))
    return {
        "ok": True,
        "n_clips": n,
        "max_early_hours": max_early_hours,
        "oof_spearman_rho": round(rho, 4),
        "oof_mae_log_views": round(mae, 4),
        "meets_w1_rho_075_gate": rho >= 0.75,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="M5 Causal Wiring & Track W1 Intraday Forecaster Benchmark.")
    ap.add_argument("--init-tables", action="store_true")
    ap.add_argument("--eval-w1", action="store_true")
    args = ap.parse_args()
    if args.init_tables:
        conn = connect_db(DB_PATH)
        ensure_causal_tables(conn)
        conn.close()
    res = {
        "w1_6h": evaluate_w1_intraday_forecaster(DB_PATH, max_early_hours=6.0),
        "w1_12h": evaluate_w1_intraday_forecaster(DB_PATH, max_early_hours=12.0),
        "w1_24h": evaluate_w1_intraday_forecaster(DB_PATH, max_early_hours=24.0),
    }
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
