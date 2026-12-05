#!/usr/bin/env python3
"""Prism Judge — learned, versioned weights for the owner's human judgments (stdlib only).

The owner's labels are NOT ground truth. Real outcomes (views within duration strata, viewer replies on a
comment, thread outcomes of posted replies) are. Every judgment task therefore gets a weight that starts
from a configured prior and is re-estimated from measured agreement with matured outcomes:

  * Accuracy model: Beta-binomial shrinkage. A prior weight w0 maps to a prior accuracy
    p0 = sigmoid(w0 * logit(p_ref)) (p_ref = accuracy that earns weight 1.0, default 0.80), with
    `prior_strength` pseudo-observations. Evidence (k agreements out of n) updates it; the posterior mean
    p_hat maps back to a weight w = clamp(logit(p_hat) / logit(p_ref), 0, max_weight). An accuracy at or
    below chance (0.5) gives weight 0, so weak areas fade out automatically; strong ones can exceed 1.
  * Confidence levels ("much A" = strong vs "A" = weak, yes vs no, ...) are shrunk toward the task-level
    posterior with `level_strength` pseudo-observations, so a level only departs from its task with data.
  * Imbalanced outcomes (worth-replying: ~21% of comments get a viewer reply) use class-balanced unit weights
    so "always say no" cannot look accurate.
  * Every update with changed evidence writes a new version to `judge_weight_versions` (clip_telemetry.db)
    with n, k, raw accuracy, posterior mean, credible interval and an evidence summary (ids, no text).

Outcome resolvers (one per task, named in models/judge_tasks.json) turn matured outcomes into evidence units.
Only the first (non-repeat, non-undone) judgment per item counts, so repeats do not inflate n.

CLI:
  python3 scripts/judge_weights.py --update      # recompute; writes a version only when evidence changed
  python3 scripts/judge_weights.py --show        # latest version per task/level
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from storage_guard import PROJECT_ROOT

CONFIG_PATH = PROJECT_ROOT / "models" / "judge_tasks.json"
METHOD = "beta-shrinkage-v1"


# ---------------------------------------------------------------------------
# Math (pure, unit-tested on synthetic data)
# ---------------------------------------------------------------------------

def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))


def logit(p: float) -> float:
    p = min(1 - 1e-9, max(1e-9, p))
    return math.log(p / (1 - p))


def prior_accuracy(prior_weight: float, p_ref: float = 0.8) -> float:
    return sigmoid(prior_weight * logit(p_ref))


def weight_from_accuracy(p: float, p_ref: float = 0.8, max_weight: float = 1.5) -> float:
    return max(0.0, min(max_weight, logit(p) / logit(p_ref)))


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    ln_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(ln_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(ln_front) * _betacf(b, a, 1 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def posterior(k: float, n: float, p0: float, kappa: float, ci: float = 0.95) -> dict[str, float]:
    a = p0 * kappa + k
    b = (1 - p0) * kappa + (n - k)
    tail = (1 - ci) / 2
    return {"alpha": a, "beta": b, "mean": a / (a + b), "ci_low": beta_ppf(tail, a, b), "ci_high": beta_ppf(1 - tail, a, b)}


def estimate_task(units: list[dict[str, Any]], prior_weight: float, prior_strength: float,
                  wcfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Units: {"agree": 0/1, "level": str, "w": unit weight (default 1)}. Returns one row per level + 'all'."""
    p_ref = float(wcfg.get("reference_accuracy", 0.8))
    max_w = float(wcfg.get("max_weight", 1.5))
    ci = float(wcfg.get("ci", 0.95))
    level_strength = float(wcfg.get("level_strength", 10))
    p0 = prior_accuracy(prior_weight, p_ref)

    def counts(us: list[dict[str, Any]]) -> tuple[float, float]:
        n = sum(float(u.get("w", 1.0)) for u in us)
        k = sum(float(u.get("w", 1.0)) * float(u["agree"]) for u in us)
        return k, n

    k_all, n_all = counts(units)
    post_all = posterior(k_all, n_all, p0, prior_strength, ci)
    rows = [{
        "level": "all", "prior_weight": prior_weight, "prior_accuracy": round(p0, 4), "prior_strength": prior_strength,
        "n": round(n_all, 3), "k": round(k_all, 3), "raw_accuracy": round(k_all / n_all, 4) if n_all else None,
        "post_mean": round(post_all["mean"], 4), "ci_low": round(post_all["ci_low"], 4),
        "ci_high": round(post_all["ci_high"], 4),
        "weight": round(weight_from_accuracy(post_all["mean"], p_ref, max_w), 4),
    }]
    levels = sorted({str(u.get("level") or "unspecified") for u in units})
    for lv in levels:
        us = [u for u in units if str(u.get("level") or "unspecified") == lv]
        k, n = counts(us)
        post = posterior(k, n, post_all["mean"], level_strength, ci)
        rows.append({
            "level": lv, "prior_weight": rows[0]["weight"], "prior_accuracy": round(post_all["mean"], 4),
            "prior_strength": level_strength, "n": round(n, 3), "k": round(k, 3),
            "raw_accuracy": round(k / n, 4) if n else None, "post_mean": round(post["mean"], 4),
            "ci_low": round(post["ci_low"], 4), "ci_high": round(post["ci_high"], 4),
            "weight": round(weight_from_accuracy(post["mean"], p_ref, max_w), 4),
        })
    return rows


def balance_classes(units: list[dict[str, Any]], key: str = "outcome_class") -> list[dict[str, Any]]:
    """Class-balanced unit weights: each outcome class contributes half of n (balanced accuracy)."""
    classes: dict[Any, int] = {}
    for u in units:
        classes[u.get(key)] = classes.get(u.get(key), 0) + 1
    if len(classes) < 2:
        return units
    n = len(units)
    return [{**u, "w": n / (len(classes) * classes[u.get(key)])} for u in units]


def mann_whitney_auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = 0.0
    for x in pos:
        for y in neg:
            wins += 1.0 if x > y else (0.5 if x == y else 0.0)
    return wins / (len(pos) * len(neg))


def latency_factor(latency_ms: float | None, cfg: dict[str, Any]) -> float:
    """Very fast answers are down-weighted linearly to `fast_weight_floor` (never dropped)."""
    fast = float(cfg.get("fast_latency_ms", 1200))
    floor = float(cfg.get("fast_weight_floor", 0.3))
    if latency_ms is None or latency_ms >= fast:
        return 1.0
    return floor + (1 - floor) * max(0.0, latency_ms) / fast


def judgment_weight(j: dict[str, Any], weights: dict[str, dict[str, float]], cfg: dict[str, Any]) -> float:
    """Training weight of one judgment = learned task/level weight x latency factor (0 for skips/undone)."""
    if j.get("undone") or j.get("action") in ("skip",):
        return 0.0
    task_w = weights.get(j["task_type"], {})
    level = j.get("strength") or j.get("choice") or "unspecified"
    base = task_w.get(level)
    if base is None:
        base = task_w.get("all", 0.0) * float(cfg.get("weighting", {}).get("unlabelled_level_factor", {}).get(level, 1.0))
    return round(base * latency_factor(j.get("latency_ms"), cfg), 4)


# ---------------------------------------------------------------------------
# Outcome resolvers (DB -> evidence units)
# ---------------------------------------------------------------------------

def _first_judgments(conn: sqlite3.Connection, task_type: str) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT j.*, i.ref_json, i.content_json, i.outcome_status, i.outcome_json, i.group_key, i.source
        FROM human_judgments j JOIN judge_items i ON i.item_id = j.item_id
        WHERE j.task_type = ? AND j.undone = 0 AND j.is_repeat = 0 AND j.action = 'judged'
        ORDER BY j.created_at_utc
        """,
        (task_type,),
    ).fetchall()


def resolve_clip_views(conn: sqlite3.Connection, ctx: dict[str, Any]) -> list[dict[str, Any]]:
    """Clip A/B: owner's pick vs the clip with more mature views (same duration stratum, set at pool time)."""
    units, seen = [], set()
    for j in _first_judgments(conn, "clip_ab"):
        if j["item_id"] in seen or j["outcome_status"] != "known" or j["choice"] not in ("a", "b"):
            continue
        seen.add(j["item_id"])
        out = json.loads(j["outcome_json"] or "{}")
        if out.get("winner") not in ("a", "b"):
            continue
        units.append({"judgment_id": j["judgment_id"], "agree": int(j["choice"] == out["winner"]),
                      "level": j["strength"] or "unspecified", "source": j["source"], "group_key": j["group_key"]})
    return units


def resolve_worth_reply(conn: sqlite3.Connection, ctx: dict[str, Any]) -> list[dict[str, Any]]:
    """Worth replying: yes/no vs >=1 viewer reply within 72h (untreated clips, >=72h observed; class-balanced)."""
    labels = ctx.get("worth_labels")
    if labels is None:
        labels = load_worth_labels(ctx)
    units, seen = [], set()
    for j in _first_judgments(conn, "worth_reply"):
        if j["item_id"] in seen or j["choice"] not in ("yes", "no"):
            continue
        cid = json.loads(j["ref_json"]).get("comment_id")
        if cid not in labels:
            continue
        seen.add(j["item_id"])
        y = int(labels[cid])
        units.append({"judgment_id": j["judgment_id"], "agree": int((j["choice"] == "yes") == bool(y)),
                      "level": j["choice"], "outcome_class": y, "group_key": j["group_key"]})
    return balance_classes(units)


def load_worth_labels(ctx: dict[str, Any]) -> dict[str, int]:
    try:
        from reply_target import load_rows
    except Exception:  # pragma: no cover
        return {}
    comments_db = Path(ctx.get("comments_db") or PROJECT_ROOT / "data" / "comments_telemetry.db")
    if not comments_db.exists():
        return {}
    kwargs: dict[str, Any] = {"db_path": comments_db}
    if ctx.get("clip_db"):
        kwargs["clip_db_path"] = Path(ctx["clip_db"])
    return {r["comment_id"]: r["y1"] for r in load_rows(training=True, **kwargs)}


def resolve_reply_posted(conn: sqlite3.Connection, ctx: dict[str, Any]) -> list[dict[str, Any]]:
    """Reply A/B: do posted replies the owner preferred out-perform posted replies he did not prefer?

    A reply's real outcome can only be seen for the candidate that was posted, so pairwise accuracy is not
    directly observable. Evidence = Mann-Whitney concordance of the residual outcome (>=1 thread reply at
    T+72h minus the Target Scorer expectation) between posted candidates the owner scored > 0 and those he
    scored < 0, with effective n = harmonic size of the two groups (pairs are not independent). This needs
    some posted non-preferred candidates (exploration); with none, n stays 0 and the prior holds.
    """
    posted = ctx.get("posted_replies")
    if posted is None:
        posted = load_posted_replies(ctx)
    if not posted:
        return []
    scores: dict[tuple[str, str], list[float]] = {}
    for j in _first_judgments(conn, "reply_ab"):
        ref = json.loads(j["ref_json"])
        did = ref.get("draft_id")
        texts = ref.get("texts") or {}
        if j["format"] == "single5" and j["label"] is not None:
            side = j["shown_side"] or "a"
            scores.setdefault((did, _norm(texts.get(side, ""))), []).append(2 * float(j["label"]) - 1)
        elif j["pref_a"] is not None:
            scores.setdefault((did, _norm(texts.get("a", ""))), []).append(float(j["pref_a"]))
            scores.setdefault((did, _norm(texts.get("b", ""))), []).append(-float(j["pref_a"]))
    pos, neg, ids = [], [], []
    for p in posted:
        s = scores.get((p["draft_id"], _norm(p["reply_text"])))
        if not s or p.get("residual") is None:
            continue
        m = sum(s) / len(s)
        if m > 0:
            pos.append(p["residual"])
        elif m < 0:
            neg.append(p["residual"])
        ids.append(p["reply_id"])
    auc = mann_whitney_auc(pos, neg)
    if auc is None:
        return []
    n_eff = 2 * len(pos) * len(neg) / (len(pos) + len(neg))
    return [{"judgment_id": None, "agree": auc, "w": n_eff, "level": "all_posted", "reply_ids": ids,
             "n_preferred": len(pos), "n_not_preferred": len(neg)}]


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split())


def load_posted_replies(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    comments_db = Path(ctx.get("comments_db") or PROJECT_ROOT / "data" / "comments_telemetry.db")
    if not comments_db.exists():
        return []
    c = sqlite3.connect(f"file:{comments_db}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    try:
        rows = c.execute(
            """
            SELECT r.reply_id, r.draft_id, r.reply_text, r.target_comment_id, o.thread_replies_added
            FROM our_replies r JOIN reply_outcomes o ON o.reply_id = r.reply_id AND o.horizon_h = 72
            WHERE r.draft_id IS NOT NULL AND o.thread_replies_added IS NOT NULL
            """
        ).fetchall()
    except sqlite3.Error:
        rows = []
    c.close()
    base = float(ctx.get("reply_base_rate", 0.2125))
    return [{"reply_id": r["reply_id"], "draft_id": r["draft_id"], "reply_text": r["reply_text"],
             "residual": float(r["thread_replies_added"] >= 1) - base} for r in rows]


RESOLVERS: dict[str, Callable[[sqlite3.Connection, dict[str, Any]], list[dict[str, Any]]]] = {
    "clip_views_within_bucket": resolve_clip_views,
    "comment_viewer_replies_72h": resolve_worth_reply,
    "reply_posted_concordance": resolve_reply_posted,
}


# ---------------------------------------------------------------------------
# Versioning
# ---------------------------------------------------------------------------

def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _evidence_hash(task_rows: dict[str, list[dict[str, Any]]], cfg: dict[str, Any]) -> str:
    payload = {t: sorted((str(u.get("judgment_id")), round(float(u["agree"]), 4), str(u.get("level")),
                          round(float(u.get("w", 1.0)), 4)) for u in us) for t, us in task_rows.items()}
    payload["_cfg"] = [(t["id"], t.get("prior_weight"), t.get("prior_strength")) for t in cfg["tasks"]]
    payload["_w"] = cfg.get("weighting")
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def latest_version(conn: sqlite3.Connection) -> dict[str, Any] | None:
    row = conn.execute("SELECT version_id, created_at_utc, evidence_hash FROM judge_weight_versions "
                       "ORDER BY created_at_utc DESC, version_id DESC LIMIT 1").fetchone()
    if not row:
        return None
    rows = conn.execute("SELECT * FROM judge_weight_versions WHERE version_id = ?", (row["version_id"],)).fetchall()
    return {"version_id": row["version_id"], "created_at_utc": row["created_at_utc"], "evidence_hash": row["evidence_hash"],
            "rows": [dict(r) for r in rows]}


def current_weights(conn: sqlite3.Connection, cfg: dict[str, Any]) -> tuple[str, dict[str, dict[str, float]]]:
    """(version_id, {task: {level: weight}}); falls back to configured priors before the first version."""
    v = latest_version(conn)
    out: dict[str, dict[str, float]] = {t["id"]: {"all": float(t.get("prior_weight", 0.0))} for t in cfg["tasks"]}
    if not v:
        return "prior", out
    for r in v["rows"]:
        out.setdefault(r["task_type"], {})[r["level"]] = float(r["weight"])
    return v["version_id"], out


def update_weights(conn: sqlite3.Connection, cfg: dict[str, Any], ctx: dict[str, Any] | None = None,
                   force: bool = False, now: datetime | None = None) -> dict[str, Any]:
    ctx = ctx or {}
    now = now or datetime.now(timezone.utc)
    evidence: dict[str, list[dict[str, Any]]] = {}
    for t in cfg["tasks"]:
        resolver = RESOLVERS.get(t.get("outcome_resolver") or "")
        evidence[t["id"]] = resolver(conn, ctx) if resolver else []
    h = _evidence_hash(evidence, cfg)
    prev = latest_version(conn)
    if prev and prev["evidence_hash"] == h and not force:
        return {"written": False, "version_id": prev["version_id"], "evidence_hash": h}
    version_id = f"jw-{now.strftime('%Y%m%dT%H%M%S')}-{h[:6]}"
    created = now.isoformat(timespec="seconds")
    wcfg = cfg.get("weighting", {})
    summary: dict[str, Any] = {}
    with conn:
        for t in cfg["tasks"]:
            units = evidence[t["id"]]
            rows = estimate_task(units, float(t.get("prior_weight", 0.0)), float(t.get("prior_strength", 20)), wcfg)
            by_source: dict[str, list[int]] = {}
            for u in units:
                if u.get("source"):
                    agg = by_source.setdefault(u["source"], [0, 0])
                    agg[0] += int(u["agree"])
                    agg[1] += 1
            ev = {
                "resolver": t.get("outcome_resolver"), "n_units": len(units),
                "judgment_ids": [u["judgment_id"] for u in units if u.get("judgment_id")][:500],
                "by_source": {s: {"k": a[0], "n": a[1]} for s, a in by_source.items()},
                "extra": [{k: v for k, v in u.items() if k not in ("judgment_id",)} for u in units if u.get("judgment_id") is None][:20],
            }
            for r in rows:
                conn.execute(
                    """INSERT INTO judge_weight_versions (version_id, created_at_utc, method, task_type, level,
                       prior_weight, prior_accuracy, prior_strength, n, k, raw_accuracy, post_mean, ci_low, ci_high,
                       weight, evidence_hash, evidence_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (version_id, created, wcfg.get("method", METHOD), t["id"], r["level"], r["prior_weight"],
                     r["prior_accuracy"], r["prior_strength"], r["n"], r["k"], r["raw_accuracy"], r["post_mean"],
                     r["ci_low"], r["ci_high"], r["weight"], h, json.dumps(ev if r["level"] == "all" else {}, ensure_ascii=False)),
                )
            summary[t["id"]] = rows
    return {"written": True, "version_id": version_id, "evidence_hash": h, "tasks": summary}


def main() -> int:
    from telemetry_db import DB_PATH, connect_db

    p = argparse.ArgumentParser(description="Prism Judge learned judgment weights.")
    p.add_argument("--update", action="store_true", help="Recompute weights from matured outcomes (new version if changed).")
    p.add_argument("--force", action="store_true", help="With --update: write a version even if evidence is unchanged.")
    p.add_argument("--show", action="store_true", help="Show the latest version.")
    p.add_argument("--db", type=Path, default=DB_PATH)
    p.add_argument("--comments-db", type=Path, default=None)
    args = p.parse_args()
    cfg = load_config()
    conn = connect_db(args.db)
    if args.update:
        ctx = {"comments_db": args.comments_db, "clip_db": args.db}
        res = update_weights(conn, cfg, ctx, force=args.force)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(latest_version(conn) or {"version_id": "prior"}, indent=2, ensure_ascii=False, default=str))
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
