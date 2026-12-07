#!/usr/bin/env python3
"""Prism Judge — judging pool, item serving, judgment logging, stats and honest exports (stdlib only).

Storage: tables `judge_items`, `human_judgments`, `judge_weight_versions` inside the EXISTING
`data/clip_telemetry.db` (schema in telemetry_db.py). Real comment text is read from
`data/comments_telemetry.db` at serve time (read-only connection) and never copied.

Serving
  * Task types, formats, scales, actions and selection weights come from `models/judge_tasks.json`.
  * Next item = softmax over (uncertainty, disagreement, novelty) with configured weights + temperature,
    so items where the current model is unsure (p ~ 0.5 / near the queue bar) or models disagree come first.
  * Left/right (top/bottom on phones) is randomized per serve; `repeat_rate` (~5%) re-shows an already
    judged item with sides swapped to measure self-consistency and position bias.
  * The response format is sampled per serve from the task's format mix (format experiments).

Honesty
  * Judgments are append-only; undo only sets `undone = 1`.
  * Exports carry the learned weight (task/level x latency), the weight version, and a deterministic
    group fold (by clip/source) so a model is never evaluated on judgments from groups it trained on.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sqlite3
import statistics
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from comments_db import COMMENTS_DB_PATH, LOCAL_TZ, iso, local_day_bounds, parse_ts, utc_now
from judge_weights import CONFIG_PATH, current_weights, judgment_weight, latest_version, load_config
from storage_guard import PROJECT_ROOT
from telemetry_db import DB_PATH, connect_db

APP_VERSION = "prism-judge-1.0"
OWN_JSONL = PROJECT_ROOT / "data" / "own_channel.jsonl"
RESERVE_SECONDS = 120
FOLD_SALT = "prism-judge-fold-v1"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def task_cfg(cfg: dict[str, Any], task_type: str) -> dict[str, Any]:
    for t in cfg["tasks"]:
        if t["id"] == task_type:
            return t
    raise KeyError(f"unknown task_type: {task_type}")


def group_fold(group_key: str | None, k: int = 5, salt: str = FOLD_SALT) -> int:
    return int(hashlib.sha1(f"{salt}|{group_key or ''}".encode()).hexdigest()[:8], 16) % k


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def upsert_item(conn: sqlite3.Connection, item: dict[str, Any]) -> bool:
    """Insert a pool item if new (idempotent on item_id). Returns True when inserted."""
    cur = conn.execute(
        """INSERT OR IGNORE INTO judge_items (item_id, task_type, created_at_utc, source, group_key, ref_json,
           content_json, model_json, uncertainty, disagreement, outcome_status, outcome_json, status, generator)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (item["item_id"], item["task_type"], item.get("created_at_utc") or iso(utc_now()), item.get("source"),
         item.get("group_key"), json.dumps(item.get("ref") or {}, ensure_ascii=False),
         json.dumps(item.get("content"), ensure_ascii=False) if item.get("content") is not None else None,
         json.dumps(item.get("model") or {}, ensure_ascii=False), item.get("uncertainty"), item.get("disagreement"),
         item.get("outcome_status", "none"),
         json.dumps(item.get("outcome"), ensure_ascii=False) if item.get("outcome") is not None else None,
         item.get("status", "open"), item.get("generator")),
    )
    return cur.rowcount > 0


class ClipContext:
    """Cached own-channel clip title/transcript/caption (own_channel.jsonl), refreshed on file change."""

    def __init__(self, path: Path = OWN_JSONL) -> None:
        self.path = path
        self._mtime = None
        self._data: dict[str, dict[str, str]] = {}

    def get(self, clip_id: str | None) -> dict[str, str]:
        if not clip_id:
            return {"title": "", "transcript": "", "caption": ""}
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            mtime = None
        if mtime != self._mtime:
            self._data = {}
            if mtime is not None:
                for line in self.path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    txt = rec.get("text") or {}
                    self._data[rec.get("clip_id")] = {"title": txt.get("title") or "", "transcript": txt.get("transcript") or "",
                                                     "caption": txt.get("caption") or ""}
            self._mtime = mtime
        return self._data.get(clip_id, {"title": "", "transcript": "", "caption": ""})


def comments_ro(path: Path = COMMENTS_DB_PATH) -> sqlite3.Connection | None:
    if not path.exists():
        return None
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
    c.row_factory = sqlite3.Row
    return c


# ---------------------------------------------------------------------------
# Rendering items into UI payloads (task renderers)
# ---------------------------------------------------------------------------

def _excerpt(transcript: str, comment: str, max_chars: int = 650) -> str:
    from reply_studio import relevant_excerpt

    if not transcript:
        return ""
    ex = relevant_excerpt(transcript, comment, max_chars=max_chars)
    head, sep, body = ex.partition(" [...] ")
    if sep and body[:40] and body[:40] in transcript[: len(head) + 40]:  # window overlaps the opening
        cut = transcript[:max_chars]
        return cut.rsplit(" ", 1)[0] + "…" if len(transcript) > max_chars else cut
    return ex


def render_item(row: sqlite3.Row | dict[str, Any], clips: ClipContext, comments_db: Path = COMMENTS_DB_PATH) -> dict[str, Any] | None:
    ref = json.loads(row["ref_json"])
    content = json.loads(row["content_json"]) if row["content_json"] else {}
    renderer = row["task_type"]
    if renderer in ("reply_ab", "worth_reply"):
        c = comments_ro(comments_db)
        if c is None:
            return None
        crow = c.execute("SELECT text, clip_id, category FROM comments WHERE comment_id = ?", (ref.get("comment_id"),)).fetchone()
        c.close()
        if not crow:
            return None
        ctx = clips.get(crow["clip_id"] or ref.get("clip_id"))
        out = {
            "comment": crow["text"],
            "category": crow["category"],
            "clip_title": ctx["title"] or ref.get("clip_title") or "",
            "excerpt": _excerpt(ctx["transcript"], crow["text"]),
        }
        if renderer == "reply_ab":
            out["sides"] = {s: {"text": (ref.get("texts") or {}).get(s, ""), "style": (ref.get("styles") or {}).get(s)} for s in ("a", "b")}
        return out
    if renderer == "clip_ab":
        return {"sides": {s: content.get(s, {}) for s in ("a", "b")}}
    return content or None


# ---------------------------------------------------------------------------
# Serving
# ---------------------------------------------------------------------------

def _novelty(conn: sqlite3.Connection, task_type: str, since_iso: str) -> dict[str, int]:
    rows = conn.execute(
        """SELECT i.group_key, COUNT(*) FROM human_judgments j JOIN judge_items i ON i.item_id = j.item_id
           WHERE j.task_type = ? AND j.created_at_utc >= ? AND j.undone = 0 GROUP BY i.group_key""",
        (task_type, since_iso),
    ).fetchall()
    return {r[0]: r[1] for r in rows}


def _pick_format(tcfg: dict[str, Any], rng: random.Random) -> str:
    fmts = tcfg.get("formats") or [{"id": "pairwise5", "share": 1.0}]
    total = sum(float(f.get("share", 0)) for f in fmts) or 1.0
    x = rng.random() * total
    for f in fmts:
        x -= float(f.get("share", 0))
        if x <= 0:
            return f["id"]
    return fmts[-1]["id"]


def selection_score(item: dict[str, Any], sel: dict[str, Any], seen_groups: dict[str, int]) -> float:
    unc = float(item.get("uncertainty") if item.get("uncertainty") is not None else 0.5)
    dis = float(item.get("disagreement") or 0.0)
    nov = 1.0 / (1.0 + seen_groups.get(item.get("group_key"), 0))
    return float(sel.get("uncertainty", 0.5)) * unc + float(sel.get("disagreement", 0.0)) * dis + float(sel.get("novelty", 0.2)) * nov


def next_item(conn: sqlite3.Connection, cfg: dict[str, Any], task_type: str, clips: ClipContext,
              reserved: set[str] | None = None, rng: random.Random | None = None,
              comments_db: Path = COMMENTS_DB_PATH, now: datetime | None = None) -> dict[str, Any] | None:
    rng = rng or random.Random()
    now = now or utc_now()
    reserved = reserved or set()
    tcfg = task_cfg(cfg, task_type)
    sel = tcfg.get("selection", {})

    # 1) Swapped repeat for self-consistency / position bias.
    if rng.random() < float(cfg.get("repeat_rate", 0.05)):
        rep = _pick_repeat(conn, task_type, int(cfg.get("repeat_min_gap", 8)), rng)
        if rep is not None:
            row = conn.execute("SELECT * FROM judge_items WHERE item_id = ?", (rep["item_id"],)).fetchone()
            payload = render_item(row, clips, comments_db) if row else None
            if payload:
                left = "b" if rep["left_is"] == "a" else "a"
                shown = None
                if rep["format"] == "single5":
                    shown = "b" if (rep["shown_side"] or "a") == "a" else "a"
                return _envelope(row, payload, rep["format"], left, tcfg, cfg, is_repeat=True,
                                 repeat_of=rep["judgment_id"], shown_side=shown)

    # 2) Fresh item by uncertainty / disagreement / novelty.
    rows = conn.execute(
        "SELECT * FROM judge_items WHERE task_type = ? AND status = 'open' AND n_judgments = 0", (task_type,)
    ).fetchall()
    rows = [r for r in rows if r["item_id"] not in reserved]
    if not rows:
        return None
    start, _end = local_day_bounds(now)
    seen = _novelty(conn, task_type, start)
    temp = max(1e-3, float(sel.get("temperature", 0.15)))
    scored = [(selection_score(dict(r), sel, seen) / temp, r) for r in rows]
    mx = max(s for s, _ in scored)
    weights = [math.exp(s - mx) for s, _ in scored]
    x = rng.random() * sum(weights)
    chosen = scored[-1][1]
    for w, (_s, r) in zip(weights, scored):
        x -= w
        if x <= 0:
            chosen = r
            break
    payload = render_item(chosen, clips, comments_db)
    if payload is None:  # source vanished (e.g. comment deleted upstream) -> retire and move on
        with conn:
            conn.execute("UPDATE judge_items SET status = 'retired' WHERE item_id = ?", (chosen["item_id"],))
        return next_item(conn, cfg, task_type, clips, reserved, rng, comments_db, now)
    fmt = _pick_format(tcfg, rng)
    left = rng.choice(["a", "b"])
    shown = rng.choice(["a", "b"]) if cfg["formats"].get(fmt, {}).get("kind") == "rating" else None
    return _envelope(chosen, payload, fmt, left, tcfg, cfg, shown_side=shown)


def _pick_repeat(conn: sqlite3.Connection, task_type: str, min_gap: int, rng: random.Random) -> dict[str, Any] | None:
    recent = [r[0] for r in conn.execute(
        "SELECT item_id FROM human_judgments WHERE task_type = ? AND undone = 0 ORDER BY created_at_utc DESC LIMIT ?",
        (task_type, min_gap))]
    rows = conn.execute(
        """SELECT j.* FROM human_judgments j
           WHERE j.task_type = ? AND j.undone = 0 AND j.is_repeat = 0 AND j.action = 'judged'
             AND NOT EXISTS (SELECT 1 FROM human_judgments r WHERE r.repeat_of = j.judgment_id AND r.undone = 0)""",
        (task_type,),
    ).fetchall()
    rows = [r for r in rows if r["item_id"] not in recent]
    return dict(rng.choice(rows)) if rows else None


def _envelope(row: sqlite3.Row, payload: dict[str, Any], fmt: str, left_is: str, tcfg: dict[str, Any],
              cfg: dict[str, Any], is_repeat: bool = False, repeat_of: str | None = None,
              shown_side: str | None = None) -> dict[str, Any]:
    return {
        "item_id": row["item_id"], "task_type": row["task_type"], "renderer": tcfg["renderer"],
        "layout": tcfg["layout"], "format": fmt, "left_is": left_is, "shown_side": shown_side,
        "is_repeat": is_repeat, "repeat_of": repeat_of, "served_at_utc": iso(utc_now()),
        "payload": payload,  # blind: model scores / outcomes never leave the server
    }


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def canonicalize(cfg: dict[str, Any], fmt: str, response: str | None, left_is: str | None,
                 shown_side: str | None = None) -> dict[str, Any]:
    """Map a display-space response (option key) to canonical side-independent fields."""
    fdef = cfg["formats"].get(fmt)
    if fdef is None:
        raise ValueError(f"unknown format {fmt}")
    opt = next((o for o in fdef["options"] if o["key"] == str(response)), None)
    if opt is None:
        raise ValueError(f"response {response!r} not valid for format {fmt}")
    kind = fdef["kind"]
    if kind == "pairwise":
        val = float(opt["value"])
        top = max(abs(float(o["value"])) for o in fdef["options"]) or 1.0
        pref_left = -val / top  # negative option values point at the left/top side
        pref_a = pref_left if left_is == "a" else -pref_left
        if val == 0:
            return {"choice": "tie", "strength": "tie", "pref_a": 0.0, "label": None}
        strength = opt.get("strength") or ("strong" if abs(val) >= top and top > 1 else "weak")
        return {"choice": "a" if pref_a > 0 else "b", "strength": strength, "pref_a": round(pref_a, 4), "label": None}
    if kind == "rating":
        lo = min(float(o["value"]) for o in fdef["options"])
        hi = max(float(o["value"]) for o in fdef["options"])
        return {"choice": f"rating:{int(opt['value'])}", "strength": None, "pref_a": None,
                "label": round((float(opt["value"]) - lo) / (hi - lo), 4)}
    if kind == "label":
        return {"choice": opt["choice"], "strength": None, "pref_a": None, "label": float(opt["value"])}
    raise ValueError(f"unsupported format kind {kind}")


def record_judgment(conn: sqlite3.Connection, cfg: dict[str, Any], body: dict[str, Any],
                    weight_version: str | None = None, edit_gate: dict[str, Any] | None = None) -> dict[str, Any]:
    item = conn.execute("SELECT * FROM judge_items WHERE item_id = ?", (body["item_id"],)).fetchone()
    if item is None:
        raise ValueError("unknown item_id")
    task_type = item["task_type"]
    action = body.get("action") or "judged"
    allowed = set(task_cfg(cfg, task_type).get("actions", [])) | {"judged"}
    if action not in allowed:
        raise ValueError(f"action {action} not allowed for {task_type}")
    canon = {"choice": None, "strength": None, "pref_a": None, "label": None}
    if action == "judged":
        canon = canonicalize(cfg, body["format"], body.get("response"), body.get("left_is"), body.get("shown_side"))
    if action == "edit" and not (body.get("edited_text") or "").strip():
        raise ValueError("edited_text is required for action=edit")
    model = json.loads(item["model_json"] or "{}")
    model_p = model.get("p_a", model.get("p"))
    jid = new_id("hj")
    is_repeat = 1 if body.get("is_repeat") else 0
    with conn:
        conn.execute(
            """INSERT INTO human_judgments (judgment_id, item_id, task_type, format, created_at_utc, served_at_utc,
               latency_ms, left_is, shown_side, is_repeat, repeat_of, response, choice, strength, pref_a, label, action,
               edited_text, edit_gate_json, device, input_method, session_id, config_version, weight_version, model_p,
               app_version, extra_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (jid, item["item_id"], task_type, body.get("format") or "", iso(utc_now()), body.get("served_at_utc"),
             int(body["latency_ms"]) if body.get("latency_ms") is not None else None, body.get("left_is"),
             body.get("shown_side"), is_repeat, body.get("repeat_of"), str(body.get("response")) if body.get("response") is not None else None,
             canon["choice"], canon["strength"], canon["pref_a"], canon["label"], action,
             (body.get("edited_text") or None), json.dumps(edit_gate, ensure_ascii=False) if edit_gate else None,
             body.get("device"), body.get("input_method"), body.get("session_id"), cfg.get("config_version"),
             weight_version, model_p, APP_VERSION,
             json.dumps(body.get("extra") or {}, ensure_ascii=False)),
        )
        if not is_repeat:
            conn.execute("UPDATE judge_items SET n_judgments = n_judgments + 1 WHERE item_id = ?", (item["item_id"],))
            # If the owner marked "wouldn't reply to this comment", close all sibling reply_ab pairs for the same comment.
            if task_type == "reply_ab" and action == "no_reply":
                cid = json.loads(item["ref_json"] or "{}").get("comment_id")
                if cid:
                    for sib in conn.execute(
                        "SELECT item_id, ref_json FROM judge_items WHERE task_type = 'reply_ab' AND status = 'open' AND n_judgments = 0 AND item_id != ?",
                        (item["item_id"],),
                    ).fetchall():
                        if json.loads(sib["ref_json"] or "{}").get("comment_id") == cid:
                            conn.execute("UPDATE judge_items SET status = 'closed_no_reply' WHERE item_id = ?", (sib["item_id"],))
    return {"judgment_id": jid, **canon, "action": action}


def undo_judgment(conn: sqlite3.Connection, judgment_id: str) -> dict[str, Any] | None:
    j = conn.execute("SELECT * FROM human_judgments WHERE judgment_id = ? AND undone = 0", (judgment_id,)).fetchone()
    if j is None:
        return None
    with conn:
        conn.execute("UPDATE human_judgments SET undone = 1 WHERE judgment_id = ?", (judgment_id,))
        if not j["is_repeat"]:
            conn.execute("UPDATE judge_items SET n_judgments = MAX(0, n_judgments - 1) WHERE item_id = ?", (j["item_id"],))
            if j["task_type"] == "reply_ab" and j["action"] == "no_reply":
                it = conn.execute("SELECT ref_json FROM judge_items WHERE item_id = ?", (j["item_id"],)).fetchone()
                cid = json.loads((it["ref_json"] if it else None) or "{}").get("comment_id")
                if cid:
                    for sib in conn.execute(
                        "SELECT item_id, ref_json FROM judge_items WHERE task_type = 'reply_ab' AND status = 'closed_no_reply'",
                    ).fetchall():
                        if json.loads(sib["ref_json"] or "{}").get("comment_id") == cid:
                            conn.execute("UPDATE judge_items SET status = 'open' WHERE item_id = ?", (sib["item_id"],))
    return dict(j)


def reserve_view(conn: sqlite3.Connection, j: dict[str, Any], clips: ClipContext, cfg: dict[str, Any],
                 comments_db: Path = COMMENTS_DB_PATH) -> dict[str, Any] | None:
    """Re-render an undone judgment's item exactly as it was shown (same sides / format)."""
    row = conn.execute("SELECT * FROM judge_items WHERE item_id = ?", (j["item_id"],)).fetchone()
    if row is None:
        return None
    payload = render_item(row, clips, comments_db)
    if payload is None:
        return None
    return _envelope(row, payload, j["format"], j["left_is"] or "a", task_cfg(cfg, j["task_type"]), cfg,
                     is_repeat=bool(j["is_repeat"]), repeat_of=j["repeat_of"], shown_side=j["shown_side"])


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(c - h, 4), round(c + h, 4)


def stats(conn: sqlite3.Connection, cfg: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
    now = now or utc_now()
    start, end = local_day_bounds(now)
    js = [dict(r) for r in conn.execute("SELECT * FROM human_judgments WHERE undone = 0 ORDER BY created_at_utc")]
    by_id = {j["judgment_id"]: j for j in js}
    counted = [j for j in js if j["action"] != "skip"]
    today = [j for j in counted if start <= j["created_at_utc"] < end]
    pool = {r[0]: {"open": r[1], "total": r[2]} for r in conn.execute(
        "SELECT task_type, SUM(status='open' AND n_judgments=0), COUNT(*) FROM judge_items GROUP BY task_type")}
    version_id, weights = current_weights(conn, cfg)
    lv = latest_version(conn)
    acc_rows = {(r["task_type"], r["level"]): r for r in (lv or {}).get("rows", [])}

    tasks_out = []
    for t in sorted(cfg["tasks"], key=lambda x: x.get("order", 99)):
        tid = t["id"]
        tj = [j for j in js if j["task_type"] == tid]
        firsts = [j for j in tj if not j["is_repeat"] and j["action"] == "judged"]
        # self-consistency on swapped repeats
        reps = [j for j in tj if j["is_repeat"] and j["action"] == "judged" and j["repeat_of"] in by_id]
        agree = sum(1 for r in reps if by_id[r["repeat_of"]]["choice"] == r["choice"])
        # position bias (pairwise, decisive)
        pw = [j for j in tj if j["action"] == "judged" and j["choice"] in ("a", "b") and j["left_is"]]
        left_k = sum(1 for j in pw if j["choice"] == j["left_is"])
        lat = [j["latency_ms"] for j in tj if j["latency_ms"] is not None and j["action"] != "skip"]
        fmts = []
        for f in t.get("formats", []):
            fj = [j for j in tj if j["format"] == f["id"] and not j["is_repeat"]]
            fl = [j["latency_ms"] for j in fj if j["latency_ms"] is not None]
            decisive = [j for j in fj if j["action"] == "judged" and (
                j["choice"] in ("a", "b", "yes", "no") or (j["choice"] or "").startswith("rating:") and j["choice"] != "rating:3")]
            freps = [r for r in reps if r["format"] == f["id"]]
            minutes = sum(fl) / 60000 if fl else 0
            fmts.append({
                "format": f["id"], "share": f.get("share"), "n": len(fj),
                "median_latency_ms": int(statistics.median(fl)) if fl else None,
                "decisive_rate": round(len(decisive) / len(fj), 3) if fj else None,
                "skip_rate": round(sum(1 for j in fj if j["action"] == "skip") / len(fj), 3) if fj else None,
                "decisive_per_min": round(len(decisive) / minutes, 2) if minutes else None,
                "repeat_n": len(freps),
                "repeat_agreement": round(sum(1 for r in freps if by_id[r["repeat_of"]]["choice"] == r["choice"]) / len(freps), 3) if freps else None,
            })
        acc = acc_rows.get((tid, "all"))
        lo, hi = _wilson(left_k, len(pw))
        tasks_out.append({
            "task_type": tid, "label": t["label"], "short": t.get("short"),
            "n_total": len([j for j in tj if j["action"] != "skip"]), "n_today": len([j for j in today if j["task_type"] == tid]),
            "n_first": len(firsts),
            "actions": {a: sum(1 for j in tj if j["action"] == a) for a in ["judged"] + t.get("actions", [])},
            "pool_open": (pool.get(tid) or {}).get("open", 0), "pool_total": (pool.get(tid) or {}).get("total", 0),
            "consistency": {"n": len(reps), "agreement": round(agree / len(reps), 3) if reps else None},
            "position_bias": {"n": len(pw), "left_rate": round(left_k / len(pw), 3) if pw else None, "ci": [lo, hi]},
            "latency": {"median_ms": int(statistics.median(lat)) if lat else None,
                        "fast_share": round(sum(1 for x in lat if x < cfg.get("fast_latency_ms", 1200)) / len(lat), 3) if lat else None},
            "formats": fmts,
            "outcome_accuracy": {
                "n": acc["n"] if acc else 0, "raw": acc["raw_accuracy"] if acc else None,
                "posterior": acc["post_mean"] if acc else None, "ci": [acc["ci_low"], acc["ci_high"]] if acc else [None, None],
                "by_source": json.loads(acc["evidence_json"] or "{}").get("by_source", {}) if acc else {},
            },
            "weight": weights.get(tid, {}),
            "prior_weight": t.get("prior_weight"),
        })
    return {
        "generated_at_utc": iso(now), "local_day": now.astimezone(LOCAL_TZ).strftime("%Y-%m-%d"),
        "daily_target": cfg.get("daily_target", 50), "today": len(today), "total": len(counted),
        "streak_days": _streak(counted, now), "weight_version": version_id,
        "weight_version_created": (lv or {}).get("created_at_utc"), "config_version": cfg.get("config_version"),
        "tasks": tasks_out,
    }


def _streak(js: list[dict[str, Any]], now: datetime) -> int:
    days = {parse_ts(j["created_at_utc"]).astimezone(LOCAL_TZ).date() for j in js if parse_ts(j["created_at_utc"])}
    d = now.astimezone(LOCAL_TZ).date()
    if d not in days:
        d -= timedelta(days=1)
    n = 0
    while d in days:
        n += 1
        d -= timedelta(days=1)
    return n


def weight_history(conn: sqlite3.Connection, limit: int = 30) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT version_id, created_at_utc, task_type, level, n, k, raw_accuracy, post_mean, ci_low, ci_high, weight,
                  prior_weight FROM judge_weight_versions
           WHERE version_id IN (SELECT DISTINCT version_id FROM judge_weight_versions ORDER BY created_at_utc DESC LIMIT ?)
           ORDER BY created_at_utc DESC, task_type, level""", (limit,)).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Export (training data with learned weights + group folds)
# ---------------------------------------------------------------------------

def export_rows(conn: sqlite3.Connection, cfg: dict[str, Any], task_type: str, k_folds: int = 5) -> list[dict[str, Any]]:
    version_id, weights = current_weights(conn, cfg)
    out = []
    for j in conn.execute(
        """SELECT j.*, i.group_key, i.ref_json, i.source FROM human_judgments j JOIN judge_items i ON i.item_id = j.item_id
           WHERE j.task_type = ? AND j.undone = 0 AND j.action != 'skip' ORDER BY j.created_at_utc""", (task_type,)):
        d = dict(j)
        d["ref"] = json.loads(d.pop("ref_json") or "{}")
        d["weight"] = judgment_weight(d, weights, cfg)
        d["weight_version_export"] = version_id
        d["fold"] = group_fold(d["group_key"], k_folds)
        out.append(d)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Prism Judge DB: stats and weighted, group-folded exports.")
    p.add_argument("--stats", action="store_true")
    p.add_argument("--export", metavar="TASK", default=None, help="Export judgments of TASK as JSONL (local, gitignored).")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--db", type=Path, default=DB_PATH)
    args = p.parse_args()
    cfg = load_config(CONFIG_PATH)
    conn = connect_db(args.db)
    if args.export:
        rows = export_rows(conn, cfg, args.export, args.folds)
        out = args.out or PROJECT_ROOT / "data" / f"judge_export_{args.export}.jsonl"
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(json.dumps({"task": args.export, "rows": len(rows), "out": str(out.relative_to(PROJECT_ROOT))}, indent=2))
    else:
        print(json.dumps(stats(conn, cfg), indent=2, ensure_ascii=False))
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
