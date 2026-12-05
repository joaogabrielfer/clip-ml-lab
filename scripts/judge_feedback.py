#!/usr/bin/env python3
"""Prism Judge -> Prism Reply feedback loop (stdlib only).

When the owner marks "nenhuma presta" he picks reason tags and/or writes a free-text note; when he rewrites a
reply it becomes a gold example. This module condenses that feedback into a short prompt block that
`judge_pool.py --replies` passes to `reply_studio.generate_replies(feedback=...)`, so the next batch of drafts
adjusts to what he rejected. Recent feedback weighs more (half-life), the block is size-capped, and its hash is
stored in `reply_drafts.llm_backend` (`|fb:<hash>`) so the effect of each feedback version can be measured
later (rejection rate of drafts generated with vs. without it).

  python3 scripts/judge_feedback.py          # print the current feedback block + stats
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from comments_db import parse_ts
from judge_weights import CONFIG_PATH, load_config
from telemetry_db import DB_PATH, connect_db

HALF_LIFE_DAYS = 14.0


def collect(conn: sqlite3.Connection, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    tags: Counter[str] = Counter()
    notes: list[tuple[float, str]] = []
    gold: list[tuple[float, str]] = []
    n_neither = 0
    for j in conn.execute(
        """SELECT action, extra_json, edited_text, created_at_utc FROM human_judgments
           WHERE task_type = 'reply_ab' AND undone = 0 AND action IN ('neither_good', 'edit')
           ORDER BY created_at_utc DESC LIMIT 400"""
    ):
        ts = parse_ts(j["created_at_utc"]) or now
        w = 0.5 ** (max(0.0, (now - ts).total_seconds() / 86400) / HALF_LIFE_DAYS)
        extra = json.loads(j["extra_json"] or "{}")
        if j["action"] == "neither_good":
            n_neither += 1
            for t in extra.get("reason_tags") or []:
                tags[t] += w
            note = (extra.get("reason_text") or "").strip()
            if note:
                notes.append((w, note[:200]))
        if j["action"] == "edit" and (j["edited_text"] or "").strip():
            gold.append((w, j["edited_text"].strip()[:140]))
    return {"tags": tags, "notes": notes, "gold": gold, "n_neither": n_neither}


def feedback_block(conn: sqlite3.Connection, cfg: dict[str, Any] | None = None, max_notes: int = 6,
                   max_gold: int = 3, now: datetime | None = None) -> tuple[str, str]:
    """Returns (prompt_block, hash). Empty block when there is no feedback yet."""
    cfg = cfg or load_config(CONFIG_PATH)
    reasons = {r["id"]: r for r in cfg["actions"].get("neither_good", {}).get("reasons", [])}
    data = collect(conn, now)
    lines: list[str] = []
    top = [t for t, w in data["tags"].most_common(4) if w >= 0.5 and t in reasons]
    if top:
        lines.append("o dono da página rejeitou respostas anteriores por estes motivos (evite isso):")
        lines += [f"- {reasons[t]['label'].lower()}: {reasons[t]['hint']}" for t in top]
    notes = [n for _w, n in sorted(data["notes"], key=lambda x: -x[0])[:max_notes]]
    if notes:
        lines.append("comentários dele sobre respostas ruins:")
        lines += [f'- "{n}"' for n in notes]
    gold = [g for _w, g in sorted(data["gold"], key=lambda x: -x[0])[:max_gold]]
    if gold:
        lines.append("respostas que ele mesmo reescreveu (tom certo; não copie):")
        lines += [f'- "{g}"' for g in gold]
    if not lines:
        return "", ""
    block = "FEEDBACK DO DONO DA PÁGINA:\n" + "\n".join(lines)
    return block, hashlib.sha1(block.encode()).hexdigest()[:8]


def main() -> int:
    p = argparse.ArgumentParser(description="Show the Prism Judge feedback block used by reply generation.")
    p.add_argument("--db", type=Path, default=DB_PATH)
    args = p.parse_args()
    conn = connect_db(args.db)
    data = collect(conn)
    block, h = feedback_block(conn)
    conn.close()
    print(json.dumps({"hash": h or None, "n_neither_good": data["n_neither"], "n_gold_edits": len(data["gold"]),
                      "tag_weights": {k: round(v, 2) for k, v in data["tags"].most_common()}}, indent=2, ensure_ascii=False))
    print(block or "(no feedback yet)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
