#!/usr/bin/env python3
"""Recomputes pre-publication stylometry features in-place across local JSONLs after stylometry.py upgrades."""

from __future__ import annotations

import json
from pathlib import Path

from storage_guard import PROJECT_ROOT
from stylometry import extract_stylometry

TARGET_JSONLS = [
    PROJECT_ROOT / "data" / "own_channel.jsonl",
    PROJECT_ROOT / "data" / "viral_public.jsonl",
    PROJECT_ROOT / "data" / "viral_tiktok_public.jsonl",
]


def refresh_file(path: Path) -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    updated = 0
    for r in rows:
        txt = r.get("text") or {}
        dur = (r.get("production") or {}).get("duration_sec") or r.get("duration_sec")
        r["stylometry"] = extract_stylometry(
            title=txt.get("title"),
            caption=txt.get("caption") or txt.get("description"),
            transcript=txt.get("transcript"),
            duration_sec=dur,
            first_3s_text=txt.get("first_3s_text"),
            first_5s_text=txt.get("first_5s_text"),
            first_cue_start_sec=txt.get("first_cue_start_sec"),
            speech_duration_sec=txt.get("speech_duration_sec"),
        )
        updated += 1
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    tr = sum(1 for r in rows if (r.get("stylometry") or {}).get("has_transcript"))
    return updated, tr


def main() -> None:
    for p in TARGET_JSONLS:
        n, tr = refresh_file(p)
        print(f"Refreshed {p.name}: total={n}, with_transcript={tr}")


if __name__ == "__main__":
    main()
