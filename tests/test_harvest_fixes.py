#!/usr/bin/env python3
"""Unit tests for the 3 scheduled-harvest fixes (DPO non-regression, YT null view_count, ASR queue ordering)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from collect_viral_public import _accept_flat_views  # noqa: E402
from transcribe_ephemeral import select_pending_records  # noqa: E402


def test_youtube_flat_views_allows_missing_view_count_for_phase2() -> None:
    ok_none, val_none = _accept_flat_views(None, 25000)
    assert ok_none is True and val_none is None

    ok_low, val_low = _accept_flat_views(1200, 25000)
    assert ok_low is False and val_low == 1200

    ok_hi, val_hi = _accept_flat_views(50000, 25000)
    assert ok_hi is True and val_hi == 50000


def test_asr_pending_prioritizes_newest_and_skips_exhausted_failures() -> None:
    records = [
        {"clip_id": "old_dead", "url": "https://ex/1", "text": {}, "asr_attempts": 3},
        {"clip_id": "old_retry1", "url": "https://ex/2", "text": {}, "asr_attempts": 1},
        {"clip_id": "old_done", "url": "https://ex/3", "text": {"transcript": "já tem texto"}},
        {"clip_id": "mid_fresh", "url": "https://ex/4", "text": {}},
        {"clip_id": "newest_fresh", "url": "https://ex/5", "text": {}},
    ]
    sel = select_pending_records(records, limit=3, max_attempts=3)
    ids = [r["clip_id"] for r in sel]
    # Fresh newest clips first, then prior-failure retry, skipping old_dead (attempts>=3) and old_done
    assert ids == ["newest_fresh", "mid_fresh", "old_retry1"]

    sel_all = select_pending_records(records, limit=10, max_attempts=3, retry_failed=True)
    assert [r["clip_id"] for r in sel_all][-1] == "old_dead"


def test_weekly_harvest_calls_dpo_ranker_with_promote() -> None:
    src = (ROOT / "scripts" / "weekly_harvest.py").read_text(encoding="utf-8")
    assert "train_reply_ranker_dpo.py" in src
    assert 'scripts/train_reply_ranker.py"' not in src
