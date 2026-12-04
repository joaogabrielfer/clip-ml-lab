#!/usr/bin/env python3
"""Builds leak-free pairwise training, external-validation, and blind temporal hold-out datasets for Phase 3 QLoRA.

Leakage prevention guarantees:
1. Primary channel (`data/own_channel.jsonl`) uses the EXACT same source-disjoint temporal split as
   Ranker v1 & Ranker v2 (newest 25% of mature clips frozen as blind test; any older clip sharing a
   source episode with the blind test is excluded from training).
2. External channels (`viral_public.jsonl`, `viral_tiktok_public.jsonl`, `viral_en_public.jsonl`) are
   split strictly BY CHANNEL (90% train channels / 10% unseen validation channels) and pairs are
   formed STRICTLY WITHIN THE SAME CHANNEL AND SAME DURATION BUCKET (`>= 3.0x` view contrast).
3. Composite target combines views and comment velocity: `log1p(views) + 0.25 * log1p(comments)`.
4. Slot order (A vs B) is 50/50 balanced with a fixed RNG seed to eliminate position bias.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from storage_guard import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "data"

SYSTEM_PROMPT = (
    "You are an expert short-form video editor and audience-retention judge. "
    "Given two clips from the same creator and duration tier, decide which clip will get "
    "more views and spark more viewer comments based strictly on its spoken hook, title, "
    "conversational tension, and clarity. Reply ONLY with a single letter: A or B."
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _trunc(text: str, max_chars: int) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1].rsplit(" ", 1)[0] + "…"


def _clip_card(rec: dict[str, Any], max_transcript_chars: int = 380) -> str:
    txt = rec.get("text") or {}
    title = _trunc(txt.get("title") or "", 110)
    f5 = _trunc(txt.get("first_5s_text") or "", 140)
    tr = _trunc(txt.get("transcript") or "", max_transcript_chars)
    dur = float(rec.get("duration_sec") or (rec.get("production") or {}).get("duration_sec") or 0.0)
    lang = (txt.get("language") or "pt")[:2].upper()
    lines = [f"Duration: {dur:.0f}s | Lang: {lang}"]
    if title:
        lines.append(f"Title: {title}")
    if f5:
        lines.append(f"Opening 5s: {f5}")
    lines.append(f"Transcript: {tr}")
    return "\n".join(lines)


def format_pair_prompt(clip_a: dict[str, Any], clip_b: dict[str, Any]) -> str:
    return (
        "Compare these two short-form clips from the same channel and duration tier.\n"
        "Which clip will earn higher views and spark more comments?\n\n"
        f"=== CLIP A ===\n{_clip_card(clip_a)}\n\n"
        f"=== CLIP B ===\n{_clip_card(clip_b)}\n\n"
        "Winner (A or B):"
    )


def _own_source_key(r: dict[str, Any]) -> str:
    src = r.get("source") or {}
    return str(src.get("source_group") or src.get("source_id") or r.get("clip_id"))


def _composite_target(views: int, comments: int, comment_weight: float = 0.25) -> float:
    return math.log1p(max(views, 0)) + comment_weight * math.log1p(max(comments, 0))


def _own_mature_records() -> list[dict[str, Any]]:
    rows = _load_jsonl(DATA_DIR / "own_channel.jsonl")
    out: list[dict[str, Any]] = []
    for r in rows:
        lm = r.get("latest_metrics") or {}
        tr = ((r.get("text") or {}).get("transcript") or "").strip()
        if not tr:
            continue
        if r.get("metrics_status") != "observed" or lm.get("views") is None:
            continue
        if lm.get("is_mature") is True or float(lm.get("age_hours_at_obs") or 0.0) >= 24.0:
            r = dict(r)
            r["duration_sec"] = float((r.get("production") or {}).get("duration_sec") or 0.0)
            r["duration_bucket"] = (r.get("production") or {}).get("duration_bucket") or "unknown"
            r["_views"] = int(lm.get("views") or 0)
            r["_comments"] = int(lm.get("comments") or 0)
            r["_channel"] = "primary_channel"
            r["_platform"] = "tiktok_own"
            out.append(r)
    return out


def _external_transcribed_records() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    specs = [
        ("viral_public.jsonl", "youtube_pt"),
        ("viral_tiktok_public.jsonl", "tiktok_public"),
        ("viral_en_public.jsonl", "youtube_en"),
    ]
    for fn, plat in specs:
        for r in _load_jsonl(DATA_DIR / fn):
            tr = ((r.get("text") or {}).get("transcript") or "").strip()
            if len(tr.split()) < 12:
                continue
            m = r.get("metrics") or {}
            views = int(m.get("views") or 0)
            comments = int(m.get("comments") or 0)
            if views <= 0:
                continue
            r = dict(r)
            r["_views"] = views
            r["_comments"] = comments
            ch = str(r.get("channel_handle") or r.get("channel") or r.get("uploader_id") or "").strip().lower()
            if not ch:
                continue
            r["_channel"] = f"{plat}::{ch}"
            r["_platform"] = plat
            out.append(r)
    return out


def _build_pairs_within_group(
    records: list[dict[str, Any]],
    *,
    min_view_ratio: float,
    max_pairs_per_channel: int,
    rng: random.Random,
    comment_weight: float = 0.25,
) -> list[dict[str, Any]]:
    by_ch_bucket: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_ch_bucket[(r["_channel"], str(r.get("duration_bucket") or "unknown"))].append(r)

    by_ch_pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (ch, bucket), items in by_ch_bucket.items():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                va, vb = a["_views"], b["_views"]
                hi, lo = (a, b) if va >= vb else (b, a)
                if hi["_views"] < max(lo["_views"], 1) * min_view_ratio:
                    continue
                t_hi = _composite_target(hi["_views"], hi["_comments"], comment_weight)
                t_lo = _composite_target(lo["_views"], lo["_comments"], comment_weight)
                if t_hi <= t_lo + 0.5:
                    continue
                flip = rng.random() < 0.5
                clip_a, clip_b = (lo, hi) if flip else (hi, lo)
                winner = "B" if flip else "A"
                by_ch_pairs[ch].append({
                    "pair_id": f"{clip_a.get('clip_id')}__{clip_b.get('clip_id')}",
                    "platform": hi["_platform"],
                    "channel": ch,
                    "duration_bucket": bucket,
                    "is_ge_60s": bucket in ("60s_90s", "gt_90s"),
                    "clip_a_id": clip_a.get("clip_id"),
                    "clip_b_id": clip_b.get("clip_id"),
                    "clip_a_views": clip_a["_views"],
                    "clip_b_views": clip_b["_views"],
                    "clip_a_comments": clip_a["_comments"],
                    "clip_b_comments": clip_b["_comments"],
                    "view_ratio": round(hi["_views"] / max(lo["_views"], 1), 2),
                    "prompt": format_pair_prompt(clip_a, clip_b),
                    "winner": winner,
                })

    selected: list[dict[str, Any]] = []
    for ch, plist in sorted(by_ch_pairs.items()):
        rng.shuffle(plist)
        # Prioritize balanced <60s and >=60s pairs per channel
        ge60 = [p for p in plist if p["is_ge_60s"]]
        lt60 = [p for p in plist if not p["is_ge_60s"]]
        half = max_pairs_per_channel // 2
        take = ge60[:half] + lt60[: max_pairs_per_channel - min(len(ge60), half)]
        if len(take) < max_pairs_per_channel:
            rem = [p for p in plist if p not in take]
            take.extend(rem[: max_pairs_per_channel - len(take)])
        selected.extend(take)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leak-free Phase 3 QLoRA pairwise datasets.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-ext-pairs-per-channel", type=int, default=45)
    parser.add_argument("--max-own-train-pairs", type=int, default=450)
    parser.add_argument("--own-repeat", type=int, default=2, help="Upweight factor for primary channel train pairs.")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # 1. Primary channel — EXACT source-disjoint temporal split (newest 25% frozen as blind hold-out)
    own_mature = _own_mature_records()
    own_mature.sort(key=lambda r: str(r.get("published_at") or ""))
    split_idx = int(len(own_mature) * 0.75)
    own_test = own_mature[split_idx:]
    test_sources = {_own_source_key(r) for r in own_test}
    own_train = [r for r in own_mature[:split_idx] if _own_source_key(r) not in test_sources]

    own_train_pairs = _build_pairs_within_group(
        own_train, min_view_ratio=3.0, max_pairs_per_channel=args.max_own_train_pairs, rng=rng
    )
    own_test_pairs = _build_pairs_within_group(
        own_test, min_view_ratio=3.0, max_pairs_per_channel=500, rng=rng, comment_weight=0.0
    )

    # 2. External transcribed clips — strictly channel-disjoint 90/10 split
    ext_records = _external_transcribed_records()
    ext_channels = sorted({r["_channel"] for r in ext_records})
    rng.shuffle(ext_channels)
    n_val_ch = max(4, int(round(len(ext_channels) * 0.12)))
    val_channels = set(ext_channels[:n_val_ch])

    ext_train = [r for r in ext_records if r["_channel"] not in val_channels]
    ext_val = [r for r in ext_records if r["_channel"] in val_channels]

    ext_train_pairs = _build_pairs_within_group(
        ext_train, min_view_ratio=3.2, max_pairs_per_channel=args.max_ext_pairs_per_channel, rng=rng
    )
    ext_val_pairs = _build_pairs_within_group(
        ext_val, min_view_ratio=3.2, max_pairs_per_channel=40, rng=rng, comment_weight=0.0
    )

    # Combine training set with balanced primary-channel anchor upweighting
    train_pairs = list(ext_train_pairs)
    for rep in range(max(1, args.own_repeat)):
        for p in own_train_pairs:
            p2 = dict(p)
            p2["pair_id"] = f"{p['pair_id']}__r{rep}"
            train_pairs.append(p2)
    rng.shuffle(train_pairs)

    out_train = DATA_DIR / "phase3_train_pairs.jsonl"
    out_val = DATA_DIR / "phase3_val_external_pairs.jsonl"
    out_test = DATA_DIR / "phase3_test_own_holdout.jsonl"
    for path, rows in ((out_train, train_pairs), (out_val, ext_val_pairs), (out_test, own_test_pairs)):
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    stats = {
        "own_mature_total": len(own_mature),
        "own_train_clips": len(own_train),
        "own_test_clips_blind": len(own_test),
        "own_train_pairs_unique": len(own_train_pairs),
        "own_test_pairs_blind": len(own_test_pairs),
        "own_test_ge60_pairs": sum(1 for p in own_test_pairs if p["is_ge_60s"]),
        "ext_transcribed_clips": len(ext_records),
        "ext_channels_total": len(ext_channels),
        "ext_val_channels": len(val_channels),
        "ext_train_pairs": len(ext_train_pairs),
        "ext_val_pairs": len(ext_val_pairs),
        "total_train_examples": len(train_pairs),
        "train_ge60_pct": round(100.0 * sum(1 for p in train_pairs if p["is_ge_60s"]) / max(len(train_pairs), 1), 1),
        "train_winner_a_pct": round(100.0 * sum(1 for p in train_pairs if p["winner"] == "A") / max(len(train_pairs), 1), 1),
    }
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
