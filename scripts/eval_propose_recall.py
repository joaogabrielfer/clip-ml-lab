#!/usr/bin/env python3
"""Historical Oracle Recall Benchmark — Lume Propose 1.0 vs Lume Propose 2.0 (M2b).

Evaluates Stage-1 candidate recall, breakout recall, boundary cleanliness, cold-open detection,
and intra-slate diversity across all historical own-channel episodes with cached transcripts
(`data/staging/veio_transcripts/`), strictly read-only with zero network calls.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lume_propose import _cosine_bag, _topic_bag, build_utterance_units, propose_windows_for_episode
from lume_veio import BATEIA_MODEL_PATH, TRANSCRIPT_CACHE_DIR, load_video_signals
from scan_transcript import load_transcript_cues
from score_candidates import load_model
from storage_guard import PROJECT_ROOT
from telemetry_db import DB_PATH

OWN_JSONL = PROJECT_ROOT / "data" / "own_channel.jsonl"
DEFAULT_REPORT = PROJECT_ROOT / "REPORTS" / "propose_2_0_recall_benchmark.md"
HMS_RE = re.compile(r"(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)")
TOK_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9]{3,}")


def _hms_to_sec(raw: str | float | None) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    m = HMS_RE.search(str(raw).strip())
    if not m:
        return None
    h = int(m.group(1)) if m.group(1) else 0
    mn = int(m.group(2))
    sc = float(m.group(3))
    return h * 3600.0 + mn * 60.0 + sc


def _token_set(text: str) -> set[str]:
    return set(TOK_RE.findall((text or "").lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def localize_clip_in_transcript(
    clip_transcript: str,
    units: list[dict[str, Any]],
    duration_sec: float,
) -> tuple[float, float, float] | None:
    """Aligns a historical clip transcript onto episode utterance units via sliding token Jaccard."""
    clip_toks = _token_set(clip_transcript)
    if len(clip_toks) < 6 or len(units) < 3:
        return None
    target_dur = max(15.0, min(110.0, float(duration_sec or 45.0)))
    unit_toks = [_token_set(u["text"]) for u in units]
    best_j = 0.0
    best_span: tuple[float, float] | None = None
    n = len(units)
    for i in range(n):
        t0 = float(units[i]["start"])
        acc: set[str] = set()
        j = i
        while j < n and (float(units[j]["end"]) - t0) <= target_dur + 12.0:
            acc |= unit_toks[j]
            j += 1
        end_idx = max(i, j - 1)
        jac = _jaccard(clip_toks, acc)
        if jac > best_j:
            best_j = jac
            best_span = (t0, float(units[end_idx]["end"]))
    if best_span is None or best_j < 0.22:
        return None
    return best_span[0], best_span[1], best_j


def _is_oracle_hit(
    cand: dict[str, Any],
    gt_start: float,
    gt_end: float,
    gt_toks: set[str],
) -> bool:
    c_st = float(cand["start_sec"])
    c_en = float(cand["end_sec"])
    ov = min(c_en, gt_end) - max(c_st, gt_start)
    union = max(c_en, gt_end) - min(c_st, gt_start)
    iou = ov / max(union, 1.0)
    if ov >= 12.0 or iou >= 0.25:
        return True
    if gt_toks and _jaccard(_token_set(str(cand.get("transcript") or "")), gt_toks) >= 0.28:
        return True
    return False


def _mean_intra_slate_cosine(cands: list[dict[str, Any]], top_n: int = 10) -> float:
    sub = cands[:top_n]
    if len(sub) < 2:
        return 0.0
    bags = [_topic_bag(str(c.get("transcript") or "")[:400]) for c in sub]
    sims = []
    for i in range(len(bags)):
        for j in range(i + 1, len(bags)):
            sims.append(_cosine_bag(bags[i], bags[j]))
    return round(sum(sims) / max(len(sims), 1), 4)


def run_recall_benchmark(
    *,
    own_jsonl: Path = OWN_JSONL,
    transcript_dir: Path = TRANSCRIPT_CACHE_DIR,
    db_path: Path = DB_PATH,
    report_path: Path | None = DEFAULT_REPORT,
) -> dict[str, Any]:
    bateia_model = load_model(BATEIA_MODEL_PATH)
    vtt_map = {p.stem.split(".")[0]: p for p in transcript_dir.glob("*.vtt")} if transcript_dir.exists() else {}
    rows = [json.loads(ln) for ln in own_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()] if own_jsonl.exists() else []

    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        src = r.get("source") or {}
        vid = str(src.get("source_id") or src.get("video_id") or "").strip()
        if vid and vid in vtt_map:
            by_vid[vid].append(r)

    totals: dict[str, dict[str, Any]] = {
        "propose_1_0": {"hits_5": 0, "hits_10": 0, "hits_20": 0, "hits_all": 0, "bo_hits_10": 0, "bo_hits_all": 0, "n_cands": 0, "b_scores": [], "cosines": [], "coq": 0},
        "propose_2_0": {"hits_5": 0, "hits_10": 0, "hits_20": 0, "hits_all": 0, "bo_hits_10": 0, "bo_hits_all": 0, "n_cands": 0, "b_scores": [], "cosines": [], "coq": 0, "pool_counts": defaultdict(int)},
    }
    n_gt = 0
    n_breakout = 0
    ep_rows: list[dict[str, Any]] = []

    for vid in sorted(by_vid.keys()):
        vtt_path = vtt_map[vid]
        cues = load_transcript_cues(vtt_path)
        units = build_utterance_units(cues)
        if len(units) < 6:
            continue

        gt_clips: list[dict[str, Any]] = []
        for r in by_vid[vid]:
            src = r.get("source") or {}
            win = src.get("source_window")
            tr = str((r.get("text") or {}).get("transcript") or "")
            dur = float((r.get("production") or {}).get("duration_sec") or 45.0)
            views = int((r.get("latest_metrics") or {}).get("views") or 0)
            st_sec = en_sec = None
            if isinstance(win, list) and len(win) == 2:
                st_sec = _hms_to_sec(win[0])
                en_sec = _hms_to_sec(win[1])
            if st_sec is None or en_sec is None or en_sec <= st_sec:
                loc = localize_clip_in_transcript(tr, units, dur)
                if loc is not None:
                    st_sec, en_sec, _ = loc
            if st_sec is None or en_sec is None or en_sec <= st_sec:
                continue
            gt_clips.append({
                "clip_id": str(r.get("clip_id") or ""),
                "start_sec": st_sec,
                "end_sec": en_sec,
                "views": views,
                "toks": _token_set(tr),
                "is_breakout": views >= 500,
            })

        if not gt_clips:
            continue

        sigs = load_video_signals(vid, db_path=db_path)
        c1 = propose_windows_for_episode(
            vtt_path, video_id=vid, bateia_model=bateia_model, used_windows=[],
            top_lt60=8, top_ge60=8, video_signals=None, enable_propose_v2=False,
        )
        c2 = propose_windows_for_episode(
            vtt_path, video_id=vid, bateia_model=bateia_model, used_windows=[],
            top_lt60=20, top_ge60=20, video_signals=sigs, enable_propose_v2=True,
        )

        ep_hits_1 = ep_hits_2 = 0
        for g in gt_clips:
            n_gt += 1
            if g["is_breakout"]:
                n_breakout += 1
            for tag, clist in (("propose_1_0", c1), ("propose_2_0", c2)):
                h5 = any(_is_oracle_hit(c, g["start_sec"], g["end_sec"], g["toks"]) for c in clist[:5])
                h10 = any(_is_oracle_hit(c, g["start_sec"], g["end_sec"], g["toks"]) for c in clist[:10])
                h20 = any(_is_oracle_hit(c, g["start_sec"], g["end_sec"], g["toks"]) for c in clist[:20])
                hall = any(_is_oracle_hit(c, g["start_sec"], g["end_sec"], g["toks"]) for c in clist)
                totals[tag]["hits_5"] += int(h5)
                totals[tag]["hits_10"] += int(h10)
                totals[tag]["hits_20"] += int(h20)
                totals[tag]["hits_all"] += int(hall)
                if g["is_breakout"]:
                    totals[tag]["bo_hits_10"] += int(h10)
                    totals[tag]["bo_hits_all"] += int(hall)
                if tag == "propose_1_0" and hall:
                    ep_hits_1 += 1
                if tag == "propose_2_0" and hall:
                    ep_hits_2 += 1

        for tag, clist in (("propose_1_0", c1), ("propose_2_0", c2)):
            totals[tag]["n_cands"] += len(clist)
            totals[tag]["b_scores"].extend(float(c["boundary_score_0_100"]) for c in clist)
            totals[tag]["cosines"].append(_mean_intra_slate_cosine(clist, top_n=10))
            totals[tag]["coq"] += sum(1 for c in clist if c.get("cold_open_question"))
            if tag == "propose_2_0":
                for c in clist:
                    totals[tag]["pool_counts"][str(c.get("proposal_pool") or "bateia")] += 1

        ep_rows.append({
            "video_id": vid,
            "n_gt": len(gt_clips),
            "cands_v1": len(c1),
            "cands_v2": len(c2),
            "hits_v1_all": ep_hits_1,
            "hits_v2_all": ep_hits_2,
        })

    def _summarize(tag: str) -> dict[str, Any]:
        t = totals[tag]
        d = max(n_gt, 1)
        db = max(n_breakout, 1)
        bs = t["b_scores"]
        cs = t["cosines"]
        out: dict[str, Any] = {
            "recall_at_5": round(t["hits_5"] / d, 4),
            "recall_at_10": round(t["hits_10"] / d, 4),
            "recall_at_20": round(t["hits_20"] / d, 4),
            "recall_full_pool": round(t["hits_all"] / d, 4),
            "breakout_recall_at_10": round(t["bo_hits_10"] / db, 4) if n_breakout else None,
            "breakout_recall_full": round(t["bo_hits_all"] / db, 4) if n_breakout else None,
            "mean_candidates_per_ep": round(t["n_cands"] / max(len(ep_rows), 1), 1),
            "mean_boundary_score": round(sum(bs) / max(len(bs), 1), 2),
            "mean_intra_slate_cosine": round(sum(cs) / max(len(cs), 1), 4),
            "cold_open_question_rate": round(t["coq"] / max(t["n_cands"], 1), 4),
        }
        if "pool_counts" in t:
            out["pool_counts"] = dict(t["pool_counts"])
        return out

    s1 = _summarize("propose_1_0")
    s2 = _summarize("propose_2_0")
    deltas = {
        "recall_at_5_pp": round((s2["recall_at_5"] - s1["recall_at_5"]) * 100.0, 2),
        "recall_at_10_pp": round((s2["recall_at_10"] - s1["recall_at_10"]) * 100.0, 2),
        "recall_at_20_pp": round((s2["recall_at_20"] - s1["recall_at_20"]) * 100.0, 2),
        "recall_full_pool_pp": round((s2["recall_full_pool"] - s1["recall_full_pool"]) * 100.0, 2),
        "breakout_recall_full_pp": (
            round((s2["breakout_recall_full"] - s1["breakout_recall_full"]) * 100.0, 2)
            if (s1["breakout_recall_full"] is not None and s2["breakout_recall_full"] is not None)
            else None
        ),
    }
    res = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "episodes_evaluated": len(ep_rows),
        "historical_gt_clips": n_gt,
        "breakout_gt_clips_ge500": n_breakout,
        "propose_1_0": s1,
        "propose_2_0": s2,
        "deltas": deltas,
        "episodes": ep_rows,
    }

    if report_path is not None:
        lines = [
            "# Lume Propose 2.0 vs 1.0 — Historical Oracle Recall Benchmark",
            "",
            f"**Generated:** `{res['generated_at_utc']}` · **Episodes:** `{len(ep_rows)}` · **Localized Ground-Truth Clips:** `{n_gt}` (`{n_breakout}` with `>=500` views)",
            "",
            "| Metric | `Propose 1.0` (`8+8` Bateia) | `Propose 2.0` (`20+20` Multi-Signal + Rhetorical) | Delta |",
            "| :--- | :---: | :---: | :---: |",
            f"| Oracle Recall@5 | `{s1['recall_at_5']*100:.1f}%` | **`{s2['recall_at_5']*100:.1f}%`** | `{deltas['recall_at_5_pp']:+.1f} pp` |",
            f"| Oracle Recall@10 | `{s1['recall_at_10']*100:.1f}%` | **`{s2['recall_at_10']*100:.1f}%`** | `{deltas['recall_at_10_pp']:+.1f} pp` |",
            f"| Oracle Recall@20 | `{s1['recall_at_20']*100:.1f}%` | **`{s2['recall_at_20']*100:.1f}%`** | `{deltas['recall_at_20_pp']:+.1f} pp` |",
            f"| Full-Pool Stage-1 Oracle Recall | `{s1['recall_full_pool']*100:.1f}%` | **`{s2['recall_full_pool']*100:.1f}%`** | **`{deltas['recall_full_pool_pp']:+.1f} pp`** |",
            f"| Breakout (`>=500` views) Full Recall | `{s1['breakout_recall_full']*100:.1f}%` | **`{s2['breakout_recall_full']*100:.1f}%`** | **`{deltas['breakout_recall_full_pp']:+.1f} pp`** |" if s1["breakout_recall_full"] is not None else "",
            f"| Mean Candidates / Episode | `{s1['mean_candidates_per_ep']}` | `{s2['mean_candidates_per_ep']}` | `+{s2['mean_candidates_per_ep'] - s1['mean_candidates_per_ep']:.1f}` |",
            f"| Mean Boundary Score (`0–100`) | `{s1['mean_boundary_score']}` | **`{s2['mean_boundary_score']}`** | `{s2['mean_boundary_score'] - s1['mean_boundary_score']:+.2f}` |",
            f"| Mean Intra-Slate Cosine (lower = more diverse) | `{s1['mean_intra_slate_cosine']}` | `{s2['mean_intra_slate_cosine']}` | `{s2['mean_intra_slate_cosine'] - s1['mean_intra_slate_cosine']:+.4f}` |",
            f"| `cold_open_question` Detection Rate | `{s1['cold_open_question_rate']*100:.1f}%` | **`{s2['cold_open_question_rate']*100:.1f}%`** | — |",
            "",
            f"**Propose 2.0 Candidate Pool Breakdown:** `{s2.get('pool_counts')}`",
            "",
        ]
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(ln for ln in lines if ln is not None) + "\n", encoding="utf-8")
    return res


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark Lume Propose 1.0 vs Propose 2.0 historical Oracle Recall.")
    p.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args()
    res = run_recall_benchmark(report_path=None if args.no_save else args.report)
    print(json.dumps({k: v for k, v in res.items() if k != "episodes"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
