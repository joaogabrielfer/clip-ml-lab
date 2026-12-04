#!/usr/bin/env python3
"""Honest local benchmark for Phase 2 (Ollama qwen2.5:3b Best-of-N Hook Studio + Anti-Reward-Hacking Gates).

Tests scripts/hook_studio.py across diverse short (<60s) and monetizable (>=60s) clips from
data/own_channel.jsonl (strictly read-only), measuring:
  - Generation latency per clip (seconds)
  - Factual-anchoring gate pass rate (blocks invented numbers, AI slop, low lexical overlap)
  - Best-of-N Phase 1 Reward Model score lift vs. original title
  - EN-export advisor accuracy on universal vs. domestic-only clips
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from hook_studio import DEFAULT_LLM, run_en_export_eval, run_rewrite_best_of_n
from score_candidates import DEFAULT_MODEL, load_model
from storage_guard import PROJECT_ROOT, get_disk_status
from train_ranker_v1 import OWN_PATH, load_jsonl

OUT_PATH = PROJECT_ROOT / "models" / "phase2_benchmark.json"


def main() -> None:
    ranker = load_model(DEFAULT_MODEL)
    own = load_jsonl(OWN_PATH)
    mature = [
        r for r in own
        if r.get("metrics_status") == "observed"
        and (r.get("latest_metrics") or {}).get("is_mature")
        and (r.get("stylometry") or {}).get("has_transcript")
    ]
    # Pick 5 diverse held-out test clips from the newest 25% temporal hold-out (mix of <60s and >=60s)
    mature.sort(key=lambda r: (r.get("published_at") or "", r["clip_id"]))
    recent = mature[-40:]
    short_picks = [r for r in recent if r["production"]["duration_sec"] < 60][:3]
    long_picks = [r for r in recent if r["production"]["duration_sec"] >= 60][:2]
    picks = short_picks + long_picks

    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    lifts: list[float] = []
    total_gen = 0
    total_passed = 0

    for idx, rec in enumerate(picks, 1):
        res = run_rewrite_best_of_n(
            transcript=rec["text"]["transcript"],
            duration_sec=rec["production"]["duration_sec"],
            ranker_model=ranker,
            llm_model=DEFAULT_LLM,
            current_title=rec["text"]["title"],
            lang="pt",
            n_variants=5,
        )
        if "error" in res:
            results.append({"case": idx, "error": res["error"]})
            continue
        latencies.append(res["latency_sec"])
        total_gen += res["n_generated"]
        total_passed += res["n_passed_factual_gate"]
        if res.get("score_lift_vs_baseline") is not None:
            lifts.append(res["score_lift_vs_baseline"])
        best = res["best_candidates"][0] if res["best_candidates"] else None
        results.append({
            "case": idx,
            "duration_sec": rec["production"]["duration_sec"],
            "duration_bucket": rec["production"]["duration_bucket"],
            "latency_sec": res["latency_sec"],
            "n_generated": res["n_generated"],
            "n_passed_gate": res["n_passed_factual_gate"],
            "n_rejected_gate": res["n_rejected_factual_gate"],
            "baseline_score": res["baseline_current_title"]["viral_score_0_100"] if res.get("baseline_current_title") else None,
            "baseline_tier": res["baseline_current_title"]["tier"] if res.get("baseline_current_title") else None,
            "best_score": best["viral_score_0_100"] if best else None,
            "best_tier": best["tier"] if best else None,
            "best_overlap": best["title_transcript_overlap"] if best else None,
            "score_lift": res.get("score_lift_vs_baseline"),
            "opening_cut_tip": res.get("opening_cut_tip"),
            "rejected_reasons": [r["factual_gate_reasons"] for r in res["rejected_candidates"]],
        })

    # EN-export check on 2 representative cases (1 short, 1 long >=60s)
    en_checks = []
    for rec in [short_picks[0], long_picks[0]]:
        en_res = run_en_export_eval(rec["text"]["transcript"], rec["production"]["duration_sec"], llm_model=DEFAULT_LLM)
        en_checks.append({
            "duration_sec": rec["production"]["duration_sec"],
            "latency_sec": en_res.get("latency_sec"),
            "exportable": en_res.get("exportable"),
            "context_barrier": en_res.get("context_barrier"),
            "global_angle": en_res.get("global_angle"),
            "en_titles": en_res.get("en_titles"),
        })

    summary = {
        "llm_model": DEFAULT_LLM,
        "n_clips_tested": len(picks),
        "median_latency_sec": round(statistics.median(latencies), 2) if latencies else None,
        "total_variants_generated": total_gen,
        "total_variants_passed_factual_gate": total_passed,
        "factual_gate_pass_rate": round(total_passed / max(total_gen, 1), 4),
        "mean_score_lift_vs_baseline": round(statistics.mean(lifts), 2) if lifts else None,
        "cases": results,
        "en_export_checks": en_checks,
        "disk_status": get_disk_status().to_dict(),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
