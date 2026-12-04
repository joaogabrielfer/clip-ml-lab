# Workflow Integration & Continuous Auto-Improvement Guide

This guide describes how to integrate **Clip ML Lab** into a multi-agent or human-assisted short-form video production workflow to maximize editorial ROI while preventing model drift or reward hacking.

---

## 1. Recommended 2-Stage Editorial Funnel

Rather than relying on a tabular model to auto-cut videos unsupervised — or waiting until after expensive editing/rendering — use the model in **two complementary stages**:

### Stage 1: High-Speed Transcript Pre-Filter (`scan_transcript.py`)
* **When:** Before a scouting agent or editor reads a 1–3 hour podcast/interview transcript.
* **What it does:** Slides overlapping windows (`--window 35` for short `<60s` discovery cuts, `--window 70` for `>=60s` clips) across `.clean.txt`, `.vtt`, or `.srt` transcripts in **`< 0.2 seconds` on CPU**, skips previously cut windows (`--used-windows`), and returns the **Top 10–15 non-overlapping windows** ranked by predicted reach.
* **Why keep a human/LLM scout in the loop:** Fast stylometric features surface dense, concrete, low-jargon openings quickly, while the scout verifies speaker attribution, comedic/narrative payoff, and factual context.

```bash
python3 scripts/scan_transcript.py path/to/episode.clean.txt \
  --window 35 \
  --top 10 \
  --used-windows path/to/USED-WINDOWS.txt
```

### Stage 2: Curated Shortlist Gate & Title A/B Testing (`score_candidates.py`)
* **When:** After scouting proposes 3–10 candidate clips and **before** video rendering/QA.
* **Highest-ROI Policy ("No Tier C Without Re-Cut"):** Out-of-fold validation showed **Tier A (`>=70`) and Tier B (`40–69`) clips average `4.2×–8.2×` more views** and **`2.7×` higher odds of breaking 1K views** than Tier C (`<40`). Dropping or re-cutting Tier C proposals eliminates ~40% of low-yield production effort while keeping ~80% of breakout hits.
* **Logging for Closed-Loop Learning:** Pass `--log-prediction` when scoring curated candidates so `auto_improve.py` can automatically grade real-world accuracy once those clips publish and mature (`>= 24h`).

```bash
# Score curated scouting proposals directly from Markdown
python3 scripts/score_candidates.py --scouting-md path/to/proposals.md --log-prediction

# Compare title/hook variants for the same clip
python3 scripts/score_candidates.py --srt path/to/clip.srt --duration 40 \
  --compare "HOOK VARIANT A" "HOOK VARIANT B" "HOOK VARIANT C"
```

---

## 2. Closed-Loop Auto-Improvement (`auto_improve.py`)

`scripts/auto_improve.py` implements a safe, automated continuous-learning cycle designed to run daily or weekly via a scheduler or agent routine:

```text
[1] Storage Guard (disk/RAM pre-flight)
         │
         ▼
[2] Read-Only Channel Ingestion + Public Metric Refresh (--skip-download)
         │
         ▼
[3] Grade Past Pre-Publication Predictions (data/prediction_log.jsonl -> REPORTS/prediction_tracking.json)
         │
         ▼
[4] Optional Bounded v2 Data Growth (--collect-v2: <=15 polite subtitle backfills + new high-view Shorts)
         │
         ▼
[5] Rebuild Intra-Stratum Pairs & Train Challenger Model (5-Fold GroupKFold + Temporal Hold-out)
         │
         ▼
[6] Champion-vs-Challenger Promotion Gate:
      • Challenger GroupKFold Acc >= Duration-Only + 1.0 pp
      • Challenger GroupKFold Acc >= Champion - 1.0 pp
      ├── PASS -> Archive old champion to models/history/ & promote new ranker_v1.json
      └── FAIL -> Restore previous champion & log rejection
         │
         ▼
[7] Blind External-Channel Audit + Zero-Media Cleanup + Append REPORTS/auto_improve_log.jsonl
```

### Command Reference
```bash
# Standard feedback + safe retrain cycle
python3 scripts/auto_improve.py

# Full cycle including polite v2 subtitle backfill & new high-view viral clip growth
python3 scripts/auto_improve.py --collect-v2 --backfill-limit 15 --v2-max-new 10 --v2-en-max-new 5
```

---

## 3. Readiness Triggers for v2 and Phase 2/3

* **Ranker v2 (Cross-Channel Transfer + Refined Features):** Trigger once Track B PT-BR subtitle backfill crosses `>= 120` fully transcribed clips (and tighten `MONEY_RE` to separate true financial/currency references from non-monetary scale numbers such as *"1 million km/h"*).
* **Phase 2 (Local 3B–4B LLM Rewriter):** Trigger once sufficient free storage is available (`>= 12 GB` free) to host a quantized 4-bit local model alongside the Phase 1 ranker.
* **Phase 3 (LoRA Fine-Tuning):** Trigger once mature labeled primary-channel examples reach `>= 400–500` clips and real-world `prediction_tracking.json` confirms sustained Tier A/B lift over 30+ post-deployment clips.
