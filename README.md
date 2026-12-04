# Clip ML Lab — Lightweight Pairwise Ranking & Pre-Screening for Short-Form Video Clips

A lightweight, CPU-first machine learning system for pre-screening, ranking, and diagnosing short-form video clips (political commentary, debates, podcast cuts, and educational explainers) on TikTok and YouTube Shorts using strictly pre-publication text, timing, and stylometric signals.

Built in **pure Python + NumPy** (`< 4 MB` total repository footprint, `5.7 KB` trained model artifact, `< 0.15s` full-episode transcript scanning, zero GPU requirement, zero media storage).

---

## Key Engineering Highlights

* **Leak-Free Pairwise Learning-to-Rank:** Regularized L2 pairwise logistic regression (Bradley–Terry / RankNet linear formulation solved via exact damped Newton-Raphson / IRLS in NumPy) trained strictly on intra-duration-bucket pairs (`>= 3×` view separation) with all imputation, scaling, and TF-IDF fitting confined inside each training fold.
* **Rigorous Out-of-Sample Validation:**
  * **5-Fold GroupKFold by source episode** (preventing episode/speaker leakage across splits) + **strictly source-disjoint temporal hold-out** (newest 25% of mature posts frozen as an untouched future test set).
  * Benchmarked against three mandatory baselines: Random (`50.0%`), Duration-Only (`-duration_sec`), and Origin/Production-Metadata-Only.
  * **Out-of-fold results (v1.1):**
    * **5-Fold GroupKFold (`N=160` mature clips, `1,704` pairs, `52` source episodes):** **`54.8%`** overall (`95% CI: [52.5%, 57.0%]`, vs `51.0%` duration-only), **`59.6%`** in `>=60s` (`Spearman ρ = +0.226`, `NDCG@10 = 0.467` vs `0.344` duration-only).
    * **Untouched Source-Disjoint Temporal Hold-out (`N=40` newest clips, `81` pairs):** **`58.0%–59.3%`** overall and **`61.5%–63.1%`** in `<60s` (`+12 to +14 pp` over duration-only), while an unconstrained 32-feature model collapsed to `38.3%` — demonstrating disciplined bias-variance control.
    * **Out-of-Fold Tier Lift:** Tier A predicted clips achieved **`8.2×` higher average views** than Tier C (`7,039` vs `863` avg views; `10.4%–14.6%` `>=1K` hit rate in Tiers A/B vs `4.7%` in Tier C).
    * **Blind Generalization on External Unseen Creators:** Evaluated zero-shot on `34` external YouTube Shorts from `14` unseen creators (never seen during training), achieving **`64.7%` within-channel intra-bucket pairwise accuracy** (vs `55.9%` duration-only).
* **Diagnosed & Fixed Target Confounding:** Discovered that standard sublinear age-normalization ($\alpha = 0.65$) over-penalizes mature TikTok posts (`Spearman(age, vpd) = -0.151`), inflating recent low-view clips by `2.6×` over older clips with higher actual reach. Switching mature (`>=24h`) pairs to intra-bucket `log1p(views)` eliminated recency leakage and lifted held-out accuracy from `37%` to `54.8%–59.3%`.
* **Closed-Loop Auto-Improvement (Champion vs. Challenger):** Automated continuous-learning pipeline (`scripts/auto_improve.py`) that refreshes public metrics (`--skip-download`, zero cookies), grades logged pre-publication predictions once clips mature, retrains a challenger model, and only promotes it if strict anti-regression gates pass.
* **Storage-Safe, Zero-Media Architecture:** Strict metadata- and subtitle-only ingestion with automatic ephemeral `/tmp` cleanup (`storage_guard.py` + `cleanup_media.py`) and zero raw video/audio retention.

---

## Project Roadmap

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 1 — Tabular Pairwise Ranker & Pre-Screener** | Unified pre-publication stylometry (33 features), leak-free pairwise L2 ranker, OOF calibration (`0–100` score + Tiers A/B/C), long-transcript CPU scanner, anti-clickbait guardrails, and Champion-vs-Challenger auto-improvement loop | **Complete** (`models/ranker_v1.json`) |
| **Phase 2 — Local LLM Hook Studio & Narrative Triage** | Local quantized 3B LLM (`qwen2.5:3b` via Ollama) paired with Phase 1 Reward Model for Best-of-N title/hook drafting, hard anti-reward-hacking factual gates, Stage-1.5 narrative & comment-spark triage (`<60s` and `>=60s`), and EN-export evaluation | **Complete** (`scripts/hook_studio.py`) |
| **Milestone 1 & Wave 2 — Multi-Platform Scale, Ranker v2.2 & Weekly Harvest** | Expanded curated corpus to **1,811 clips across 108 channels** (`60.0%` `>=60s`, **`1,734` = `95.7%` transcribed** via zero-retention GPU ephemeral `/tmp` `faster-whisper`), upgraded **Ranker v2.2** (**`57.36%`** 5-Fold CV, **`62.72%`** `>=60s` CV, `60.0%` temporal `>=60s`, `30.8x` Tier A/B vs. Tier C view lift), and built automated weekly harvest + `1d`/`1w` prediction calibration | **Complete** (`models/ranker_v2.json`) |
| **Phase 3 & Model v2.0 — Frozen `Qwen3-4B` Probe + Stylometry Fusion** | Diagnosed `r=16` QLoRA v1 overfitting (`train 81.8%` vs `val 50.7%`) and built **`v2.0`** (frozen `Qwen3-4B-Instruct-2507` 2,560-dim embeddings + inside-fold PCA-24 + 11 comment-spark stylometry features in L2 Bradley–Terry). **New Champion:** **`60.27%`** 5-Fold GroupKFold (`rho_comments = +0.276`), **`76.14%`** `[67.1%, 85.2%]` blind temporal hold-out (`+29.0 pp` vs Ranker v2.2), **`54.0%–55.3%`** unseen creators, plus zero-retention acoustic hook features & `1d`/`1w` calibration | **Complete (New Champion)** (`models/v2_0_probe.json`) |

---

## Repository Structure

```text
clip-ml-lab/
├── README.md                          # Project overview, benchmark highlights, and quick start
├── ARCHITECTURE.md                    # Data schemas, normalization, validation protocol, and guardrails
├── docs/
│   ├── index.html                     # Static GitHub Pages / local interactive web demo (video + SRT analyzer)
│   └── AGENT-INTEGRATION.md           # 2-stage workflow integration & continuous learning specification
├── data/
│   ├── own_channel.jsonl              # Track A: primary short-form channel archive (160 mature labeled clips)
│   ├── viral_public.jsonl             # Track B (PT-BR): 148 public politics, podcast & educational Shorts
│   ├── viral_en_public.jsonl          # Track B (EN): 35 high-view English reference Shorts (separate lane)
│   └── pairs.jsonl                    # 2,844 comparable intra-stratum pairs
├── scripts/
│   ├── storage_guard.py               # Disk/RAM safety gates and ephemeral temp directory manager
│   ├── cleanup_media.py               # Zero-residual media scanner and cleanup audit
│   ├── stylometry.py                  # Unified pre-publication hook, pacing, and readability extractor
│   ├── ingest_own_channel.py          # Read-only Track A ingestion pipeline
│   ├── refresh_own_tiktok_metrics.py  # Public metadata metric refresh (--skip-download, zero cookies)
│   ├── collect_viral_public.py        # Stratified within-channel PT-BR Shorts collector & sub backfill
│   ├── collect_viral_en_public.py     # Separate EN viral Shorts reference collector
│   ├── collect_tiktok_public.py       # Public TikTok metadata collector (--skip-download, zero cookies)
│   ├── transcribe_ephemeral.py        # Zero-retention ephemeral /tmp faster-whisper ASR pipeline
│   ├── refresh_stylometry.py          # In-place stylometry & comment-spark feature recomputation
│   ├── analyze_kickoff.py             # Comparative stylometry statistics and pair generation
│   ├── train_ranker_v1.py             # Phase 1 GroupKFold + temporal hold-out trainer & OOF calibrator
│   ├── train_ranker_v2.py             # Milestone 1 comment-spark + within-channel transfer Ranker v2 trainer
│   ├── evaluate_unseen.py             # Blind zero-shot evaluation on external unseen creators
│   ├── score_candidates.py            # Calibrated scorer (0–100, Tier A/B/C, A/B title compare, logging)
│   ├── scan_transcript.py             # <0.2s CPU sliding-window scanner for 1–3h transcripts
│   ├── hook_studio.py                 # Phase 2 local Ollama Best-of-N hook studio, triage & EN-export advisor
│   ├── benchmark_phase2.py            # Reproducible local Phase 2 latency & factual-anchoring benchmark
│   ├── auto_improve.py                # Champion-vs-Challenger continuous retraining & tracking loop
│   ├── weekly_harvest.py              # Weekly multi-platform harvest, ephemeral ASR & behavior tracker
│   ├── prediction_tracker.py          # 1-day (24h) & 1-week (168h) predicted-vs-actual calibration logger
│   ├── telemetry_db.py                # Local SQLite daily views/comments trajectory & predictions DB manager
│   ├── build_phase3_dataset.py        # Leak-free source-disjoint & channel-disjoint pairwise builder
│   ├── train_phase3_qlora.py          # Local 4-bit NF4 QLoRA trainer & symmetric logit evaluator
│   ├── judge_v3.py                    # Single-forward-pass symmetric logit judge + 1d/1w logging CLI
│   ├── train_v2_embedding_probe.py    # clip-rank-v2.0 frozen Qwen3-4B embedding probe & ensemble trainer
│   ├── score_v2_0.py                  # clip-rank-v2.0 production scorer (0.25s/clip GPU) + 1d/1w logging CLI
│   └── analyze_edit.py                # clip-edit-v1.0 post-edit video/audio QA critic & adaptive policy learner
├── models/
│   ├── registry.json                  # Standardized model registry (clip-rank/filter/judge/hook/edit versions)
│   ├── edit_policy.json               # Living post-edit QA thresholds (adapts automatically from SQLite)
│   ├── ranker_v1.json                 # clip-filter-v1.0 Phase 1 calibrated baseline (5.7 KB)
│   ├── ranker_v1_eval.json            # clip-filter-v1.0 GroupKFold and temporal hold-out benchmark metrics
│   ├── ranker_v2.json                 # clip-filter-v1.2 comment-spark + 2,368-pair transfer artifact
│   ├── ranker_v2_eval.json            # Full clip-filter-v1.2 benchmark metrics
│   ├── phase3_qlora_eval.json         # clip-judge-v1.0 vs. clip-judge-v1.0-qlora-exp blind benchmark
│   ├── v2_0_probe.json                # clip-rank-v2.0 Champion fused Qwen3-4B PCA-24 + Stylometry-11 artifact
│   ├── v2_0_eval.json                 # Full clip-rank-v2.0 CV, blind temporal hold-out & unseen-channel metrics
│   └── unseen_eval.json               # Blind external-creator evaluation results
└── REPORTS/
    ├── 01-kickoff-dataset.md          # Initial dataset audit and exploratory stylometry findings
    ├── 02-ranker-v1-benchmark.md      # Full benchmark report, error analysis, and unseen-channel test
    ├── 03-data-curation-v2.md         # Multi-platform corpus QA, relevance audit & channel expansion
    ├── 04-phase2-local-llm-eval.md    # Phase 2 local 3B LLM Best-of-N, triage & comment-spark analysis
    ├── 05-milestone1-ranker-v2.md     # Milestone 1 705-clip corpus scale, ephemeral ASR & Ranker v2 benchmark
    ├── 06-wave2-1800-corpus-and-weekly-pipeline.md  # Wave 2 1,811-clip scale, Ranker v2.1 & weekly harvest pipeline
    ├── 07-phase3-qlora-vs-zeroshot-benchmark.md     # Phase 3 1,734-clip ASR, Ranker v2.2 & QLoRA vs Zero-Shot eval
    └── 08-v2-0-frozen-qwen3-4b-probe.md             # Model v2.0 frozen Qwen3-4B probe breakthrough (60.3% CV / 76.1% blind)
```

---

## Interactive Demo (Local & GitHub Pages Ready)

Open [`docs/index.html`](docs/index.html) directly in any browser — or serve locally with `python3 -m http.server 8000` and visit `http://localhost:8000/docs/` (or enable GitHub Pages from the `/docs` folder).

* **100% client-side inference:** Runs the exact `ranker_v1.1` weights and OOF calibration curve in browser JavaScript with zero server uploads.
* **Video & subtitle checks:** Drop any `.mp4`/`.mov`/`.webm` to inspect duration bucket, 9:16 vertical resolution, and opening audio dead air (via Web Audio API), plus `.srt`/`.vtt` subtitles or pasted transcripts for live feature drivers, editorial guardrails, and A/B title comparison.

---

## Quick Start

```bash
# 1. Scan a long interview/podcast transcript (.clean.txt, .vtt, or .srt) in <0.2s on CPU
python3 scripts/scan_transcript.py path/to/episode.clean.txt --window 35 --top 10

# 2. Score and rank curated clip proposals (supports Markdown proposals, JSONL, folders, or CLI text)
python3 scripts/score_candidates.py --scouting-md path/to/proposals.md --log-prediction

# 3. A/B compare title/hook variants for the same clip before editing
python3 scripts/score_candidates.py --srt path/to/clip.srt --duration 40 --compare "TITLE A" "TITLE B"

# 4. Run the full Champion-vs-Challenger auto-improvement and metric-refresh loop
python3 scripts/auto_improve.py --collect-v2 --backfill-limit 15

# 5. Evaluate zero-shot generalization on unseen external creators
python3 scripts/evaluate_unseen.py

# 6. Phase 2 — Local Ollama Best-of-N hook rewriter & Stage-1.5 monetizable (>=60s) narrative triage
python3 scripts/hook_studio.py --mode rewrite --srt path/to/clip.srt --duration 45
python3 scripts/hook_studio.py --mode triage --transcript-file path/to/episode.clean.txt --window 70 --top-scan 5
python3 scripts/hook_studio.py --mode en-export --srt path/to/clip.srt --duration 45
```

---

## Methodological Principles

* **Zero data leakage:** Source-episode grouping (`GroupKFold`), source-disjoint temporal hold-out, and strictly inside-fold feature scaling/imputation.
* **Honest reporting:** Sample sizes, bootstrap 95% confidence intervals, rejected experiments (e.g., engagement-rate head, 32-feature overfitting), and collection rate limits are documented explicitly in `REPORTS/`.
* **Ethical, lightweight collection:** Public metadata and subtitles only (`--skip-download`), no authentication cookies or anti-bot bypasses, no third-party media redistribution, and automated zero-media disk audits.
