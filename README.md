# Clip ML Lab — The `Lume` Model Family & Rust Harness for Short-Form Video Intelligence

A local-first, leak-free machine learning ecosystem and **Rust-orchestrated CLI harness (`./lume`)** for **video discovery, pre-screening, ranking, hook drafting, post-edit auditing, comment engagement, and longitudinal tracking** of short-form video clips across TikTok and YouTube Shorts.

Built around a **1,987-clip multi-platform corpus** (`108+` public channels, `93.6%` transcribed via zero-retention ephemeral GPU Whisper, `100%` of mature clips embedded), a local SQLite telemetry engine, and strict Champion-vs-Challenger governance (**Lume Prova 1.0**) — with **zero raw media retained on disk**.

---

## The `Lume` Model Family ([`models/registry.json`](models/registry.json))

All models follow **`Lume <Archetype> <MAJOR>.<MINOR>`** (`lume-<archetype>-<MAJOR>.<MINOR>`, Brazilian *garimpo* / gemstone-craft semantics; legacy `prism-*` aliases are resolved automatically), unified behind the native Rust CLI **`./lume`** (`harness/Cargo.toml`):

| Model | Role & Symbolism | Architecture | Verified Performance (`Lume Prova 1.0`) | CLI / Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lume Farol 2.1** (`lume-farol-2.1`) | **Flagship viral & comment-spark predictor** — shines light ahead before editing (`0–100`, Tier A/B/C) | Hybrid Frozen `Qwen3-4B-Instruct-2507` (`PCA-16`) + `Stylometry-11` + `>=10×` transfer (`60%`) + `Core-8 Bateia` (`40%`) | **`63.64%`** 5-Fold CV (`>=60s: 68.21%`) · **EVQA `+0.3433`** · **`30.1×`** lift · **`80.17%`** blind (`>=60s: 86.00%`) | **`./lume score`** — **Champion** ([`score_v2_0.py`](scripts/score_v2_0.py)) |
| **Lume Bateia 1.2** (`lume-bateia-1.2`) | **Prospector's pan** — rejects obvious Tier C gravel in `<1 ms` on CPU | `Stylometry-11` comment-spark L2 Bradley–Terry + `2,368` transfer pairs | **`57.39%`** CV (`80.17%` blind) · **`79.3%`** live `1d` prospective (`EVQA +0.519`) | **`./lume sieve`** — **Active Filter** ([`score_candidates.py`](scripts/score_candidates.py)) |
| **Lume Quilate 1.0** (`lume-quilate-1.0`) | **Carat weigher** — head-to-head A-vs-B semantic tie-breaker | Zero-Shot position-debiased symmetric logit probability | **`60.0%`** blind `>=60s` · **`77.3%`** live `1d` prospective (`1.0-qlora` rejected & gated off) | **`./lume duel`** — **Active Tie-Breaker** ([`judge_v3.py`](scripts/judge_v3.py)) |
| **Lume Lapida 1.0** (`lume-lapida-1.0`) | **Facet-cutter** — grounded Best-of-N hook/title writer & EN-export advisor | Local Ollama `qwen2.5:3b` + hard factual-overlap anti-reward-hacking gate | **`92.0%`** factual-gate pass rate · **`0.0`** title-only score inflation | **`./lume hook`** — **Active Studio** ([`hook_studio.py`](scripts/hook_studio.py)) |
| **Lume Talhe 1.0** (`lume-talhe-1.0`) | **The cut & bevel** — audits rendered `.mp4` pacing, audio & UI safe zones before upload | Deterministic `ffprobe`/`ffmpeg` + NumPy (`~2s` CPU) + adaptive SQLite `edit_policy.json` + optional `--vision` VL | **`ρ=+0.634`** cuts/min vs views · **`ρ=+0.592`** score vs comments (`24/30` to `Talhe 1.1`) | **`./lume cut`** — **Active Critic** ([`analyze_edit.py`](scripts/analyze_edit.py)) |
| **Lume Faísca 1.0** (`lume-faisca-1.0`) | **Spark** — calm, ultra-natural PT-BR comment replies (3–5/day) + causal holdout | Ollama `gemma2:9b` + subtext prompt + hard grounding gates + Target Scorer + pairwise Quality Ranker | Target Scorer AUC **`0.766`** (PR-AUC `>=3`: `0.530` vs `0.379`) · Ranker owner OOF **`63.9%`** vs `38.9%` | **`./lume reply`** — **Draft Mode** ([`reply_studio.py`](scripts/reply_studio.py)) |
| **Lume Veio 1.0** (`lume-veio-1.0`) | **Mineral vein** — automated video discovery (new uploads, deep catalog, YouTube search) & peak moment miner | Zero-download `yt-dlp` sweep + UCB1 SQLite lane bandit + ephemeral auto-caption `Bateia` window miner | Configured privately via `.env` (`CLIP_ML_SOURCE_CHANNELS`, `CLIP_ML_SPEAKER_QUERY`) | **`./lume scout`** — **Active Discovery** ([`lume_veio.py`](scripts/lume_veio.py)) |
| **Lume Crivo 1.0 / Lume Lab** (`lume-crivo-1.0`, tool) | **Master's scrutiny & unified local hub** — Modelos & `Lume Prova` + fast Julgar + Números + Bancada | Stdlib Python server + Svelte 5 UI + Beta-shrinkage learned owner trust weights | `165` active judgments across `3` weight versions; local only, never posts | **`./lume lab [--lan]`** ([`judge_app.py`](scripts/judge_app.py)) |
| **Lume Prova 1.0** (`lume-prova-1.0`, tool) | **Assay / purity test** — contamination-locked 6-track benchmark & 8-gate promotion engine | 5-Fold CV + EVQA + ECE/Brier + Blind Temporal + Unseen Creators + Live `1d`/`1w` + Suite Audit | **`8/8`** promotion gates passing; SHA-256 dataset manifest | **`./lume prova`** ([`prism_bench.py`](scripts/prism_bench.py)) |

*Archived / Legacy:* `Lume Farol 2.0` (`models/v2_0_probe.json`, previous Champion) · `Lume Bateia 1.0` (`models/ranker_v1.json`) · `Lume Quilate 1.0-qlora` (rejected `r=16` QLoRA overfit branch).

---

## Key Engineering Highlights

* **Frozen LLM Probing Beat Naive QLoRA by `+27.3 pp` Blind and `~18×` Speed:** Fine-tuning `~30M` LoRA parameters (`r=16`) on `1,800` noisy pairs memorized specific clips (`81.8%` train vs `50.7%` unseen, `2.1 hours`). Freezing **`Qwen/Qwen3-4B-Instruct-2507`** (`O(N)` single forward pass per clip, `~7 min` for `1,716` clips) and fitting **35 L2-regularized weights** (`24` inside-fold PCA semantic directions + `11` comment-spark stylometry features) jumped blind temporal accuracy from `47.1%` → **`76.14%`** (`[67.1%, 85.2%]`) and 5-Fold GroupKFold to **`60.27%`** (`66.62%` `>=60s` with pure PCA-16 probe).
* **Strict Zero-Leakage Validation & `PrismBench 1.0` Governance:** Every model is benchmarked uniformly via [`scripts/prism_bench.py`](scripts/prism_bench.py) (`make bench`) across **6 contamination-locked tracks** (5-Fold Source-Episode GroupKFold, EVQA `0.6·SROCC + 0.4·PLCC`, ECE/Brier calibration, source-disjoint blind temporal hold-out with `id_overlap = 0, source_overlap = 0`, channel-disjoint unseen external creators, live prospective `1d`/`1w` pre-publication reality, and ecosystem health) with SHA-256 dataset manifests and **8 automated promotion gates** ([`REPORTS/prismbench-leaderboard.md`](REPORTS/prismbench-leaderboard.md)).
* **Frontier Research-Backed Roadmap & Automated CI:** External benchmark synthesis ([Report 10](REPORTS/10-frontier-benchmarks-and-lab-blueprint.md) — EVQA-SnapUGC, VideoPrism, MicroLens, KuaiRand, QVHighlights, Monolith, RewardBench 2, PMDC/SURE) directly shapes `Oracle 2.1`/`2.2`, `Cutter 1.1`, and `Judge 1.1`, while `make check` (`scripts/audit_repo.py` + `pytest`) and GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) enforce zero-media, registry integrity, sterilization, and unit tests on every push.
* **Diagnosed & Fixed Target Confounding:** Discovered that standard sublinear age-normalization ($\alpha = 0.65$) over-penalized mature TikTok posts (`Spearman(age, vpd) = -0.151`), inflating recent low-view clips by `2.6×`. Switching mature (`>=24h`) pairs to intra-bucket `log1p(views)` eliminated recency leakage and lifted held-out accuracy across every generation.
* **Monetizable `>=60s` Balance & Comment-Spark Modeling:** Curated corpus maintains `60.0%` `>=60s` representation with zero/negligible duration penalty, while pre-publication comment-spark features (`pop_culture_hits`, `comment_spark_proxy`, `binary_debate_marker`, `opinion_stance_hits`) drive strong comment correlation (`ρ = +0.276`).
* **Local SQLite Telemetry + `1d` / `1w` Prospective Calibration:** [`telemetry_db.py`](scripts/telemetry_db.py) (`data/clip_telemetry.db`) tracks daily view/comment growth curves (`clips`, `daily_metrics`, `predictions`, `edit_metrics`), while [`prediction_tracker.py`](scripts/prediction_tracker.py) grades pre-publication predictions at **1 day (`>=24h`)** and **1 week (`>=168h`)**, flagging high-surprise clips (`|error| >= 30 pct`) for `Prism Oracle 2.1` & `2.2`.
* **Causally Clean Comment Engagement (`Prism Reply`):** A dedicated `comments_telemetry.db` logs every reply with an exact T0 snapshot, 3×/day `intraday_metrics` lock `T+6h/24h/72h` deltas by interpolation (tolerant of missed slots), and stratified permuted-block randomization holds out `25%` of eligible clips. Reply features are kept out of `Prism Oracle` inputs; treatment labels only filter same-treatment training pairs or subtract the estimated lift `tau_hat` (no post-treatment bias).
* **Zero-Retention Ephemeral Pipeline:** Strict `--skip-download` metadata harvesting, in-RAM `ffmpeg` audio/frame decoding, immediate `finally:` deletion of `/tmp` audio, zero-retention acoustic delivery extraction, and automated `cleanup_media.py` audits guaranteeing `0` residual media files.

---

## Project Roadmap

| Milestone | Scope | Status |
| :--- | :--- | :--- |
| **Phase 1 — `Prism Sieve 1.0`** | Unified pre-publication stylometry (33 features), leak-free pairwise L2 ranker, OOF calibration, `<0.2s` CPU transcript scanner, static GitHub Pages demo | **Complete** ([Report 02](REPORTS/02-ranker-v1-benchmark.md)) |
| **Phase 2 — `Prism Quill 1.0`** | Local Ollama `qwen2.5:3b` Best-of-N hook studio, factual-overlap anti-reward-hacking gates, Stage-1.5 narrative & comment-spark triage, EN-export advisor | **Complete** ([Report 04](REPORTS/04-phase2-local-llm-eval.md)) |
| **Wave 1 & 2 — Corpus Scale & `Prism Sieve 1.2`** | Expanded corpus to **1,811 clips across 108 channels** (`60.0%` `>=60s`, `1,734` = `95.7%` GPU-transcribed), comment-spark stylometry, `2,368` transfer pairs (`57.36%` CV, `30.8×` Tier lift), automated harvest & SQLite telemetry | **Complete** ([Report 05](REPORTS/05-milestone1-ranker-v2.md), [Report 06](REPORTS/06-wave2-1800-corpus-and-weekly-pipeline.md)) |
| **Phase 3 & `Prism Oracle 2.0` + `Prism Cutter 1.0`** | Diagnosed `Prism Duel 1.0-qlora` overfitting, shipped **Prism Duel 1.0**, promoted **Prism Oracle 2.0** (`60.27%` CV / `76.14%` blind), wired zero-retention acoustic hooks, and shipped **Prism Cutter 1.0** post-edit QA critic | **Complete** ([Report 07](REPORTS/07-phase3-qlora-vs-zeroshot-benchmark.md), [Report 08](REPORTS/08-v2-0-frozen-qwen3-4b-probe.md)) |
| **`Prism Cutter 1.1` & `Prism Oracle 2.1`** *(~Dec 12–21)* | Data-driven `edit_policy.json` from `>=30` edit-tracked posts; retrain `Oracle` with acoustic delivery features, `>=10×` pairs, and `>=60` locked `1d`/`1w` prospective surprises | Scheduled (2×/week harvest active) |
| **`Prism Reply 1.0` → `1.1`** | Local grounded reply drafts + randomized reply-lift experiment (shipped, draft mode) → learned Best-of-N Reply Ranker after `~50–100` graded interventions | In progress |
| **`Prism Oracle 2.2`** *(~Jan 2–5)* | Full multimodal-lite ensemble (text + acoustics + vision) + optional cloud GPU bake-off comparing a larger backbone (`Qwen3.5-9B` / `Qwen4-35B-A3B`) against local `Qwen3-4B` | Planned |

---

## Repository Structure

```text
clip-ml-lab/
├── AGENTS.md                          # Concise context & operating invariants for autonomous agents
├── README.md                          # Project overview, Prism family benchmarks, and quick start
├── ARCHITECTURE.md                    # Data schemas, normalization, validation protocol, and guardrails
├── Makefile                           # Standardized lab commands (make check, make bench, make lab, make clean)
├── lume                               # Unified Rust CLI Harness launcher (auto-builds harness/target/release/lume)
├── harness/                           # Rust control-plane crate (Cargo.toml + src/main.rs)
├── lab                                # Shortcut to Lume Lab web hub (#/modelos)
├── judge                              # Shortcut to Lume Crivo judging view (#/julgar)
├── pyproject.toml                     # Package metadata, pytest & ruff configuration
├── .github/workflows/ci.yml           # Automated GitHub Actions CI (repo hygiene audit + pytest suite)
├── .env.example                       # Template for local private archive/profile paths (.env is gitignored)
├── docs/
│   ├── index.html                     # Static GitHub Pages / local interactive web demo (video + SRT analyzer)
│   └── AGENT-INTEGRATION.md           # Full multi-agent workflow, SQLite telemetry & 1d/1w tracking playbook
├── scripts/
│   ├── storage_guard.py               # Disk/RAM safety gates and ephemeral /tmp directory manager
│   ├── cleanup_media.py               # Zero-residual media scanner and cleanup audit
│   ├── stylometry.py                  # Unified pre-publication hook, pacing, readability & comment-spark extractor
│   ├── ingest_own_channel.py          # Read-only primary channel ingestion pipeline
│   ├── refresh_own_tiktok_metrics.py  # Public metadata metric refresh (--skip-download, zero cookies)
│   ├── collect_viral_public.py        # Stratified within-channel PT-BR Shorts collector
│   ├── collect_viral_en_public.py     # Separate EN viral Shorts reference collector
│   ├── collect_tiktok_public.py       # Public TikTok metadata collector (38 verified active handles)
│   ├── transcribe_ephemeral.py        # Zero-retention GPU faster-whisper ASR + in-RAM acoustic hook extractor
│   ├── refresh_stylometry.py          # In-place stylometry & comment-spark feature recomputation
│   ├── scan_transcript.py             # <0.2s CPU sliding-window scanner for 1–3h transcripts
│   ├── score_candidates.py            # Prism Sieve 1.2 fast CPU scorer (Markdown proposals, SRT, A/B titles)
│   ├── score_v2_0.py                  # Prism Oracle 2.0 Champion scorer (~0.25s/clip GPU) + 1d/1w logging
│   ├── judge_v3.py                    # Prism Duel 1.0 symmetric logit A/B tie-breaker
│   ├── hook_studio.py                 # Prism Quill 1.0 local Ollama hook rewriter, triage & EN-export advisor
│   ├── analyze_edit.py                # Prism Cutter 1.0 post-edit .mp4 critic & adaptive edit_policy learner
│   ├── prediction_tracker.py          # 1-day (24h) & 1-week (168h) predicted-vs-actual calibration tracker
│   ├── telemetry_db.py                # SQLite daily + 3x/day intraday metrics, predictions & edit_metrics DB manager
│   ├── public_metrics.py              # Stdlib-only yt-dlp public metrics/comments fetchers (headless host friendly)
│   ├── comments_db.py                 # Prism Reply comments DB, randomized experiment, T0/T+h outcomes & tau_hat
│   ├── reply_studio.py                # Prism Reply 1.0 daily queue + grounded natural PT-BR reply drafts & gates
│   ├── analyze_comments.py            # Step-1 comment analyzer, "what gets replies" report & style-anchor miner
│   ├── reply_target.py                # Prism Reply Target Scorer features & stdlib scoring (which comments to answer)
│   ├── train_reply_target.py          # Target Scorer trainer: clip-grouped CV, decision-time gate, queue bar
│   ├── train_reply_ranker.py          # Learned Best-of-N Reply Quality Ranker (within-video engagement + owner judgments)
│   ├── harvest_external_comments.py   # Weekly public YouTube Shorts comment + creator-reply harvest
│   ├── judge_app.py                   # Prism Judge local web app (./judge; builds UI, auto-refills pool; --lan for phone)
│   ├── judge_pool.py                  # Prism Judge pool builder (reply pairs via Prism Reply, comments, blind clip pairs)
│   ├── judge_db.py                    # Prism Judge serving, append-only judgments, stats & weighted group-folded export
│   ├── judge_weights.py               # Learned, versioned trust weights of the owner's judgments vs real outcomes
│   ├── judge_feedback.py              # "Nenhuma presta" reasons + rewrites -> feedback block for the next reply batch
│   ├── weekly_harvest.py              # Automated harvest, ephemeral ASR, SQLite sync & edit policy update
│   ├── train_ranker_v1.py             # Prism Sieve 1.0 trainer & OOF calibrator
│   ├── train_ranker_v2.py             # Prism Sieve 1.2 comment-spark + transfer trainer
│   ├── build_phase3_dataset.py        # Leak-free source-disjoint & channel-disjoint pairwise builder
│   ├── train_phase3_qlora.py          # Local 4-bit NF4 QLoRA trainer & symmetric logit evaluator
│   ├── train_v2_embedding_probe.py    # Prism Oracle 2.0 frozen Qwen3-4B embedding probe & ensemble trainer
│   ├── evaluate_unseen.py             # Blind zero-shot evaluation on external unseen creators
│   ├── benchmark_phase2.py            # Reproducible local Prism Quill 1.0 latency & factual-anchoring benchmark
│   ├── prism_bench.py                 # PrismBench 1.0 unified 6-track benchmark & 8-gate promotion engine
│   ├── audit_repo.py                  # Automated CI repo audit (registry schema, zero-media, sterilization, leak check)
│   └── auto_improve.py                # Champion-vs-Challenger continuous retraining & tracking loop
├── models/
│   ├── registry.json                  # Authoritative Prism model family registry
│   ├── prismbench_leaderboard.json    # Machine-readable PrismBench 1.0 multi-track leaderboard & gate verdicts
│   ├── edit_policy.json               # Living Prism Cutter post-edit QA thresholds
│   ├── judge_tasks.json               # Prism Judge task/format/action registry (priors, selection, reasons)
│   ├── reply_target_scorer.json       # Prism Reply Target Scorer weights + CV metrics (no comment text)
│   ├── reply_ranker.json              # Prism Reply Quality Ranker weights + CV metrics (no comment text)
│   ├── v2_0_probe.json                # Prism Oracle 2.0 Champion artifact (Qwen3-4B PCA-24 + Stylometry-11)
│   ├── v2_0_eval.json                 # Full Prism Oracle 2.0 CV, blind hold-out & unseen-channel metrics
│   ├── ranker_v2.json                 # Prism Sieve 1.2 artifact
│   ├── ranker_v2_eval.json            # Prism Sieve 1.2 benchmark metrics
│   ├── ranker_v1.json                 # Prism Sieve 1.0 legacy baseline (5.7 KB)
│   ├── ranker_v1_eval.json            # Prism Sieve 1.0 benchmark metrics
│   └── phase3_qlora_eval.json         # Prism Duel 1.0 vs. Prism Duel 1.0-qlora blind benchmark
├── web/                               # Prism Judge Svelte 5 + Vite UI (npm run build -> web/dist, served by judge_app.py)
├── tests/
│   ├── test_prism_bench.py            # PrismBench 1.0 metrics, leakage guard, calibration & promotion-gate tests
│   ├── test_prism_core.py             # Stylometry, Prism Cutter critic, SQLite telemetry & repo audit tests
│   ├── test_prism_judge.py            # Prism Judge weighting / serving / feedback tests (synthetic data)
│   ├── test_prism_reply.py            # Prism Reply unit tests (python3 -m unittest discover -s tests)
│   └── fixtures/synthetic_own_comments.jsonl  # Synthetic (invented) own-comment staging example
└── REPORTS/
    ├── 01-kickoff-dataset.md          # Initial dataset audit and exploratory stylometry findings
    ├── 02-ranker-v1-benchmark.md      # Target confounding fix & Prism Sieve 1.0 benchmark
    ├── 03-data-curation-v2.md         # Multi-platform corpus QA, relevance audit & channel expansion
    ├── 04-phase2-local-llm-eval.md    # Prism Quill 1.0 local 3B LLM Best-of-N & comment-spark triage
    ├── 05-milestone1-ranker-v2.md     # Comment-spark stylometry, ephemeral ASR & Ranker v2 benchmark
    ├── 06-wave2-1800-corpus-and-weekly-pipeline.md  # Wave 2 1,811-clip scale & automated harvest pipeline
    ├── 07-phase3-qlora-vs-zeroshot-benchmark.md     # 1,734-clip GPU ASR & Prism Duel 1.0 vs QLoRA overfit eval
    ├── 08-v2-0-frozen-qwen3-4b-probe.md             # Prism Oracle 2.0 breakthrough (60.3% CV / 76.1% blind)
    ├── 09-prism-judge.md                            # Prism Judge: human-in-the-loop judging with learned trust
    ├── 10-frontier-benchmarks-and-lab-blueprint.md  # External SOTA benchmark synthesis & frontier-lab blueprint
    └── prismbench-leaderboard.md                    # Auto-generated PrismBench 1.0 multi-track leaderboard
```

---

## Lume Lab & Lume Crivo — Unified Local Control Center

```bash
./lume lab         # http://127.0.0.1:8765/#/modelos (Família Lume & Lume Prova hub, opens browser)
./lume judge       # http://127.0.0.1:8765/#/julgar  (jumps straight into Lume Crivo judging)
./lume lab --lan   # also reachable from your phone on the same Wi-Fi (link + QR in Números)
```

One local web app hosts the whole lab (**Modelos & Lume Prova** across all `Lume` models with an in-browser **Rodar Lume Prova** trigger, **Julgar** for fast human-in-the-loop labeling, **Números** for learned trust weights & QR code, and **Bancada** for interactive clip/SRT testing). `./lab` and `./judge` remain as convenient root aliases.

* **Tasks** ([`models/judge_tasks.json`](models/judge_tasks.json)): reply A vs B on the same comment (5-point scale + *nenhuma presta* with reasons, *não responderia*, *reescrever* → gold SFT example, *pular*), "worth replying?" (sim / talvez / não, swipe on phones), and blind clip A vs B (known-outcome pairs + scout candidates graded later). New tasks are a registry entry + a small renderer.
* **Data quality:** randomized sides, ~5% swapped repeats (self-consistency, position bias), visible-time latency with fast-answer down-weighting, active selection of model-uncertain / disagreeing items, and format experiments compared in the stats page.
* **Learned trust:** the owner's labels are not ground truth. [`judge_weights.py`](scripts/judge_weights.py) re-estimates a per-task / per-confidence weight from agreement with real outcomes (views, viewer replies, posted-reply thread outcomes) with Beta shrinkage from priors (replies 1.0, worth 0.7, clips 0.3), versioned with n / accuracy / CI. Exports carry the weight and a group fold for held-out honesty. Details: [Report 09](REPORTS/09-prism-judge.md).
* **Feedback loop:** rejection reasons and rewrites feed the next Prism Reply draft batch ([`judge_feedback.py`](scripts/judge_feedback.py)).
* **Private:** binds `127.0.0.1` by default, never posts anywhere, comments are read-only from `comments_telemetry.db`; judgments live in `clip_telemetry.db`. Never deploy it to a public host.
* **Bancada:** the old Phase-1 demo, redesigned and scored by the real Prism Sieve 1.2 code path (video stays in the browser).

## Interactive Web Demo (Frozen Phase 1, GitHub Pages)

The maintained version of this demo is the *Bancada* section of Prism Judge. Open [`docs/index.html`](docs/index.html) directly in any browser — or serve locally with `python3 -m http.server 8000` and visit `http://localhost:8000/docs/` (or enable GitHub Pages from the `/docs` folder).

* **100% client-side inference:** Runs browser JavaScript scoring with zero server uploads.
* **Video & subtitle checks:** Drop any `.mp4`/`.mov`/`.webm` to inspect duration bucket, 9:16 vertical resolution, and opening audio dead air (Web Audio API), plus `.srt`/`.vtt` subtitles or pasted transcripts for live feature drivers and A/B title comparison.

---

## Quick Start

```bash
# 1. Pre-scan a 1–3h transcript in <0.2s on CPU (both <60s discovery & >=60s monetizable)
python3 scripts/scan_transcript.py path/to/episode.clean.txt --window 40 --top 8
python3 scripts/scan_transcript.py path/to/episode.clean.txt --window 70 --top 8

# 2. Prism Sieve 1.2 — Fast CPU Tier C pre-filter on scouting proposals
python3 scripts/score_candidates.py --model models/ranker_v2.json --scouting-md path/to/proposals.md

# 3. Prism Oracle 2.0 — Champion pre-edit scorer (~0.25s GPU) + mandatory 1d/1w prediction log
.venv/bin/python scripts/score_v2_0.py \
  --clip-id "post-178-slug" --title "FINAL TITLE" \
  --transcript-file path/to/clip.txt --duration 68 --log-prediction

# 4. Prism Duel 1.0 — Symmetric A/B semantic tie-breaker on close calls
.venv/bin/python scripts/judge_v3.py \
  --title "TITLE A" --transcript "SPEECH A..." --duration 68 \
  --title-b "TITLE B" --transcript-b "SPEECH B..." --duration-b 72

# 5. Prism Quill 1.0 — Grounded title/hook rewriter & Stage-1.5 narrative triage
python3 scripts/hook_studio.py --mode rewrite --srt path/to/clip.srt --duration 68
python3 scripts/hook_studio.py --mode triage --transcript-file path/to/episode.clean.txt --window 70 --top-scan 5

# 6. Prism Cutter 1.0 — Post-edit .mp4 QA critic (before upload/deletion) & adaptive edit policy
python3 scripts/analyze_edit.py path/to/rendered.mp4 --clip-id "post-178-slug" --log-db
python3 scripts/analyze_edit.py --learn-policy

# 7. Daily SQLite telemetry snapshot & 1d/1w calibration grading (~15s, 0 LLM tokens)
python3 scripts/telemetry_db.py --daily-snapshot

# 8. 3x/day intraday snapshot (clips <=7d) + Prism Reply checkpoint locking (idempotent per slot)
python3 scripts/telemetry_db.py --intraday-snapshot

# 9. Prism Reply 1.0 — import own comments, build today's queue with drafts, log each posted reply
python3 scripts/comments_db.py --import-own data/staging/own_comments_2026-12-05.jsonl
python3 scripts/reply_studio.py --queue --generate
python3 scripts/comments_db.py --log-reply --clip-id "post-178-slug" --target-comment-id "<cid>" \
  --reply-text "onde ele fala isso no vídeo?" --style-tag concrete_question --draft-id "<did>"
python3 scripts/comments_db.py --lift-report

# 10. Unified Rust Harness (`./lume`) — status, discovery, Lume Prova, self-improve & CI
./lume status           # instant overview of Champion, Lume Prova gates & environment
./lume scout --mine-top 3   # Lume Veio 1.0: sweep channels + search + ephemeral caption mining
./lume prova            # Lume Prova 1.0: 6-track benchmark & 8 automated promotion gates
./lume self-improve     # full gate-protected continuous improvement cycle
make check              # audit_repo.py + pytest -q + cargo test
```

---

## Methodological Principles

* **Zero data leakage:** Source-episode grouping (`GroupKFold`), untouched source-disjoint temporal hold-out, channel-disjoint unseen creators, and strictly inside-fold PCA/scaling/imputation.
* **Honest reporting:** Sample sizes, bootstrap 95% confidence intervals, Brier calibration, and rejected experiments (e.g., engagement-rate head, 32-feature overfitting, `r=16` QLoRA memorization) are documented transparently in `REPORTS/`.
* **Ethical, zero-media collection:** Public metadata (`--skip-download`) and ephemeral local `/tmp` audio decoding only — no authentication cookies, no anti-bot bypasses, no third-party media redistribution, and automated `cleanup_media.py` disk audits.
