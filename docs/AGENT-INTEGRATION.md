# Agent Integration, Prediction Tracking & Continuous Evolution Playbook

**Single source of truth for any autonomous clip-production or scouting agent integrating with Clip ML Lab.**

Read this document first before running commands. All local paths (`CLIP_ML_ARCHIVE_DIR`, `CLIP_ML_TIKTOK_PROFILE_URL`, etc.) are configured privately in `.env` (gitignored; see `.env.example`).

---

## 1. The `Prism` Model Family & Production Registry (`models/registry.json`)

All models share the **`Prism`** family using **`Prism <Archetype> <MAJOR>.<MINOR>`** (machine ID: `prism-<archetype>-<MAJOR>.<MINOR>`, no `"v"` prefix). Each archetype name encodes its exact role in the pipeline; always check `models/registry.json` for live status.

| Model Name (Machine ID) | Symbolism / Role | Script / Artifact | Current Verified Status |
| :--- | :--- | :--- | :--- |
| **Prism Oracle 2.0** (`prism-oracle-2.0`) | **Flagship viral & comment-spark predictor** (`0–100`, Tier A/B/C) | `.venv/bin/python scripts/score_v2_0.py` (`models/v2_0_probe.json`) | **Active Champion** (`60.27%` CV, **`76.14%`** blind temporal, `54.0%` unseen, `~0.25s` GPU) |
| **Prism Sieve 1.2** (`prism-sieve-1.2`) | Fast CPU coarse filter that **sifts out Tier C noise** in `<1 ms` | `python3 scripts/score_candidates.py --model models/ranker_v2.json` | **Active Fast Filter** (`57.36%` CV, `30.8×` Tier A/B vs. Tier C view lift) |
| **Prism Duel 1.0** (`prism-duel-1.0`) | Head-to-head **A-vs-B semantic tie-breaker** (zero-shot symmetric logit) | `.venv/bin/python scripts/judge_v3.py` | **Active Tie-Breaker** (`60.0%` blind `>=60s`; `prism-duel-1.0-qlora` gated off) |
| **Prism Quill 1.0** (`prism-quill-1.0`) | Grounded **hook & title writer**, Stage-1.5 triage & EN-export advisor | `python3 scripts/hook_studio.py` (local Ollama `qwen2.5:3b`) | **Active Studio** (`92%` factual-overlap gate pass rate) |
| **Prism Cutter 1.0** (`prism-cutter-1.0`) | Post-edit **film critic & adaptive edit policy** for rendered `.mp4` files | `python3 scripts/analyze_edit.py` (`models/edit_policy.json`) | **Active Post-Edit Critic** (`~2s` CPU `ffmpeg`+NumPy; optional `--vision` VL mode) |
| **Episode Scanner** | Fast `<0.2s` CPU sliding-window transcript pre-scanner | `python3 scripts/scan_transcript.py` | **Active** (`--window 40` and `--window 70`) |
| **SQLite Telemetry & `1d`/`1w` Tracker** | Daily view/comment curves, `edit_metrics`, and `1d`/`1w` calibration | `scripts/telemetry_db.py` (`data/clip_telemetry.db`) + `scripts/prediction_tracker.py` | **Active — Mandatory for `Oracle 2.1` / `2.2` / `Cutter 1.1`** |

> **Why `prism-duel-1.0-qlora` is NOT default:** On blind evaluation ([REPORTS/07-phase3-qlora-vs-zeroshot-benchmark.md](../REPORTS/07-phase3-qlora-vs-zeroshot-benchmark.md)), `r=16` LoRA overfit noisy `3.2×` external pairs (`train 81.8%` vs. `val 50.7%`). Do **not** pass `--use-adapter` to `judge_v3.py` in production.

---

## 2. Recommended Multi-Agent Editorial Organization (1 Editor + 2 Scouts)

For a multi-agent workflow (one high-reasoning **Editor-in-Chief** agent coordinating two lightweight **Scout** subagents) producing **6–9 clips/day**:

### Step 0 — Source Discovery & Daily Episode Mix (Beyond Podcasts)
Do **not** source exclusively from podcasts. Have **Scout #1 (Radar Scout)** run a fast sweep (`yt-dlp --flat-playlist --skip-download`, checking `USED-WINDOWS.txt`) across three content lanes and present a compact 6–8 video **Source Menu** to the Editor-in-Chief:

1. **Timely News, Lives & Reactions (~40%):** Recent uploads, livestreams, and commentary on trending political/economic/cultural controversies (highest comment-spark velocity).
2. **Personal, Informal & Deep Catalog (~35%):** Q&As, casual livestreams, older high-energy talks, humorous or pop-culture remarks (historically the strongest viral outliers).
3. **Debates & External Podcast Appearances (~25%):** Guest interviews, panels, and debate exchanges (high conversational energy + visual variety).

The **Editor-in-Chief** picks **2–3 diverse sources** for the day so daily uploads vary visually and topically rather than repeating one studio background.

### Step 1 — Specialized Parallel Clip Extraction
After `scan_transcript.py` pre-scores the chosen sources (`<0.2s` CPU, 0 LLM tokens), specialize the two lightweight scouts:
* **Scout #1 (`<60s` Viral & Comment-Spark Scout):** Mines punchy 20–55s takes, irony, pop-culture anchors, and relatable remarks from the top `--window 40` hits.
* **Scout #2 (`>=60s` Monetizable Narrative Scout):** Mines self-contained 60–95s arcs (clear 0–5s thesis → concrete everyday example → clean closing payoff) from the top `--window 70` hits.

### Step 2 — Automated Pre-Filter Before Editor Review
Run **Ranker v2.2** on the scouts' combined `proposals.md` **before** waking the Editor-in-Chief:
* Auto-reject or bounce **Tier C (`<40`)** proposals back to the scouts for a tighter `0–3s` opening cut.
* Pass only **Tier A / Tier B finalists (`8–12` cuts)** to the Editor-in-Chief.

### Step 3 — Editor-in-Chief Final Daily Slate Rules
* **Daily volume ceiling:** Target **6–9 clips/day** (avoid exceeding 9/day to prevent self-cannibalization in feed distribution and noisy ML labels).
* **Format & source diversity:** Maintain **~40–50% monetizable `>=60s`** clips; publish at most **2–3 clips from the same source video per day**, staggered across morning, afternoon, and evening.
* **Mandatory pre-publication logging:** Log every selected clip via `prediction_tracker.py --log` (both `ranker_v2.2` and `judge_v3.py`) **before publishing** so the twice-weekly calibration loop tracks `1d` (`24h`) and `1w` (`168h`) real outcomes automatically.

---

## 3. Standard 4-Stage Clip Production Commands (Copy-Paste)

Run all commands from the `clip-ml-lab` repository root.

### Stage 0 — Pre-Scan Raw Long Episode (`<60s` + Monetizable `>=60s`)
Always run **both** window lengths so the channel maintains a healthy mix of fast discovery clips (`<60s`) and monetizable clips (`>=60s`):

```bash
# 1. Punchy discovery windows (<60s)
python3 scripts/scan_transcript.py path/to/episode.clean.txt \
  --window 40 --top 8 --used-windows path/to/USED-WINDOWS.txt

# 2. Monetizable long-short windows (>=60s)
python3 scripts/scan_transcript.py path/to/episode.clean.txt \
  --window 70 --top 8 --used-windows path/to/USED-WINDOWS.txt

# 3. Optional Stage-1.5 local LLM narrative & comment-spark triage (requires local Ollama)
python3 scripts/hook_studio.py --mode triage \
  --transcript-file path/to/episode.clean.txt --window 70 --top-scan 5
```

### Stage 1 — Pre-Edit Quality Gate (Kill or Re-Cut Tier C Before Rendering)
Score all proposed cuts with **Ranker v2.2** before investing editing/rendering time:

```bash
python3 scripts/score_candidates.py \
  --model models/ranker_v2.json \
  --scouting-md path/to/proposals.md
```

**Editorial decision rules:**
* **Tier A (`>=70`) / Tier B (`40–69`):** Proceed to editing.
* **Tier C (`<40`):** **Do not render as-is.** Either drop the cut, trim opening verbal filler/dead air (`0–3s`), or move the start timestamp to a stronger personal-stance, pop-culture, everyday-anchor, or binary-debate moment.
* **Monetizable balance rule:** Do **not** optimize exclusively for 15–25s clips. Preserve strong `>=60s` output; Ranker v2.2 evaluates `<60s` and `>=60s` clips without penalizing length.

### Stage 2 — Semantic Tie-Breaker & Packaging (Optional on Close Calls)
When choosing between two strong cuts or two hook/title angles:

```bash
# Direct symmetric A/B comparison (position-debiased probability, ~0.3s on GPU)
.venv/bin/python scripts/judge_v3.py \
  --title "CANDIDATE A TITLE" --transcript "SPOKEN TRANSCRIPT A..." --duration 68 \
  --title-b "CANDIDATE B TITLE" --transcript-b "SPOKEN TRANSCRIPT B..." --duration-b 72

# Grounded title/hook rewrites (blocks clickbait with factual-overlap gate)
python3 scripts/hook_studio.py --mode rewrite --srt path/to/clip.srt --duration 68

# A/B compare title variants with Ranker v2.2
python3 scripts/score_candidates.py --model models/ranker_v2.json \
  --srt path/to/clip.srt --duration 68 --compare "TITLE A" "TITLE B"
```

### Stage 3 — MANDATORY Data-Gathering Protocol (Per-Clip + Daily SQLite Telemetry)
To ensure **`v2.1`** and **`v2.2`** have clean growth trajectories (`1d → 3d → 7d → 30d`), source-lane attribution, and prospective predicted-vs-actual labels, the production agent MUST follow these three checkpoints:

**CRITICAL ID RULE:** Use the exact `folder` / `clip_id` name that will exist in the production archive so automatic matching across `own_channel.jsonl`, `prediction_calibration_log.jsonl`, and `data/clip_telemetry.db` succeeds 100%.

#### Checkpoint A — Before Publishing Each Selected Clip (Log Pre-Publication Predictions)
```bash
# 1. Score AND log automatically with Prism Oracle 2.0 (~0.25s GPU)
.venv/bin/python scripts/score_v2_0.py \
  --clip-id "post-178-example-slug" \
  --title "FINAL PUBLISHED TITLE" \
  --transcript-file path/to/clip.txt \
  --duration 68.0 \
  --log-prediction

# 2. Also log Prism Sieve 1.2 for head-to-head prospective grading (optional, recommended)
python3 scripts/prediction_tracker.py --log \
  --clip-id "post-178-example-slug" \
  --folder "post-178-example-slug" \
  --model-version "prism-sieve-1.2" \
  --score 76.4 \
  --tier A \
  --title "FINAL PUBLISHED TITLE" \
  --duration 68.0
```

#### Checkpoint A2 — After Rendering `.mp4` & BEFORE Uploading/Deleting (`Prism Cutter 1.0` Post-Edit QA!)
**Run right after rendering the final `.mp4` (and BEFORE it gets deleted post-upload)** so the editing agent catches technical/pacing flaws and logs `edit_metrics` permanently into SQLite:
```bash
# Fast deterministic audio + visual + safe-zone critic (~2s CPU, 0 temp files)
python3 scripts/analyze_edit.py path/to/rendered_clip.mp4 \
  --clip-id "post-178-example-slug" --log-db

# Optional Layer-2 multimodal visual critique (framing, captions, scroll-stop via Qwen3.5-4B VL)
.venv/bin/python scripts/analyze_edit.py path/to/rendered_clip.mp4 \
  --clip-id "post-178-example-slug" --log-db --vision
```
* **`edit_status == FAIL` (or high-impact `WARN`):** Apply the machine-readable `edit_actions` (e.g., `trim_opening_silence`, `boost_audio_loudness`, `insert_visual_change` at exact `at_sec`, `raise_captions_above_bottom_ui`), re-render, and re-run `--log-db` so the final posted edit's metrics are stored.
* **Adaptive editing policy (`models/edit_policy.json`):** The editing agent should read `models/edit_policy.json` before cutting/rendering. Once `>= 30` edit-tracked clips mature (`>= 24h`), `python3 scripts/analyze_edit.py --learn-policy` (also run automatically in `weekly_harvest.py`) updates thresholds empirically into **Prism Cutter 1.1** from real channel views & comments.

#### Checkpoint B — Right After Publishing Each Clip (Tag Source Lane & Remote ID in SQLite)
Record the published platform ID/URL and which content lane the clip came from (`timely_news`, `personal_catalog`, or `debate_podcast`):
```bash
python3 scripts/telemetry_db.py --link-post \
  --clip-id "post-178-example-slug" \
  --remote-id "7591234567890123456" \
  --remote-url "https://www.tiktok.com/@handle/video/7591234567890123456" \
  --source-lane "personal_catalog" \
  --source-group "episode-2026-12-04" \
  --title "FINAL PUBLISHED TITLE" \
  --duration 68.0
```

#### Checkpoint C — Once Per Day (Capture Daily Views/Comments Curve in SQLite)
Run once every 24h (zero LLM tokens, `--skip-download`, ~15s) to log that day's exact views, likes, comments, and shares for every active clip into `data/clip_telemetry.db` AND lock any `1d` (`>=24h`) or `1w` (`>=168h`) prediction grades:
```bash
python3 scripts/telemetry_db.py --daily-snapshot
```

**SQLite Schema (`data/clip_telemetry.db`, local & gitignored):**
* `clips` — `clip_id`, `folder`, `remote_id`, `remote_url`, `source_group`, `source_lane`, `title`, `duration_sec`, `duration_bucket`, `published_at`, `comment_spark_proxy`, acoustic hook fields.
* `daily_metrics` — `(clip_id, observed_date)` primary key with `age_hours`, `views`, `likes`, `comments`, `shares`, `saves`, `avg_watch_sec`, `completion_pct`, `new_followers` (enables full Day-1 vs Day-3 vs Day-7 growth-curve analysis).
* `predictions` — `(clip_id, model_version)` primary key with `predicted_score_0_100`, `predicted_tier`, locked `d1_*` / `w1_*` actuals, residual errors (`d1_error_pct`, `w1_error_pct`), and `growth_1d_to_1w`.
* `edit_metrics` — `clip_id` primary key storing post-edit audio (`first_speech_delay_sec`, `overall_rms_db`, `longest_mid_silence_sec`, `clipping_ratio`), visual pacing (`visual_changes_per_min`, `longest_static_shot_sec`, `opening_3s_visual_motion`), TikTok UI safe-zone collision risks, `edit_score_0_100`, `edit_status`, and optional VL `vision_feedback_json`.

*(Note: Keep this playbook updated in sync on every future model or pipeline change.)*

---

## 4. Automated Twice-Weekly Maintenance & `1d`/`1w` Grading Cycle

Runs **2×/week** (every 3.5 days via scheduled agent task, or runnable manually anytime):

```bash
# 1. Pre-flight disk/RAM check (abort if / < 5 GB or /tmp < 1 GB)
python3 scripts/storage_guard.py

# 2. Twice-weekly own-channel behavior snapshot + external harvest + GPU ephemeral ASR & acoustics
python3 scripts/weekly_harvest.py \
  --yt-pt-max-new 80 --yt-en-max-new 45 --tiktok-max-per-channel 28 \
  --asr-limit-pt 70 --asr-limit-tt 70 --asr-limit-en 40

# 3. Grade all logged pre-publication predictions at 1-day (>=24h) and 1-week (>=168h)
python3 scripts/prediction_tracker.py --grade

# 4. Enforce zero residual media files on disk and /tmp
python3 scripts/cleanup_media.py
```

### What Gets Tracked Automatically (All Local, Gitignored)
| File | What It Tracks |
| :--- | :--- |
| `data/own_channel.jsonl` | Full primary channel archive + historical TikTok views, likes, comments, shares (`metrics_history`) |
| `data/own_channel_weekly_snapshots.jsonl` | Longitudinal cohort stats (median/mean views, comments, `>=1K` hit rate split by `<60s` vs. `>=60s`) |
| `data/prediction_calibration_log.jsonl` | Every logged pre-publication prediction paired with locked **`1d` (`>=24h`)** and **`1w` (`>=168h`)** actual outcomes + `growth_1d_to_1w` + `error_pct` |
| `REPORTS/prediction_calibration_summary.json` | Live `1d` & `1w` Spearman rank correlation, MAE, Tier A/B/C actual hit rates, and **`top_surprises_for_retraining`** (`\|error_pct\| >= 30`) |
| `data/viral_public.jsonl`, `data/viral_tiktok_public.jsonl`, `data/viral_en_public.jsonl` | Multi-platform external benchmark corpus (`1,811+` clips across `108+` channels, `95.7%` transcribed, plus zero-retention `acoustics` on all new harvests) |
| `data/qwen3_4b_embeddings.npz` | Local cache of frozen 2,560-dim `Qwen3-4B-Instruct-2507` hidden embeddings (reused across retraining runs in seconds) |
| `REPORTS/weekly_harvest_log.jsonl` | Audit log of every harvest run (net new clips, ASR count, disk space, cleanup audit) |

---

## 5. Reference Reports Index (`REPORTS/`)

Any agent auditing history, baselines, or rejected experiments should read:

* [REPORTS/01-kickoff-dataset.md](../REPORTS/01-kickoff-dataset.md) — Initial dataset audit & exploratory stylometry findings.
* [REPORTS/02-ranker-v1-benchmark.md](../REPORTS/02-ranker-v1-benchmark.md) — Target confounding discovery (`age_days` bug fix) & Phase 1 benchmark.
* [REPORTS/03-data-curation-v2.md](../REPORTS/03-data-curation-v2.md) — Relevance QA, noise pruning & channel expansion methodology.
* [REPORTS/04-phase2-local-llm-eval.md](../REPORTS/04-phase2-local-llm-eval.md) — Phase 2 local 3B LLM Hook Studio, anti-reward-hacking factual gates & comment-spark triage.
* [REPORTS/05-milestone1-ranker-v2.md](../REPORTS/05-milestone1-ranker-v2.md) — Comment-spark stylometry (`opinion_stance_hits`, `binary_debate_marker`, `comment_spark_proxy`), ephemeral Whisper ASR & Ranker v2 benchmark.
* [REPORTS/06-wave2-1800-corpus-and-weekly-pipeline.md](../REPORTS/06-wave2-1800-corpus-and-weekly-pipeline.md) — Wave 2 `1,811`-clip corpus scale (`60%` `>=60s`) & weekly harvest pipeline.
* [REPORTS/07-phase3-qlora-vs-zeroshot-benchmark.md](../REPORTS/07-phase3-qlora-vs-zeroshot-benchmark.md) — Full `1,734`-clip GPU ASR, Ranker v2.2 (`57.36%` CV), QLoRA v1 overfitting diagnosis, and Zero-Shot Symmetric Logit Judge benchmark.
* [REPORTS/08-v2-0-frozen-qwen3-4b-probe.md](../REPORTS/08-v2-0-frozen-qwen3-4b-probe.md) — **Model `v2.0` Champion breakthrough** (`60.27%` CV, `76.14%` blind temporal, `54.0%–55.3%` unseen creators, `0.25s/clip` GPU inference) and why frozen LLM probing beat 30M-parameter QLoRA by `+27.3 pp` and `18×` speed.

---

## 6. Non-Negotiable Safety & Scientific Invariants

1. **Strictly read-only toward external clip archives:** Never modify, rename, or delete files inside `CLIP_ML_ARCHIVE_DIR`.
2. **Zero retained media files:** Never leave `.mp4`, `.mov`, `.mkv`, `.webm`, `.mp3`, `.m4a`, `.wav`, or `.opus` inside this repository or `/tmp/clip-ml-tmp/`. Always verify `cleanup_media.py` returns `found_count == 0`.
3. **Zero cookies / zero anti-bot bypasses / zero paid scraping APIs:** Use `--skip-download` public metadata + local ephemeral `faster-whisper` only.
4. **Zero data leakage:** Always evaluate challengers on source-episode-grouped 5-Fold CV (`source_group`) AND untouched source-disjoint temporal hold-out + channel-disjoint unseen creators. Never promote a challenger that fails blind anti-regression gates.
5. **Portfolio sterilization for any git commit:** Never commit `.env`, `data/*.jsonl`, `data/*.npz`, `data/*.json`, runtime logs, personal names, specific private channel handles, or local filesystem paths into tracked files (`README.md`, `docs/*`, `REPORTS/0*.md`, `scripts/*`, `models/*.json`).

---

## 7. Architectural Lessons & Roadmap (`v2.0` → `v2.1` → `v2.2`)

### Key Lesson (Do Not Repeat Naive Full-Rank QLoRA on Small N)
* **Why `v2.0` crushed `QLoRA v1` (`76.14%` vs `48.86%` blind, `7 min` vs `2.1 hours`):** Fine-tuning `30M` LoRA parameters on `~1,800` noisy pairs memorized individual clips (`81.8%` train vs `50.7%` unseen). Freezing **`Qwen/Qwen3-4B-Instruct-2507`** (`O(N)` single forward pass per clip) and fitting **35 L2-regularized pairwise weights** (`11` comment-spark stylometry features + `24` inside-fold PCA semantic directions) preserved full PT-BR/irony understanding with zero memorization.

### Scheduled Upgrade Milestones (`Prism` Family)
| Model | Target Window | Trigger Criteria | Planned Upgrade |
| :--- | :--- | :--- | :--- |
| **Prism Oracle 2.0** | **Complete** | `163` own · `1,734` ASR | Frozen `Qwen3-4B-Instruct-2507` PCA-24 + Stylometry-11 Champion (`models/v2_0_probe.json`), zero-retention acoustic hook extractor enabled in `transcribe_ephemeral.py`. |
| **Prism Cutter 1.1** | **~Dec 12–18** | `>= 30` edit-tracked mature clips | Auto-learned `models/edit_policy.json` thresholds from real SQLite `edit_metrics × views/comments`. |
| **Prism Oracle 2.1** | **~Dec 18–21** | `~290–310` own (`>=60` locked `1d`/`1w` grades) · `~2,600–3,000` ASR | Retrain fused probe incorporating **acoustic delivery features**, `>=10×` contrast external pairs, and `top_surprises_for_retraining` from `prediction_tracker.py`. |
| **Prism Oracle 2.2** | **~Jan 2–5** | `~400–430` own (`>=150–200` locked `1w` grades) · `~3,800–4,500` ASR | Full multimodal-lite ensemble (**Stylometry + Acoustics + Vision + Frozen LLM Probe**) + optional short cloud GPU bake-off testing a larger backbone (`Qwen3.5-9B` / `Qwen4-35B-A3B`) head-to-head against local `Qwen3-4B`. Promote only if it wins blind hold-out. |
