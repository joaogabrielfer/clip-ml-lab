# AGENTS.md — Clip ML Lab Project Context & Operating Rules

Read this file first before modifying code, running models, or integrating this repository with an external production workflow. For full step-by-step editorial commands, multi-agent scouting roles, and SQLite telemetry protocols, see [`docs/AGENT-INTEGRATION.md`](docs/AGENT-INTEGRATION.md).

---

## 1. Project Purpose

**Clip ML Lab** is a local-first machine learning ecosystem for pre-screening, ranking, packaging, post-edit auditing, and longitudinally tracking short-form video clips (political commentary, debates, economics, history/science explainers, and podcast cuts) across TikTok and YouTube Shorts.

It operates on a **1,811-clip multi-platform corpus** (`108` channels, `60.0%` monetizable `>=60s`, **`1,734` clips = `95.7%` transcribed** via zero-retention ephemeral GPU Whisper) paired with a local SQLite telemetry database (`data/clip_telemetry.db`) and a strict zero-leakage validation harness.

---

## 2. The `Prism` Model Family (`models/registry.json`)

All models share the **`Prism`** family using **`Prism <Archetype> <MAJOR>.<MINOR>`** (machine ID: `prism-<archetype>-<MAJOR>.<MINOR>`, no `"v"` prefix). Always treat [`models/registry.json`](models/registry.json) as the authoritative registry.

| Model Name (`id`) | Role | CLI / Artifact | Status |
| :--- | :--- | :--- | :--- |
| **Prism Oracle 2.0** (`prism-oracle-2.0`) | **Primary pre-edit scorer** — forecasts viral views & comment spark (`0–100`, Tier A/B/C) | `.venv/bin/python scripts/score_v2_0.py` (`models/v2_0_probe.json`) | **Champion** (`60.27%` 5-Fold CV, **`76.14%`** blind temporal, `54.0%` unseen creators, `~0.25s` GPU) |
| **Prism Sieve 1.2** (`prism-sieve-1.2`) | Fast CPU coarse filter — sifts out Tier C noise (`<1 ms`, no GPU) | `python3 scripts/score_candidates.py --model models/ranker_v2.json` | **Active Filter** (`57.36%` CV, `30.8×` Tier A/B vs. Tier C view lift) |
| **Prism Duel 1.0** (`prism-duel-1.0`) | Head-to-head A-vs-B semantic tie-breaker (zero-shot symmetric logit) | `.venv/bin/python scripts/judge_v3.py` | **Active Tie-Breaker** (`60.0%` blind `>=60s`; `prism-duel-1.0-qlora` rejected & gated off) |
| **Prism Quill 1.0** (`prism-quill-1.0`) | Grounded Best-of-N hook/title writer, Stage-1.5 triage & EN-export advisor | `python3 scripts/hook_studio.py` (local Ollama `qwen2.5:3b`) | **Active Studio** (`92%` factual-overlap gate pass rate) |
| **Prism Cutter 1.0** (`prism-cutter-1.0`) | Post-edit `.mp4` QA critic (dead air, loudness, jump-cuts, static shots, UI safe zones + optional `--vision`) | `python3 scripts/analyze_edit.py` (`models/edit_policy.json`) | **Active Post-Edit Critic** (`~2s` CPU; auto-adapts into `Prism Cutter 1.1` once `>=30` edit-tracked clips mature) |
| **Prism Judge 1.0 / Prism Lab** (`prism-judge-1.0`, tool) | Unified local web hub (`./lab` → Modelos & PrismBench; `./judge` → Julgar) with human-in-the-loop judging (reply A/B, worth-replying, blind clip A/B), full PrismBench leaderboards, model registry, and Bancada | `./lab [--lan]` / `./judge [--lan]` (`scripts/judge_app.py`, + `judge_pool.py`, `judge_weights.py`, `judge_feedback.py`, `models/judge_tasks.json`, UI in `web/`) | **Active Local Hub** (local only, never posts) |
| **Prism Reply 1.0** (`prism-reply-1.0`) | Calm, ultra-natural PT-BR comment replies (3–5/day) grounded in the clip + data-driven Target Scorer + learned Reply Quality Ranker (`models/reply_ranker.json`, `gemma2:9b` default) + randomized control-holdout reply-lift experiment | `python3 scripts/reply_studio.py` (+ `comments_db.py`, `train_reply_ranker.py`, `data/comments_telemetry.db`) | **Draft Mode** (human review; hard anti-AI/template/persona/grounding gates + LLM relevance critic) |
| **PrismBench 1.0** (harness) | Unified, contamination-locked 6-track evaluation benchmark & automated 8-gate promotion engine (5-Fold CV, EVQA `0.6·ρ+0.4·r`, ECE/Brier, blind temporal, unseen creators, live `1d`/`1w` prospective grading, ecosystem health) | `make bench` (`scripts/prism_bench.py --verify-gates` → `models/prismbench_leaderboard.json`, `REPORTS/prismbench-leaderboard.md`) | **Active Harness** (`8/8` promotion gates enforced; SHA-256 dataset manifest in gitignored `data/prismbench_manifest.json`) |

---

## 3. Runtime Environments & Local Configuration

* **System Python (`python3`):** Pure stdlib + NumPy — used for fast CPU scripts (`scan_transcript.py`, `score_candidates.py`, `analyze_edit.py`, `telemetry_db.py`, `prism_bench.py`, `audit_repo.py`, `judge_app.py`, `judge_pool.py`, `judge_db.py`, `judge_weights.py`, `judge_feedback.py` (stdlib; the Bancada scorer and clip pool use NumPy via `score_candidates.py`), `prediction_tracker.py`, `weekly_harvest.py`, `cleanup_media.py`, `storage_guard.py`, `hook_studio.py`). Prism Reply scripts (`comments_db.py`, `reply_studio.py`, `reply_target.py`, `analyze_comments.py`, `harvest_external_comments.py`, `public_metrics.py`) are **stdlib-only** (`train_reply_target.py` uses NumPy); the intraday collector also runs on a tiny always-on host (Python + `yt-dlp`).
* **Local Virtualenv (`.venv/bin/python`):** PyTorch CUDA + `transformers` + `peft` + `bitsandbytes` + `faster-whisper` — required for GPU inference/training (`score_v2_0.py`, `judge_v3.py`, `train_v2_embedding_probe.py`, `train_phase3_qlora.py`, `transcribe_ephemeral.py`, `analyze_edit.py --vision`, and `reply_studio.py --backend transformers`).
* **Dev / CI Entry Points (`Makefile`, `pyproject.toml`, `.github/workflows/ci.yml`):** Run `make check` before every commit (`python3 scripts/audit_repo.py` + `python3 -m pytest -q`) and `make bench` (`python3 scripts/prism_bench.py --verify-gates`) whenever updating models or data.
* **Private local config (`.env`, gitignored):** Defines `CLIP_ML_ARCHIVE_DIR` (read-only external archive) and `CLIP_ML_TIKTOK_PROFILE_URL`. See `.env.example`.

---

## 4. Core Scientific & Engineering Lessons (Do Not Regress)

1. **Frozen LLM representation probing (`Prism Oracle 2.0`) beat full `r=16` QLoRA (`prism-duel-1.0-qlora`) by `+27.3 pp` blind (`76.1%` vs `48.9%`) and `~18×` speed (`7 min` vs `2.1h`):** Updating 30M LoRA parameters on `~1,800` noisy pairs caused severe memorization (`81.8%` train vs `50.7%` unseen). Freezing `Qwen/Qwen3-4B-Instruct-2507` + inside-fold PCA-24 + 11 comment-spark stylometry features fits only `35` regularized weights with zero overfitting. Do **not** repeat naive full-rank QLoRA on small N.
2. **Mature TikTok targets must NOT divide by `age_days^0.65`:** Age-rate normalization introduced `-0.151` negative age confounding on mature (`>=24h`) clips. Always rank mature clips within duration strata using `log1p(views)` (+ `0.20 * log1p(comments)` for training).
3. **Preserve monetizable `>=60s` balance:** Never bias models toward `<30s`-only clips. Keep intra-duration-bucket stratification and zero/negligible duration penalty.
4. **Comment velocity is a primary viral signal:** Pre-publication comment-spark features (`pop_culture_hits`, `comment_spark_proxy`, `binary_debate_marker`, `opinion_stance_hits`) consistently rank among the top positive drivers.
5. **Reply interventions are post-treatment:** Never feed reply counts / reply likes / thread activity into `Prism Oracle`. Use `comments_db.py --export-treatment` labels only to filter same-treatment pairs or subtract `tau_hat`, and keep a randomized `control_holdout` (never reply on those clips).
6. **Reply-target features must be decision-time consistent:** Lifetime likes and scrape-time comment age look strong in CV but are collection artifacts (fresh comments would be penalized for being young). The Target Scorer uses likes/day, clip comment volume, clip age at comment, and the provocation/side-taking flag, with a fixed 72h label and treated clips excluded.
7. **The owner's judgments are a signal, not ground truth:** Prism Judge labels carry a weight re-estimated from real outcomes (`judge_weights.py`, versioned in `judge_weight_versions`). Train on `judge_db.py --export` rows (weight + group fold), never evaluate a model on folds it trained on, and never hard-code the owner's labels as targets.
8. **All rejected experiments, benchmarks & frontier blueprint are documented in `REPORTS/01`–`10`:** Read `REPORTS/10-frontier-benchmarks-and-lab-blueprint.md` and `REPORTS/prismbench-leaderboard.md` before designing `Oracle 2.1`/`2.2`, `REPORTS/09-prism-judge.md` before changing judgment weighting, and `REPORTS/08-v2-0-frozen-qwen3-4b-probe.md` + `REPORTS/07-phase3-qlora-vs-zeroshot-benchmark.md` before proposing new model architectures.

---

## 5. Non-Negotiable Safety & Repository Invariants

1. **External archive is strictly READ-ONLY:** Never create, edit, rename, or delete any file inside `CLIP_ML_ARCHIVE_DIR`.
2. **Zero retained media files:** Never leave `.mp4`, `.mov`, `.mkv`, `.webm`, `.mp3`, `.m4a`, `.wav`, or `.opus` in this repo or `/tmp/clip-ml-tmp/`. Always run `python3 scripts/storage_guard.py` before collection/ASR and verify `python3 scripts/cleanup_media.py` returns `found_count == 0`.
3. **Zero cookies, zero anti-bot bypasses, zero paid scraping APIs:** Use public metadata (`--skip-download`) and local ephemeral `/tmp` audio decoding only.
4. **Zero data leakage:** Every model evaluation must use source-episode-grouped 5-Fold CV (`source_group`), untouched source-disjoint temporal hold-out, and channel-disjoint unseen creators, with all scaling/PCA/imputation fit strictly inside each training fold. Never promote a challenger that fails blind anti-regression gates.
5. **Strict public-repo sterilization:** Never commit `.env`, `data/*.jsonl`, `data/*.json`, `data/*.npz`, `data/*.db*` (incl. `data/comments_telemetry.db`), `data/staging/`, real comment text, heavy model weights (`*.safetensors`, `*.bin`, `*.pt`), runtime logs, personal names, private channel handles, personal filesystem paths, or unnecessary personal hardware specs into any tracked file. Verify with `make check` (`scripts/audit_repo.py` + `pytest`).
6. **Keep documentation in sync on EVERY change:** Whenever a model, script, registry entry, or telemetry schema changes, update [`models/registry.json`](models/registry.json), [`docs/AGENT-INTEGRATION.md`](docs/AGENT-INTEGRATION.md), [`AGENTS.md`](AGENTS.md), and [`README.md`](README.md) in the same commit.

---

## 6. Daily & Scheduled Data-Gathering Checklist

* **Before publishing each clip:** Run `.venv/bin/python scripts/score_v2_0.py --clip-id <id> --title "..." --transcript-file clip.txt --duration <sec> --log-prediction` (logs `prism-oracle-2.0` pre-pub score for `1d`/`1w` grading).
* **After rendering `.mp4` & BEFORE uploading/deleting:** Run `python3 scripts/analyze_edit.py clip.mp4 --clip-id <id> --log-db` (`Prism Cutter 1.0` catches dead air, loudness, static shots, and TikTok UI collisions, persisting `edit_metrics` into SQLite before `.mp4` deletion).
* **Right after publishing:** Run `python3 scripts/telemetry_db.py --link-post --clip-id <id> --remote-id <id> --source-lane <timely_news|personal_catalog|debate_podcast>`.
* **3×/day (10:00 / 16:00 / 21:00 America/Recife; safe to run hourly, idempotent per slot):** Run `python3 scripts/telemetry_db.py --intraday-snapshot` (clips `<=7d` into `intraday_metrics` + locks Prism Reply `T+6h/24h/72h` checkpoints).
* **Daily comment loop (3–5 replies):** Export TikTok Studio comments → `python3 scripts/comments_db.py --import-own data/staging/own_comments_<date>.jsonl` → `python3 scripts/reply_studio.py --queue --generate` (Target Scorer picks only comments with `P(>=1 viewer reply) >= 2×` base rate; an **empty queue is a valid outcome**, never pad it with slogans/praise; human-reviewed drafts for the first 2–3 days) → right after each post `python3 scripts/comments_db.py --log-reply --clip-id <id> --target-comment-id <cid> --reply-text "..." --style-tag <style> --draft-id <did>`. Never reply on `control_holdout` clips.
* **Once per day (~15s, 0 tokens):** Run `python3 scripts/telemetry_db.py --daily-snapshot` to record daily view/comment trajectories and lock `1d` (`>=24h`) and `1w` (`>=168h`) calibration grades.
* **Prism Judge (~50 judgments/day, ~5 s each):** `./judge --lan` (= `python3 scripts/judge_app.py --lan`; rebuilds the UI when `web/` changed, starts local Ollama and auto-refills low queues in the background). Manual refill: `python3 scripts/judge_pool.py --replies 20 --worth --clips 40`; weights update automatically from matured outcomes (`python3 scripts/judge_weights.py --update`). Judgments go to `human_judgments` in `data/clip_telemetry.db`; never create another SQLite file and never expose the app publicly.
* **Twice per week (scheduled):** Run `python3 scripts/weekly_harvest.py` (now also harvests external YouTube Shorts comments, refreshes `analyze_comments.py` anchors, and re-fits the gate-protected Prism Reply Target Scorer) + `python3 scripts/prediction_tracker.py --grade` + `make bench` (refreshes `PrismBench 1.0` leaderboard & promotion gates) + `python3 scripts/cleanup_media.py`.

---

## 7. Planned Evolution

* **Prism Cutter 1.1 (`~Dec 12–18`):** Auto-learn `models/edit_policy.json` thresholds once `>=30` edit-tracked clips mature in SQLite.
* **Prism Oracle 2.1 (`~Dec 18–21`):** Retrain fused probe with acoustic delivery features, `>=10×` contrast pairs, and `>=60` locked `1d`/`1w` prospective surprises, de-confounded against Prism Reply interventions.
* **Prism Reply 1.1 (after `~50–100` graded interventions):** Learned Best-of-N Reply Ranker (regularized pairwise probe on `reply_drafts` × `reply_outcomes`) replacing the heuristic pick.
* **Prism Oracle 2.2 (`~Jan 2–5`):** Full multimodal-lite ensemble (text + acoustics + vision) + short cloud GPU bake-off comparing a larger backbone (`Qwen3.5-9B` / `Qwen4-35B-A3B`) against local `Qwen3-4B` on blind hold-out.
