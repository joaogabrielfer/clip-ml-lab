# AGENTS.md — Clip ML Lab Operating Rules & `Lume` Model Context

Read this file first before modifying code, running models, or integrating with an external production workflow. All user-facing dashboards, benchmark leaderboards, logs, and roadmap live in the local web UI (**`./lume web`**); Markdown files in this repo are strictly for agents and engineering contracts. See [`docs/AGENT-INTEGRATION.md`](docs/AGENT-INTEGRATION.md) for detailed editorial workflows and SQLite telemetry protocols.

---

## 1. Unified CLI Harness (`./lume`)

Operate everything through the single native Rust CLI **`./lume`** (`harness/Cargo.toml`). Never rely on legacy shell wrappers or Makefiles.

* `./lume web [--lan]` — Launch the local web dashboard (Benchmarks, Models, Logs, Roadmap, Julgar, Números, Bancada).
* `./lume judge [--lan]` — Jump straight into human-in-the-loop judging.
* `./lume status` / `./lume models` / `./lume doctor` — Instant status, registry listing, and repo/storage audit.
* `./lume worker` — Start persistent localhost GPU daemon (`127.0.0.1:8766`) so `./lume score` runs in `~200 ms/clip`.
* `./lume check` — Run full CI suite (`audit_repo.py` + `pytest -q` + `cargo test`). Run before every commit.
* `./lume bench` — Run the 6-track contamination-locked benchmark & verify all 8 promotion gates.
* `./lume cloud` / `./lume cloud-eval` — Extract frozen `8B`/`35B` cloud teacher embeddings on Modal's `$30/mo` free tier (`scripts/modal_teacher.py`) and run zero-leakage bake-off + local student distillation (`scripts/eval_cloud_teacher.py`).
* `./lume self-improve` — Run the full gate-protected continuous improvement cycle + PMDC disagreement sampling.
* `./lume clean` — Purge caches and verify zero residual media files.

---

## 2. The `Lume` Model Family (`models/registry.json`)

Only ML models carry archetypes (**`Lume <Archetype> <MAJOR>.<MINOR>`**, machine ID `lume-<archetype>-<MAJOR>.<MINOR>`, no `"v"` prefix). Infrastructure tools use plain functional names under `./lume`. Treat [`models/registry.json`](models/registry.json) as authoritative.

| Model (`id`) | Role | CLI / Artifact | Status |
| :--- | :--- | :--- | :--- |
| **Lume Farol 2.3** (`lume-farol-2.3`) | Flagship multi-teacher cloud-distilled (`Qwen4-35B-A3B` + `Qwen3-Embedding-8B`) local 4B viral predictor (`0–100`, Tier A/B/C) + calibrated `P(>=3k)` breakout head | `./lume score` (`models/lume_farol_2_3.json`) | **Champion** (`69.60%` CV, `79.57%` `>=60s`, EVQA `+0.4222`, ECE `0.0230`, Brier `0.1977`, `30.9×` lift, `82.76%` blind, **`90.00%` blind `>=60s`**, `P>=3k` AUC **`0.8634`**) |
| **Lume Bateia 1.3** (`lume-bateia-1.3`) | Teacher-distilled ultra-fast CPU coarse filter (`<0.1 ms` native Rust via `./lume fast-score`) | `./lume fast-score` / `./lume sieve` (`models/ranker_v2.json`) | **Active Filter** (`59.81%` CV, `68.30%` `>=60s`, `81.90%` blind, **`88.00%` blind `>=60s`**, `79.3%` live `1d`) |
| **Lume Quilate 1.0** (`lume-quilate-1.0`) | Head-to-head A/B semantic tie-breaker (zero-shot symmetric logit) | `./lume duel` (`scripts/judge_v3.py`) | **Active Tie-Breaker** (`60.0%` blind `>=60s`; `lume-quilate-1.0-qlora` rejected & gated off) |
| **Lume Lapida 1.1** (`lume-lapida-1.1`) | Grounded Best-of-N hook/title writer (auto-reranked by `Lume Farol 2.3` via warm worker) & EN-export advisor | `./lume hook` (`scripts/hook_studio.py`, Ollama `qwen2.5:3b`) | **Active Studio** (`92%` factual-overlap gate pass rate) |
| **Lume Talhe 1.0** (`lume-talhe-1.0`) | Post-edit `.mp4` QA critic (dead air, loudness, jump-cuts, static shots, UI safe zones + opening-5s acoustic prosody logging) | `./lume cut` (`scripts/analyze_edit.py`, `models/edit_policy.json`) | **Active Critic** (`28/30` to `Talhe 1.1`; live `ρ=+0.634` cuts/min vs views, `ρ=+0.592` score vs comments) |
| **Lume Faísca 1.0** (`lume-faisca-1.0`) | Natural PT-BR comment replies (3–5/day) + Target Scorer + Quality Ranker + causal holdout | `./lume reply` (`scripts/reply_studio.py`, `data/comments_telemetry.db`) | **Draft Mode** (Target AUC `0.766`; Ranker owner OOF `63.9%` vs `38.9%` heuristic) |
| **Lume Veio 1.0** (`lume-veio-1.0`) | Adaptive video discovery (channels, deep catalog, date-sorted search, public social buzz radar) & zero-download caption miner | `./lume scout` (`scripts/lume_veio.py`) | **Active Discovery** (`.env` configured; zero cookies/video downloads) |

---

## 3. Runtime Environments & Private Local Config

* **Rust Harness (`./lume`, `harness/Cargo.toml`):** Native control plane + `<0.1 ms` Rust `Lume Bateia` inference (`fast-score`).
* **System Python (`python3`):** Stdlib + NumPy for CPU scripts, SQLite telemetry, evaluation, and the local web server.
* **Local Virtualenv (`.venv/bin/python`):** PyTorch CUDA + `transformers` + `peft` + `bitsandbytes` + `faster-whisper` for GPU scoring/embedding/ASR/vision (`./lume worker`, `./lume score`, `./lume duel`, `./lume cut --vision`).
* **Private local config (`.env`, gitignored):** Defines `CLIP_ML_ARCHIVE_DIR`, `CLIP_ML_TIKTOK_PROFILE_URL`, `CLIP_ML_SOURCE_CHANNELS`, `CLIP_ML_SPEAKER_QUERY`, and `CLIP_ML_USED_WINDOWS_FILE`. See `.env.example`.

---

## 4. Core Scientific & Engineering Lessons (Do Not Regress)

1. **Frozen LLM probing beats small-N full QLoRA by `+27 pp` blind:** Updating 30M LoRA weights on `~1,800` noisy pairs memorized training clips (`81.8%` train vs `48.9%` blind). Always freeze large backbones (`Qwen3-4B`, future `Qwen3-VL-Embedding` / `Qwen4-35B-A3B`) and fit regularized probes with inside-fold PCA + stylometry.
2. **Never divide mature TikTok targets by `age_days^0.65`:** Rank mature (`>=24h`) clips within duration strata using `log1p(views)` (+ `0.20 * log1p(comments)` for training).
3. **Preserve monetizable `>=60s` balance:** Never bias toward `<30s`-only clips; enforce `>=60s` non-regression gates.
4. **Comment velocity is a primary viral signal:** Keep pre-publication comment-spark features active.
5. **Reply interventions are post-treatment:** Never feed reply counts/likes into `Lume Farol`. Use `comments_db.py --export-treatment` only for same-treatment pair filtering or subtracting `tau_hat`, and never reply on `control_holdout` clips.
6. **Reply-target features must be decision-time consistent:** Use likes/day, clip comment volume, clip age at comment, and provocation/side-taking flag on fixed 72h labels (untreated clips only).
7. **Owner judgments are a signal, not ground truth:** Human labels carry Beta-shrinkage weights re-estimated from matured real outcomes (`judge_weights.py`). Never hard-code owner labels as ground truth.

---

## 5. Non-Negotiable Safety & Repository Invariants

1. **External archive is strictly READ-ONLY:** Never create, edit, rename, or delete any file inside `CLIP_ML_ARCHIVE_DIR`.
2. **Zero retained media files:** Never leave `.mp4`, `.mov`, `.mkv`, `.webm`, `.mp3`, `.m4a`, `.wav`, or `.opus` in this repo or `/tmp/clip-ml-tmp/`. Verify with `./lume doctor`.
3. **Zero cookies, zero anti-bot bypasses, zero paid scraping APIs:** Use public metadata (`--skip-download`), public feeds (Google News RSS / Bluesky public API), and ephemeral `/tmp` decoding only.
4. **Zero data leakage:** Evaluate strictly on source-episode-grouped 5-Fold CV, source-disjoint temporal hold-out (`id_overlap=0`, `source_overlap=0`), and channel-disjoint unseen creators with inside-fold PCA/scaling. Never promote a model failing `./lume bench` gates.
5. **Strict public-repo sterilization:** Never commit `.env`, `data/*.jsonl`, `data/*.json`, `data/*.npz`, `data/*.db*`, `data/staging/`, real comment text, heavy model weights (`*.safetensors`, `*.bin`, `*.pt`), runtime logs, personal names, private channel handles, personal filesystem paths, or personal hardware specs. Verify with `./lume check`.
6. **Keep agent docs and registry in sync:** Update [`models/registry.json`](models/registry.json), [`AGENTS.md`](AGENTS.md), and [`docs/AGENT-INTEGRATION.md`](docs/AGENT-INTEGRATION.md) whenever models or schemas change.

---

## 6. Daily & Scheduled Operations Checklist

* **Start of production session (spin up warm GPU worker once):** Launch `./lume worker &` (auto-exits after 20 min idle if forgotten) and wait for `http://127.0.0.1:8766/health` so `scout`, `hook`, and `score` all run at `~200 ms/clip`.
* **Discover videos & peak moments:** `./lume scout --mine-top 3 --out data/staging/daily_scout.json` (`Lume Veio 1.0`, logs `Farol 2.3` silver labels when worker is up) + log picked/skipped episodes via `./lume scout --feedback --video-id <id> --decision selected|rejected`.
* **Before publishing each clip:** `./lume score --clip-id <id> --title "..." --transcript-file clip.txt --duration <sec> --log-prediction` (uses `Lume Farol 2.3` automatically — do not pass `--probe`).
* **End of scoring/titling session (free GPU VRAM):** Call `curl -sf -X POST http://127.0.0.1:8766/shutdown` before GPU video rendering or Ollama `gemma2:9b` replies.
* **After rendering `.mp4` & before upload cleanup:** `./lume cut clip.mp4 --clip-id <id> --log-db` (`Lume Talhe 1.0` + opening-5s acoustic prosody); if `CLIP_ML_MEDIA_ARCHIVE_DIR` is set in `.env`, copy the posted `.mp4` there (never inside this repo).
* **Right after publishing:** `python3 scripts/telemetry_db.py --link-post --clip-id <id> --remote-id <id> --source-lane <timely_news|personal_catalog|debate_podcast|social_buzz>`.
* **3×/day intraday (idempotent per slot):** `./lume intraday`.
* **Daily comment loop (3–5 replies):** Import Studio export → `./lume reply --queue --generate` → log posted replies via `comments_db.py --log-reply` (never reply on `control_holdout`).
* **Daily snapshot & `1d`/`1w` grading:** `./lume daily`.
* **Human judging & lab review:** `./lume web --lan` (or `./lume judge --lan`).
* **Twice-weekly maintenance & gated self-improvement:** `./lume harvest` + `./lume self-improve` + `./lume doctor`.
