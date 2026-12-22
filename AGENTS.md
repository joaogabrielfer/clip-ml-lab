# AGENTS.md — Clip ML Lab Operating Rules & `Lume` Model Context

Read this file first before modifying code, running models, or integrating with an external production workflow. All user-facing dashboards, benchmark leaderboards, logs, and roadmap live in the local web UI (**`./lume web`**); Markdown files in this repo are strictly for agents and engineering contracts.

**Using this project to produce, schedule or publish clips? Read [`docs/AGENT-INTEGRATION.md`](docs/AGENT-INTEGRATION.md) before you start, and follow its section 0 (Daily Production Rules) every day.** Those rules replace any different number of posts, clip length or source mix in your own guide. The same file has the editorial workflow and the SQLite telemetry protocols.

---

## 1. Unified Rust Orchestrator & MCP Harness (`./lume`)

The type-safe Rust harness **`./lume`** (`harness/Cargo.toml`, v2.0) is the single front door for production agents and humans. It owns **The Vault** (append-only `lume_events` + materialized `lume_clip_state` & `lume_runs` in SQLite), hot-reloadable policy (`models/lume_policy.json`), automatic GPU VRAM worker lifecycle, mandatory telemetry logging, and a native `stdio` JSON-RPC 2.0 MCP server (`./lume mcp`). Models are tools the harness reaches.

* **Unified Orchestrator (Preferred for External Agents — CLI or `./lume mcp`):**
  * `./lume mcp` — Native Rust `stdio` MCP server exposing 8 typed tools (`lume_plan_day`, `lume_propose_clips`, `lume_backlog`, `lume_package_clip`, `lume_inspect_render`, `lume_record_publish`, `lume_engage_queue`, `lume_vault_trace`).
  * `./lume plan [--mine-top 3]` — Starts/checks warm GPU worker → runs `Lume Veio 1.1` + `Bateia`/`Farol` peak mining → logs Vault session.
  * `./lume reach [--channel <id>] [--evaluate heat|volume]` — Posts to publish on each date, channel heat and source limits. Also included in `./lume plan` as `reach`. `--evaluate` reads out the two registered tests (roadmap 10.3).
  * `./lume propose [--channel <id>] [--count 9] [--mine-top 4]` — **100% local zero-token scout & clip proposer** (exhaustive 4-scale `Bateia 1.3` scan → PT-BR sentence/pause boundary snapper → warm `Farol 3.1` rerank → warm `Lapida 1.2` grounded titles → auto-saves Tier A/B ideas into SQLite `clip_backlog`).
  * `./lume backlog [--channel <id>] [--bucket lt60|ge60] [--claim <backlog_id> --clip-id <id>]` — Reads/claims `Farol 3.1`-ranked unused clip ideas from the persistent video backlog (`clip_backlog`).
  * `./lume scout-audit --sonnet-json <file> [--veio-json <file>] [--channel <id>]` — **Weekly contender (Sonnet Low) head-to-head benchmark & miss-audit**: audits `Veio` recall + same-video clip quality on `Farol 3.1` & boundary cleanliness, logs every missed episode/moment into `scout_miss_log` + `scout_audit_runs`, and saves all unused Tier A/B winners into `clip_backlog`.
  * `./lume package --clip-id <id> --title "..." --transcript-file clip.txt --duration <sec> [--channel <id>] [--rewrite-titles] [--release-vram]` — Runs `Farol 3.1` (auto-selecting `primary` vs `cross_creator` profile by `--channel`) + native Rust `Bateia 1.3` + optional `Lapida 1.2` (reusing warm `Qwen3-4B` in `./lume worker`), **mandatorily** writes predictions to SQLite + Vault, enforces Tier C gate.
  * `./lume inspect <clip.mp4> --clip-id <id> [--vision]` — Runs `Talhe 1.1` (+ opening-5s prosody) + native Rust **Stage-2 Multimodal Fusion** (`70%` Vault `Farol` + `30%` `Talhe 1.1` pacing/energy → `stage2_fused_score_0_100`), **mandatorily** logs `edit_metrics`, auto-archives `PASS`/`WARN` `.mp4` to `$CLIP_ML_MEDIA_ARCHIVE_DIR` outside this repo.
  * `./lume publish --clip-id <id> --remote-id <id>` — Links platform ID, inherits Vault metadata, logs `Veio` selected feedback.
  * `./lume engage [--generate]` — Releases GPU worker VRAM automatically → runs `Lume Faísca` reply queue (`control_holdout` safe).
  * `./lume vault [--clip-id <id>]` — `<1 ms` native Rust SQLite inspection of hot policy, recent runs, and per-clip event traces.
* **Lab Hub, Benchmarking & CI:**
  * `./lume web [--lan]` / `./lume judge [--lan]` — Local web dashboard & human-in-the-loop judging.
  * `./lume status` / `./lume models` / `./lume channels` / `./lume doctor` — Instant harness/policy/Champion status, registry listing, multi-channel profiles (`--channel <id>` supported across `plan | package | inspect | publish | engage | vault | intraday | studio-ingest | curves | scout`), and repo/storage audit.
  * `./lume check` — Full CI suite (`audit_repo.py` + `pytest -q` + `cargo test` + real GPU worker startup via `smoke_worker.py`, skipped when the GPU is absent or busy). Run before every commit.
  * `./lume bench` — 7-track zero-leakage benchmark & promotion gates (`PrismBench 2.1`). Challengers: `scripts/prism_bench.py --challenger <artifact.json>` (same clips and splits as the champion, paired deltas).
  * `./lume cloud` / `./lume cloud-eval` — Frozen `8B`/`35B` Modal cloud teacher extraction & zero-leakage local student distillation.
  * `./lume self-improve` / `./lume clean` — Gate-protected continuous improvement cycle & cache/media purge.

---

## 2. The `Lume` Model Family (`models/registry.json`)

Only ML models carry archetypes (**`Lume <Archetype> <MAJOR>.<MINOR>`**, machine ID `lume-<archetype>-<MAJOR>.<MINOR>`, no `"v"` prefix). Infrastructure tools use plain functional names under `./lume`. Treat [`models/registry.json`](models/registry.json) as authoritative.

| Model (`id`) | Role | CLI / Artifact | Status |
| :--- | :--- | :--- | :--- |
| **Lume Farol 3.1** (`lume-farol-3.1`) | Flagship 7-branch channel-conditioned local 4B viral predictor (noise-robust TikTok Studio FYP Gate `saves+completion+watch` + isolated 34-channel BR Radical Left Cross-Creator Specialist + 4-Beat Arc + 5-Dim Rubric + Tail-Weighted 6-Branch `P(>=3k)`) | `./lume score` (`models/lume_farol_3_1.json`) | **Champion** (`n=263`: `69.08%` CV, `74.70%` `>=60s`, EVQA `+0.3985`, ECE `0.0217`, **`62.77%`** blind [`+13.86 pp` vs `3.0`], `80.00%` blind `>=60s`, `P>=3k` AUC **`0.8373`**, unseen BR Left **`61.56%`** / **`63.52%`** `>=60s` [`+7.80 pp` / `+8.49 pp` vs `3.0`]; **refreshed on `n=306` (Dec 21): `69.45%` CV, `62.57%` walk-forward, `40.14%` blind on Dec 11–20 clips**) |
| **Lume Bateia 1.3** (`lume-bateia-1.3`) | Teacher-distilled ultra-fast CPU coarse filter (`<0.1 ms` native Rust via `./lume fast-score`) | `./lume fast-score` / `./lume sieve` (`models/ranker_v2.json`) | **Active Filter** (`61.65%` CV, `69.25%` `>=60s`, `79.3%` live `1d`) |
| **Lume Quilate 1.1** (`lume-quilate-1.1`) | Head-to-head A/B semantic tie-breaker upgraded to local `Qwen3.5-4B` (zero-shot symmetric logit) | `./lume duel` (`scripts/judge_v3.py`) | **Active Tie-Breaker** (`60.0%` blind `>=60s`; `lume-quilate-1.0-qlora` rejected & gated off) |
| **Lume Lapida 1.2** (`lume-lapida-1.2`) | Grounded Best-of-N hook/title writer & strict-JSON transcript triage reusing warm `Qwen3-4B-Instruct` in `./lume worker` (zero extra VRAM, Ollama fallback), auto-reranked by `Lume Farol 3.1` | `./lume hook` (`scripts/hook_studio.py`, `POST /generate_json`) | **Active Studio** (`91.7%` factual gate, `+8.40` `Farol` lift, `100%` triage JSON, `4.6s`/clip) |
| **Lume Talhe 1.1** (`lume-talhe-1.1`) | Data-learned post-edit `.mp4` QA critic (`lume-talhe-1.1-n75`) + opening-5s acoustic prosody + Stage-2 Multimodal Fusion in `./lume inspect` | `./lume inspect` / `./lume cut` (`scripts/analyze_edit.py`, `models/edit_policy.json`) | **Active Critic** (`n=75` learned thresholds; `72.12%` pair acc, Stage-2 Fusion `ρ=+0.391`) |
| **Lume Faísca 1.0** (`lume-faisca-1.0`) | Natural PT-BR comment replies (3–5/day) + Target Scorer + Quality Ranker + causal holdout | `./lume reply` (`scripts/reply_studio.py`, `data/comments_telemetry.db`) | **Draft Mode** (Target AUC `0.766`; Ranker owner OOF `63.9%` vs `38.9%` heuristic) |
| **Lume Veio 2.0** (`lume-veio-2.0`) | Learned dual-head episode selection & viral-yield ranker (`P(select)` + `E[1w_yield]`) + Hybrid Sonnet Seed Absorption (`veio_seed_sources`: guest channels searched for the speaker, least-used seeds first) + graduated 3/5/8 multi-clip fatigue (cap 20 for episodes with a 1,000+ view clip), own-channel limit of `15%` & backlog cooldown + real publish/live-end dates + `<24h` deferral queue + Whisper fallback | `./lume scout` (`scripts/lume_veio.py`, `models/lume_veio_2_0.json`) | **Active Discovery** (`n=154`: `0.8863` CV AUC [`+0.271` vs `1.1`], `95.0%` Precision@20, `3.79` expected log-yield; AUC measures agreement with past editor picks, not views) |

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
3. **No `>=60s` posting target for now:** It was for the creator program and was paused on 2026-12-21. `min_ge60_share` in `models/lume_policy.json` is the only switch (`0` = off, `0.4` = the old target). Use the length the story needs. Models must still pass the `>=60s` non-regression gates.
4. **Comment velocity is a primary viral signal:** Keep pre-publication comment-spark features active.
5. **Reply interventions are post-treatment:** Never feed reply counts/likes into `Lume Farol`. Use `comments_db.py --export-treatment` only for same-treatment pair filtering or subtracting `tau_hat`, and never reply on `control_holdout` clips.
6. **Reply-target features must be decision-time consistent:** Use likes/day, clip comment volume, clip age at comment, and provocation/side-taking flag on fixed 72h labels (untreated clips only).
7. **Owner judgments are a signal, not ground truth:** Human labels carry Beta-shrinkage weights re-estimated from matured real outcomes (`judge_weights.py`). Never hard-code owner labels as ground truth.
8. **Experiment aggressively on low-cost training runs & follow the `Farol 4.0` blueprint:** When training `Farol 3.1+` / `4.0` (where cost is mainly time on local GPU or free cloud tier), run wide ablation sweeps, test bold TikTok-algorithm-aligned hypotheses, and iterate freely — promoting only challengers that beat all zero-leakage `./lume bench` gates. Always consult [`docs/FAROL-4-0-RESEARCH-BACKLOG.md`](docs/FAROL-4-0-RESEARCH-BACKLOG.md) before starting `Farol 3.1` / `3.2` / `4.0` training or multi-channel expansion.

9. **The goal is TikTok reach, not benchmark points:** Reach is decided first by which episodes get clipped and by how the channel is doing that day. Guest episodes beat the speaker's own channel by about `50%` in views. Read [`reach-diagnosis-20261221.md`](REPORTS/history/reach-diagnosis-20261221.md) and roadmap section 10.3 before starting model work.
10. **Momentum features must use only views observed before the post:** Final views of recent clips leak. They turned a chance-level signal into `70.5%`. Heat separates days, not clips within a day, so judge it over at least 20 days.
11. **Join clip rows by `remote_id`:** A published clip has two rows in `clips`: the packaging row (holds the prediction) and the imported row (holds `published_at`). Today's clips have no imported row until the daily import.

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

* **Recommended (Unified Orchestrator / MCP — Zero Dropped Steps):** Talk only to `./lume mcp` (or `./lume plan` → `./lume package` → `./lume inspect` → `./lume publish` → `./lume engage`). The Rust harness manages GPU VRAM, mandatory SQLite predictions/prosody logging, Vault traces, Tier C blocking, and external `/storage` `.mp4` archiving automatically.
* **Intraday, Daily & TikTok Studio Telemetry:** `./lume intraday` (3×/day, idempotent per slot), `./lume daily` (24h snapshot + `1d`/`1w` grading), `./lume studio-ingest <file.json|.csv>` (ingests private TikTok Studio retention 2s/5s, avg watch time, completion %, saves, FYP %, viewer active-hours heatmap & search queries into SQLite), and `./lume curves` (weekly views trajectory + retention coverage + audience peak hours).
* **Human judging & lab review:** `./lume web --lan` (or `./lume judge --lan`).
* **Twice-weekly maintenance & gated self-improvement:** `./lume harvest` + `./lume self-improve` + `./lume doctor`.
