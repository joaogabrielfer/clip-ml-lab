# Agent Integration, Prediction Tracking & Continuous Evolution Playbook

**Single source of truth for any autonomous clip-production or scouting agent integrating with Clip ML Lab.**

Read this document first before running commands. All local paths (`CLIP_ML_ARCHIVE_DIR`, `CLIP_ML_TIKTOK_PROFILE_URL`, etc.) are configured privately in `.env` (gitignored; see `.env.example`).

---

## 0. Daily Production Rules (Follow These First)

Start each production day with `./lume plan` (or `lume_plan_day`) and follow its `reach` block. Run `./lume reach` to see that block alone. Add `--channel <id>` for any channel other than `primary`, because the rules differ by channel. **If your own production guide says something different on these points, follow this section.**

1. **Number of posts:** If a date is in `posts_by_day`, publish exactly that number, counting clips scheduled the day before. Those dates belong to a test of 4 vs 9 posts a day on the `primary` channel (2026-12-23 to 2027-01-27), and extra or missing posts spoil it. On any other date or channel, `max_posts_per_day` is a limit, not a target.
2. **Which clips:** Take the ones with the highest `Farol` scores.
3. **Length:** There is no quota of 60-second clips while `min_ge60_share` is `0`. Use the length the story needs.
4. **Sources:** Prefer episodes where the speaker is a guest. If `reach` has `max_own_channel_clips_per_day`, publish at most that many clips from the speaker's own channel.
5. **Episodes that hit:** If an episode already has a clip above 1,000 views, keep cutting it, up to the limit shown in `reach` and 2–3 clips a day.
6. **Channel heat:** Information only. Do not hold or move clips because of it.

The numbers come from `models/lume_policy.json` and can change, so read them from `reach` every day. If `reach` returns an error, tell the owner and do not guess the number of posts.

---

## 1. The `Lume` Rust Orchestrator (`./lume`, `./lume mcp`) & Model Family (`models/registry.json`)

**Prefer the Unified Orchestrator (`./lume mcp` or `./lume plan | package | inspect | publish | engage | vault`).** The type-safe Rust harness v2.0 is the center of the workflow: it owns The Vault (append-only `lume_events` + `lume_clip_state` + `lume_runs` in SQLite), hot-reloadable policy (`models/lume_policy.json`), automatic GPU VRAM lifecycle, mandatory SQLite telemetry, and external `.mp4` archiving (`CLIP_ML_MEDIA_ARCHIVE_DIR`). Agents talk only to the orchestrator instead of chaining individual model scripts:

| Unified Tool (MCP / CLI) | What the Rust Harness Orchestrates Automatically |
| :--- | :--- |
| `lume_plan_day` / `./lume plan` | Ensures warm GPU worker → runs `Lume Veio 2.0` (`50+` videos + buzz + real dates + 24h deferral + Whisper fallback) + `Bateia`/`Farol` peak mining → starts Vault session (`run-YYYY-MM-DD`). |
| `./lume reach` (also the `reach` block of `lume_plan_day`) | **Follow it every day:** posts to publish on each date, own-channel limit, the 60-second switch, and channel heat (information only). `--evaluate heat\|volume` reads out the registered tests. |
| `lume_propose_clips` / `./lume propose` | **100% local clip proposer** (replaces daily proprietary scouts): 4-scale exhaustive `Bateia 1.3` scan → PT-BR sentence/pause boundary snapper → warm `Farol 3.1` rerank → warm `Lapida 1.2` grounded titles → auto-saves all Tier A/B ideas to SQLite `clip_backlog`. |
| `lume_backlog` / `./lume backlog` | Lists or claims unused `Farol 3.1`-ranked clip ideas from the persistent SQLite `clip_backlog` (fed by daily `./lume propose` + weekly `./lume scout-audit`). |
| `./lume scout-audit` | **1×/week contender (Sonnet Low) miss-audit & bake-off:** compares local `Veio` + `Propose` vs. a weekly Sonnet Low run on identical episodes, logs missed episodes/moments to `scout_miss_log` + `scout_audit_runs`, and saves all Tier A/B winners to `clip_backlog`. |
| `lume_package_clip` / `./lume package` | Scores with `Lume Farol 3.1` (`0–100`, channel-conditioned `primary` / `cross_creator` profiles, TikTok Studio FYP Gate `saves+retention`, `4-Beat Arc`, `5-Dim Rubric`, Tail-Weighted `P>=3k`) + native Rust `Bateia 1.3` (`47 µs`) + optional `Lapida 1.2` warm `Qwen3-4B` titles → **mandatorily** logs predictions to SQLite + Vault → blocks Tier C cuts before render. |
| `lume_inspect_render` / `./lume inspect` | Auto-releases GPU worker VRAM if `--vision` → runs `Lume Talhe 1.1` + opening-5s prosody + native Rust **Stage-2 Multimodal Fusion** (`70/30` `Farol` + `Talhe 1.1`) → **mandatorily** logs `edit_metrics` → auto-archives `PASS`/`WARN` `.mp4` to `$CLIP_ML_MEDIA_ARCHIVE_DIR` outside repo. |
| `lume_record_publish` / `./lume publish` | Links `remote_id` in SQLite → inherits Vault metadata (`title`, `duration_sec`, `video_id`, `source_lane`) → logs `Veio --feedback selected` automatically. |
| `lume_engage_queue` / `./lume engage` | Auto-releases GPU worker VRAM → runs `Lume Faísca` reply queue honoring `control_holdout`. |
| `lume_vault_trace` / `./lume vault` | `<1 ms` native Rust inspection of hot policy, recent runs, and full per-clip event traces. |
| `./lume studio-ingest <file>` / `./lume curves` | Ingests private TikTok Studio CSV/JSON/JSONL (`retention_2s_pct`, `retention_5s_pct`, `avg_watch_sec`, `completion_pct`, `saves`, `new_followers`, `fyp_traffic_pct`, `active_hours` viewer heatmap, `search_queries`, `views_daily_series`) into `studio_analytics` + `channel_audience_analytics` & backfills `daily_metrics`; `./lume curves` prints weekly views trajectory + growth ratios + peak viewer hours. |

All models share the **`Lume`** family (Brazilian *garimpo* / gemstone-craft semantics: **`Lume <Archetype> <MAJOR>.<MINOR>`**, machine ID `lume-<archetype>-<MAJOR>.<MINOR>`).

| Model Name (Machine ID) | Symbolism / Role | Unified CLI / Artifact | Current Verified Status |
| :--- | :--- | :--- | :--- |
| **Lume Farol 3.1** (`lume-farol-3.1`) | **Flagship 7-branch channel-conditioned local 4B viral predictor** (`0–100`, noise-robust **TikTok Studio FYP Gate** `saves+completion+watch`, **34-channel BR Radical Left Cross-Creator Specialist**, `4-Beat Arc`, `5-Dim Rubric`, 6-Branch **`P(>=3k)`**) | `./lume score` (`models/lume_farol_3_1.json`) | **Active Champion** (`n=263`: `69.08%` CV, `74.70%` `>=60s`, EVQA `+0.3985`, ECE `0.0217`, **`62.77%`** blind [`+13.86 pp` vs `3.0`], `80.00%` blind `>=60s`, `P>=3k` AUC **`0.8373`**, unseen BR Left **`61.56%`** / **`63.52%`** `>=60s`) |
| **Lume Bateia 1.3** (`lume-bateia-1.3`) | Teacher-distilled fast CPU prospector's pan that **sifts out Tier C gravel** in `<0.1 ms` (native Rust) | `./lume fast-score` / `./lume sieve` (`models/ranker_v2.json`) | **Active Fast Filter** (`61.65%` CV, `69.25%` `>=60s`, **`79.3%`** live `1d` prospective) |
| **Lume Quilate 1.1** (`lume-quilate-1.1`) | Carat weigher — head-to-head **A-vs-B semantic tie-breaker** upgraded to local `Qwen3.5-4B` | `./lume duel` (`scripts/judge_v3.py`) | **Active Tie-Breaker** (`60.0%` blind `>=60s`; `lume-quilate-1.0-qlora` gated off) |
| **Lume Lapida 1.2** (`lume-lapida-1.2`) | Gem facet-cutter — grounded **hook & title writer** + strict-JSON transcript triage reusing warm `Qwen3-4B` in `./lume worker` (`POST /generate_json`, zero extra VRAM), auto-reranked by `Lume Farol 3.1` | `./lume hook` (`scripts/hook_studio.py`) | **Active Studio** (`91.7%` factual gate, `+8.40` `Farol` lift, `100%` triage JSON, `4.6s`/clip) |
| **Lume Talhe 1.1** (`lume-talhe-1.1`) | The cut & bevel — data-learned post-edit **film critic** (`lume-talhe-1.1-n75`) + opening-5s acoustic prosody + Stage-2 Multimodal Fusion in `./lume inspect` | `./lume inspect` / `./lume cut` (`models/edit_policy.json`) | **Active Critic** (`n=75` learned thresholds; `72.12%` pair acc, Stage-2 Fusion **`ρ=+0.391`**) |
| **Lume Faísca 1.0** (`lume-faisca-1.0`) | Spark — **ultra-natural PT-BR comment replies** + randomized causal holdout | `./lume reply` (`data/comments_telemetry.db`) | **Draft Mode** (Target AUC `0.766`; Ranker owner OOF `63.9%` vs `38.9%` heuristic) |
| **Lume Veio 2.0** (`lume-veio-2.0`) | Mineral vein — **learned dual-head episode selection & viral-yield ranker** (`P(select)` + `E[1w_yield]`) + Hybrid Sonnet Seed Absorption (`veio_seed_sources`: `guest_channel` seeds must be channel links and are searched for the speaker; least-used seeds run first) + graduated 3/5/8 multi-clip fatigue (cap 20 for episodes with a 1,000+ view clip) + own-channel limit of `15%` + real publish/live-end dates + `<24h` deferral queue + ephemeral local Whisper ASR | `./lume scout` (`models/lume_veio_2_0.json`) | **Active Discovery Engine** (`n=154`: `0.8863` CV AUC [`+0.271` vs `1.1`], `95.0%` Precision@20) |
| **Local Web Hub & Judging** | Unified local web dashboard (Benchmarks, Models, Logs, Roadmap, Julgar, Números, Bancada) with Beta-shrinkage learned owner trust weights | `./lume web [--lan]` / `./lume judge [--lan]` | **Active Local Hub** — local only, never posts (see §3C) |
| **Evaluation & CI Suite** | 7-track zero-leakage benchmark + 9 promotion gates + Rust/Python CI + PMDC disagreement sampler | `./lume bench` · `./lume check` · `./lume self-improve` | **Active Governance** (`9/9` gates passing, `.github/workflows/ci.yml`) |

> **Why `lume-quilate-1.0-qlora` is NOT default:** On blind evaluation ([REPORTS/07-phase3-qlora-vs-zeroshot-benchmark.md](../REPORTS/07-phase3-qlora-vs-zeroshot-benchmark.md)), `r=16` LoRA overfit noisy `3.2×` external pairs (`train 81.8%` vs. `val 50.7%`). Do **not** pass `--use-adapter` to `judge_v3.py` in production.

---

## 2. Recommended Multi-Agent Editorial Organization (1 Editor + 2 Scouts)

For a multi-agent workflow (one high-reasoning **Editor-in-Chief** agent coordinating two lightweight **Scout** subagents) producing the number of clips given by `./lume reach`:

### Step 0 — Session GPU Worker Lifecycle & Source Discovery (`Lume Veio`)
**Start of daily production session:** Fire up `./lume worker` **once** in the background (it holds `Qwen3-4B` + `Lume Farol 3.1` + `Lume Lapida 1.2` warm in VRAM so `scout`, `hook`, `package`, and `score` all run fast with zero extra VRAM instead of ~45s cold boot, and auto-exits after 20 min idle as a VRAM safety net):

```bash
# 1. Start warm worker once at session start (idempotent: skips if already healthy)
curl -sf http://127.0.0.1:8766/health >/dev/null || (nohup ./lume worker >/tmp/clip-ml-tmp/lume_worker.log 2>&1 &
  for _ in $(seq 1 45); do curl -sf http://127.0.0.1:8766/health >/dev/null && break; sleep 2; done)

# 2. Run Lume Veio discovery + peak mining (0 LLM tokens, ~35s; attaches Farol 3.1 silver labels while worker is up)
./lume scout --mine-top 3 --out data/staging/daily_scout.json

# 3. Log picked/skipped episodes for Lume Veio 2.0 training (50 ms)
./lume scout --feedback --video-id <yt_id> --decision selected
./lume scout --feedback --video-id <yt_id> --decision rejected --reason attack_channel
./lume scout --grade-outcomes
```

**End of scoring/titling session (ALWAYS run before GPU rendering or Ollama `gemma2:9b` replies):** Shut down the worker cleanly to free `~2.7 GB` of GPU VRAM:

```bash
curl -sf -X POST http://127.0.0.1:8766/shutdown >/dev/null || true
```

Do **not** waste LLM tokens or search turns running ad-hoc `yt-dlp` sweeps. Pass `data/staging/daily_scout.json` to your lightweight Scout / Editor-in-Chief agent (1 short turn instead of 10+ search turns) to pick **2–3 diverse sources**, snap clean sentence boundaries, and write grounded PT-BR cover titles. Prefer guest episodes, and keep the speaker's own channel within `max_own_channel_clips_per_day` from `./lume reach`. Three lanes, by priority:

1. **Debates & External Podcast Appearances (first choice):** Guest interviews, panels, and debate exchanges (high conversational energy + visual variety). About 50% more views than the speaker's own channel.
2. **Timely News, Lives & Social Buzz:** Recent uploads, livestreams, and trending buzz topics surfaced by `Lume Veio` (highest comment-spark velocity).
3. **Personal, Informal & Deep Catalog:** Q&As, casual livestreams, older high-energy talks, humorous or pop-culture remarks (own-channel uploads count toward the limit).

Finally, score every finalist with **`./lume package --clip-id <id> ...`** (or **`./lume score --clip-id <id> ... --log-prediction`**, running **`Lume Farol 3.1`** via `./lume worker`, emitting `viral_score_0_100` + `studio_fyp_z` + calibrated `p_breakout_3k`) before rendering.

### Step 1 — Specialized Parallel Clip Extraction
After `scan_transcript.py` pre-scores the chosen sources (`<0.2s` CPU, 0 LLM tokens), specialize the two lightweight scouts:
* **Scout #1 (`<60s` Viral & Comment-Spark Scout):** Mines punchy 20–55s takes, irony, pop-culture anchors, and relatable remarks from the top `--window 40` hits.
* **Scout #2 (`>=60s` Narrative Scout, optional while the 60-second target is off):** Mines self-contained 60–95s arcs (clear 0–5s thesis → concrete everyday example → clean closing payoff) from the top `--window 70` hits.

### Step 2 — Automated Pre-Filter Before Editor Review
Run **Lume Bateia 1.3** (`./lume sieve --scouting-md`) on the scouts' combined `proposals.md` **before** waking the Editor-in-Chief:
* Auto-reject or bounce **Tier C (`<40`)** proposals back to the scouts for a tighter `0–3s` opening cut.
* Pass only **Tier A / Tier B finalists (`8–12` cuts)** to the Editor-in-Chief.

### Step 3 — Editor-in-Chief Final Daily Slate Rules
* **Volume, clip choice, length and sources:** Follow section 0.
* **Source diversity:** Publish at most **2–3 clips from the same source video per day**, staggered across morning, afternoon, and evening.
* **Mandatory pre-publication logging:** Log every selected clip via **`./lume package`** (which runs `Lume Farol 3.1` + native Rust `Lume Bateia 1.3` and logs atomically to SQLite + The Vault) **before publishing** so the daily/weekly calibration loop tracks `1d` (`24h`) and `1w` (`168h`) real outcomes automatically.

---

## 3. Standard 4-Stage Clip Production Commands (Copy-Paste)

Run all commands from the `clip-ml-lab` repository root.

### Stage 0 — Pre-Scan Raw Long Episode
Run both window lengths to find the best moments. Neither length has a quota:

```bash
# 1. Punchy discovery windows (<60s)
python3 scripts/scan_transcript.py path/to/episode.clean.txt \
  --window 40 --top 8 --used-windows path/to/USED-WINDOWS.txt

# 2. Longer windows (>=60s)
python3 scripts/scan_transcript.py path/to/episode.clean.txt \
  --window 70 --top 8 --used-windows path/to/USED-WINDOWS.txt

# 3. Optional Stage-1.5 local LLM narrative & comment-spark triage (Lume Lapida 1.2 via warm Qwen3-4B worker)
./lume hook --mode triage \
  --transcript-file path/to/episode.clean.txt --window 70 --top-scan 5
```

### Stage 1 — Pre-Edit Quality Gate (Kill or Re-Cut Tier C Before Rendering)
Score all proposed cuts with **Lume Bateia 1.3** before investing editing/rendering time:

```bash
./lume sieve --scouting-md path/to/proposals.md
```

**Editorial decision rules:**
* **Tier A (`>=70`) / Tier B (`40–69`):** Proceed to editing.
* **Tier C (`<40`):** **Do not render as-is.** Either drop the cut, trim opening verbal filler/dead air (`0–3s`), or move the start timestamp to a stronger personal-stance, pop-culture, everyday-anchor, or binary-debate moment.
* **Length:** Do not cut or stretch a clip to reach a length. `Lume Bateia 1.3` evaluates `<60s` and `>=60s` clips without penalizing length.

### Stage 2 — Semantic Tie-Breaker & Packaging (Optional on Close Calls)
When choosing between two strong cuts or two hook/title angles:

```bash
# Direct symmetric A/B comparison (Lume Quilate 1.1, position-debiased probability on GPU)
./lume duel \
  --title "CANDIDATE A TITLE" --transcript "SPOKEN TRANSCRIPT A..." --duration 68 \
  --title-b "CANDIDATE B TITLE" --transcript-b "SPOKEN TRANSCRIPT B..." --duration-b 72

# Grounded title/hook rewrites (Lume Lapida 1.2: warm Qwen3-4B worker + Farol 3.1 reranking + factual gate)
./lume hook --mode rewrite --srt path/to/clip.srt --duration 68

# A/B compare title variants with Lume Bateia 1.3
./lume sieve --srt path/to/clip.srt --duration 68 --compare "TITLE A" "TITLE B"
```

### Stage 3 — MANDATORY Data-Gathering Protocol (Per-Clip + Daily SQLite Telemetry)
To ensure **`Lume Farol 3.1+`** has clean growth trajectories (`1d → 3d → 7d → 30d`), private TikTok Studio retention (`2s`/`5s`/`avg_watch`/`completion`), source-lane attribution, and prospective predicted-vs-actual labels, the production agent MUST follow these checkpoints (A, A2, B, C, D; the comment-reply loop is in §3B):

**CRITICAL ID RULE:** Use the exact `folder` / `clip_id` name that will exist in the production archive so automatic matching across `own_channel.jsonl`, `prediction_calibration_log.jsonl`, and `data/clip_telemetry.db` succeeds 100%.

#### Checkpoint A — Before Publishing Each Selected Clip (Log Pre-Publication Predictions)
```bash
# Preferred (Unified Rust Orchestrator): scores Farol 3.1 + Bateia 1.3 + optional Lapida 1.2, logs SQLite + Vault, blocks Tier C
./lume package \
  --clip-id "post-210-example-slug" \
  --title "FINAL PUBLISHED TITLE" \
  --transcript-file path/to/clip.txt \
  --duration 68.0 \
  --source-lane "personal_catalog"

# Direct model CLI alternative (auto-resolves Champion Lume Farol 3.1):
./lume score \
  --clip-id "post-210-example-slug" \
  --title "FINAL PUBLISHED TITLE" \
  --transcript-file path/to/clip.txt \
  --duration 68.0 \
  --log-prediction
```

#### Checkpoint A2 — After Rendering `.mp4` & BEFORE Uploading/Archiving (`Lume Talhe 1.1` Post-Edit QA + Opening-5s Prosody + Stage-2 Fusion!)
**Run right after rendering the final `.mp4` (and BEFORE upload cleanup)** so the editing agent catches technical/pacing flaws, computes **Stage-2 Multimodal Fusion** (`70%` Vault `Farol 3.1` + `30%` `Talhe 1.1` → `stage2_fused_score_0_100`), logs `edit_metrics` + `prosody_json` permanently into SQLite, and auto-archives `PASS`/`WARN` renders to `$CLIP_ML_MEDIA_ARCHIVE_DIR`:
```bash
# Preferred (Unified Rust Orchestrator — Talhe 1.1 + prosody + Stage-2 Fusion + Vault + auto-archive .mp4)
./lume inspect path/to/rendered_clip.mp4 --clip-id "post-210-example-slug"

# Optional Layer-2 multimodal visual critique (framing, captions, scroll-stop via Qwen3.5-4B VL; auto-releases worker VRAM)
./lume inspect path/to/rendered_clip.mp4 --clip-id "post-210-example-slug" --vision
```
* **`edit_status == FAIL` (or high-impact `WARN`):** Apply the machine-readable `edit_actions` (e.g., `trim_opening_silence`, `boost_audio_loudness`, `insert_visual_change` at exact `at_sec`, `raise_captions_above_bottom_ui`), re-render, and re-run `./lume inspect` so the final posted edit's metrics are stored.
* **Adaptive editing policy (`models/edit_policy.json`):** The editing agent should read `models/edit_policy.json` before cutting/rendering. **`Lume Talhe 1.1`** (`lume-talhe-1.1-n75`) uses data-learned thresholds from real channel views & comments and refreshes weekly via `python3 scripts/analyze_edit.py --learn-policy` (also run automatically in `weekly_harvest.py`). Keep visual cuts `>=8–10`/min and longest static shot `<12s` on renders.
* **External Media Archive (for `Lume Farol 3.1+` Multimodal Training):** Never store `.mp4` files inside this repository. If `CLIP_ML_MEDIA_ARCHIVE_DIR` is configured in `.env` (an external directory strictly *outside* `clip-ml-lab`), `./lume inspect` automatically copies the final `PASS`/`WARN` `.mp4` to `$CLIP_ML_MEDIA_ARCHIVE_DIR/<clip_id>.mp4` — enabling retroactive opening-5s vision/audio extraction for `Lume Farol 3.1+` while keeping this repo 100% zero-media (`./lume doctor`).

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
* `predictions` — `(clip_id, model_version)` primary key with `predicted_score_0_100`, `predicted_tier`, locked `d1_*` / `w1_*` actuals, residual errors (`d1_error_pct`, `w1_error_pct`), and `growth_1d_to_1w`. `./lume package` also logs a passive `lume-farol-4.0` shadow row here (Track W2, warm worker only); it never affects the returned score or tier.
* `intraday_metrics` — `(clip_id, observed_at_utc)` primary key, unique per `(clip_id, slot_key)`; `slot_label` (`10:00` / `16:00` / `21:00` America/Recife, or ad-hoc `pre_reply` / `assignment`), `remote_id`, `age_hours`, `views`, `likes`, `comments`, `shares`. Only clips aged `<= 7 days` (plus clips with open `Lume Faísca` checkpoints). `daily_metrics` is untouched.
* `edit_metrics` — `clip_id` primary key storing post-edit audio (`first_speech_delay_sec`, `overall_rms_db`, `longest_mid_silence_sec`, `clipping_ratio`), visual pacing (`visual_changes_per_min`, `longest_static_shot_sec`, `opening_3s_visual_motion`), TikTok UI safe-zone collision risks, `edit_score_0_100`, `edit_status`, `prosody_json`, and optional VL `vision_feedback_json`.
* `source_prosody` — one row per `(video_id, start, end)` source window with 8 level-invariant acoustic scalars of the raw episode audio's first 5s, measured **before** editing by `scripts/source_prosody.py` (streams only the window, original-language track, zero media on disk). Measurement only: `scripts/evaluate_source_prosody.py` rejected fusing it into `Farol 4.0` (`REPORTS/source_prosody_ablation.md`), so no score reads it.
* `studio_analytics` & `channel_audience_analytics` — private TikTok Studio per-video retention (`retention_2s_pct`, `retention_5s_pct`, `avg_watch_sec`, `completion_pct`, `saves`, `new_followers`, `fyp_traffic_pct`, `search_traffic_pct`, `retention_curve_json`) and weekly channel audience active-hours heatmap, search queries & daily views trajectory (`./lume studio-ingest` + `./lume curves`).

#### Checkpoint D — 3×/Day Intraday Snapshot (10:00 / 16:00 / 21:00 America/Recife)
Headless, `~20s`, zero tokens, `--skip-download`, zero cookies. Captures active clips aged `<= 7 days` into `intraday_metrics` and locks any due `Lume Faísca` `T+6h` / `T+24h` / `T+72h` checkpoints:
```bash
python3 scripts/telemetry_db.py --intraday-snapshot
```
* **Idempotent per slot:** a second run inside the same slot is a `0.1s` no-op (no network call). A late run (machine was off) is attributed to the most recent missed slot while storing its true `observed_at_utc`; checkpoints are linearly interpolated between bracketing observations, so missed slots cost precision, not validity.
* **Recommended schedule:** run it **hourly** (cheap no-op when already captured) so missed slots self-heal, e.g. cron `CRON_TZ=America/Recife` + `5 * * * * cd /path/to/clip-ml-lab && python3 scripts/telemetry_db.py --intraday-snapshot >> /tmp/intraday.log 2>&1`.

*(Note: Keep this playbook updated in sync on every future model or pipeline change.)*

---

## 3B. `Lume Faísca 1.0` — Comment Engagement & Causal Reply-Lift Protocol

**Goal:** reply selectively to **3–5 comments/day** (questions & constructive criticism first) in a calm, non-aggressive, ultra-natural PT-BR voice (lowercase sentence starts, short, no essay punctuation), as an **independent clips page** (never as the speaker), while measuring the **causal** effect of replying with a randomized control holdout so `Lume Farol` stays free of post-treatment bias.

**Why no small-N LoRA fine-tuning:** `lume-quilate-1.0-qlora` proved that LoRA on small N memorizes and turns robotic. Instead, `Lume Faísca` uses a strong PT-BR local model (`gemma2:9b` default in Ollama after a 7-model local bake-off), subtext-first prompting (`leitura` → `respostas`) with PT-BR creator reply tips, paired owner gold-edit feedback from the local judging UI, category-routed styles, anti-template/grounding gates, an LLM relevance+fluency critic, and a learned **Best-of-N Reply Quality Ranker** (`scripts/train_reply_ranker.py` → `models/reply_ranker.json`, clip-grouped 5-fold CV on within-video real engagement pairs + weighted owner judgments).

### Data store: `data/comments_telemetry.db` (gitignored, separate from video telemetry)
Joinable with `data/clip_telemetry.db` on exact `clip_id` / `remote_id`:

| Table | Grain / Key | Contents |
| :--- | :--- | :--- |
| `comments` | `comment_id` | own + external comments: `source_type` (`own`/`external`), `platform`, `channel_handle`, `clip_id`, `remote_id`, `parent_comment_id`, `root_comment_id`, `author_is_creator`, hashed `author_key`, `text`, `commented_at_utc` (+ `commented_at_is_approx`), `likes`, `reply_count`, `category` (`criticism`/`question`/`humor`/`praise`/`opinion`/`noise`, rule-based or `manual`), `is_toxic`, `collected_at_utc` |
| `reply_drafts` | `draft_id` | every generated batch: all passing candidates + rejections with gate reasons (future ranker training pairs), review `status` |
| `our_replies` | `reply_id` | posted reply: target comment, `reply_text`, `style_tag`, `model_version`, `draft_id`, `human_edited`, `experiment_group`, `replied_at_utc` + **T0 snapshot** `views_t0`, `comments_t0`, `likes_t0`, `video_age_hours_t0`, `t0_source` |
| `reply_outcomes` | `(reply_id, horizon_h)` | `T+6h` / `T+24h` / `T+72h`: `video_views_delta`, `video_comments_delta`, `reply_likes`, `thread_replies_added`, interpolation `method` + `bracket_gap_hours` |
| `comment_experiments` | `clip_id` | immutable assignment: `treatment_group` (`treated`/`control_holdout`), `stratum`, block index/position, `oracle_score_at_assignment`, `video_age_hours`, views/comments at assignment, `first_reply_at_utc`, `n_replies` |
| `experiment_outcomes` | `(clip_id, horizon_h)` | clip-level ITT growth from assignment time (both arms): deltas + `log_views_growth`, `log_comments_growth` |
| `external_channels`, `harvested_videos` | channel / video | external creator-reply rate per channel, harvest dedupe |
| `v_our_replies_wide` (view) | `reply_id` | `reply_likes_6h`, `video_views_delta_24h`, … pivoted wide |

**Design refinements vs. the original sketch:** (1) post-reply checkpoints live in a long `reply_outcomes` table (records the real interpolation lag per horizon; wide view provided); (2) **intent-to-treat anchor**: outcomes are measured from `assigned_at_utc` for **both** arms, so reply-timing differences cannot bias `tau_hat`; (3) **stratified permuted-block randomization** (Oracle tier × `<60s`/`>=60s`, 1 control per block of 4, salted-hash seeded → reproducible and balanced even at small N) instead of independent coin flips; (4) randomization happens **inside the daily queue, in priority order**, only for clips we would actually reply to, so controls come from the same pool and compliance stays high; (5) `intraday_metrics` lives in `clip_telemetry.db` because it is video-grain telemetry like `daily_metrics`.

### Step 1 — Own-comment collection (NEW staging step; TikTok Studio export)
`yt-dlp` cannot read TikTok comments without cookies (verified: `0` of `44` returned; TikTok's comment API needs signed request parameters), and zero cookies is a hard rule, so the production agent exports comments from the TikTok Studio comments page (its existing logged-in browser session, read-only) into a staging file, then imports it:

```bash
python3 scripts/comments_db.py --import-own data/staging/own_comments_2026-12-05.jsonl
```

**Own-comment staging format** (`data/staging/own_comments_*.jsonl`, gitignored; one JSON object per comment):

| Field | Required | Notes |
| :--- | :--- | :--- |
| `remote_id` | yes (or `clip_id`) | TikTok video id; mapped to `clip_id` via the `clips` table |
| `text` | yes | comment text as shown |
| `comment_id` | recommended | platform id if visible; otherwise a stable hash of `(remote_id, parent, author, text)` is used for dedupe |
| `parent_comment_id` *or* `parent_text` | for replies | `null` for top-level; `parent_text` is resolved to the parent automatically |
| `author_is_creator` | yes | `true` for the page's own replies |
| `author` | optional | display name/handle, **hashed** on import (never stored raw) |
| `commented_at_utc` *or* `commented_at_relative` | one of | exact ISO time, or Studio relative strings (`"2h"`, `"há 3 dias"`, `"ontem"`, `"28-11"`) resolved against `collected_at_utc` and flagged approximate |
| `collected_at_utc` | yes | export time (ISO UTC) |
| `likes`, `reply_count` | yes | `"1,2k"` style counts accepted |

The import is idempotent (re-exports update likes/reply counts, refine approximate times, keep manual categories). A synthetic example lives in `tests/fixtures/synthetic_own_comments.jsonl`. Re-export daily (or at least before each `T+24h`/`T+72h` checkpoint) so `reply_likes` / `thread_replies_added` stay fresh.

**Step-1 analyzer** (runs on whatever is imported; reports `small_n` gracefully):
```bash
python3 scripts/analyze_comments.py
```
Category × likes/thread-reply tables, creator-reply vs. no-reply thread comparison (matched by parent-likes bucket; observational only), speech-register profile (length p10/p50/p90, lowercase-start, question, no-final-period, laughter, emoji rates, top openers), Spearman of reply style features vs. reply likes, and mined few-shot **style anchors** → `data/reply_style_anchors.json` (gitignored: real third-party text).

**Anchor sources (each anchor has `source`, `style`, `parent_category`, `reply_likes`, `followups_after`, `score`):**
1. `creator_reply` (primary): human creator replies (own page or external channels) passing the `Lume Faísca` voice/format gates. Always ranked first in prompts once they exist.
2. `viewer_reply` (secondary/fallback, used while the page has never replied and external creator replies are rare): viewer-to-viewer thread replies, `20–140` chars, `>= 1` like (follow-ups add to the score, capped at 10), non-toxic, passing the same gates **plus** a stricter calm-voice filter: no profanity, first-person takes, sarcasm/condescension markers ("estude", "pensa um pouco"…), rhetorical jab questions (only open questions starting with onde/qual/como/o que… are kept), or capitalized names; threads with `> 40` replies are skipped as flame wars; max 20 per style.

Style is inferred (`?` → `concrete_question`, laughter → `light_banter`, references to the speaker/clip → `clip_detail_hook`, else `light_banter`). Anchors are **tone references only**: the prompt tells the model not to reuse their phrases, and the `copied_fewshot_example` gate rejects drafts with Jaccard `>= 0.6` against any anchor.

### Step 2 — Daily reply loop (draft mode for the first 2–3 days)
```bash
# 1. Build today's queue: skips noise/insults/own/answered threads AND low-value comments (slogans/praise,
#    <25 chars, bare links), ranks the rest by the Lume Faísca Target Scorer P(>=1 viewer reply in 72h),
#    keeps only comments with P >= queue_min_score (2x base rate, ~0.34), applies caps (<=5/day, <=2/video,
#    1/thread), randomizes newly reached clips (25% control_holdout -> skipped) and drafts 3 styles each
#    (+ community_handoff for viewer questions). THE QUEUE MAY BE EMPTY: that is the intended outcome on days
#    without good targets (see `empty_reason` / `best_below_threshold`). Do not lower the bar to fill slots.
python3 scripts/reply_studio.py --queue --generate
#    Overrides (use sparingly): --min-score 0.25  |  --include-low-value
#    Higher-quality drafts (GPU, recommended when free):
.venv/bin/python scripts/reply_studio.py --queue --generate --backend transformers

# 2. Single comment (manual pick / re-draft)
python3 scripts/reply_studio.py --clip-id "post-178-example-slug" --comment "ah mas o cara acha X"

# 3. Gate-check a human-written or edited reply before posting
python3 scripts/reply_studio.py --check "onde ele fala isso no vídeo?"   --clip-id "post-178-example-slug" --comment "ah mas o cara acha X" --style concrete_question

# 4. Immediately after posting: log it (captures the exact T0 public snapshot; refuses control clips & cap violations)
python3 scripts/comments_db.py --log-reply --clip-id "post-178-example-slug"   --target-comment-id "<comment_id from queue>" --reply-text "onde ele fala isso no vídeo?"   --style-tag concrete_question --draft-id "<draft_id>" [--human-edited]
#    style tags: concrete_question | clip_detail_hook | light_banter | community_handoff
```
* **Styles (A/B-testable):** `concrete_question` (calm concrete question back; for praise/slogans an open question inviting the commenter to elaborate, e.g. "o que seria sair das migalhas pra você?"), `clip_detail_hook` (a real detail from the clip / caption that answers or reframes), `light_banter` (light, never mocking), `community_handoff` (only for viewer questions the clip/caption can't answer: "alguém aí de perto sabe onde ele vende?" instead of inventing). The prompt also gets a per-category hint (question / praise / opinion / criticism / humor). Slogans ("fulano presidente 2030", "chega de X") are classified as `praise`.
* **Category-aware ranking:** questions → grounded relevant `clip_detail_hook` first, else `community_handoff`; criticism → `concrete_question`; praise/opinion → open `concrete_question` (bonus when it addresses "você"), `clip_detail_hook` down-ranked; humor → `light_banter`. A `clip_detail_hook` that shares no topic word with the comment (capitalized entity names don't count) gets `-0.45` (non-sequitur guard).
* **Hard gates (auto-reject → regenerate):** `20–140` chars, `<=2` sentences; PT-BR AI-cliché blocklist (`ótimo ponto`, `excelente reflexão`, `vale lembrar`, `de fato`, `sem dúvida`, `obrigado pelo comentário`, formal connectives…); em/en dashes & semicolons; `>1` emoji / `!`; hashtags, mentions, URLs; **persona** (`eu disse`, `meu argumento`… never speak as the speaker); aggression/lecturing; laughter on criticism/questions, laughter spam, char spam, low content; conceding a criticism's premise; invented numbers, names (capitalized tokens), quotes, timecodes; **claims attributed to the speaker** (`ele fala X`) must be supported by the transcript; **assertion grounding**: every content word of every declarative (non-question) sentence must come from the transcript, caption or title, or a small page/discourse vocabulary. Comment words do **not** ground a claim, so "não tem instagram", "só tem Y" and "na feira" are rejected unless the clip says so (`ungrounded_claim:<word>`). **Page voice**: no first-person plural ("a gente", "nós", "nosso"), no first-person possessives ("meu tio"), and no unattributed statements about politicians, parties, government or politics; only transcript-supported "ele fala que …" is allowed. Quotes must come from the transcript or the comment. `community_handoff` must be a question addressed to the community. `clip_detail_hook` must overlap the transcript/caption. Also rejected: parroting the comment, copying few-shot examples, and near-duplicates of our last 40 replies.
* **Fluency (2 layers):** (1) a deterministic `noun_collage` check flags `<contraction> W1 W2` glued nouns (e.g. "a crítica ao trabalho classe") when both words are transcript nouns and the bigram never occurs; (2) a per-sentence LLM grammar judge (few-shot, temperature 0; casual register allowed) runs on every surviving draft. The judge fails open with an error note if the model is unavailable; disable with `--no-fluency-check`. Batched judging was unreliable on `qwen2.5:3b` (inverted verdicts), while per-sentence judging scored 10/12 on a labeled mini set. `--check` runs the judge too.
* **Known limits:** lowercase invented names, and claims built entirely from transcript words but recombined into a false statement, can still pass. Keep human review on during draft mode.
* **Autonomy switch:** after 2–3 days of reviewed drafts with near-zero edits, the agent may post the top candidate directly, but must still run `--log-reply` for every post. This script never posts on its own.
* **Never reply on `control_holdout` clips** (`--log-reply` hard-blocks them, even with `--force-caps`). Do not skip queue items to "choose" clips; the queue order is the randomization order.

### Step 2B — `Lume Faísca` Target Scorer (which comments are worth replying to)
Data-driven target selection, trained on own-channel comment threads (`scripts/reply_target.py` = stdlib features + scoring; `scripts/train_reply_target.py` = NumPy trainer; artifact `models/reply_target_scorer.json`, weights/metrics only, **no comment text**).

```bash
python3 scripts/comments_db.py --reclassify               # re-run rule categories after lexicon updates
python3 scripts/train_reply_target.py                     # clip-grouped CV report + gated artifact (also run by weekly_harvest.py)
python3 scripts/train_reply_target.py --no-write          # evaluate only
.venv/bin/python scripts/train_reply_target.py --no-write --embeddings   # Qwen3-4B embedding experiment (GPU)
python3 scripts/analyze_comments.py --what-gets-replies   # human-review breakdown tables
```
* **Label:** viewer replies within **72h** of a top-level own comment (`y1 >= 1`, `y3 >= 3`). The fixed horizon removes exposure bias (older comments simply had more time), so only comments observed for `>= 72h` are used.
* **Feedback-contamination guard:** clips where the page (or any creator account) replied are excluded entirely. The comment import keeps only the latest counters (no pre-reply history), so treated clips can never be used for training.
* **New rule categories:** `provocation` (ideology lexicon + contradiction marker / irony / question, e.g. "comunista que joga X de empresa bilionária", "escolheu logo a única burguesa kkkk") and `side_taking_debate` ("arroz é por cima", "ainda boto farinha"). Slogans ("presidente 2030", "votar nele em 2030") and support ("tá certo ele", "um dos poucos que…") count as `praise`.
* **Decision-time consistency:** features must mean the same at queue time (fresh comments) as in training. Lifetime likes and "comment age at scrape time" are collection artifacts (a fresh comment would be penalized for being young), so models using them are evaluated for reference but are **not deployable**. Deployable candidates: `likes_velocity` (likes/day), `decision_time` (likes/day, clip comment volume, clip age when the comment was posted, `prov_side` = provocation or side-taking), `decision_time_plus_length`, `text_only`.
* **Selection & gate:** clip-grouped 5-fold CV on the eligible pool; selection = PR-AUC(≥1) + PR-AUC(≥3) + PR-AUC(≥1 | likes ≤ 3, the decision-time regime). Promotion requires beating the current heuristic queue (champion) **and** the fitted 1-feature likes-velocity model. Raw-score baselines are reported but not refit per fold (which favors them in pooled OOF ranking). If not promoted, the queue falls back to the legacy heuristic plus the low-value filter.
* **First fit (764 untreated comments observed ≥72h, 433 eligible across 49 clips, eligible base rate 21%):**

| Ranker (eligible pool, OOF) | AUC ≥1 | PR-AUC ≥1 | AUC ≥3 | PR-AUC ≥3 | AUC ≥1, ≤3 likes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`decision_time` (deployed)** | **0.771** | **0.530** | 0.881 | **0.538** | **0.633** |
| Current heuristic queue (champion) | 0.752 | 0.529 | 0.924 | 0.387 | 0.565 |
| `likes_velocity` (fitted) | 0.730 | 0.508 | 0.900 | 0.474 | 0.510 |
| `text_only` (25 text features) | 0.524 | 0.251 | 0.568 | 0.194 | 0.538 |
| Lifetime likes, raw (not deployable) | 0.773 | 0.583 | 0.949 | 0.556 | 0.592 |
| Rule category only | 0.494 | 0.222 | 0.545 | 0.072 | 0.499 |

  Standardized coefficients: likes/day `+0.81`, clip comment volume `+0.29`, `prov_side` `+0.24`, clip age when commented `−0.22` (early comments on a clip get more threads). OOF tiers: top 10% → 68% get replies (39% get ≥3, mean 6.9 replies); rest → 12%. **Queue bar** `P >= 0.335` (2× base rate): 13% of eligible comments pass, OOF reply rate 56% (30% ≥3) vs 16% for rejected. Frozen `Qwen3-4B` embeddings (PCA-8/16 inside fold) did **not** improve the text signal at this N and are not deployed.
* **What gets replies (own data, 72h label, untreated):** base 17%; `provocation` 41% (2.4×, mean 5.9 replies), `side_taking_debate` 29%, contradiction markers 60% (small n), comments `<25` chars 8.5%, praise markers 9%, noise 0%. Within every likes bucket, provocation/side-taking comments get replies more often than others (0 likes: 19% vs 10%). Plain questions (once provocations are split out) are only 13.5%.
* **Known limits:** small N (~92 positives), likes partly reflect replies (reverse causality), and only ~23 comments younger than 72h exist to validate the fresh-comment regime directly. Re-fit weekly; the gate keeps the previous behavior if a re-fit loses.

### Step 3 — Causal measurement & de-confounding for `Lume Farol`
```bash
python3 scripts/comments_db.py --update-outcomes          # also run automatically by --intraday-snapshot
python3 scripts/comments_db.py --lift-report              # tau_hat per horizon (ITT + per-protocol, bootstrap CI, 12h pre-period placebo)
python3 scripts/comments_db.py --export-treatment data/reply_treatment_labels.json
```
* `tau_hat(h) = mean log-growth(treated) − mean log-growth(control)` over `[assignment, assignment + h]`; reported only when each arm has `>= 5` clips.
* **Zero leakage:** reply counts, reply likes and thread activity are **never** `Lume Farol` input features.
* **`Lume Farol` training options** (helpers in `comments_db.py`): `pair_allowed(status_a, status_b, "same_treatment")` keeps only treated-vs-treated / untreated-vs-untreated pairs (untreated = `none` + `control_holdout`); or `deconfound_log_target(log_target, status, tau_hat)` subtracts the estimated lift from treated (and historically replied) clips before pairing.
* **Modular forecast:** `Total Forecast = Lume Farol (pre-publication clip score) + Expected Reply Lift (tau_hat / future Lume Faísca lift model)`, kept additive and separately versioned.

### Step 4 — Weekly external comment harvest (YouTube Shorts)
Runs automatically inside `weekly_harvest.py` (`--comments-max-videos 24`, `--skip-comments` to disable), or manually:
```bash
python3 scripts/harvest_external_comments.py --max-videos 24 --per-channel 2
```
Public `yt-dlp --write-comments --skip-download -J` (nothing written to disk) over recent PT-BR Shorts from `data/viral_public.jsonl` (+ `--url` extras). `author_is_uploader` flags creator replies; channels with a measured creator-reply rate are prioritized, then unexplored channels; videos are re-harvested at most every 21 days.

### Always-on collector host (VPS / old laptop / phone) & SQLite sync
* **Minimal requirements:** Python `>= 3.10` (stdlib only: `sqlite3`, `zoneinfo`), the `yt-dlp` binary on `PATH`, `~50 MB` disk, outbound HTTPS. No GPU, NumPy, ffmpeg, browser, media or cookies. Files needed: `scripts/{telemetry_db,comments_db,public_metrics,storage_guard}.py` + `.env` (`CLIP_ML_TIKTOK_PROFILE_URL`). `intraday_metrics` grows `~8 MB/year`.
* **Recommended topology — single writer:** the always-on host owns `data/clip_telemetry.db` and `data/comments_telemetry.db` writes for `--intraday-snapshot`; the production agent runs `comments_db.py --log-reply` / `--import-own` against the same host (e.g. `ssh host 'cd clip-ml-lab && python3 scripts/comments_db.py --log-reply ...'`). The workstation pulls consistent read-only copies for analysis/training with `sqlite3 data/clip_telemetry.db "VACUUM INTO '/tmp/clip_telemetry.snapshot.db'"` + `rsync` (never copy a live DB file mid-write).
* **Alternative — split writers:** if the workstation keeps writing its own `clip_telemetry.db` (daily snapshot, edit metrics), copy the host's DB snapshot over and merge only the append-only intraday points: `python3 scripts/telemetry_db.py --merge-intraday-from /path/to/host_snapshot.db` (`INSERT OR IGNORE`, dedupes per `(clip_id, slot_key)`, re-keys `remote:<id>` placeholders), then run `python3 scripts/comments_db.py --update-outcomes`.

---

## 3C. Human-in-the-Loop Judging (owner labels with learned trust)

Local web app where the owner judges ~50 items/day (~5 s each) on desktop (keys `1`–`5`, `N` nenhuma presta, `X` não responderia, `E` reescrever, `S` pular, `Z` desfazer) or phone (thumb bar + swipe). Design history & open questions: [`REPORTS/09-prism-judge.md`](../REPORTS/09-prism-judge.md).

```bash
./lume web [--lan]                                      # unified local Lume Lab web hub (Benchmarks, Models, Logs, Roadmap, Julgar)
./lume judge [--lan]                                    # all-in-one: opens Julgar, auto-syncs newer comments, refills low queues
python3 scripts/judge_pool.py --replies 20 --worth --clips 40   # manual pool refill: Lume Faísca drafts, newer comments, blind clip pairs
python3 scripts/judge_pool.py --clip-scout data/staging/scout_<date>.jsonl   # optional: unposted scout candidates
python3 scripts/judge_pool.py --refresh-outcomes        # grade scout pairs once both clips matured (>=168h)
python3 scripts/judge_app.py [--lan] [--no-refill]      # what ./judge runs; --lan prints a phone URL with a stable key (data/judge_lan_key)
python3 scripts/judge_weights.py --update               # new weight version when matured evidence changed (also on app start / stats)
python3 scripts/judge_feedback.py                       # the feedback block the next reply batch will receive
python3 scripts/judge_db.py --export reply_ab           # data/judge_export_reply_ab.jsonl with weight + group fold
```

**Storage (existing `data/clip_telemetry.db`, schema in `telemetry_db.py`):** `judge_items` (pool; pointers to comments/drafts, never comment text), `human_judgments` (append-only; canonical `choice`/`strength`/`pref_a`/`label`, raw display `response`, `left_is`, `is_repeat`/`repeat_of`, `latency_ms`, `device`, `input_method`, `config_version`, `weight_version`, `extra_json` with `reason_tags`/`reason_text`), `judge_weight_versions` (per version × task × level: prior, n, k, raw accuracy, posterior mean, 95% CI, weight, evidence summary).

**Rules for agents:**
1. The owner's judgments are NOT ground truth. Use the exported `weight` (learned task/level weight × latency factor) and never evaluate a model on rows from folds it trained on (`fold` = hash of the clip/source group).
2. Weights move only through `judge_weights.py` resolvers against real outcomes (clip views within duration strata; ≥1 viewer reply within 72 h, class-balanced; posted-reply thread outcomes via preferred-vs-not concordance). Do not hand-edit weights; change priors in `models/judge_tasks.json` and bump `config_version`.
3. Never generate judging drafts on `control_holdout` clips, never post from the app, never bind it publicly.
4. New task types: add a registry entry (layout `pair`/`single`, renderer, formats, actions, prior, resolver) + a pool source in `judge_pool.py` + a renderer in `web/src/lib/tasks.js`.

## 4. Automated Twice-Weekly Maintenance & `1d`/`1w` Grading Cycle

Runs **2×/week** (every 3.5 days via scheduled agent task, or runnable manually anytime):

```bash
# 1. Pre-flight disk/RAM check (abort if / < 5 GB or /tmp < 1 GB)
python3 scripts/storage_guard.py

# 2. Twice-weekly own-channel behavior snapshot + external harvest + GPU ephemeral ASR & acoustics
#    (+ Lume Faísca external YouTube Shorts comment harvest & analyze_comments.py anchor refresh)
./lume harvest

# 3. Grade all logged pre-publication predictions at 1-day (>=24h) and 1-week (>=168h)
./lume grade

# 4. Refresh benchmark leaderboard & verify all 8 automated promotion gates
./lume bench

# 5. Enforce zero residual media files on disk and /tmp + run CI audit & unit tests
./lume doctor
./lume check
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
| `data/comments_telemetry.db` | `Lume Faísca`: own + external comments, drafts, posted replies with T0 snapshots, randomized experiment, `T+6h/24h/72h` outcomes |
| `models/reply_target_scorer.json` (tracked) | `Lume Faísca` Target Scorer weights, scaler, CV metrics and queue bar (no comment text) |
| `data/reply_target_embeddings.npz` | Optional Qwen3-4B comment-embedding cache for the scorer experiment (local only) |
| `data/reply_style_anchors.json` | Few-shot style anchors: creator replies first, high-performing calm viewer-to-viewer replies as fallback (`source` field; local only) |
| `data/staging/own_comments_*.jsonl` | TikTok Studio own-comment exports awaiting/after `--import-own` |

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
* [REPORTS/09-prism-judge.md](../REPORTS/09-prism-judge.md) — Prism Judge: human-in-the-loop judging, active selection, format experiments, and learned (Beta-shrinkage) trust in the owner's labels vs real outcomes.
* [REPORTS/10-frontier-benchmarks-and-lab-blueprint.md](../REPORTS/10-frontier-benchmarks-and-lab-blueprint.md) — External frontier short-video & reward-model benchmark synthesis (EVQA-SnapUGC, VideoPrism, MicroLens, KuaiRand, QVHighlights, Monolith, RewardBench 2, PMDC/SURE) + engineering blueprint for `Oracle 2.1`/`2.2`, `Cutter 1.1`, `Reply 1.1`, and `Judge 1.1`.
* [REPORTS/prismbench-leaderboard.md](../REPORTS/prismbench-leaderboard.md) — Auto-generated **PrismBench 1.0** multi-track leaderboard and automated 8-gate promotion checklist.

---

## 6. Non-Negotiable Safety & Scientific Invariants

1. **Strictly read-only toward external clip archives:** Never modify, rename, or delete files inside `CLIP_ML_ARCHIVE_DIR`.
2. **Zero retained media files:** Never leave `.mp4`, `.mov`, `.mkv`, `.webm`, `.mp3`, `.m4a`, `.wav`, or `.opus` inside this repository or `/tmp/clip-ml-tmp/`. Always verify `cleanup_media.py` returns `found_count == 0`.
3. **Zero cookies / zero anti-bot bypasses / zero paid scraping APIs:** Use `--skip-download` public metadata + local ephemeral `faster-whisper` only.
4. **Matched challengers only:** `.venv/bin/python scripts/prism_bench.py --challenger <artifact.json>` refits the champion on the challenger's exact clips, folds and windows and reports paired episode-bootstrap deltas, overall and per walk-forward window. Artifacts without `raw_eval_predictions` cannot pass. Read the per-window table before trusting a pass. The worker's `POST /score` accepts an optional `first_5s_text` (words actually spoken in the first 5s); without it the first 18 words are assumed, which shifts scores.
5. **Zero data leakage:** Always evaluate challengers on source-episode-grouped 5-Fold CV (`source_group`) AND untouched source-disjoint temporal hold-out + channel-disjoint unseen creators. Never promote a challenger that fails blind anti-regression gates.
6. **Portfolio sterilization for any git commit:** Never commit `.env`, `data/*.jsonl`, `data/*.npz`, `data/*.json`, `data/*.db*` (incl. `data/comments_telemetry.db`), `data/staging/`, real comment text, runtime logs, personal names, specific private channel handles, or local filesystem paths into tracked files (`README.md`, `docs/*`, `REPORTS/0*.md`, `scripts/*`, `models/*.json`).

---

## 7. Architectural Lessons & Roadmap (`Lume` Family)

### Key Lesson (Do Not Repeat Naive Full-Rank QLoRA on Small N)
* **Why frozen probing crushed `lume-quilate-1.0-qlora` (`+27 pp` blind, `18×` faster):** Fine-tuning `30M` LoRA parameters on `~1,800` noisy pairs memorized individual clips (`81.8%` train vs `50.7%` unseen). Freezing **`Qwen/Qwen3-4B-Instruct-2507`** (`O(N)` single forward pass per clip), distilling from frozen cloud teachers (`Qwen4-35B-A3B` + `Qwen3-Embedding-8B`), and fitting regularized probes with inside-fold PCA preserved full PT-BR/irony understanding with zero memorization.

### Upgrade Milestones (`Lume` Family — authoritative details in `models/registry.json`)
| Model | Status / Target | Trigger Criteria | Capabilities / Planned Upgrade |
| :--- | :--- | :--- | :--- |
| **Lume Farol 3.1** | **Shipped (Champion)** | `9/9` promotion gates passed | 7-branch channel-conditioned local `Qwen3-4B` (`primary` + `cross_creator` profiles): noise-robust **TikTok Studio FYP Gate** (`saves+completion+watch`), isolated 34-channel **BR Radical Left Specialist**, `4-Beat Arc`, `5-Dim Rubric`, 6-Branch `P>=3k` (`69.08%` CV, `62.77%` blind [`+13.86 pp` vs `3.0`], `80.00%` blind `>=60s`, `P>=3k` AUC `0.8373`, unseen BR Left `61.56%` / `63.52% >=60s`). |
| **Lume Talhe 1.1** | **Shipped (Active)** | `n=75` audited mature clips | Data-learned `models/edit_policy.json` (`lume-talhe-1.1-n75`) + opening-5s acoustic prosody + native Rust Stage-2 Multimodal Fusion (`70/30` `Farol` + `Talhe` in `./lume inspect`, `72.12%` pair acc). |
| **Lume Lapida 1.2** | **Shipped (Active)** | Warm `Qwen3-4B` worker bake-off | `$0` local hook/title writer & strict-JSON triage reusing warm `Qwen3-4B-Instruct` in `./lume worker` (`POST /generate_json`, zero extra VRAM), `Farol 3.1`-reranked (`91.7%` factual gate, `+8.40` lift). |
| **Lume Farol 3.2 / 4.0** | **Next (Multimodal + Multi-Channel)** | `>=200` `/storage` `.mp4` renders + `>=100` multi-channel Studio retention clips | Learned Stage-2 multimodal video/audio prosody (`Qwen3-VL-Embedding` / `Whisper` prosody) + full multi-channel cross-niche viral transfer (`docs/FAROL-4-0-RESEARCH-BACKLOG.md`). |
| **Lume Veio 2.0** | **Planned** | `>=40` selected/rejected episodes with matured `1w` outcomes | Learned episode-level viral yield ranker replacing the UCB1 lane bandit using `veio_discoveries` feedback logs. |
| **Lume Faísca 1.1** | **Planned** | `~50–100` graded reply interventions | Re-fit Best-of-N Reply Ranker + causal lift estimator (`tau_hat`) from matured `reply_outcomes` + weighted owner judgments. |
