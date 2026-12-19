# Lume Farol 4.0 — TikTok Algorithm Reverse-Engineering, Multi-Channel & Experimentation Blueprint

**Status:** Persistent Research Backlog & Standing Training Directive (Active for `Farol 3.1` → `Farol 3.2` → `Farol 4.0+`)  
**Scope:** Engineering memory for all future training sessions. Strictly public-repo sterilized (no private handles, personal names, or local paths).

---

## 1. Standing Experimentation Philosophy (All Future Model Training)

Whenever training **`Lume Farol 3.1`**, **`Farol 3.2`**, **`Farol 4.0`**, or any companion model where compute cost is low (local GPU or free-tier cloud credits — i.e., mainly wall-clock time):

1. **Explore aggressively, iterate freely:** Do **not** stop at the first working model. Run wide, structured hypothesis sweeps (feature engineering, prompt/rubric variants, loss functions, non-linear probes, GBDT/MLP/residual-adapter architectures, cascading heads, calibration methods, teacher mixtures, sample weighting).
2. **Expect and welcome failed experiments:** It is explicitly acceptable to test unconventional ideas that fail, diagnose *why* they failed, and train another challenger. Keep a concise ablation table of every tested hypothesis so discoveries compound rather than repeat.
3. **Hard scientific guardrails remain non-negotiable:** Every experiment is judged strictly on **zero-leakage** episode-grouped 5-Fold CV, source-disjoint blind temporal hold-out, channel-disjoint unseen creators, `>=60s` monetizable non-regression, calibration (ECE/Brier), and all 9 `./lume bench` promotion gates. Never promote a challenger that wins only by overfitting.

---

## 2. Reverse-Engineering the TikTok Distribution Algorithm (Core Thesis for `Farol 4.0`)

TikTok's recommender does **not** evaluate clips with a single flat regression score. Empirically and architecturally (cascading multi-stage retrieval + real-time bandit pool escalation), a clip must clear **four distinct algorithmic gates**. `Lume Farol 4.0` should explicitly model each gate rather than collapsing everything into one noisy `log(views)` target:

| Algorithmic Pool / Gate | What TikTok Measures in Real Time | Primary Failure Mode | What `Lume Farol 4.0` Must Predict & Optimize |
| :--- | :--- | :--- | :--- |
| **Gate 1 — Pool 1 (`0–300` views): Instant Scroll-Stop** | `retention_2s_pct`, `retention_5s_pct`, swipe-away rate in first 1–3s, audio/visual clarity | Opening silence, vague warm-up, low vocal energy, muddy visual framing, academic jargon in line 1 | **`P(retention_5s)` head** trained directly on TikTok Studio 2s/5s retention + **Opening-5s Multimodal Hook** (Whisper 5s audio emotion embeddings + `Qwen3.5-4B` opening keyframes + `Talhe 1.1` dead-air/motion) |
| **Gate 2 — Pool 2 (`300–3k` views): Hold, Watch-Time & Rewatch** | `avg_watch_sec`, `completion_pct`, holding past `30s`/`60s` cliffs (`>=60s` Creator Rewards), rewatch/loop rate, low mid-clip drop-off slope | Mid-clip boredom plateau (long static shot + abstract detour), anticlimactic ending, bloated pacing | **`E[completion_pct]` & `E[avg_watch_sec]` heads** + **Second-by-Second Retention Drop-Off Detector** trained by aligning `studio_analytics.retention_curve_json` cliffs with transcript turns, silence gaps, and static shots |
| **Gate 3 — Pool 3 (`3k–30k+` views): High-Intent Social & Cross-Bubble Contagion** | **Saves/Bookmarks**, **Shares (DM/WhatsApp)**, **Comment Depth & Back-and-Forth Threads** (higher weight than passive likes), **Follows per View**, engagement across *multiple* interest clusters | "Nice clip, scroll on" (agrees with choir only, zero urgency to share, save, or argue) | **`E[saves + shares]`, `E[comment_velocity]`, `P(breakout >= 3k)`** + **Virtual Brazilian Audience Panel** measuring both mean appeal AND **cross-persona polarization variance** (`supporter_share × skeptic_debate`) |
| **Gate 4 — Long Tail (`Day 3–30`): Search & Topic Indexing** | `search_traffic_pct`, keyword match between spoken first 10s / cover text / caption and live TikTok search queries | Unsearchable vague titles ("ele falou tudo"), missing concrete entity/topic anchor | **Searchability & Evergreen Score** calibrated against `studio_analytics.search_traffic_pct` and `channel_audience_analytics.search_queries` |

### Additional TikTok Mechanics to Reverse-Engineer & Model
1. **Cascading Probability Fusion:** Test combining gate heads multiplicatively / log-additively:
   $$\log \hat{S}_{\text{cascade}} = w_1 \log \hat{P}(\text{Gate 1: 5s Hold}) + w_2 \log \hat{P}(\text{Gate 2: Completion}) + w_3 \log \hat{P}(\text{Gate 3: Social Breakout}) + w_4 \hat{S}_{\text{search}}$$
   A video with a 95/100 payoff but a 15/100 opening-5s hold dies in Pool 1 — multiplicative gating captures that bottleneck far better than an unweighted average.
2. **Context-Debiased Residual Labels (Content Quality vs. Timing Luck):** Fit a lightweight nuisance model $\hat{y}_{\text{context}}$ from `(channel_id, published_hour, weekday, channel_7d_momentum, buzz_matched)` using `channel_audience_analytics.active_hours`. Train `Farol 4.0` on **residualized performance** so great clips posted at weak hours are not mislabeled, while a separate **Scheduling Optimizer** schedules posts `1–2h` before peak viewer windows.
3. **Topic Saturation & Audience Fatigue Decay:** Compute cosine similarity between each candidate clip's embedding and the channel's last `7–14 days` of published clips. Test whether posting near-duplicate topics back-to-back triggers distribution cannibalization (and penalize overly redundant topics automatically in `./lume plan` / `./lume package`).
4. **Loop / Rewatch Ending Mechanics:** Measure whether clips that end sharply on a punchline/twist or seamlessly bridge back into the opening claim earn higher `completion_pct` and `avg_watch_sec > duration_sec` (>100% rewatch!).
5. **Length-Conditioned Thresholds (`<30s`, `30–59s`, `60–90s`, `90s+`):** TikTok benchmarks completion rate relative to duration peers, while `>=60s` clips compete on total watch seconds and Creator Rewards retention. Test explicit duration-conditioned calibration curves and gate thresholds per stratum.
6. **Comment-Spark vs. View-Only Tradeoff Analysis:** Analyze empirically when high comment velocity lifts FYP distribution vs. when purely entertaining/relatable clips break out via high completion + shares with lower comment density.
7. **Title-Casing Invariance (`Farol 3.2`/`4.0`):** Normalize ALL-CAPS cover titles to sentence case before LLM embedding (retaining capitalization ratio strictly as an explicit optional stylometry feature if validated) so identical copy never gets penalized purely for on-screen ALL-CAPS formatting.

---

## 3. Eight Concrete Technical Leaps to Benchmark for `Lume Farol 3.2 / 4.0`

All designed for small-to-medium N (`500–2,500` clips) on a single local consumer GPU + free-tier cloud teacher extraction:

0. **Cross-Family Frozen Dense 30B + Native Video Cloud Teacher (`meta-models/Muse-Glimmer-1.5-30B`):**
   - Add Meta's Apache 2.0 **`Muse-Glimmer-1.5-30B`** (29.6B **dense** active parameters per token + native `ViT-G/14` temporal image/video perception encoder + 200k+ multilingual BPE tokenizer) to `scripts/modal_extract_teacher.py` alongside `Qwen4-35B-A3B` and `Qwen3-Embedding-8B`.
   - **Strictly FROZEN as-is (NEVER fine-tune 30B weights on small N):** Extract frozen hidden-state embeddings (text-only for Stage 1, and native video frames + transcript/title on `/storage` `.mp4` renders for Stage 2 multimodal) on Modal A100-80GB, fit heavily regularized inside-fold probes, and distill soft logits into our local `4B` student.
   - Always run a strict 3-way zero-leakage `./lume bench` ablation: `Qwen` teachers alone vs. `Muse-Glimmer-1.5-30B` alone vs. **Cross-Family Ensemble (`Qwen4 + Qwen3-Emb-8B + Muse-Glimmer-1.5-30B`)**, promoting only what clears all `9/9` gates.

1. **Channel-Conditioned Dual-Head `Farol 4.0` + Cross-Channel Router:**
   - Factorize scoring into `Shared Multi-Channel Trunk` + shrunk per-channel residual adapter (`L2`-regularized toward `0` so new channels immediately inherit the full shared trunk and smoothly specialize as they reach `30–50+` mature clips).
   - Enable a **Cross-Channel Clip Router** (`./lume route`) that scores a mined candidate across every active channel profile and recommends where it fits best.
2. **Multi-Task TikTok Studio Retention & Engagement Heads:**
   - Jointly predict `P(retention_5s)`, `E[completion_pct]`, `E[comment_velocity]`, `E[saves+shares]`, and `P(breakout >= 3k)` from frozen `Qwen3-4B` + cloud teacher distilled representations.
   - Surface pre-render editorial diagnostics (e.g., *"strong 42% completion payoff, weak 5s hold -> tighten first 3 seconds"*).
3. **"Virtual Brazilian Audience Panel" (Zero-Training Multi-Persona Logit Stress Test):**
   - Score every clip via single-token Yes/No logits across 5 distinct PT-BR viewer personas (warm local `Qwen3-4B` or cloud teacher):
     1. Everyday exhausted worker (practical relatability / daily life impact)
     2. Skeptical / opposing-camp viewer (organic debate & comment-chain trigger)
     3. Loyal aligned supporter (WhatsApp/DM share & save intent)
     4. Fast pop-culture scroller (0–3s pattern-interrupt strength)
     5. Non-political curious viewer (zero jargon, self-contained clarity)
   - Extract both **persona means** and **cross-persona variance (`std`)** as zero-overfit viral contagion features.
4. **True Multimodal Opening-5s Audio Emotion + Visual Attention (`$0` Local):**
   - Extract **Whisper encoder embeddings** on `[0s, 5s]` (capturing vocal indignation, irony, laughter, pitch dynamics, cadence) + **`Qwen3.5-4B` visual keyframe embeddings** at `0.5s`, `2.5s`, `5.0s` (framing, eye contact, caption readability, motion) from the external media archive (`CLIP_ML_MEDIA_ARCHIVE_DIR`), fused with `Talhe 1.1` edit metrics in a learned Stage-2 Multimodal Probe.
5. **Retention-Curve Aligned Second-by-Second Drop-Off Detector:**
   - Align sharp drops in `studio_analytics.retention_curve_json` with transcript windows, pauses, and static-shot durations to build a pre-upload timestamped boredom/drop-off critic inside `./lume inspect`.
6. **Context-Debiased Residual Labels + Active-Hours Scheduler:**
   - Decouple content quality from upload-hour luck using `channel_audience_analytics.active_hours` and `veio_discoveries.buzz_matched`.
7. **Uncertainty-Aware Portfolio Bandit (`Exploit + Smart Explore`):**
   - Allocate daily slates via Contextual Thompson Sampling / UCB across topic/style/speaker embedding clusters (e.g., ~75–80% highest-expected-value Exploit + ~20–25% high-uncertainty Smart Explore) to permanently prevent single-style mode collapse while expanding the empirical frontier.

---

## 4. Multi-Channel Portfolio Plan (`Channel 1` + `Option 1` + `Option 3` Experiment)

| Channel Slot (`channel_id`) | Concept & Strategic Role | ML & Data Role for `Farol 4.0` |
| :--- | :--- | :--- |
| **`primary` (Channel #1 — Active)** | Single-speaker flagship commentary channel (`6–9` clips/day, `>=40%` `>=60s`) | High-density baseline anchor; richest historical telemetry, Studio retention, and archived `.mp4` renders. |
| **`multi_voice_hub` (Channel #2 — Option 1, Core Expansion)** | Multi-voice Brazilian radical-left / collective commentary hub (history, geopolitics, debates, analysis across 6–8+ speakers) | Unlimited daily `>=60s` source supply; highest zero-shot `Farol 3.0` transfer (`71%–76%`); teaches `Farol 4.0` **speaker-invariant** virality. |
| **`everyday_econ_lab` (Channel #3 — Option 3, Experimental)** | Work, everyday economy, cost of living & mainstream pop-culture commentary (widest non-militant audience) | Deliberate **exploration & data-collection channel**: tests broad-audience relatability, comment polarity, and cross-niche transfer to make `Farol 4.0` dramatically stronger across all channels. |

---

## 5. Multi-Channel Engineering Checklist (To Execute Before Launching Channel #2 / #3)

Before onboarding the new channels into production, `clip-ml-lab` needs a clean, backward-compatible multi-channel upgrade (all existing rows automatically default to `channel_id = 'primary'`):

1. **SQLite Schema Migration (`scripts/telemetry_db.py` & `harness/src/vault.rs`):**
   - Add `channel_id TEXT NOT NULL DEFAULT 'primary'` to `clips`, `lume_clip_state`, `lume_runs`, `studio_analytics`, and `channel_audience_analytics` (with composite indexes on `(channel_id, ...)`).
   - Add `channel_id` to `comments_telemetry.db` (`comments`, `our_replies`, `comment_experiments`) so `Lume Faísca` maintains separate voice/caps/holdouts per channel.
2. **Multi-Channel Configuration (`models/channels.example.json` + gitignored `data/channels.json`):**
   - Per-channel config map: `channel_id`, `profile_url`, `source_channels`, `speaker_query`, `archive_dir`, `media_archive_subdir`, `used_windows_file`, `daily_ceiling`, `min_ge60_share`, `veio_lanes`.
3. **Rust Harness & MCP CLI Flag (`--channel <id>`):**
   - Support `--channel <id>` (default `primary`) across `./lume plan`, `./lume package`, `./lume inspect`, `./lume publish`, `./lume daily`, `./lume intraday`, `./lume studio-ingest`, `./lume curves`, `./lume engage`, `./lume vault`, and all 6 `./lume mcp` tools.
   - Partition `data/staging/` outputs and `/storage` media archive paths cleanly by `channel_id` (e.g., `$CLIP_ML_MEDIA_ARCHIVE_DIR/<channel_id>/<clip_id>.mp4`) with zero collisions.
4. **Per-Channel Views in Local Web Dashboard (`./lume web`):**
   - Channel filter dropdown in Benchmarks, Logs, Curves, and Human Judging so performance, retention curves, and calibration can be inspected per channel or pooled.
5. **External Agent Integration Templates:**
   - Standardized per-channel agent workspace contract (pointing each channel's agent at the same `./lume` harness with its own `--channel <id>` and isolated `USED-WINDOWS.txt`).

---

## 6. Local-First SLM Autonomy Roadmap (Minimizing Proprietary Model Spend)

Long-term architecture goal: run **100% of editorial judgment, discovery, clip proposing, scoring, title writing, and post-render QA locally on `Lume` SLMs**, restricting proprietary frontier models strictly to browser computer-use and thin exception supervision — while **beating** frontier zero-shot baselines on real-world channel outcomes.

| Gap | Deliverable | Status | Scope & Design |
| :--- | :--- | :---: | :--- |
| **Gap 1 — Retire Daily Proprietary Scouts + Hybrid Seed Feeder** | `./lume propose` + `./lume backlog` + `./lume scout-audit` + `veio_seed_sources` (`scripts/lume_propose.py`, `scripts/lume_veio.py`) | **Shipped (v1.1)** | Exhaustive 4-scale CPU scan (`Bateia 1.3`) + PT-BR sentence/pause snapping + warm `Farol 3.1` reranking + anti-Goodhart `Lapida 1.2` triage/titles + persistent `clip_backlog`. Includes graduated multi-clip fatigue (`3/5/8` clips by episode length + backlog-saturation cooldown so videos don't repeat daily) and **Hybrid Sonnet Seed Absorption (`veio_seed_sources`)** so guest channels/queries found by Sonnet are permanently monitored locally at `$0`. |
| **Gap 2 — Deterministic `Talhe`-Native Renderer (Auto-Fixes `WARN`s)** | `./lume render` (Roadmap) | **Planned** | Eliminate per-batch LLM FFmpeg scripting tokens and fix the 4 recurring `Talhe 1.1` `WARN`s structurally (32/40 recent renders): hard-coded mobile safe-zone margins (`pad_right_safe_zone` 17×, `raise_captions_above_bottom_ui` 3×), automatic `6–8s` punch-in keyframes (`increase_visual_pacing` 12×), auto-trim of mid-clip pauses `>0.65s` (`tighten_mid_silence_gap` 10×), local MediaPipe/OpenCV speaker-centered crop, word-level Whisper `.ass` captions, and real-frame cover extraction. |
| **Gap 2.5 — Ambitious Rebuttal Cross-Cut Editing** | `./lume render --with-context-cut` (Future R&D) | **Planned (Advanced)** | Original multi-source storytelling: when a speaker responds to criticism from another creator/podcast, local `Qwen3-4B` detects the reference (`{critic, claim, show}`), retrieves & Whisper-verifies the exact 4–6s source quote (strict factual alignment gate so zero wrong quotes are ever spliced), and builds a high-originality cold open (`[4–6s critic clip with source tag] → hard cut → rebuttal`). Boosts TikTok originality signals and 3s conflict hooks. |
| **Gap 3 — Semi-Deterministic Browser Supervisor** | Playwright/CDP Uploader & Studio JSON Interceptor (Roadmap) | **Planned** | Keep proprietary computer-use strictly as an exception handler when TikTok Studio changes DOM/modals, executing routine uploads, scheduling, and Studio analytics pulls via deterministic local browser automation. |

---

## 7. Autonomous Creative Editing Architecture (Avoiding the "Fixed-Preset Box")

Hard-coding 4 discrete editing templates traps the editor's ceiling. Conversely, letting a 4B LLM write raw FFmpeg filtergraphs causes broken renders. The frontier solution splits **creative direction** from **deterministic compilation**:

1. **Composable Multi-Track Timeline DSL (Atomic Primitives, Not Rigid Presets):**
   - The local Edit Director outputs a typed multi-track Timeline JSON composed from universal pro-editing primitives, compiled deterministically by Rust/FFmpeg with hard-enforced mobile safe zones:
     - **Timeline Slices:** `slice(src, t0, t1, speed)` — arbitrary reordering, flash-forwards, mid-detour jump-cuts, reaction cutaways, or multi-source rebuttal splices.
     - **Camera Keyframes:** `camera(t, mode=speaker_closeup | wide | split_2cam | punch_in(1.18x) | slow_push | freeze_frame(0.8s))`.
     - **Audio & Rhythm:** `audio(t, op=j_cut(-0.4s) | l_cut(+0.4s) | silence_drop | subtle_sfx | speed_ramp | music_bed)` — J-cuts/L-cuts bridge visual transitions seamlessly.
     - **Safe-Zone Graphic Overlays:** `overlay(t0, t1, type=headline_card | stat_callout | quote_highlight | source_badge | word_pop)` synced to exact Whisper word timestamps.
2. **Viral Edit Playbook (Reverse-Engineered via `Muse-Glimmer-1.5-30B` Video Perception):**
   - On Modal (ephemeral `/tmp`, zero retained media), feed `50–100+` real `100k–1M+`-view viral commentary/debate short-form clips into **`Muse-Glimmer-1.5-30B`** (`ViT-G/14` with temporal `Time: <s>s` markers) to reverse-engineer their exact timestamped Timeline DSL & rhetorical edit anatomy.
   - Use this playbook in two ways:
     1. **RAG Edit References:** For every new clip, retrieve the 3 most structurally similar viral timelines as live in-context demonstrations.
     2. **Distilled Local 4B Edit Director (QLoRA *does* work here):** Unlike noisy scalar view ranking (`n=263`), structured Timeline DSL generation has dense token-level supervision — fine-tuning a local `4B` Edit Director on `500–1,000` reverse-engineered viral timelines + synthetic edit critiques yields genuinely creative, valid Timeline JSONs locally.
3. **Two-Stage `Post-Edit Potential` + Narrative-Aware Post-Edit Critique + Discard Telemetry:**
   - `Farol` emits both `raw_score` and **`post_edit_potential`** (predicted score if Gate 1 / pacing is repaired by editing), rescuing clips with weak warm-ups and elite payoffs (`raw=42, potential=84`) instead of discarding them.
   - `./lume inspect` evaluates BOTH technical/audiovisual quality (`Talhe`) AND **edited narrative-arc coherence** (verifying that flash-forwards tease without spoiling, jump-cuts preserve grammar, and the final render clears the upload bar).
   - Every failed post-edit render is discarded *before* upload and logged (`raw_clip, timeline_dsl, post_edit_score, reject_reason`) into SQLite to calibrate both `post_edit_potential` and the Edit Director.

---

## 8. Five Excellence Upgrades Required for True `Farol 4.0` (No Slop Standard)

Passive waiting on 1–3 small accounts alone will **not** produce a frontier-class `Farol 4.0`. To truly excel on all four `4.0` pillars:

1. **Large-Scale Ephemeral Multimodal Pretraining Corpus (`3,000–5,000` Clips, Zero Retained Media):**
   - Don't wait 6 months for `primary` alone. Ephemerally decode `3,000–5,000` high-contrast viral vs. flop commentary shorts across `50+` PT-BR & EN creators into `/tmp`, extract dense audio+video+pacing `.npz` vectors + reverse-engineered Timeline DSLs, and delete the `.mp4` immediately.
2. **Dense Temporal Video & Acoustic Contours (Not 3 Static JPEGs + Flat RMS):**
   - Sample `1–2 fps` across `[0–10s]` + cut transitions (`12–20` frames) via native video teacher **`Muse-Glimmer-1.5-30B`**, fused with temporal motion acceleration, cut-to-speech alignment, and continuous vocal arousal/pitch/rate contours (`Whisper` encoder / `Wav2Vec2`).
3. **Controlled Causal Edit Experiments (Not Pure Observational Guesswork):**
   - Once `./lume render` is live, randomize a clean `20%` holdout of edit techniques (e.g., J-cut / flash-forward / stat-callout vs. straight cut) to estimate **true causal lift (`tau_hat`)** on TikTok Studio `2s`/`5s`/`completion` retention.
4. **Upgrade the Local Student Backbone (`Qwen3.5-4B` VL + Audio Encoder):**
   - Benchmark native multimodal local student backbones (`Qwen3.5-4B` vision+text + `Whisper` audio encoder) rather than staying locked to text-only `Qwen3-4B` out of habit.
5. **High-Taste Guardrails Against Clickbait Drift:**
   - Optimize joint **TikTok Studio `saves/view` + `follows/view` + Beta-shrunk `./lume judge` owner taste preferences** so neither `Farol 4.0` nor the Edit Director drifts toward cheap engagement bait.


