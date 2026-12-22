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
| **`primary` (Channel #1 — Active)** | Single-speaker flagship commentary channel (4 or 9 clips/day during the volume test; no `>=60s` target since Dec 21) | High-density baseline anchor; richest historical telemetry, Studio retention, and archived `.mp4` renders. |
| **`multi_voice_hub` (Channel #2 — Option 1, Core Expansion)** | Multi-voice Brazilian radical-left / collective commentary hub (history, geopolitics, debates, analysis across 6–8+ speakers) | Unlimited daily `>=60s` source supply; highest zero-shot `Farol 3.0` transfer (`71%–76%`); teaches `Farol 4.0` **speaker-invariant** virality. |
| **`everyday_econ_lab` (Channel #3 — Option 3, Experimental)** | Work, everyday economy, cost of living & mainstream pop-culture commentary (widest non-militant audience) | Deliberate **exploration & data-collection channel**: tests broad-audience relatability, comment polarity, and cross-niche transfer to make `Farol 4.0` dramatically stronger across all channels. |

---

## 5. Multi-Channel Engineering Checklist (To Execute Before Launching Channel #2 / #3)

Before onboarding the new channels into production, `clip-ml-lab` needs a clean, backward-compatible multi-channel upgrade (all existing rows automatically default to `channel_id = 'primary'`):

1. **SQLite Schema Migration (`scripts/telemetry_db.py` & `harness/src/vault.rs`):**
   - Add `channel_id TEXT NOT NULL DEFAULT 'primary'` to `clips`, `lume_clip_state`, `lume_runs`, `studio_analytics`, and `channel_audience_analytics` (with composite indexes on `(channel_id, ...)`).
   - Add `channel_id` to `comments_telemetry.db` (`comments`, `our_replies`, `comment_experiments`) so `Lume Faísca` maintains separate voice/caps/holdouts per channel.
2. **Multi-Channel Configuration (`models/channels.example.json` + gitignored `data/channels.json`):**
   - Per-channel config map: `channel_id`, `profile_url`, `source_channels`, `speaker_query`, `archive_dir`, `media_archive_subdir`, `used_windows_file`, `daily_ceiling`, `veio_lanes`.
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

---

## 9. Technical Audit Findings & `Lume 4.0` Frontier ML Blueprint (2026-12-20)

This section records the concrete statistical traps, `Farol 3.1` root-cause defects, and upgraded 8-model roadmap identified in the December 20, 2026 technical audit. **All Phase 1 hygiene/parity fixes are already shipped; Phase 2 & Phase 3 below are the execution blueprint for `Farol 4.0` and companion v2/v3 models.**

### 9.1 `Farol 3.1` Root Causes to Fix in `Farol 4.0` (Zero New Data Required)
1. **Transcript truncation (`scripts/score_v2_0.py`):** `_clip_card` truncates transcripts to `max_transcript_chars=420` and `_embed_prompt` caps at `520` chars / `256` tokens, slicing off the punchline of `>=60s` clips.
2. **Rubric trailing-space artifact:** The rubric prompt ends with `"Responda apenas Sim ou Não: "`, causing subword tokenization artifacts when extracting `"Sim"`/`"Não"` logits (severe skew `-2.17` to `+0.80` → inverted weights on `scroll_stop_hook` `-0.0291` and `br_relatability` `-0.0616`).
3. **Prompt-inclusive pooling & PCA loss:** `last_hidden_state[0]` blends 50% full-sequence mean (mixing static Portuguese boilerplate into every vector) + 50% final token, then discards `99.4%` of `2,560` dims via unsupervised PCA (`k=4..16`) before hand-tuned fixed branch weights (`PRIMARY_BLEND_3_1`).
4. **Companion attenuation (`lume-talhe-1.1`):** Registry originally reported `ρ=+0.3781` at `n=37`, whereas `n=82` (`174` clips) attenuated to `ρ=+0.1643` views and `-0.0037` comments because flat global cuts/min conflates fast hooks (`0–5s`) with jarring mid-clip cuts.

### 9.2 Six Zero-New-Data `Farol 4.0` Architectural Leaps (Local `Qwen3-4B`)
1. **Dual-Space `N × N` Kernel Ridge & Exact Analytical LOO-CV:** Replace unsupervised PCA (`k=16` on `d=2560`) with Representer-Theorem dual-space RBF/cosine Gram matrices (`K = XXᵀ`, just `263×263`!), retaining 100% of dimensions and tuning `λ` via the exact Hat-matrix Leave-One-Out CV formula in `<5 ms`.
2. **Mid-Upper Layer Probing (`0.60L–0.80L`) + `PromptEOL` + Shared KV-Cache:** Sweep intermediate layers (where rhetorical tension/stance peaks), replace prompt-inclusive mean pooling with single-token `PromptEOL` after a compression suffix (e.g. `"Resumo em uma palavra:"`), fix the rubric trailing space, and share one `past_key_values` KV-cache prefix across all rubric/persona questions (`9` forward passes → `~1.8` pass equivalents, **`~5×` speedup**). **Measured (Dec 21, `farol4_forward.py`):** six rubric questions packed in one sequence with a branch mask → `1.84 → 1.31 s/clip` (`-29%`) and `3,725 → 2,802 MB` peak vs the cloned-cache version. Sharing one header between the analysis and rubric prompts too is faster (`0.88 s`) but was **rejected**: rubric-only Block-LOO fell `63.1% → 53.5%`.
3. **Token-Level Surprisal `S(t)` & Predictive Entropy `H(t)` Curves:** From the same forward pass (zero extra compute), extract `S(t) = -log P(w_t | w_<t)` and `H(t)` across 5 temporal bins to detect the viral information-gap signature (low 0–2s entropy, high-surprisal twist in 2–5s, sustained mid-clip curiosity variance, payoff resolution drop). **Status:** slice now starts at the exact transcript character offset (the first version dropped the first spoken token on 834/837 clips); surprisal-only signal is unchanged by the fix (`62.2% → 62.3%`).
4. **Discrete-Time Survival (Hazard) Retention Head:** Replace scalar completion averages with per-bin exit hazard `h(t) = P(swipe at t | still watching at t-1)` over TikTok Studio second-by-second retention curves (`S(t) = ∏(1 - h(t))`), unifying 5s hold, length-conditioned completion, and exact drop-off detection.
5. **Counterfactual Leave-One-Clause-Out (`LOCO`) Hook Surgery:** Score prefix perturbations (`drop first sentence`, `drop filler clause`, `start at peak-surprisal sentence`) and compute `Δf = f(clip_trimmed) - f(clip_raw)` to hand `Propose` and `Lapida` exact timestamped hook cuts (`Δf >= +8 pts`).
6. **Split-Conformal Intervals `[L_i, U_i]` + Intraday Early-Velocity Forecasting:** Wrap `Farol` in split-conformal prediction calibrated on temporal holdout residuals (route high `L_i` → Exploit, wide/high `U_i` → `Quilate`/Explore, low `U_i` → auto-reject), and train a `1h/3h/6h → 7d log-views` forecaster so bandit rewards arrive in hours instead of a week.

### 9.3 Statistical-Trap Fixes for Existing `Farol 4.0` Bets

| Planned Bet | Small-N / Statistical Trap | Required ML Reformulation |
| :--- | :--- | :--- |
| **4-Gate TikTok Simulator** | Multiplying 4 noisy regressors amplifies variance (Jensen's inequality) & ignores right-censoring | Discrete-time survival hazard head `h(t)` + L2-regularized log-odds stacking strictly on OOF predictions |
| **Context-Debiased Residuals & Topic Decay** | Naive cosine decay conflates topic fatigue with temporal drift & posting-hour luck | Hierarchical mixed-effects baseline (cyclic hour splines + 14d rolling channel baseline + learned decay `τ`) |
| **Cross-Family Cloud Teacher Distillation** | Direct scalar distillation inherits teacher verbosity/length bias | Pairwise Ranking Margin + Temperature-Scaled KL on matched duration buckets + `σ_teachers` disagreement dampener |
| **Channel-Conditioned Residual Adapter** | Per-channel heads either memorize identity or over-shrink small channels | Empirical Bayes / James-Stein shrinkage (`∝ 1/n_c`) + orthogonal topic-channel projection |
| **Virtual Brazilian Audience Panel** | 5 personas on 4B suffer prompt-order/sycophancy correlation | Bradley-Terry pairwise comparisons + empty-clip null-logit calibration + preference-rank entropy |
| **Multimodal 0–5s Audio + Keyframes** | Concatenating `d>4000` vectors on `n~262` recreates curse of dimensionality | Start with 10–15 compact physical causal scalars (rate accel, pitch/energy contrast, 0–2s optical flow, face ratio, subtitle latency) before dual-kernel fusion. **Tested pre-edit (Dec 21): rejected.** 8 raw-audio 5s scalars on 258 clips add no significant lift over `Farol 4.0`; the one correlated scalar (dynamic range) mostly identifies the episode's recording chain (`REPORTS/source_prosody_ablation.md`). Re-test when `>=125` clips have 5s-hold labels (46 today) |
| **Exploit + Smart Explore Bandit** | Epsilon-greedy wastes slots on Tier C; naive UCB assumes stationarity | Discounted / Sliding-Window Thompson Sampling constrained by split-conformal lower bounds |
| **Timeline DSL + 20% Causal Experiments** | Raw 4B outputs break syntax; raw view averages have huge outlier variance | Constrained Grammar Decoding (JSON Schema / CFG) + **CUPED** evaluation (using `Farol` pre-edit score as covariate, cutting sample size 40–60%) |
| **3k–5k Ephemeral Corpus** | 20 creators reacting to the same viral news event causes story-arc leakage | MinHash/cosine 7-day story-arc clustering before train/val splits + within-cluster pairwise ranking |

### 9.4 Full 8-Model Frontier Upgrade Plan (Phases 2 & 3)

| Model | Target Upgrade | Core Frontier Technique | Target Gate |
| :--- | :--- | :--- | :--- |
| **`Farol 3.1 → 4.0`** | Dual-space kernel + single-pass + hazards + conformal | `N×N` Kernel Ridge (exact LOO-CV), `0.60–0.80L` `PromptEOL`, KV-cache prefix sharing, surprisal curves, discrete-time hazards, split-conformal intervals | CV-to-blind gap `<2 pp`; blind temporal `>70%`; `~5×` throughput |
| **`Bateia 1.3 → 2.0`** | Slang-robust sub-ms filter | Shared-contract Core-8 (done!) + compiled Char-Ngram / subword FastLinear + **Prosodic Dissonance** (Whisper energy vs lexical sentiment polarity for deadpan irony) | Zero Rust/Python drift (`<1e-4`, enforced in CI!) |
| **`Veio 2.0 → 3.0`** | Debiased adaptive discovery | Positive-Unlabeled (`PU`) Learning (Elkan-Noto propensity) + Contextual `LinUCB` channel bandit + **YouTube Crowd Timestamp-Comment Density** (`MM:SS` comments/hr) | Eliminate selection-bias drift at `n > 300` episodes |
| **`Propose 1.0 → 2.0`** | Optimal cut boundaries & diverse slates | **1D DP Saliency Optimization** over surprisal + prosody + silence, `LOCO` hook trimming, and **Determinantal Point Process (DPP)** slate selection | Higher first-pass usable clip rate & stronger 0–3s hook density |
| **`Quilate 1.1 → 2.0`** | Uncertainty-gated tie-breaker | Trigger **only** inside `Farol`'s conformal band (~70% latency savings); 3-question micro-rubric + Dawid-Skene / Bradley-Terry log-odds + position-swap debiasing | `>65%` blind on uncertain pair slice |
| **`Lapida 1.2 → 2.0`** | Outcome-grounded writer | Best-of-N + DPO / `MIPROv2` prompt optimization on real retention + Judge Studio preferences (`n=271`), NLI entailment factual gate, CFG Timeline DSL decoding | Factual gate `>98%` aligned with live 5s hold & completion |
| **`Talhe 1.1 → 2.0`** | Phase-aligned pacing critic | Replace flat global cuts/min with **Cut-to-Prosody Phase Alignment**, Hook-vs-Body Pacing Ratio (`0–8s` vs body), and Optical-Flow energy synced to Studio drop-offs | `ρ > 0.30` on `n >= 100` clips |
| **`Faísca 1.0 → 2.0`** | Causal reply uplift | **Causal Uplift / CATE** (`T-Learner` / `X-Learner` on randomized holdout vs treated) + Owner-Preference Pairwise DPO on `reply_ab` judgments | Scale randomized holdout to `n >= 60`; maximize incremental threads/min |

### 9.5 Deferred Engineering Refactors (Low Urgency / Post-Training Day)
* Compact large float arrays inside `models/*.json` (`~10.2 MB` / `93%` of LOC) into binary `.safetensors`/`.npz` alongside tiny metadata JSONs.
* Consolidate shared feature/training helpers from `scripts/` (`59` flat files) into a clean `lume/` Python package and archive the 6 unreferenced legacy scripts.
* Auto-generate `README.md` model/leaderboard tables directly from `models/registry.json` during `prism_bench.py` runs.
* Replace hand-rolled CLI arg loops in `harness/src/main.rs` with `clap` once comfortable adding a crate dependency.

---

## 10. Master Step-by-Step Execution Roadmap (Milestones M0–M6 & Passive Tracks W1–W5)

**Operating rule:** Execute **one milestone at a time**. Do **not** pause offline engineering waiting for new live channel posts — over 80% of the leverage is unblocked right now on existing data (`263` mature own clips, `262` Studio retention curves, `531` BR Left clips / 34 channels, `154` `Veio` episodes, `174` `Talhe` clips, `271` Judge judgments, `24` viral playbooks). Only Tracks **W1–W5** genuinely wait on live outcomes.

### 10.1 Active Milestones (Accomplishments & Definition of Done)

| Milestone | Status | Core Accomplishments | Definition of Done |
| :--- | :---: | :--- | :--- |
| **M0: Stage 0 Residuals (R1–R5)** | **DONE** | R1 `modal_teacher.py` (`max_transcript_chars=2400`, `max_len=768`, `layer_frac=0.70`, `prompt_eol`, `meta_json` cache guard); R2 `judge_app.py` (`_open_read_conn` + `PoolKeeper` lock); R3 `models.rs` (remove silent `raw_output` fallback + malformed-JSON test); R4 CI blocking (`ruff`, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`); R5 `cmd_self_improve` `--train-challenger` hook writing to `data/challengers/`. | All 5 fixes merged, new unit tests pass, `audit_repo.py` ok, zero `\|\| true` bypasses in CI. |
| **M1: `PrismBench 2.0`** | **DONE** | SQLite-unified matched Track 4 (`channel_id` + `<60s`/`>=60s` + `±14d`), Top-K Selection Yield (`NDCG@5`, Top-20% median view lift, Breakout Recall@Top-20%), Track 2B Expanding-Window Walk-Forward CV + Episode-Cluster Bootstrap CIs, Track 2C Studio Retention & High-Taste Alignment, Conformal/AURC helpers, and hardened **13-gate promotion policy** (`11/13` baseline on `Farol 3.1`). | `prism_bench.py` reads SQLite `predictions`, writes `models/prismbench_leaderboard.json` + `REPORTS/prismbench-leaderboard.md`, archives snapshots in `REPORTS/history/`. |
| **M1b: `PrismBench 2.0` Completion** | **DONE** | M1b-1 wire `Farol 3.0/3.1` into Track 2B 3-window Walk-Forward (zero silent fallback); M1b-2 real `eval_conformal_calibration` & Exploit-slice gate; M1b-3 Track 5 companion reality metrics (`Propose` recall/diversity, `Veio` clips/hr & PU P@20, `Talhe` drop-off `ρ`, `Lapida` human pref & 5s delta); M1b-4 `--challenger` side-by-side eval CLI + frozen M1b baseline snapshot (`c93fc27`). | Real 3-window WF computed for `Farol 3.0`/`3.1`, explicit `walk_forward_fallback_used` guard, full Track 5 metrics, `--challenger` report tested, frozen snapshot saved in `REPORTS/history/`. |
| **M2: `Farol 4.0-alpha` (Local `Qwen3-4B`)** | **STAGED (Alpha)** | Isolated `farol4_features_core.py` + `extract_farol4_features.py` + `modal_extract_farol4.py` (2,400 chars, `max_len=768`, `PromptEOL`, `0.60L/0.70L/0.80L`, `DynamicCache.crop(-s_len)` KV-cache, stripped rubric `"Não:"` + null-logit calibration, 18-dim token surprisal/entropy); `train_lume_farol_4_0.py` + `score_farol_4_0.py` (Dual-Space Kernel Ridge + Hat-matrix exact LOO-CV, EB `1/n_c` BR-Left specialist **`64.56%`** / **`68.94%`** `10×`, Survival Hazard `C-Index=0.585`, `5s Hold ρ=+0.190`, `86.3%` Split-Conformal, `content_only`/`cross_creator` profiles, `3.59 GiB` VRAM, `1.54 s/clip`). Staged strictly at `data/challengers/lume_farol_4_0_alpha.json` (`11/13` on `n=306`; beats cloud-distilled `Farol 3.1` on exact `n=263` cohort: CV `70.54%`, WF `70.63%`, Blind `69.59%`). Champion `models/lume_farol_3_1.json` untouched until M4 closes `13/13`. | Challenger staged without touching Champion, ablation report & history archived, unit tests + local latency/VRAM verified; `M4` cloud distillation closes final 2 gates on Dec 15–20 shift. |
| **M2b: `Propose 2.0 + Veio` Yield Engine** | **DONE** | Persisted free YouTube `heatmap` & `chapters` + `±12s` comment timestamp clusters + ephemeral `/tmp` RMS peaks in `veio_video_meta` (`lume_veio.py`); widened Stage-1 funnel (`top_lt60=20, top_ge60=20`) with `bateia` + `crowd` + `novelty` pools, rhetorical-turn boundary snapping (`±12.5s`) & `cold_open_question` detection (`lume_propose.py`); passed `scoring_profile="content_only"` (`title=""`) pre-`Lapida` to eliminate `pseudo_title` depression; added adaptive `--target-tier-a 5 --max-episodes 10` mining + automatic Tier-A `clip_backlog` backfill; added `eval_propose_recall.py` & `tests/test_propose_2_0.py`. | Historical 17-episode (`82` GT clips) recall benchmark verified **`+23.2 pp`** Stage-1 full-pool recall (`47.6% → 70.7%`), **`+15.9 pp`** Recall@20 (`47.6% → 63.4%`), **`+4.9 pp`** Recall@10, **`+8.3 pp`** breakout recall (`66.7% → 75.0%`), `26.2%` `cold_open_question` rate, `0.049` intra-slate cosine; archived in `REPORTS/history/`. |
| **M3: Offline Companions** | **DONE** | Shipped & benchmarked all 5 offline companions (`f3112ea`): `Propose 2.0` (1D DP Saliency + `LOCO` hook trim + Greedy MAP `DPP` slate -> 17-ep Recall@10 `+7.32 pp`, Recall@20 `+17.07 pp`, Full-Pool `+24.39 pp` to `71.95%`); `Veio 3.0` (Elkan-Noto PU `c_hat=0.638` + Contextual `LinUCB` + YT `MM:SS` density -> `P@20` `85% → 90%`, Top-20 Expected Log-Yield `1.33 → 5.02`, staged); `Talhe 2.0` (Cut-to-Prosody Phase Alignment + Hook-vs-Body `0-8s` Pacing + Prosodic Dissonance -> `n=125` `ρ` `0.138 → 0.243`, Pair Acc `56.2% → 62.8%`, `>=60s` `66.4%`, staged); `Quilate 2.0` (conformal-gated 3-question micro-rubric + Bradley-Terry log-odds + swap debiasing -> `64.2%` GPU call savings on `±0.10` tie band); `Bateia 2.0` (Compiled Char-Ngram 3-5g FastLinear via FNV-1a signed hashing in Python + Rust `harness/src/models.rs` -> CV `59.3% → 60.1%`, `>=60s` `66.2% → 67.1%`, staged; Rust/Python parity `< 1e-4` enforced in `cargo test` & `pytest`). | All 5 companions implemented, benchmarked, unit-tested (`test_m3_companions.py` + Rust parity test), archived in `REPORTS/history/m3-companions-20261221.md`, CI green. |
| **M4: Cloud Distillation (`Farol 4.0`)** | **STAGED (`12/13` Gates)** | Added 7-day Story-Arc + Creator Cluster Dedup (`story_arc_dedup.py`: `8` BR-Left & `29` ext multi-creator arcs deduped, Story-Arc+Creator-Disjoint BR-Left **`65.30%` `3×` / `69.39%` `10×`**); extracted non-truncated `2,505`-clip `Muse-Glimmer-1.5-30B` (`0.70L PromptEOL`, full+hook) & `Qwen3-Embedding-8B` (full+hook) on Modal + fused `Qwen4-35B` & `ViT-G/14` video teacher into Disagreement-Damped (`1/(1+σ_teachers)`) Pairwise Margin + Temperature-Scaled KL distillation (`train_lume_farol_4_0_distilled.py`) + 12 physical AV scalars (`Stage-2` `65.11% → 65.53%`, `w_av=0.15`). On `n=306`: **`12/13` `PrismBench 2.0` gates PASS** (closed `generalization_gap_ok` `7.70 → 3.44 pp`!, WF `61.84% → 65.91%` [`+4.07 pp`], Blind `56.36% → 62.91%` [`+6.55 pp`], Conformal **`85.0%`**, Studio 5s `ρ=+0.179`, C-Index `0.575`). On apples-to-apples `n=263`: CV **`70.25%`**, WF **`70.90%`** (`gap=-0.65 pp`), Blind **`76.61%`** (`+13.84 pp` vs `Farol 3.1`!). Only tiny newest-22-clip `blind_ge60` (`62.65%` vs `75%`) remains before promotion; Champion `models/lume_farol_3_1.json` untouched. | Zero story-cluster leakage verified, `12/13` gates passing on `n=306`, `+3.44 pp` WF bootstrap over `4.0-alpha`, `76.61%` Blind on `n=263`, staged at `data/challengers/lume_farol_4_0.json`, archived in `REPORTS/history/farol-4.0-distillation-20261221.md`. **Superseded:** after the leakage audit and clean re-extraction the honest status is `11/13` (CV `70.76%`, WF `66.46%`, Blind `63.27%`, gap `4.3 pp`); see `REPORTS/history/farol4-features-prosody-20261221.md`. |
| **Sprint A: `Farol 4.0.2` + `PrismBench 2.1`** | **STAGED, not promoted** | Matched champion re-evaluation with paired bootstrap gates, causal external cutoffs, nested stacker weights, isotropic kernels, out-of-fold norms, proportional-hazards retention (previously fitted on zero clips), locally weighted conformal routing. 16/16 gates, but the walk-forward gain comes from one window and whitening adds nothing. See [`farol-4.0.2-sprint-a-20261221.md`](../REPORTS/history/farol-4.0.2-sprint-a-20261221.md) | W2 live shadow confirmation (`n >= 30`) before any promotion |
| **Sprint R: Reach First** | **ACTIVE** (R0, R1 done; R2, R4 running) | The goal is TikTok reach, not benchmark points. R0 found why `4.0` did not improve and fixed guest-channel collection: [`reach-diagnosis-20261221.md`](../REPORTS/history/reach-diagnosis-20261221.md). Steps in 10.3 | Each step names its own measure of views before it starts |
| **M5: `Lapida 2.0` & Causal Wiring** | **DONE** | Shipped `Lapida 2.0` NLI entailment factual gate (`scripts/lapida_2_0.py` wired into `scripts/hook_studio.py`: **`100.0%`** verified pass on `76` grounded titles, **`100.0%`** adversarial block on `320` synthetic hallucinations/slop) + outcome-grounded `MIPROv2` policy (`models/lapida_2_0_policy.json`, `+0.5583` log-views lift on `5–9`w titles); `Timeline DSL CFG` schema & repair decoder (`scripts/timeline_dsl_cfg.py`: `80.0% → 100.0%` valid parse rate on `30/30` viral playbooks); Two-Stage KL-Anchored `Faísca` Reply-Ranker DPO (`scripts/train_reply_ranker_dpo.py`: promoted to `models/reply_ranker.json`, owner OOF **`74.51%`** [`+5.88 pp` vs `68.63%` v1], engagement **`59.40%`** [`+0.44 pp` vs heuristic]); passive causal SQLite wiring (`scripts/causal_experiments.py` + `edit_experiments`/`causal_experiment_flags` in `telemetry_db.py`, CUPED `>=55%` variance reduction, Track W1 `<=24h` `n=64` `ρ=0.7839`). | All M5 gates cleared (`100%` factual gate, `100%` Timeline DSL parse, `74.51%` owner OOF DPO, SQLite causal tables & CUPED tested), archived in `REPORTS/history/m5-lapida-causal-20261221.md`, CI green. |
| **M6: Structural Cleanup** | **DONE** | Compacted all 6 large `Farol` model JSONs (`lume_farol_3_1.json` .. `v2_0_probe.json`) into compressed `.weights.npz` sidecars via `lume_core/artifacts.py` (`572,204 → 12,566` JSON lines = **`-97.80%`** LOC, `10.47 MB → 2.24 MB` = **`-78.6%`** bytes, max numerical drift **`<= 1.11e-7`**); created shared `lume_core/` Python package (`artifacts.py`, `metrics.py`, `storage.py`, `readme_sync.py`) & retired 4 dead unreferenced scripts (`benchmark_phase2.py`, `evaluate_unseen.py`, `train_v2_embedding_probe.py`, `train_lume_farol_2_1.py`); added automated `README.md` sync from `registry.json` & `prismbench_leaderboard.json` (`python3 -m lume_core.readme_sync --write` + `prism_bench.py --sync-readme`); migrated `harness/src/main.rs` hand-rolled CLI arg loops to `clap v4` derive with typed subcommands & full alias compatibility (`10/10` Rust tests, zero clippy warnings). | Tracked model JSON LOC dropped `97.80%` (`> 85%` gate), `lume_core/` shared package tested (`test_m6_structural.py`), `README.md` auto-sync verified in pytest, `clap` CLI tested & built, archived in `REPORTS/history/m6-structural-cleanup-20261221.md`, CI green. |

### 10.2 Genuinely Data-Constrained Live Wait Tracks (Collect Passively — Never Block M2–M6)

| Track | Trigger Threshold (SQLite) | What to Build When Triggered | Definition of Done |
| :--- | :--- | :--- | :--- |
| **W1: Intraday Velocity Forecaster** (**trigger met Dec 21:** `6h → 168h` `r = 0.98` on 45 clips; not built, R2 only covers channel heat) | `n >= 40` clips with `1h/3h/6h` + `7d` trajectories in `intraday_metrics` & `daily_metrics` | Hierarchical `1h/3h/6h → 7d log-views` regressor normalized by `channel_audience_analytics` active-hour splines. | OOF `6h → 7d` Spearman `ρ >= 0.75` on `PrismBench 2.0` Track 4. |
| **W2: `Farol 4.0` Live Confirmation** | `n >= 30` newly locked `1d`/`7d` `Farol 4.0` predictions in SQLite `predictions` (collection starts Dec 21 2026: earlier shadow mode never ran and logged nothing; `./lume package` now requests shadow scoring and surfaces errors) | Run `PrismBench 2.0` Track 4 matched-window prospective audit. | Live `1d`/`7d` EVQA and Top-20% Realized Lift outperform `Farol 3.1` & `Bateia 1.3`. |
| **W3: CUPED Edit Experiment Readout** | `n >= 40` randomized treatment/control published pairs logged | Compute CUPED-adjusted treatment effect on 5s hold & log-views using pre-edit `Farol 4.0` as covariate. | Statistically positive CUPED 5s-hold or log-views lift (`95% CI > 0`) before scaling edits to 100%. |
| **W4: `Faísca 2.0` Causal Uplift (CATE)** | `n >= 60` (`>= 30` control, `>= 30` treated) in `comment_experiments` | Fit `T-Learner` / `X-Learner` CATE uplift targeting persuadable commenters. | Positive Qini / AUUC on held-out randomized comment folds. |
| **W5: Discounted Thompson / LinUCB Tuning** | `n >= 30–60` live explore/exploit slate outcomes | Tune sliding-window decay and conformal lower-bound exploration budget from realized regret. | Lower cumulative regret than pure greedy Exploit without hurting median weekly views. |

### 10.3 Sprint R: Reach First (Priority Order)

Evidence for every row is in [`reach-diagnosis-20261221.md`](../REPORTS/history/reach-diagnosis-20261221.md). It is exploratory, so each step needs its own confirmation on new clips.

| Step | Status | What | Measure |
| :--- | :---: | :--- | :--- |
| **R0** | **DONE** | Fix guest-channel seeds, seed rotation, the dead cooldown and own-channel recognition in `./lume scout` | Ready candidates `85 → 131` |
| **R1** | **DONE** (Dec 21, owner approved) | Own-channel clips capped at `15%` of posts in `scout` and `propose`. Episodes with a clip above 1,000 views can be cut up to 20 times and are exempt from the repeat penalty. Set per channel in `channel_rules` (`models/lume_policy.json`) | Median views and share of clips above 1,000, by source |
| **R2** | **BUILT**, test running | Channel heat in `./lume plan` and `./lume reach`: age-adjusted views of clips from the last 24h. Information only: it does not rank clips, and holding clips for a better day is untested | Registered: heat plus `Farol` beats `Farol` alone on clips from Dec 22 on, day-bootstrap CI above 0. Read once, after 20 days (`./lume reach --evaluate heat`) |
| **R3** | **REJECTED** (Dec 21) | Retraining `Veio` to rank episodes by views. On 80 episodes, walk-forward, it was worse than simply preferring guest episodes, which R1 already does | Spearman with mean clip views: `0.09` vs `0.26` for the guest rule |
| **R4** | **STARTS Dec 23**, ends Jan 27 | Volume test: 4 vs 9 posts a day, 12 blocks of 3 days in random paired order. The first day of each block is left out. `./lume reach` gives the number for each date | Main: views of each day's 4 best clips by `Farol`. Guardrail: total views per day. Read once at the end (`./lume reach --evaluate volume`). With 6 pairs, only a consistent effect can reach `p = 0.03`. Unused clips from 4-post days can improve the pool on 9-post days, which works against finding a gain from posting less |
| **R5** | Wait for data | Next `Farol`: retrain at `n >= 600` own clips; test the 30B opening-line embedding alone; test a pretrained video-and-audio engagement model on rendered clips | `PrismBench` paired gates |

Rejected, do not retry without new evidence: YouTube "most replayed" as a moment picker, source-video popularity as an episode ranker, longer label waits, larger text backbones on full transcripts, an episode ranker trained on views at the current sample size (R3).

**60-second target: paused on Dec 21.** It existed for the TikTok creator program. `min_ge60_share` in `models/lume_policy.json` is the only switch: `0` is off, `0.4` restores the old target. The `>=60s` checks in the model benchmark stay.
