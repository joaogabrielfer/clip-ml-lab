# Clip ML Lab — Technical Architecture, Data Schema & Validation Protocol

> **Version:** 1.1 (Phase 1 Complete)  
> **Design Goal:** Lightweight, CPU-first (`< 5 MB` model + data footprint), leak-free pairwise ranking and pre-screening for short-form political commentary, podcast cuts, and educational clips.

---

## 1. Phased Architecture

| Phase | Scope | Data Requirements | Runtime Footprint | Promotion Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1 (Production)** | Multi-source ingestion, pre-publication stylometry (33 features), intra-stratum pair generation, L2 pairwise logistic ranker, OOF score calibration, CPU transcript scanner, and Champion-vs-Challenger auto-improvement loop | `160+` mature primary-channel clips + `150+` public reference clips | `< 10 MB` disk · CPU only (`< 0.15s` inference) | Beat Random, Duration-Only, and Origin-Only baselines on both `GroupKFold` and source-disjoint temporal hold-out |
| **Phase 2 (Planned)** | Quantized 3B–4B local LLM pre-filter & title/hook rewriter grounded in Phase 1 signals | Prompt templates anchored to validated hook/readability features | Local quantized model (4-bit) | Reduce manual curation time with zero factual hallucination |
| **Lume Faísca 1.0 (Draft Mode)** | Comment engagement: rule-based PT-BR comment triage, local-LLM grounded reply drafts with hard gates, randomized clip-level reply experiment, 3×/day intraday snapshots | Own-comment staging exports + external YouTube Shorts comments (`data/comments_telemetry.db`) | Stdlib + `yt-dlp` (collector runs on a tiny always-on host); optional local GPU for `Qwen3-4B` drafts | `Lume Faísca 1.1` ranker only after `~50–100` graded interventions and beating the heuristic Best-of-N pick |
| **Phase 3 (Planned)** | Fine-tuned LoRA *Views Judge* / hook editor | `>= 400–500` clean, mature (`>= 48h`) labeled examples | Dependent on training target | Consistently outperform Phase 1 ranker on blind held-out splits without reward hacking |

---

## 2. Canonical JSONL Schemas

All datasets in `data/` use **UTF-8 JSON Lines** (one deterministically sorted JSON record per line) for constant-memory streaming reads.

### 2.1 `data/own_channel.jsonl` (Track A — Primary Short-Form Channel)

Each record represents a produced short-form clip paired with its pre-publication transcript/metadata and timestamped performance history:

```json
{
  "schema_version": "1.0",
  "clip_id": "clip_032_gaming_theory",
  "post_num": 32,
  "platform": "tiktok",
  "status": "published",
  "published_at": "2026-11-16T12:30:00-03:00",
  "source": {
    "source_id": "EPISODE_ID",
    "source_window": "02:35:00-02:35:26",
    "source_group": "EPISODE_ID"
  },
  "production": {
    "duration_sec": 26.1,
    "duration_bucket": "lt_35s",
    "is_creator_rewards_eligible": false,
    "layout": "dynamic_2up",
    "pillar": "commentary_pop"
  },
  "text": {
    "title": "...",
    "caption": "...",
    "hashtags": ["#politics", "#podcast"],
    "transcript": "...",
    "first_3s_text": "...",
    "first_5s_text": "...",
    "first_cue_start_sec": 0.08,
    "speech_duration_sec": 24.9
  },
  "metrics_status": "observed",
  "latest_metrics": {
    "observed_at": "2026-12-03T22:04:00-03:00",
    "age_hours_at_obs": 417.6,
    "age_bucket": "7d_30d",
    "is_mature": true,
    "views": 243300,
    "likes": 23300,
    "comments": 580,
    "shares": 1207
  },
  "norm_metrics": {
    "log1p_views": 12.4021,
    "log_views_z_in_bucket": 6.53,
    "bucket_percentile": 1.0
  },
  "stylometry": { "...": "33 pre-publication features (Section 3)" }
}
```

**Allowed `metrics_status` values:**
* `observed`: verified public or studio metric reading exists (never impute missing views as `0`).
* `pending`: published or scheduled without an observed metric reading yet.
* `unpublished`: draft, preview, or superseded cut excluded from training.

### 2.2 `data/viral_public.jsonl` & `data/viral_en_public.jsonl` (Track B — Public Reference Corpora)

Public YouTube Shorts collected strictly via `--skip-download` (zero video/audio downloads, zero cookies) across political debate, economics, podcast interviews, history, and science explainers. English and Portuguese corpora are stored in separate files so language-specific stopword/jargon lexicons and TF-IDF vocabularies never contaminate one another.

**Stratified Within-Channel Sampling:** To prevent channel-size confounding (e.g., comparing a 5M-subscriber channel's hit against a 100K-subscriber channel's clip), Track B interleaves both high-view winners and lower/median-view clips from the **same channel**, enabling clean within-channel pairwise contrasts.

### 2.3 `data/pairs.jsonl` (Intra-Stratum Comparable Pairs)

* Both clips belong to the same domain and the same `duration_bucket` (`lt_35s`, `35s_59s`, `60s_90s`, `gt_90s`) — `<60s` discovery clips are never paired against `>=60s` long-form clips.
* Both clips are **mature** (`>= 24h` on TikTok; `>= 48h` on YouTube Shorts).
* Minimum separation margin: `|log1p(views_a) - log1p(views_b)| >= 1.10` (`~3×` actual view ratio) to filter micro-fluctuation noise.

---

## 3. Pre-Publication Feature Block (`stylometry.py`)

**Golden rule:** 100% of features are extracted strictly from artifacts available **before publication** (`title`, `caption`, timestamped `transcript`, `duration_sec`).

| Feature Group | Key Signals | Motivation |
| :--- | :--- | :--- |
| **Opening Hook (0–3s / 0–5s)** | `first_3s_word_count`, `first_5s_word_count`, `first_cue_start_sec`, `starts_with_filler`, `starts_with_question`, `has_question_first_5s`, `has_direct_quote_hook` | Short-form swipe decisions occur in the first 1–3 seconds; verbal preambles and dead air raise immediate drop-off |
| **Concreteness vs. Jargon** | `has_number_first_5s`, `has_money_ref`, `everyday_concrete_hits`, `pop_culture_hits`, `dry_jargon_hits`, `title_transcript_overlap` | Conversational, concrete hooks outperform bureaucratic/legislative jargon; lexical overlap enforces factual anchoring |
| **Pacing & Readability** | `word_count`, `words_per_sec`, `avg_word_len`, `lexical_diversity_ttr`, `sentence_count`, `avg_words_per_sentence`, `speech_density_ratio` | Separates punchy, conversational delivery from dense academic exposition |
| **Editorial Packaging** | `title_word_count`, `title_char_len`, `title_all_caps_ratio`, `title_has_question`, `title_has_contrast_marker`, `caption_char_len`, `hashtag_count` | Captures title clarity without rewarding artificial clickbait |

**Production Feature Subset (`Core-8 Hook & Clarity`):** At `N ~ 160` clips, fitting all 32 features overfits batch/episode templates (`38.3%` temporal hold-out). The production v1.1 ranker uses a compact, episode-invariant subset (`avg_word_len`, `dry_jargon_hits`, `pop_culture_hits`, `first_5s_word_count`, `has_question_first_5s`, `starts_with_filler`, `has_number_first_5s`, `has_money_ref`, plus within-bucket `duration_sec`).

---

## 4. Target Normalization & Saturation Finding

1. **Duration Stratification:**
   * `lt_35s`: `< 35s` (ultra-short discovery / punchline)
   * `35s_59s`: `35s <= d < 60s` (short narrative / debate reply)
   * `60s_90s`: `60s <= d <= 90s` (long-form monetizable short)
   * `gt_90s`: `> 90s` (extended argument / debate)
2. **Why Mature TikTok Pairs Use `log1p(views)` Instead of $\alpha = 0.65$ Velocity:**
   * Empirical testing showed TikTok reach largely saturates within 24–72h (median views for 1–3d posts `130` vs 3–10d posts `106`).
   * Dividing by $(\text{age\_days})^{0.65}$ induced a negative age correlation (`Spearman = -0.151`), inflating 1–3d low-view posts (`93.1 vpd`) above 10d+ posts (`36.2 vpd`) with higher actual views — causing models to learn recency/template artifacts instead of clip quality.
   * Training on intra-bucket `log1p(views)` for mature (`>=24h`) clips eliminated recency bias and lifted out-of-sample pairwise accuracy from `37%` to `54.8%–59.3%`.

---

## 5. Leak-Free Validation & Anti-Reward-Hacking Protocol

### 5.1 Split Discipline
1. **5-Fold `GroupKFold` by `source_group`:** All clips cut from the same long-form episode stay strictly in the same fold.
2. **Source-Disjoint Temporal Hold-out:** The newest 25% of mature clips are frozen as a future test set; any training clip sharing a `source_group` with the test window is removed from training.
3. **Inside-Fold Preprocessing:** Imputation medians, standardization parameters, and TF-IDF vocabularies are fitted strictly on training folds.
4. **Out-of-Fold Calibration:** Raw scores are calibrated into `0–100` percentiles and Tiers `A` (`>=70`), `B` (`40–69`), and `C` (`<40`) using out-of-fold predictions only.

### 5.2 Mandatory Baselines & Metrics
Every candidate model is evaluated against:
* **Baseline 0 (Random):** `50.0%` pairwise accuracy, `0.000` Spearman.
* **Baseline 1 (Duration-Only):** `-duration_sec`.
* **Baseline 2 (Origin/Production-Only):** smoothed target mean over `(duration_bucket, pillar, layout)`.

Reported metrics: intra-stratum **Pairwise Accuracy** (with 1,000-sample bootstrap 95% CI), **Spearman $\rho$**, **NDCG@5 / NDCG@10**, and **Brier Score**.

### 5.3 Anti-Reward-Hacking Guardrails
* **Factual anchoring:** `score_candidates.py` flags titles with low lexical overlap (`< 0.20`) against spoken transcript content.
* **Editorial quality warnings:** Explicit alerts for filler openings, dry jargon, dense academic vocabulary (`avg_word_len >= 4.75`), and initial dead air (`> 0.6s`).
* **Reply post-treatment isolation (`comments_db.py`):** Reply counts, reply likes, and thread activity are never model inputs; treatment labels only filter same-treatment pairs or subtract the estimated lift `tau_hat` (see §7).
* **Champion-vs-Challenger Promotion Gates (`./lume self-improve` / `prism_bench.py`):** Automated retraining never overwrites the production model unless the challenger clears all 9 zero-leakage promotion gates (beats Duration-Only on 5-Fold `GroupKFold`, zero-overlap blind temporal hold-out, `>=60s` non-regression, calibration, and unseen BR Left transfer).

---

## 6. Storage & Zero-Media Policy

* **Pre-flight resource guard (`storage_guard.py`):** Aborts automatically if root disk falls below `5.0 GB` free or `/tmp` falls below `1.0 GB` free.
* **Metadata-only collection:** Public collection uses `--skip-download` strictly, with temporary `.info.json`/`.vtt` files isolated in `/tmp/clip-ml-tmp/<run_id>/` and deleted in `finally:` blocks.
* **Media audit (`cleanup_media.py`):** Scans the repository and temp folder to guarantee zero `.mp4`, `.mov`, `.mkv`, `.webm`, `.wav`, `.m4a`, `.opus`, or `.part` files remain.

---

## 7. `Lume Faísca` — Comments Telemetry & Causal Reply-Lift Architecture

Full commands, staging-file format, and the daily loop live in [`docs/AGENT-INTEGRATION.md` §3B](docs/AGENT-INTEGRATION.md). This section covers the design invariants.

### 7.1 Storage Split
* **`data/clip_telemetry.db`** (video grain): `clips`, `daily_metrics` (1×/day, unchanged), `predictions`, `edit_metrics`, `studio_analytics`, `channel_audience_analytics`, `lume_events`, `lume_clip_state`, `lume_runs`, and **`intraday_metrics`** (`(clip_id, observed_at_utc)` PK, unique per `(clip_id, slot_key)`; 10:00 / 16:00 / 21:00 America/Recife slots for clips `<= 7 days`, plus ad-hoc `pre_reply` / `assignment` points).
* **`data/comments_telemetry.db`** (comment / intervention grain, gitignored): `comments`, `reply_drafts`, `our_replies` (with the T0 snapshot), `reply_outcomes` (`T+6h/24h/72h`, long format + `v_our_replies_wide` view), `comment_experiments`, `experiment_outcomes`, `external_channels`, `harvested_videos`. The two DBs join on exact `clip_id` / `remote_id`.

### 7.2 Experiment Design
* **Unit:** clip. **Arms:** `treated` vs. `control_holdout` (control clips never receive replies; `--log-reply` hard-blocks them).
* **Randomization:** stratified (`Lume Farol` tier × `<60s`/`>=60s`) permuted blocks (1 control per block of 4 = `25%`), seeded by a salted hash (reproducible, balanced at small N), immutable once written, run inside the daily queue in priority order so only clips we would actually reply to are randomized.
* **Estimand:** intent-to-treat difference in mean `log1p` growth of views/comments over `[assigned_at, assigned_at + h]`, anchored at assignment for **both** arms; bootstrap 95% CI, per-protocol variant, and a 12h pre-period placebo check. Reported only when each arm has `>= 5` clips.
* **Missed slots:** checkpoints lock only once an observation exists at/after the target time and are linearly interpolated between bracketing observations (`method` + `bracket_gap_hours` stored).

### 7.3 Reply Generation Guardrails
* No fine-tuning (lesson from `lume-quilate-1.0-qlora`). Local LLM (Ollama `gemma2:9b` default; `.venv` `Qwen3-4B-Instruct-2507` fallback) prompted with the most relevant transcript window, the post caption, synthetic seed few-shots, and optional locally mined style anchors (`creator_reply` first; calm, liked `viewer_reply` thread replies as fallback). Anchors are tone references only and the anti-copy gate rejects drafts that reuse them.
* Deterministic naturalizer (lowercase sentence starts for common words, no trailing period, dashes → commas) followed by hard gates: length `20–140` chars and `<= 2` sentences; PT-BR AI-cliché and formal-connective blocklist; persona boundary (never the speaker's first person); aggression, mocking laughter, spam, and low-content checks; grounding (no invented numbers, capitalized names, quotes, timecodes, or speaker-attributed claims absent from the transcript/caption; every content word of a declarative sentence must come from the clip or a page-discourse vocabulary, since comment words never ground a claim); page voice (no first-person plural or possessives, no unattributed political statements); anti-parroting, anti-few-shot-copying, and near-duplicate checks against recent replies; fluency (deterministic glued-noun check + per-sentence LLM grammar judge, fail-open).
* Styles: `concrete_question`, `clip_detail_hook`, `light_banter`, plus `community_handoff` for viewer questions the clip cannot answer. Ranking is category-aware and penalizes clip details that share no topic word with the comment.
* Caps: `<= 5/day`, `<= 2/video`, `1/thread`; toxic and noise comments are never targets. Drafts are human-reviewed during the first 2–3 days; the scripts never post.

### 7.3b Reply Target Scorer (which comments to answer)
* Label: viewer replies within 72h of an own top-level comment (`>=1`, `>=3`); only comments observed `>= 72h`; clips with any page/creator reply excluded (feedback-contamination guard, since imports keep only the latest counters).
* Features must be decision-time consistent: likes/day, clip comment volume, clip age when the comment was posted, and `prov_side` (provocation / side-taking rule category). Lifetime likes and scrape-time comment age are evaluated but never deployed.
* L2 logistic probe, clip-grouped 5-fold CV with inside-fold scaling; low-value comments (slogans/praise, `<25` chars, noise, bare links) are filtered before scoring. Promotion gate: beat the current heuristic queue and a fitted likes-velocity model on PR-AUC(≥1) + PR-AUC(≥3) + PR-AUC(≥1 | likes ≤ 3).
* Queue bar: `P(>=1 reply) >= 2 × base rate`; the daily queue is allowed to be empty.

### 7.4 De-Confounding Contract for `Lume Farol`
`Total Forecast = Lume Farol (pre-publication clip score) + Expected Reply Lift (tau_hat / future reply-lift model)`. `Lume Farol` training uses `comments_db.py --export-treatment` labels only via `pair_allowed(..., "same_treatment")` or `deconfound_log_target(..., tau_hat)`, never as features.
