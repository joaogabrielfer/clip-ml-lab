# M3 Offline Companions Benchmark Report (2026-12-21)

**Scope:** Offline upgrades across all 5 companion models (`Propose 2.0`, `Veio 3.0`, `Talhe 2.0`, `Quilate 2.0`, `Bateia 2.0`) under strict zero-leakage evaluation, Rust/Python parity enforcement (`< 1e-4`), and public-repo sterilization. Active Champions (`models/lume_farol_3_1.json`, `models/ranker_v2.json`, `models/lume_veio_2_0.json`) remain untouched where challengers are staged under `data/challengers/`.

---

## Executive Summary

| Companion | Upgrade Shipped | Benchmark Metric | Baseline | M3 Result | Delta / Status |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Lume Propose 2.0** | 1D DP Saliency + LOCO Hook Trim + Greedy MAP DPP Slate (`scripts/lume_propose.py`) | 17-ep (`82` GT clips) Recall@10 / Recall@20 / Full Pool | `41.46%` / `47.56%` / `47.56%` | **`48.78%` / `64.63%` / `71.95%`** | **`+7.32 pp` / `+17.07 pp` / `+24.39 pp`** (**Active**) |
| **Lume Veio 3.0** | Elkan-Noto PU (`c_hat=0.638`, `n=185` lab + `155` unl) + Contextual LinUCB + YT `MM:SS` Density (`scripts/train_lume_veio_3_0.py`) | 5-Fold CV P@20 / Top-20 Expected Log-Yield / ROC-AUC | `85.0%` / `1.332` / `0.8643` | **`90.0%` / `5.0234`** / `0.8549` (PU Lee-Liu `0.5436`) | **`+5.0 pp` P@20, `+3.69` log-yield**; `-0.0094` AUC -> **Staged** (`data/challengers/lume_veio_3_0.json`) |
| **Lume Talhe 2.0** | Cut-to-Prosody Phase Alignment + Hook-vs-Body Pacing (`0-8s`) + Prosodic Dissonance (`scripts/analyze_edit.py`, `scripts/train_talhe_2_0.py`) | 5-Fold Group CV (`n=125` mature clips) Spearman `ρ` / Pair Acc / `>=60s` | `0.1384` / `56.24%` / — | **`0.2427` / `62.84%` / `66.36%`** | **`+0.1043 ρ`, `+6.60 pp` acc** (`<0.30` target -> **Staged** `data/challengers/lume_talhe_2_0.json`) |
| **Lume Quilate 2.0** | Conformal Gating + 3-Question Micro-Rubric (`hook_stop`/`debate_spark`/`clarity_payoff`) + Bradley-Terry Log-Odds + Swap Debiasing (`scripts/judge_v3.py`) | GPU Call Savings on `46,665` OOF Pairs (`±0.10` tie band) | `0.0%` (always run) | **`64.19%` calls skipped** (`29,954 / 46,665`) | **Active** (`compare_two_clips_v2`, unit-tested) |
| **Lume Bateia 2.0** | Compiled Char-Ngram (3-5g) FastLinear (`FNV-1a` 32-bit signed hashing, 256 buckets) in Python + Native Rust (`harness/src/models.rs`) | 5-Fold CV / `>=60s` / Blind (`n=306`) + Rust/Py Parity | `59.34%` / `66.24%` / `44.36%` | **`60.12%` / `67.12%`** / `44.00%` (Parity **`< 1e-4`**) | **`+0.78 pp` CV, `+0.88 pp` `>=60s`**, `-0.36 pp` blind -> **Staged** (`data/challengers/lume_bateia_2_0.json`); Rust engine ready |

---

## Detailed Notes per Companion

### 1. Lume Propose 2.0 (`scripts/lume_propose.py`)
- **1D DP Saliency (`dp_select_saliency_spans`):** Globally optimal non-overlapping weighted interval scheduling over utterance-level IDF novelty + rhetorical/numeric/question impulses + speaker shifts + crowd signals (`96` DP saliency candidates contributed across 17 episodes).
- **LOCO Hook Surgery (`loco_hook_trim`):** Counterfactually drops 1–2 weak opening clauses (filler/housekeeping preambles) when remaining duration stays in bucket, emitting `loco_trim_delta` and auto-trimming at `Δ >= +8.0`.
- **Greedy MAP DPP Slate Selection (`select_dpp_slate`):** Incremental Cholesky L-ensemble (`L_ij = q_i S_ij q_j`) balancing Farol quality with topical + same-video diversity while preserving `>=60s` Creator Rewards balance, `max_per_video`, and Tier C blocking.
- **17-Episode Recall Gains (vs Propose 1.0):** Recall@5 `+2.44 pp` (`28.05% → 30.49%`), Recall@10 `+7.32 pp` (`41.46% → 48.78%`), Recall@20 `+17.07 pp` (`47.56% → 64.63%`), Full-Pool `+24.39 pp` (`47.56% → 71.95%`), Breakout Full-Pool `+8.33 pp` (`66.7% → 75.0%`), Cold-Open Question Rate `28.99%`.

### 2. Lume Veio 3.0 (`scripts/train_lume_veio_3_0.py` + `scripts/lume_veio.py`)
- Trained on `185` labeled episodes (`selected`/`rejected`) + `155` unique unlabeled episodes via two-stage Elkan-Noto PU learning (`c_hat = 0.638`), monotone log-odds calibration, 6-dim Contextual `LinUCB` lane bandit, and YouTube `MM:SS` timestamp-comment density (`veio_video_meta.comment_clusters_json`).
- **Why Staged:** Lifts Top-20 Precision (`85% → 90%`) and Top-20 Expected Log-Yield (`1.33 → 5.02`, `+3.69` log-yield!) dramatically, while raw labeled ROC-AUC is `-0.0094` (`0.8549` vs `0.8643`). Staged under `data/challengers/lume_veio_3_0.json` pending `n >= 250` labeled episodes + fresh `comment_clusters_json` coverage; `scripts/lume_veio.py` (`score_veio_v3_rerank`) automatically activates `models/lume_veio_3_0.json` upon promotion.

### 3. Lume Talhe 2.0 (`scripts/analyze_edit.py` + `scripts/train_talhe_2_0.py`)
- Added `compute_talhe_v2_signals` extracting `cut_prosody_phase_alignment_ratio`, `jarring_mid_word_cuts_count`, `hook_vs_body_pacing_ratio` (`0–8s` cuts/min, motion, and energy vs `8s+` body), and `prosodic_dissonance_score` (vocal arousal vs lexical heat for deadpan irony).
- On `n=125` mature clips (5-Fold Group CV by `source_group`), `Talhe 2.0` lifts view Spearman from **`0.1384 → 0.2427`** (`+0.1043`) and pairwise accuracy from **`56.24% → 62.84%`** (`66.36%` on `>=60s`). Staged under `data/challengers/lume_talhe_2_0.json` until live `cut_prosody_phase_alignment_ratio` accumulates on new renders to push `ρ >= 0.30`.

### 4. Lume Quilate 2.0 (`scripts/judge_v3.py`)
- Added `should_trigger_quilate`, `simulate_conformal_gating_savings`, 3-question `QUILATE_V2_MICRO_RUBRIC`, `aggregate_bradley_terry_log_odds`, and `compare_two_clips_v2` with strict A/B + B/A position-swap debiasing.
- Diagnostic finding: At raw 85% marginal coverage (`q_hat = 0.526` on `[0, 1]` percentile scale), intervals span full `[0, 1]`; capping tie-breaker band to `max_half_width = 0.10` (`20pt` close-tie band) skips **`64.19%`** of pairwise GPU comparisons (`29,954 / 46,665`).

### 5. Lume Bateia 2.0 (`scripts/train_bateia_2_0.py`, `scripts/score_candidates.py`, `harness/src/models.rs`)
- Implemented shared, strictly PII-free **Compiled Char-Ngram (3–5g) FastLinear** using deterministic 32-bit FNV-1a signed feature hashing over Unicode scalar characters (`256` buckets) in BOTH Python and native Rust (`harness/src/models.rs`).
- **Verified Parity:** Automated CI test `models::tests::bateia_rust_python_parity_under_1e4` in `cargo test` AND `tests/test_m3_companions.py` verify **`|rust - python| < 1e-4`** across accented PT-BR test clips on both `models/ranker_v2.json` and `tests/fixtures/bateia_v2_char_ngram_golden.json`.
- **Why Staged:** Lifts 5-Fold CV (`59.34% → 60.12%`) and `>=60s` (`66.24% → 67.12%`) on `n=306`, while newest-25% blind hold-out is `-0.36 pp` (`44.00%` vs `44.36%`); staged under `data/challengers/lume_bateia_2_0.json`.
