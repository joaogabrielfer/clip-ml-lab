# Report 10 — Frontier Benchmarks, Literature Synthesis & Lab Engineering Blueprint (`PrismBench 1.0`)

**Date:** 2026-12-08  
**Scope:** External short-video & pairwise reward-model literature synthesis (2024–2026), concrete architectural upgrades for the next `Prism` generations (`Oracle 2.1/2.2`, `Cutter 1.1`, `Reply 1.1`, `Judge 1.1`), and specification of the unified **`PrismBench 1.0`** evaluation harness and CI governance layer.

---

## 1. Frontier External Benchmarks & Datasets (What Top Labs Test On)

Short-form video virality and pairwise preference modeling sit at the intersection of three active research communities: **short-video popularity/engagement prediction**, **video highlight localization**, and **LLM reward-model evaluation**.

| Benchmark / Dataset | Venue / Origin | Core Task & Scale | Key Metrics | Direct Relevance to Clip ML Lab |
| :--- | :--- | :--- | :--- | :--- |
| **EVQA-SnapUGC** | ICCV 2025 VQualA Workshop | Cold-start short-video engagement prediction from real behavioral aggregates (`>=1,000–2,000` real viewers/video) on Snapchat Spotlight | **`0.6 × SROCC + 0.4 × PLCC`** on `ECR` (Engagement Continuation Rate) & `NAWP` (Normalized Avg Watch %) | **Adopted directly into `PrismBench 1.0`:** We compute the exact `EVQA Composite (0.6×SROCC + 0.4×PLCC)` on log-views alongside pairwise accuracy, bridging our local TikTok/Shorts benchmark to ICCV standards. |
| **SMPD-Video (SMP Challenge)** | ACM Multimedia (2024–2026) | Multimodal popularity & temporal trajectory forecasting from short video + metadata + author history | Spearman `ρ`, MAE, MSE on popularity score | Validates our **SQLite daily & intraday trajectory schema** (`daily_metrics` + `intraday_metrics`) and longitudinal `1d → 7d` growth modeling. |
| **MicroLens** | Content-Driven RecSys (1M short videos, 1B interactions) | Raw multimodal (video frames + audio + text) short-video understanding & recommendation | NDCG@K, Recall@K, AUC | Confirms that raw content modalities (not just IDs) unlock cold-start generalization across unseen creators. |
| **KuaiRand / KuaiRec** | Kuaishou Research | Unbiased sequential short-video evaluation using Missing-At-Random (`MAR`) exposure logs (12 feedback signals) | Debiased AUC, NDCG, exposure-adjusted lift | Highlights **algorithmic exposure bias** — validating why we strictly evaluate **within-channel, intra-duration-bucket pairs** and use **randomized control-holdout** (`25%`) for `Prism Reply`. |
| **QVHighlights / Moment-DETR** | NeurIPS / Highlight Localization | Sub-clip highlight detection & continuous 5-point saliency curves inside longer videos | mAP, HIT@1, Saliency correlation | Blueprint for upgrading `scan_transcript.py` from heuristic sliding windows into a learned **per-window saliency curve** over 1–3h raw episodes. |
| **RewardBench 2 & PPE** | AI2 / LMSYS (2025–2026) | Contamination-resistant pairwise reward-model evaluation tied directly to downstream Best-of-N & RLHF outcomes | Stratified pairwise accuracy, downstream correlation, calibration (`ECE`, `Brier`) | Direct blueprint for **`PrismBench 1.0`**: frozen manifest splits, multi-slice reporting (`<60s`, `>=60s`, comment-spark, unseen creators, prospective `1d`/`1w`), and probability calibration (`ECE` + `Brier`). |
| **PMDC & SURE** | Pairwise Active Evaluation (2025–2026) | **Pairwise Maximum Discrepancy Competition** & uncertainty-driven evolution: route highest-disagreement pairs across competing models to human/oracle judging | Active sample efficiency, disagreement discovery rate | Direct blueprint for **`Prism Judge 1.1`**: prioritize `clip_ab` and `reply_ab` pairs where `Prism Oracle 2.0`, `Prism Sieve 1.2`, and `Prism Duel 1.0` **maximally disagree** (`disagreement` & `uncertainty` columns already exist in `judge_items`). |

---

## 2. How Frontier Short-Video & Reward Models Are Built (Actionable Lessons)

Synthesizing winning papers from 2024–2026 yields five concrete architectural principles for the next `Prism` versions:

### Lesson 1 — Audio-Visual-Language Fusion Beats Vision+Text Alone (*ICCV 2025 EVQA-SnapUGC*)
* **Finding:** In the ICCV 2025 VQualA Engagement Challenge, the winning team (*ECNU-SJTU VQA*, final score `> 0.710`) ensembled **VideoLLaMA2** (joint audio + video frames + text) with **Qwen2.5-VL** (vision + text). Models with native **audio** consistently outperformed vision+text-only variants because vocal energy, pacing, dead air, and delivery dynamics drive 3-second retention.
* **Action for `Prism Oracle 2.1` → `2.2`:**
  * **`Oracle 2.1`:** Fuse our zero-retention **in-RAM PCM acoustic features** (`opening_3s_silence_ratio`, `opening_energy_boost_db`, `energy_dynamic_range_db`, `peak_energy_bursts_per_min`) + `Prism Cutter` post-edit metrics with frozen `Qwen3-4B` embeddings + `Stylometry-11`.
  * **`Oracle 2.2`:** Add frozen multimodal visual embeddings from `Qwen3.5-4B` (or a dedicated video encoder) sampled at 3–5 keyframes (`0.5s`, `3s`, midpoint) — keeping all encoders frozen and fitting a low-variance regularized head so small-N memorization stays impossible.

### Lesson 2 — Frozen Spatiotemporal Distillation Over Raw Fine-Tuning (*Google VideoPrism*)
* **Finding:** *VideoPrism* demonstrated that distilling clean video-text alignment + noisy ASR transcripts into **frozen foundational representations** — and feeding those dense vectors into lightweight downstream rankers — outperforms end-to-end fine-tuning on small/noisy downstream datasets.
* **Validation in our lab:** Our own `Report 07` vs. `Report 08` independently reproduced this exact law: frozen `Qwen3-4B-Instruct-2507` probing (`35` regularized weights) beat full `r=16` QLoRA (`30M` weights) by **`+27.3 pp`** blind (`76.14%` vs. `48.86%`) and **`~18×`** training speed.

### Lesson 3 — Concept Drift Requires Recency-Weighted Online Calibration (*ByteDance Monolith*)
* **Finding:** Short-form audience preferences drift continuously as news cycles, memes, and platform distribution rules shift. Static offline snapshots decay over weeks.
* **Action for `Prism Oracle 2.1`:** Add exponential recency weighting (`exp(-age_days / tau_half_life)`) on mature primary-channel pairs and fold locked **`1d` (`>=24h`) and `1w` (`>=168h`) prospective surprises** (`|error_pct| >= 30`) directly into retraining, strictly de-confounded against `Prism Reply` treatment labels.

### Lesson 4 — Pairwise Models Have an Absolute-Thresholding Blind Spot (*Calibration Literature 2025–2026*)
* **Finding:** Bradley–Terry models optimize within-stratum *differences* (`s_i - s_j`), which leaves the global scale/offset uncalibrated when thresholding clips into Tier A/B/C across batches.
* **Action for `PrismBench 1.0`:** Measure **both** ranking quality (`Pairwise Acc`, `NDCG@10`, `EVQA 0.6×SROCC + 0.4×PLCC`) **and** probabilistic calibration (**Brier Score** + **Expected Calibration Error `ECE`** + **Empirical Tier A/B vs. Tier C View & Comment Lift**), fitting temperature scaling strictly out-of-fold.

### Lesson 5 — Disagreement-Driven Active Judging (*PMDC & SURE*)
* **Finding:** Random sampling of human preference pairs wastes annotator bandwidth on easy/obvious pairs. Querying pairs with **maximum inter-model disagreement** (`|P_oracle - P_sieve|` or `|P_oracle - P_duel|`) exposes blind spots up to `3–5×` faster.
* **Action for `Prism Judge 1.1`:** Upgrade `judge_pool.py` clip-pair selection to allocate `50%` of blind `clip_ab` pairs to **PMDC maximum-disagreement pairs** across `Prism Oracle 2.0` vs. `Prism Sieve 1.2` while preserving the learned outcome-based beta-shrinkage weighting (`judge_weights.py`).

---

## 3. `PrismBench 1.0` — Unified Multi-Track Evaluation Standard

To bring frontier-lab evaluation discipline to Clip ML Lab, **`scripts/prism_bench.py`** standardizes every model evaluation under a single immutable protocol:

1. **Deterministic Manifest Locking (`data/prismbench_manifest.json`):**
   - Records SHA-256 fingerprints of input datasets and exact clip/pair IDs for every evaluation split so historical leaderboard comparisons are 100% reproducible and auditable.
2. **Six Canonical Evaluation Tracks:**
   - **Track 1 — Primary 5-Fold Source-Episode CV (`own_5fold_cv`):** Source-episode-grouped (`source_group`) out-of-fold evaluation across all mature primary-channel clips (`<60s`, `>=60s`, overall, comment correlation, Tier A/B/C lift, **EVQA Composite `0.6×SROCC + 0.4×PLCC`**, Brier, ECE).
   - **Track 2 — Untouched Source-Disjoint Temporal Hold-out (`own_blind_temporal`):** Newest 25% of mature clips with strict zero overlap (`id_overlap = 0`, `source_overlap = 0`) — simulates real future deployment.
   - **Track 3 — Channel-Disjoint Unseen External Creators (`unseen_external_creators`):** Completely held-out external creators across YouTube Shorts & TikTok (`>= 3.2×` and high-contrast `>= 10×` slices).
   - **Track 4 — Live Prospective `1d` / `1w` Reality (`prospective_live`):** Grades real pre-publication predictions logged *before* posting (`data/prediction_calibration_log.jsonl` / `clip_telemetry.db`) against actual observed `24h` and `168h` views & comments — zero hindsight bias possible!
   - **Track 5 — Human Alignment & Reply Ecosystem (`ecosystem_health`):** Summarizes `Prism Reply` target-scorer AUC/PR-AUC, reply-ranker OOF concordance, `Prism Cutter` post-edit QA pass rates & sample progress toward `Cutter 1.1`, and `Prism Judge` human-label volume & learned weight versions.
   - **Track 6 — Efficiency & Production Guardrails (`ops_and_safety`):** Model artifact size, inference latency, zero-media compliance (`cleanup_media.py`), registry schema validity, and public-repo sterilization check.
3. **Automated Promotion Gates:**
   - A challenger model can only be promoted over the active Champion if it passes **all** non-regression gates:
     1. Zero leakage (`id_overlap == 0` and `source_overlap == 0`),
     2. Overall 5-Fold GroupKFold accuracy `>= Champion - 0.5 pp` (and strictly beats Duration-Only by `>= +2.0 pp`),
     3. No collapse in monetizable `>=60s` (`>= 58.0%` CV or `>= Champion_ge60 - 2.0 pp`),
     4. Blind temporal accuracy `>= Champion - 2.0 pp` (or statistically superior on `prospective_live` once `N >= 40`),
     5. Calibration sanity (`ECE <= 0.15`, `Brier <= 0.255`),
     6. `cleanup_media.py` `found_count == 0` and full pytest suite green.

---

## 4. Frontier-Lab Repository Hygiene Checklist

Every commit and pull request is validated through a single standardized workflow (`Makefile` + `pyproject.toml` + `.github/workflows/ci.yml`):

* `make test` — Full `pytest` unit & integration suite (`tests/test_prism_core.py`, `tests/test_prism_bench.py`, `tests/test_prism_judge.py`, `tests/test_prism_reply.py`).
* `make audit` — Registry schema integrity + zero-residual-media check + strict public-repo sterilization leak scanner.
* `make bench` — Runs **`PrismBench 1.0`** (`scripts/prism_bench.py`), updates `models/prismbench_leaderboard.json` and `REPORTS/prismbench-leaderboard.md`, and prints Champion-vs-Challenger promotion gate status.
* `make check` — Runs `audit` + `test` together (exact command mirrored in GitHub Actions CI).
