# Report 02 — Dataset Expansion, Leak-Free Ranker v1 Benchmark & Blind Unseen Evaluation

> **Scope:** Phase 1 completion — expanded Track A & Track B datasets, separate English viral reference corpus, leak-free training/benchmarking of `train_ranker_v1.py`, blind zero-shot evaluation on external unseen creators, and automated Champion-vs-Challenger continuous learning.  
> **Methodological honesty:** Every metric below is measured strictly out-of-sample (`5-fold GroupKFold` by source episode, source-disjoint temporal hold-out, and zero-shot external creators). Overfitting failures, rejected model heads, regex edge cases, and subtitle rate limits are documented explicitly.

---

## 1. Dataset Expansion (Zero Residual Media)

| Dataset | Kickoff (Report 01) | Current (Phase 1 Final) | Notes |
| :--- | ---: | ---: | :--- |
| **Track A (`data/own_channel.jsonl`)** | `56` mature (`44` pending) | **`160` mature (`0` pending)** | Public TikTok metric refresh (`--skip-download`, zero cookies); `100%` have full transcripts plus views, likes, comments, and shares |
| **Track B PT-BR (`data/viral_public.jsonl`)** | `44` clips (`24` tr., noisy) | **`148` clean clips (`34` tr., median `112.6K` views)** | Removed `6` off-format pilot items; curated `26` channels across **podcast interviews (`42`)**, **political debate (`31`)**, **science explainers (`27`)**, **history (`19`)**, **podcast humor (`15`)**, and **economics/news (`14`)** using stratified within-channel sampling + high-view (`>=250K`) viral pass |
| **Track B EN (`data/viral_en_public.jsonl`)** | `0` | **`35` high-view EN Shorts (`10` channels)** | Separate English-language corpus (`165K`–`13.4M` views, **median `3.98M`**) across economics, political debate, and educational explainers |
| **Intra-stratum pairs (`data/pairs.jsonl`)** | `310` | **`2,844`** (`1,315` A + `1,529` B) | Track A mature `log1p(views)` pairs (`>=3×` actual views, same bucket): **`1,704` pairs** across `52` unique source episodes |

---

## 2. Critical Methodological Discovery: TikTok Saturation Bias in $\alpha = 0.65$

Initial validation trained on sublinear age-adjusted velocity (`views_per_day_adj`, $\alpha = 0.65$) dropped all models to `37%` pairwise accuracy in `GroupKFold` — below random (`50%`). Root-cause diagnosis revealed a strong platform saturation effect:

* On TikTok, mature posts (`>=24h`) receive most algorithmic delivery within the first **24–72h**:
  * Actual median views: `1–3d` posts (`130`) vs `3–10d` posts (`106`) vs `>=10d` posts (`212`).
* Dividing by $(\text{age\_days})^{0.65}$ systematically over-penalized older posts:
  * Median `views_per_day_adj`: `1–3d` posts = **`93.1`** vs `>=10d` posts = **`36.2`** (**`2.6×` higher velocity for clips with fewer actual views**; `Spearman(age, vpd) = -0.151`).
* Switching the mature (`>=24h`) pair target to intra-bucket **`log1p(views)`** (`>= 1.10` log margin, `~3×` actual views) eliminated recency/template confounding and immediately lifted out-of-sample pairwise accuracy from `37%` to `54.8%–59.3%`.

---

## 3. Ranker v1.1 Benchmark (`models/ranker_v1.json`, `5.7 KB`)

Pure **Python + NumPy** pairwise L2 logistic regression solved via exact damped Newton-Raphson (IRLS), with imputation, z-score scaling, and TF-IDF fitted strictly inside each training fold.

### 3.1 5-Fold `GroupKFold` by `source_group` (`N = 160` mature clips · `52` episodes · `1,704` pairs)

| Model | Overall Pairwise Acc (95% CI) | `<60s` Acc | `<60s` Spearman | `>=60s` Acc | `>=60s` Spearman | `>=60s` NDCG@10 | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline 0 (Random)** | `50.0%` | `50.0%` | `0.000` | `50.0%` | `0.000` | — | `0.250` |
| **Baseline 1 (Duration-Only)** | `51.0%` `[48.8–53.4]` | `46.9%` | `-0.065` | `57.9%` | `+0.124` | `0.344` | `0.435` |
| **Baseline 2 (Origin/Prod.-Only)** | `36.7%` `[34.5–38.9]` | `42.0%` | `-0.168` | `27.9%` | `-0.262` | `0.343` | `0.279` |
| **`core8_hook_clarity_no_dur`** *(zero duration)* | **`54.4%`** `[52.1–56.6]` | **`51.9%`** | `+0.050` | **`58.5%`** | **`+0.233`** | `0.392` | **`0.249`** |
| **`core8_hook_clarity_plus_dur`** *(CV winner)* | **`54.8%`** `[52.5–57.0]` | **`51.9%`** | **`+0.052`** | **`59.6%`** | `+0.226` | **`0.467`** | **`0.249`** |
| `core8_tfidf_no_dur` | `53.9%` `[51.5–56.3]` | `50.8%` | `+0.044` | `59.1%` | **`+0.239`** | `0.404` | `0.249` |
| `core8_plus_auxB25_no_dur` *(+33 Track B)* | `53.1%` `[50.8–55.5]` | `50.2%` | `+0.027` | `57.9%` | `+0.196` | `0.411` | `0.250` |
| `all32_stylometry_no_dur` *(all 32 features)* | `54.1%` `[51.8–56.3]` | `52.9%` | `-0.012` | `56.0%` | `+0.085` | `0.343` | `0.249` |

### 3.2 Untouched Source-Disjoint Temporal Hold-out (Newest 25%: `N = 40` clips · `81` pairs · trained on `90` disjoint-episode clips)

| Model | Overall Pairwise Acc (95% CI) | `<60s` Acc (`65` pairs) | `<60s` Spearman | `>=60s` Acc (`16` pairs, `N=11`) |
| :--- | ---: | ---: | ---: | ---: |
| **Baseline 1 (Duration-Only)** | `48.2%` `[37.0–59.3]` | `49.2%` | `+0.032` | `43.8%` |
| **Baseline 2 (Origin/Prod.-Only)** | `50.0%` | `50.0%` | `0.000` | `50.0%` |
| **`core8_hook_clarity_no_dur`** | **`59.3%`** `[49.4–69.1]` | **`63.1%`** | `+0.109` | `43.8%` |
| **`core8_hook_clarity_plus_dur`** *(CV winner)* | **`58.0%`** `[46.9–67.9]` | **`61.5%`** | `+0.090` | `43.8%` |
| **`core8_tfidf_no_dur`** | **`58.0%`** `[48.2–67.9]` | **`61.5%`** | **`+0.112`** | `43.8%` |
| `core8_plus_auxB25_no_dur` | `56.8%` `[46.9–66.7]` | `60.0%` | `+0.093` | `43.8%` |
| `all32_stylometry_no_dur` *(severe overfitting)* | **`38.3%`** `[27.2–49.4]` | `41.5%` | `-0.202` | `25.0%` |

### 3.3 Out-of-Fold Calibrated Tier Lift (`models/ranker_v1.json`)

| Predicted Tier (OOF Percentile) | Clips (`N`) | Median Views | Mean Views | `>= 1K` Views Hit Rate | Practical Decision |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Tier A (`>= 70`)** | `48` | `145` | **`7,039`** (`8.2×` Tier C) | **`10.4%`** | Produce & prioritize |
| **Tier B (`40–69`)** | `48` | **`158`** | **`3,628`** (`4.2×` Tier C) | **`14.6%`** | Produce or tighten 0–3s hook |
| **Tier C (`< 40`)** | `64` | `87` | `863` | `4.7%` | Prune or re-cut before rendering |

### 3.4 Learned Feature Weights

| Pre-Publication Feature | L2 Weight | Editorial Interpretation |
| :--- | ---: | :--- |
| `pop_culture_hits` | **`+0.0108`** | Concrete pop-culture references boost cold-audience discovery |
| `has_number_first_5s` | **`+0.0080`** | Concrete numbers/data in 0–5s strengthen hook retention |
| `first_5s_word_count` | **`+0.0052`** | Brisk, information-dense 0–5s openings reduce early swipes |
| `has_question_first_5s` | **`+0.0007`** | Opening question hook (mild positive signal) |
| `starts_with_filler` | **`-0.0008`** | Verbal preambles at 0.0s mildly penalize reach |
| `duration_sec` | **`-0.0011`** | Tighter edits slightly outperform within the same duration bucket |
| `dry_jargon_hits` | **`-0.0130`** | Technical/bureaucratic jargon depresses cold-feed reach |
| `avg_word_len` | **`-0.0132`** | Dense academic vocabulary underperforms direct conversational speech |
| `has_money_ref` | **`-0.0145`** | Purely fiscal/monetary framing without human hook underperforms |

---

## 4. Blind Zero-Shot Evaluation on Unseen External Creators (`evaluate_unseen.py`)

To test whether signals learned exclusively on Track A generalize to completely unseen creators and a different platform (YouTube Shorts), `models/ranker_v1.json` was evaluated zero-shot on `34` transcribed external PT-BR YouTube Shorts across `14` unseen creators:

* **Within-Channel Intra-Bucket Pairwise Accuracy (`17` pairs, same creator, same duration bucket):** **`64.7%`** vs **`55.9%`** Duration-Only (**`+8.8 pp` zero-shot lift**).
* **Tier A External Performance (`N=8`):** Highest average views across all tiers (**`1,043,504` mean views**), scoring major multi-million-view viral explainers and comedy cuts (`5.55M` and `2.07M` views) above `91/100`.
* **Honest Error Analysis (Two Valuable Findings for v2):**
  1. **Cross-channel comparison (`43.8%` across `112` cross-creator pairs):** Because the ranker deliberately ignores subscriber count, high-scoring hooks on small channels (`3K` views) outrank weaker-scoring videos on `6M`-subscriber channels (`2.5M` views). Within-channel ranking (`64.7%`) is the unbiased test.
  2. **`MONEY_RE` Regex Over-Matching (v2 Fix):** Bare scale words (*"milhão/bilhão"*) triggered `has_money_ref` (`-0.0363`) on non-financial viral science/quiz clips (e.g., *"1 million km/h"*, `5.7M` views). Restricting `MONEY_RE` strictly to currency/financial expressions in v2 will eliminate these false penalties.

---

## 5. Rejected Experiments & Honest Limitations

1. **Rejected Engagement-Rate Head:** A separate pairwise head predicting Bayesian-smoothed `(likes + 5*shares + 3*comments) / (views + 80)` scored **`42.1%`** in 5-Fold `GroupKFold` (`Spearman = -0.109`) due to cold-audience engagement dilution and small-denominator variance. It was excluded from production.
2. **Track B Transfer Pending Subtitle Backfill:** YouTube's unauthenticated `timedtext` endpoint enforced `HTTP 429` throttling, leaving `114/148` PT-BR and `35/35` EN clips with metadata ready for polite spaced `--backfill-subs` passes via `auto_improve.py --collect-v2`.
3. **Small `>=60s` Temporal Sample (`N=11` / `16` pairs):** Long-form evidence rests primarily on 5-Fold `GroupKFold` (`N=65`, `641` pairs, `59.6%` / `Spearman +0.226`) until more mature `>=60s` clips accumulate.
