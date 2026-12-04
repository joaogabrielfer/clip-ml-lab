# Report 04 — Phase 2 Local Quantized LLM Evaluation (`hook_studio.py`)

> **Scope:** Phase 2 completion — local quantized 3B LLM (`qwen2.5:3b` Q4_K_M, `1.9 GB` via Ollama) integrated with the Phase 1 Bradley–Terry Reward Model (`models/ranker_v1.json`) for Best-of-N title/hook drafting, Stage-1.5 narrative & comment-spark triage, and English-export evaluation.  
> **Methodological honesty:** Latency, factual-anchoring pass rates, and zero-reward-hacking behavior were measured on held-out temporal test clips (both `<60s` and monetizable `>=60s`) with zero cloud API cost.

---

## 1. Architecture: Separation of Generator vs. Reward Model

To avoid **reward hacking** (Goodhart's Law), Phase 2 strictly separates three roles:

1. **Generator (`qwen2.5:3b` local via Ollama):** Proposes `N` human-sounding, non-clickbait titles/hooks, evaluates narrative arc / standalone clarity / comment-spark potential (`1–5`), and assesses EN-exportability.
2. **Hard Editorial Guardrails (`check_anti_reward_hacking`):** Deterministic rules rejecting:
   * Any number/statistic in a generated title not present in the spoken transcript (`invented_number_not_in_transcript`).
   * AI-slop clickbait phrases (*"You won't believe"*, *"Mind-blowing"*, *"Você não vai acreditar"*, *"O segredo que"*).
   * Low factual lexical overlap (`title_transcript_overlap < 0.20`).
3. **Phase 1 Reward Model (`models/ranker_v1.json`):** Ranks surviving candidates using the calibrated out-of-fold L2 pairwise weights.

---

## 2. Local Benchmark Results (`scripts/benchmark_phase2.py`)

Measured locally on `5` held-out clips (`3` short `<60s` + `2` monetizable `>=60s`, `25` generated variants) plus a full-episode `>=60s` (`70s` window) Stage-1.5 triage run:

| Metric | Measured Result | Notes |
| :--- | ---: | :--- |
| **Local model** | `qwen2.5:3b` (`1.9 GB` Q4_K_M) | Zero external API tokens; runs locally on CPU (GPU-accelerated if CUDA runner enabled) |
| **Median Best-of-5 latency** | **`9.04 s / clip`** | `6.7s – 12.4s` on CPU for 5 structured JSON variants + cut tip |
| **Factual-anchoring gate pass rate** | **`92.0%` (`23 / 25`)** | Automatically caught and rejected `2` zero-overlap hallucinated titles (`low_factual_overlap: 0.00`) |
| **Stage-1.5 full-episode triage (`70s` monetizable)** | **`0.094s` CPU scan + `22.0s` LLM triage** | Evaluated 4 top `>=60s` windows from a 45-minute episode; correctly flagged low standalone context (`2/5`) instead of blindly rubber-stamping |
| **Best-of-N title-only reward lift** | **`0.0` (by design!)** | Confirms zero title-only reward hacking: changing a cover title alone cannot trick the Phase 1 Reward Model into promoting a dry-jargon Tier-C spoken clip |

---

## 3. Comment-Spark Signal Analysis (Human-in-the-Loop Finding)

Empirical check across `161` mature Track A clips confirmed that **comment-provoking clips drive breakout distribution**:

* **`Spearman(views, comments) = +0.584`** · **`Spearman(views, shares) = +0.648`**
* **Clips with `>= 5` comments (`N=30`):** median **`662` views**, mean **`18,132` views**
* **Clips with `0` comments (`N=37`):** median **`77` views**, mean **`114` views** (**`159×` mean-view gap**)

To capture this pre-publication (zero leakage), `hook_studio.py --mode triage` weights a local LLM **`comment_spark` (`1–5`)** rating alongside `narrative_arc`, `standalone`, and the Phase 1 Reward Model (`40%` Phase 1 + `60%` Phase 2), prioritizing clips with genuine binary debates, surprising personal preferences, or relatable cultural contrasts — across both `<60s` discovery and `>=60s` monetizable formats.

Public YouTube comment sampling (`yt-dlp --skip-download --write-comments --extractor-args youtube:max_comments=5,all,0,0`) was also verified to work without cookies or media downloads, opening clean comment-trigger labeling for v2.
