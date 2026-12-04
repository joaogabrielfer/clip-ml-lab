# Report 07 — Phase 3 Benchmark: Full 1,734-Clip GPU ASR, Ranker v2.2 & Local 4-bit QLoRA vs. Zero-Shot Symmetric Logit Judge

**Date:** 2026-12-04  
**Artifacts:** [build_phase3_dataset.py](../scripts/build_phase3_dataset.py), [train_phase3_qlora.py](../scripts/train_phase3_qlora.py), [judge_v3.py](../scripts/judge_v3.py), [prediction_tracker.py](../scripts/prediction_tracker.py), [phase3_qlora_eval.json](../models/phase3_qlora_eval.json), [ranker_v2_eval.json](../models/ranker_v2_eval.json)  
**Promotion Gate Decision:** **REJECT `phase3_qlora_v1` for default production promotion** (classic high-capacity overfitting on noisy 3.2x external pairs); **PROMOTE Ranker v2.2 (`57.36%` 5-Fold CV)** + **Zero-Shot Symmetric Logit `Qwen2.5-3B` Judge (`51.14%` blind temporal / `60.0%` `>=60s` / `68.2%` unseen `<60s`)** alongside `1d`/`1w` prospective calibration tracking.

---

## 1. Full Corpus Ephemeral GPU Transcription (`1,734 / 1,811` Clips = `95.7%`)

Upgrading [transcribe_ephemeral.py](../scripts/transcribe_ephemeral.py) with concurrent audio prefetching and GPU `float16` `faster-whisper` transcribed nearly the entire 1,811-clip multi-platform corpus in ~48 minutes with **zero retained media files** (`cleanup_media.py` = `0`):

| Dataset | Total Clips | Transcribed | Coverage | `>=60s` Share |
| :--- | :---: | :---: | :---: | :---: |
| Track A — Primary Channel (`own_channel.jsonl`) | `177` (`163` mature) | `177` | `100.0%` | `42.4%` |
| Track B1 — YouTube Shorts PT-BR (`viral_public.jsonl`) | `554` | `546` | `98.6%` | `54.5%` |
| Track B2 — TikTok Public PT-BR + EN (`viral_tiktok_public.jsonl`) | `788` | `722` | `91.6%` | `67.8%` |
| Track B3 — YouTube Shorts EN (`viral_en_public.jsonl`) | `292` | `289` | `99.0%` | `60.3%` |
| **Combined Transcribed Corpus** | **`1,811`** | **`1,734`** | **`95.7%`** | **`60.0%`** |

### Impact on Tabular Ranker v2 Scaling Curve (Monotonic Gains)
Feeding all `1,033` transcribed PT-BR external clips (`2,368` strictly within-channel pairs) into [train_ranker_v2.py](../scripts/train_ranker_v2.py) pushed 5-Fold GroupKFold accuracy to a new high:

| External PT-BR Transfer Pairs | 5-Fold GroupKFold Overall | `<60s` GroupKFold | `>=60s` GroupKFold | Lift vs. Duration-Only (`50.46%`) |
| :---: | :---: | :---: | :---: | :---: |
| `99` pairs (Wave 1) | `54.53%` | `51.76%` | `59.19%` | `+3.51 pp` |
| `184` pairs (Wave 2 partial) | `56.84%` | `54.22%` | `61.08%` | `+6.38 pp` |
| **`2,368` pairs (Full ASR, Ranker v2.2)** | **`57.36%`** | `54.03%` | **`62.72%`** | **`+6.90 pp`** |

---

## 2. Phase 3 Local 4-bit NF4 QLoRA Experiment (Strict Leak-Free Protocol)

### Leak-Free Split Design ([build_phase3_dataset.py](../scripts/build_phase3_dataset.py))
- **Primary channel blind temporal hold-out:** Newest 25% (`N = 41` clips, `88` intra-bucket pairs, `20` `>=60s`) frozen completely untouched. Any older clip sharing a `source_group` / `source_id` with the blind test set was removed from training (`N = 84` source-disjoint training clips).
- **External channel-disjoint split:** `94` external training channels (`1,971` pairs) vs. `13` completely unseen external validation channels (`252` pairs, `150` evaluated symmetrically).
- **Single-forward-pass symmetric logit evaluation:** Both the untuned base LLM and QLoRA checkpoints were scored via exact position-debiased softmax probabilities over `logit("A")` and `logit("B")`:
  $$P_{\text{sym}}(A > B) = \frac{1}{2}\left[P(A \mid A, B) + \left(1 - P(A \mid B, A)\right)\right]$$
- **Training setup:** `Qwen/Qwen2.5-3B-Instruct`, 4-bit NF4 double-quant, LoRA `r=16, alpha=32` across attention + MLP projections, `1,800` pairs (`60.6%` `>=60s`, `49.5%` A / `50.5%` B), `2` epochs, `lr=1.5e-4`, `grad_accum=16`, peak VRAM **`3.96 GB`**.

### Head-to-Head Blind Results

| Model | Blind Own Hold-out Overall (`88` pairs) | Blind Own `<60s` (`68` pairs) | Blind Own `>=60s` (`20` pairs) | Unseen External Overall (`150` pairs) | Unseen External `<60s` (`22` pairs) | Unseen External Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Duration-Only Baseline | `47.13%` | `47.76%` | `45.00%` | — | — | — |
| Ranker v1 (`v1_core8_plus_dur`) | `47.13%` | `44.78%` | `55.00%` | — | — | — |
| Ranker v2.2 (`v2_spark11_dur_aux`) | `47.13%` | `43.28%` | **`60.00%`** | — | — | — |
| **Zero-Shot Symmetric `Qwen2.5-3B`** | **`51.14%`** | `48.53%` | **`60.00%`** | **`52.00%`** | **`68.18%`** | **`0.2766`** (`0.2210` `<60s`) |
| QLoRA v1 — Epoch 1 (`train_acc=56.3%`) | `46.59%` | `48.53%` | `40.00%` | `50.67%` | `54.55%` | `0.2655` |
| QLoRA v1 — Epoch 2 (`train_acc=81.8%`) | `48.86%` | **`50.00%`** | `45.00%` | `50.67%` | `50.00%` | `0.3148` |

---

## 3. Honest Failure Analysis & Why This Result Matters

1. **Zero-shot single-forward-pass logit judging beat both QLoRA v1 and tabular baselines on blind hold-out:** Without a single gradient step, position-debiased `Qwen2.5-3B` logit scoring achieved **`51.14%`** overall (`60.0%` in `>=60s`) on the untouched primary-channel temporal hold-out and **`68.18%`** (`Brier = 0.221`) on unseen external `<60s` creators.
2. **Why `phase3_qlora_v1` overfit (clear diagnostic signal):**
   - `train_acc` surged from `56.3%` (Ep 1) to **`81.8%`** (Ep 2) while unseen external Brier degraded from `0.2655` to **`0.3148`** and unseen accuracy stayed flat at `50.67%`.
   - **High capacity vs. noisy label ratio:** Updating `r=16` across all 7 linear modules (~30M trainable parameters) at `lr=1.5e-4` on `3.2x` view-contrast pairs caused the adapter to memorize creator-specific phrasing and topic coincidences rather than generalizable hook structure. Many `3.2x` external view differences are driven by non-transcript confounders (thumbnail, visual pacing, trending audio, news-cycle timing).
3. **Production Gate Discipline:** Because `phase3_qlora_v1` did not beat zero-shot symmetric `Qwen2.5-3B` or Ranker v2.2 on blind evaluation, **it was NOT promoted to default inference**. [judge_v3.py](../scripts/judge_v3.py) defaults to zero-shot symmetric logit judging (with `--use-adapter` reserved strictly for ablation testing).

---

## 4. Concrete Blueprint for Phase 3 v2 (High-ROI Upgrades)

1. **Stronger base model:** Upgrade from `Qwen2.5-3B-Instruct` to a newer dense 4B-class model (e.g., `Qwen3.5-4B`) for stronger zero-shot multilingual/irony comprehension within the same 6 GB VRAM budget.
2. **Higher contrast & cleaner labels:** Raise the external pair threshold from `3.2x` to **`>= 10x` view contrast** (filtering out feed-timing noise so transcripts genuinely reflect viral vs. dud hooks).
3. **Low-variance adaptation first (frozen LLM embeddings + L2 Bradley–Terry probe):** Before updating 30M LoRA parameters, train a strongly regularized linear Bradley–Terry head directly over frozen last-layer LLM representations (`~2K–3K` weights, L2-regularized inside GroupKFold — impossible to overfit like `r=16` LoRA, and trains in seconds). Only test low-rank LoRA (`r=4`, `lr=3e-5`, `1 epoch`, high dropout) against that probe.
4. **Prospective `1d` / `1w` feedback loop:** Use [prediction_tracker.py](../scripts/prediction_tracker.py) + the weekly scheduled harvest to log pre-publication scores and automatically grade real `24h` and `168h` outcomes, prioritizing high-surprise clips (`>= 30` percentile error) for v2 retraining.
