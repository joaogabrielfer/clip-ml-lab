# Report 06 — Wave 2 Scale (`1,811` Clips), Automated Weekly Harvest & Ranker v2.1 Update

**Date:** 2026-12-04  
**Artifacts:** [weekly_harvest.py](../scripts/weekly_harvest.py), [collect_tiktok_public.py](../scripts/collect_tiktok_public.py), [ranker_v2.json](../models/ranker_v2.json), [ranker_v2_eval.json](../models/ranker_v2_eval.json)  
**Zero-Media Audit:** `0` retained media files (`cleanup_media.py` verified).

---

## 1. Corpus Expansion Summary (`705` -> `1,811` Clips, `2.57x` Growth)

Using deterministic, zero-token Python collectors (`--skip-download`, zero cookies) across 108 public channels, the curated multi-platform dataset grew to **1,811 clips** with a **60.0% monetizable (`>=60s`)** duration share and **449 fully transcribed clips** via ephemeral `/tmp` `faster-whisper` ASR (`0 B` media retained).

| Track / Dataset | Clips | Channels | Transcribed | `>=60s` Monetizable | Dominant Niches |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Track A — Primary Channel (`own_channel.jsonl`)** | `177` (`163` mature) | `1` | `177` (`100.0%`) | `75` (`42.4%`) | Primary archive + longitudinal metric snapshots |
| **Track B1 — YouTube Shorts PT-BR (`viral_public.jsonl`)** | `554` (`+310`) | `37` | `80` (`+50`) | `302` (`54.5%`) | Podcast cuts, history, economics, politics, science |
| **Track B2 — TikTok Public PT-BR + EN (`viral_tiktok_public.jsonl`)** | `788` (`+621`) | `46` | `192` (`+35`) | `534` (`67.8%`) | Political commentary/debate, economics, podcast cuts |
| **Track B3 — YouTube Shorts EN (`viral_en_public.jsonl`)** | `292` (`+175`) | `24` | `0` (queued weekly) | `176` (`60.3%`) | EN economics, politics, explainers, history/geo |
| **Combined Wave 2 Corpus** | **`1,811`** | **`108`** | **`449` (`24.8%`)** | **`1,087` (`60.0%`)** | **`0` residual media files** |

---

## 2. Ranker v2.1 Retrain (`N = 163` Mature + `206` Transcribed External PT-BR Clips, `184` Same-Channel Pairs)

Expanding transcribed external PT-BR transfer data from `121` -> `206` clips (`99` -> `184` strictly within-channel pairs) lifted **5-Fold GroupKFold accuracy from `54.53%` -> `56.84%`** (`+6.38 pp` over Duration-Only):

| Model | 5-Fold GroupKFold Overall (`1,747` pairs) | `<60s` (`1,079` pairs) | `>=60s` (`668` pairs) | Temporal Hold-out `>=60s` (`20` pairs) |
| :--- | :---: | :---: | :---: | :---: |
| **Duration-Only Baseline** | `50.46%` `[48.3%, 52.8%]` | `46.76%` | `56.44%` | `45.00%` |
| **Ranker v1 (`v1_core8_plus_dur`)** | `55.75%` `[53.5%, 58.1%]` | `50.60%` | `64.07%` | `55.00%` |
| **Ranker v2.1 (`v2_spark11_dur_aux_samech_20`)** | **`56.84%`** `[54.6%, 59.2%]` | **`54.22%`** (`+3.62 pp` vs v1) | `61.08%` | **`60.00%`** (`+15.0 pp` vs Dur) |

- **Near-zero duration penalty:** `duration_sec` received a negligible standardized weight of **`-0.0003`** (35x smaller than `avg_word_len = -0.0106`), while `pop_culture_hits (+0.0061)`, `comment_spark_proxy (+0.0057)`, and `binary_debate_marker (+0.0050)` remained the top positive weights.
- **Stronger Out-of-Fold Tier Separation (`30.8x` View Lift):**
  - **Tier A (`n = 49`):** `4,066` mean views, `18.1` mean comments, `12.2%` `>=1K` hit rate.
  - **Tier B (`n = 49`):** `7,410` mean views (`238` median), `21.9` mean comments, `16.3%` `>=1K` hit rate.
  - **Tier C (`n = 65`):** **`186` mean views** (`82` median), **`1.5` mean comments**, **`1.54%` `>=1K` hit rate** (14 of 15 `>=1K`-view clips landed in Tier A/B).

---

## 3. Zero-Token Weekly Automated Harvest Pipeline (`scripts/weekly_harvest.py`)

To accumulate training data and longitudinal channel-behavior snapshots continuously without spending LLM tokens:

1. **Deterministic orchestrator ([weekly_harvest.py](../scripts/weekly_harvest.py)):**
   - Pre-flight disk/RAM safety gate (`storage_guard.py`).
   - Refreshes primary channel metrics and appends a weekly longitudinal cohort snapshot to `data/own_channel_weekly_snapshots.jsonl` (tracking median/mean views, comments, likes, and `<60s` vs. `>=60s` hit rates over time).
   - Incrementally harvests up to `+60` PT-BR YouTube Shorts, `+35` EN YouTube Shorts, and fresh clips across 38 verified active TikTok accounts.
   - Runs bounded ephemeral `/tmp` `faster-whisper` ASR (`+90` clips/week across TikTok, YT PT-BR, and YT EN) and immediately deletes temporary audio.
   - Recomputes stylometry (`refresh_stylometry.py`), enforces zero residual media (`cleanup_media.py`), and logs a compact run summary to `REPORTS/weekly_harvest_log.jsonl`.
2. **Local OS Scheduler (`systemd --user` timer):** Configured to run every Sunday at `05:00` local time (`Persistent=true`, `Nice=10`, `IOSchedulingClass=idle`, **0 LLM tokens per run**).
