# Lume Bench 1.0 — Official Multi-Track Leaderboard

**Generated:** `2026-12-08T19:05:29.423843+00:00` · **Active Champion:** `lume-farol-2.3` · **Promotion Gates:** `ALL PASSED`

---

## Track 1 & 2 — Primary Channel Ranking (5-Fold Source-Grouped CV & Blind Temporal Hold-out)

| Model ID | 5-Fold CV Acc (95% CI) | CV `>=60s` | CV EVQA (`0.6·ρ+0.4·r`) | CV Comments `ρ` | CV ECE / Brier | Blind Temporal (`id/src overlap=0`) | Blind `>=60s` | Tier A/B vs C Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lume-farol-2.2` | 67.93% [65.8%, 69.9%] | 73.84% | +0.4016 | +0.2851 | 0.0188 / 0.2069 | 82.76% (`n=116`) | 88.00% | 33.2× |
| `lume-farol-2.1` | 63.64% [61.6%, 65.6%] | 68.21% | +0.3433 | +0.2808 | 0.0466 / 0.2317 | 80.17% (`n=116`) | 86.00% | 30.1× |
| `lume-farol-2.0` | 62.77% [60.7%, 64.6%] | 66.54% | +0.3111 | +0.2494 | 0.043 / 0.2358 | 75.00% (`n=116`) | 80.00% | 4.0× |
| `lume-farol-2.0-pca16` | 65.35% [63.4%, 67.3%] | 69.78% | +0.2907 | +0.1700 | 0.0324 / 0.2176 | 72.41% (`n=116`) | 80.00% | 24.2× |
| `lume-bateia-1.2` | 57.39% [55.4%, 59.3%] | 62.29% | +0.2393 | +0.1920 | 0.0911 / 0.26 | 80.17% (`n=116`) | 84.00% | 3.1× |
| `lume-bateia-1.0` | 60.52% [58.5%, 62.5%] | 67.56% | +0.2839 | +0.2444 | 0.0709 / 0.2501 | 81.90% (`n=116`) | 85.00% | 27.9× |
| `baseline-duration-only` | 51.94% [50.1%, 54.0%] | 55.31% | +0.3298 | +0.1340 | 0.0492 / 0.2527 | 54.31% (`n=116`) | 53.00% | 8.4× |
| `lume-quilate-1.0` | — | — | — | — | — | 51.14% (`n=88`) | 60.00% | — |
| `lume-quilate-1.0-qlora` | — | — | — | — | — | 48.86% (`n=88`) | 45.00% | — |

## Track 3 — Channel-Disjoint Unseen External Creators

| Model ID | All Pairs (`>=3.2×`) | High-Contrast (`>=10×`) | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: |
| `lume-bateia-1.2` | 51.98% (`n=252`) | 50.79% (`n=126`) | 0.2734 | 0.1458 |
| `lume-farol-2.0` | 55.56% (`n=252`) | 58.73% (`n=126`) | 0.2746 | 0.1301 |
| `lume-farol-2.0-pca16` | 45.63% (`n=252`) | 44.44% (`n=126`) | 0.2931 | 0.1895 |
| `lume-farol-2.1` | 53.57% (`n=252`) | 53.97% (`n=126`) | 0.2707 | 0.1251 |
| `lume-farol-2.2` | 53.17% (`n=252`) | 50.00% (`n=126`) | 0.2756 | 0.1254 |
| `lume-farol-2.3` | 52.78% (`n=252`) | 46.03% (`n=126`) | 0.2681 | 0.1237 |
| `lume-quilate-1.0` | 52.00% (`n=150`) | — | 0.2766 | — |
| `lume-quilate-1.0-qlora` | 50.67% (`n=150`) | — | 0.3148 | — |

## Track 4 — Live Prospective Pre-Publication Reality (`1d` / `1w`)

| Model ID | Logged | Locked `1d` | `1d` Pairwise (`>=2×`) | `1d` EVQA (`0.6·ρ+0.4·r`) | `1d` MAE (pct) | Locked `1w` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `lume-bateia-1.2` | `37` | `21` | 79.3% (`n=104`) | +0.5187 | 23.4 | `0` |
| `lume-farol-2.0` | `33` | `21` | 75.0% (`n=104`) | +0.4401 | 21.4 | `0` |
| `lume-farol-2.1` | `4` | `0` | — | — | — | `0` |
| `lume-quilate-1.0` | `9` | `9` | 77.3% (`n=11`) | +0.4261 | 19.6 | `0` |
| `v2.0_embedding_probe` | `3` | `0` | — | — | — | `0` |

## Track 5 — Companion Models & Human Judging (`Faísca`, `Talhe`, `Lapida`, Judging)

| Model / Component | Primary Metric | Baseline / Reference | Sample / Readiness | Status |
| :--- | :--- | :--- | :--- | :---: |
| `lume-faisca-target-1.0` | AUC `≥1` = `0.7661` · PR-AUC `≥3` = `0.5299` · Low-likes AUC = `0.6311` | Heuristic AUC `0.7487` / PR-AUC `≥3` `0.3786` | `425` comments / `44` clips | `PROMOTED` |
| `lume-faisca-ranker-1.0` | OOF All = `0.5538` · Engagement = `0.5511` · **Owner = `0.6389`** | Heuristic All `0.5894` / Owner `0.3889` | `1152` pairs (`36` owner) | `GATED` |
| `lume-talhe-1.0` | Median score = `88.0` · Dead air = `0.1s` · Cuts/min = `8.8` | `ρ(cuts/min, views)` = `0.6336` · `ρ(score, comments)` = `0.5919` (`n=12`) | `28/30` (`93.3%` to `1.1`) | `ACTIVE` |
| `lume-lapida-1.0` | Factual-overlap gate = `92.0%` · Median latency = `9.04s` | Title score inflation = `0.0` | `25` variants / `5` clips | `ACTIVE` |
| `human_judging` | Active judgments = `200` · Weight ver = `jw-20261208T174526-ee5324` (`17` versions) | Tasks: `{'reply_ab': 111, 'worth_reply': 78, 'clip_ab': 11}` | Faísca exp arms: `{'control_holdout': 2, 'treated': 4}` | `ACTIVE` |

## Track 6 — Ops, Safety & Promotion Gates

* **Safety & Integrity:** Registry models = `12` · Missing artifacts = `0` · Residual media = `0`.

### Promotion Gate Checklist

- [x] `zero_data_leakage`
- [x] `beats_duration_baseline_by_2pp`
- [x] `monetizable_ge60_non_regression`
- [x] `blind_temporal_above_chance`
- [x] `calibration_ece_ok`
- [x] `calibration_brier_ok`
- [x] `zero_retained_media`
- [x] `registry_artifacts_present`
