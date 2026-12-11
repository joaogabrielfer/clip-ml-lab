# Lume Bench 1.0 — Official Multi-Track Leaderboard

**Generated:** `2026-12-11T17:50:44.801823+00:00` · **Active Champion:** `lume-farol-3.0` · **Promotion Gates:** `ALL PASSED`

---

## Track 1 & 2 — Primary Channel Ranking (5-Fold Source-Grouped CV & Blind Temporal Hold-out)

| Model ID | 5-Fold CV Acc (95% CI) | CV `>=60s` | CV EVQA (`0.6·ρ+0.4·r`) | CV Comments `ρ` | CV ECE / Brier | Blind Temporal (`id/src overlap=0`) | Blind `>=60s` | Tier A/B vs C Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lume-farol-2.2` | 69.26% [67.6%, 70.8%] | 74.15% | +0.4112 | +0.2595 | 0.0212 / 0.1994 | 70.72% (`n=181`) | 73.76% | 25.6× |
| `lume-farol-2.1` | 64.68% [63.0%, 66.3%] | 67.48% | +0.3508 | +0.2465 | 0.0276 / 0.2222 | 76.24% (`n=181`) | 81.56% | 11.2× |
| `lume-farol-2.0` | 65.32% [63.6%, 67.1%] | 69.25% | +0.3365 | +0.2310 | 0.0369 / 0.2203 | 67.96% (`n=181`) | 70.92% | 24.3× |
| `lume-farol-2.0-pca16` | 66.94% [65.3%, 68.7%] | 71.50% | +0.3295 | +0.2003 | 0.0235 / 0.2107 | 48.62% (`n=181`) | 48.23% | 24.1× |
| `lume-bateia-1.2` | 61.87% [60.2%, 63.6%] | 66.33% | +0.2946 | +0.1862 | 0.0585 / 0.2386 | 74.59% (`n=181`) | 80.85% | 10.6× |
| `lume-bateia-1.0` | 60.90% [59.3%, 62.6%] | 64.83% | +0.2970 | +0.2078 | 0.0562 / 0.2374 | 79.56% (`n=181`) | 85.11% | 4.7× |
| `baseline-duration-only` | 52.81% [51.3%, 54.6%] | 56.12% | +0.3017 | +0.1198 | 0.0411 / 0.2523 | 56.91% (`n=181`) | 53.55% | 7.4× |
| `lume-quilate-1.0` | — | — | — | — | — | 51.14% (`n=88`) | 60.00% | — |
| `lume-quilate-1.0-qlora` | — | — | — | — | — | 48.86% (`n=88`) | 45.00% | — |

## Track 3 — Channel-Disjoint Unseen External Creators

| Model ID | All Pairs (`>=3.2×`) | High-Contrast (`>=10×`) | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: |
| `lume-bateia-1.2` | 53.97% (`n=252`) | 51.59% (`n=126`) | 0.2716 | 0.1234 |
| `lume-farol-2.0` | 53.17% (`n=252`) | 56.35% (`n=126`) | 0.2721 | 0.1303 |
| `lume-farol-2.0-pca16` | 48.41% (`n=252`) | 46.83% (`n=126`) | 0.2949 | 0.1761 |
| `lume-farol-2.1` | 53.17% (`n=252`) | 53.17% (`n=126`) | 0.2635 | 0.1273 |
| `lume-farol-2.2` | 55.16% (`n=252`) | 53.97% (`n=126`) | 0.2712 | 0.1107 |
| `lume-farol-2.3` | 54.76% (`n=252`) | 50.00% (`n=126`) | 0.2518 | 0.108 |
| `lume-farol-3.0` | 53.57% (`n=252`) | 51.59% (`n=126`) | 0.2705 | 0.1158 |
| `lume-quilate-1.0` | 52.00% (`n=150`) | — | 0.2766 | — |
| `lume-quilate-1.0-qlora` | 50.67% (`n=150`) | — | 0.3148 | — |

## Track 4 — Live Prospective Pre-Publication Reality (`1d` / `1w`)

| Model ID | Logged | Locked `1d` | `1d` Pairwise (`>=2×`) | `1d` EVQA (`0.6·ρ+0.4·r`) | `1d` MAE (pct) | Locked `1w` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `lume-bateia-1.2` | `37` | `36` | 62.1% (`n=352`) | +0.2485 | 25.6 | `1` |
| `lume-bateia-1.3` | `18` | `10` | 56.2% (`n=16`) | +0.2629 | 23.3 | `0` |
| `lume-farol-2.0` | `33` | `32` | 71.6% (`n=271`) | +0.4060 | 22.2 | `1` |
| `lume-farol-2.1` | `4` | `4` | 0.0% (`n=3`) | -0.4740 | 25.4 | `0` |
| `lume-farol-2.3` | `18` | `10` | 43.8% (`n=16`) | -0.0619 | 26.4 | `0` |
| `lume-quilate-1.0` | `9` | `9` | 77.3% (`n=11`) | +0.4261 | 19.6 | `1` |
| `v2.0_embedding_probe` | `3` | `3` | — | +0.9094 | 9.9 | `0` |

## Track 5 — Companion Models & Human Judging (`Faísca`, `Talhe`, `Lapida`, Judging)

| Model / Component | Primary Metric | Baseline / Reference | Sample / Readiness | Status |
| :--- | :--- | :--- | :--- | :---: |
| `lume-faisca-target-1.0` | AUC `≥1` = `0.7661` · PR-AUC `≥3` = `0.5299` · Low-likes AUC = `0.6311` | Heuristic AUC `0.7487` / PR-AUC `≥3` `0.3786` | `425` comments / `44` clips | `PROMOTED` |
| `lume-faisca-ranker-1.0` | OOF All = `0.5538` · Engagement = `0.5511` · **Owner = `0.6389`** | Heuristic All `0.5894` / Owner `0.3889` | `1152` pairs (`36` owner) | `GATED` |
| `lume-talhe-1.0` | Median score = `86.0` · Dead air = `0.05s` · Cuts/min = `8.9` | `ρ(cuts/min, views)` = `0.3749` · `ρ(score, comments)` = `0.1295` (`n=37`) | `56/30` (`100.0%` to `1.1`) | `ACTIVE` |
| `lume-lapida-1.0` | Factual-overlap gate = `92.0%` · Median latency = `9.04s` | Title score inflation = `0.0` | `25` variants / `5` clips | `ACTIVE` |
| `human_judging` | Active judgments = `259` · Weight ver = `jw-20261208T174526-ee5324` (`17` versions) | Tasks: `{'reply_ab': 126, 'worth_reply': 108, 'clip_ab': 25}` | Faísca exp arms: `{'control_holdout': 2, 'treated': 4}` | `ACTIVE` |

## Track 6 — Ops, Safety & Promotion Gates

* **Safety & Integrity:** Registry models = `13` · Missing artifacts = `0` · Residual media = `0`.

### Promotion Gate Checklist

- [x] `zero_data_leakage`
- [x] `beats_duration_baseline_by_2pp`
- [x] `monetizable_ge60_non_regression`
- [x] `blind_temporal_above_chance`
- [x] `calibration_ece_ok`
- [x] `calibration_brier_ok`
- [x] `zero_retained_media`
- [x] `registry_artifacts_present`
