# PrismBench 1.0 — Official Multi-Track Leaderboard

**Generated:** `2026-12-08T16:00:29.885304+00:00` · **Active Champion:** `prism-oracle-2.0` · **Promotion Gates:** `ALL PASSED`

---

## Track 1 & 2 — Primary Channel Ranking (5-Fold Source-Grouped CV & Blind Temporal Hold-out)

| Model ID | 5-Fold CV Acc (95% CI) | CV `>=60s` | CV EVQA (`0.6·ρ+0.4·r`) | CV Comments `ρ` | CV ECE / Brier | Blind Temporal (`id/src overlap=0`) | Blind `>=60s` | Tier A/B vs C Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `prism-oracle-2.0` | **59.79%** [57.5%, 62.1%] | 60.06% | +0.3187 | +0.2697 | 0.0709 / 0.2504 | **73.91%** (`n=92`) | 47.83% | 28.1× |
| `prism-oracle-2.0-pca16-ge60` | 60.01% [57.9%, 62.2%] | 66.05% | +0.2780 | +0.1875 | 0.0786 / 0.2383 | 70.65% (`n=92`) | 69.57% | 12.8× |
| `prism-sieve-1.2` | 57.39% [55.4%, 59.3%] | 62.29% | +0.2393 | +0.1920 | 0.0911 / 0.26 | 80.17% (`n=116`) | 84.00% | 3.1× |
| `prism-sieve-1.0` | 60.52% [58.5%, 62.5%] | 67.56% | +0.2839 | +0.2444 | 0.0709 / 0.2501 | 81.90% (`n=116`) | 85.00% | 27.9× |
| `baseline-duration-only` | 51.94% [50.1%, 54.0%] | 55.31% | +0.3298 | +0.1340 | 0.0492 / 0.2527 | 54.31% (`n=116`) | 53.00% | 8.4× |
| `prism-duel-1.0` | — | — | — | — | — | 51.14% (`n=88`) | 60.00% | — |
| `prism-duel-1.0-qlora` | — | — | — | — | — | 48.86% (`n=88`) | 45.00% | — |

## Track 3 — Channel-Disjoint Unseen External Creators

| Model ID | All Pairs (`>=3.2×`) | High-Contrast (`>=10×`) | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: |
| `prism-sieve-1.2` | 51.98% (`n=252`) | 50.79% (`n=126`) | 0.2734 | 0.1458 |
| `prism-oracle-2.0` | 52.38% (`n=252`) | 52.38% (`n=126`) | 0.2936 | 0.1569 |
| `prism-oracle-2.0-pca16-ge60` | 46.03% (`n=252`) | 44.44% (`n=126`) | 0.286 | 0.1671 |
| `prism-duel-1.0` | 52.00% (`n=150`) | — | 0.2766 | — |
| `prism-duel-1.0-qlora` | 50.67% (`n=150`) | — | 0.3148 | — |

## Track 4 — Live Prospective Pre-Publication Reality (`1d` / `1w`)

| Model ID | Logged | Locked `1d` | `1d` Pairwise (`>=2×`) | `1d` EVQA (`0.6·ρ+0.4·r`) | `1d` MAE (pct) | Locked `1w` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `prism-duel-1.0` | `9` | `9` | 77.3% (`n=11`) | +0.4261 | 19.6 | `0` |
| `prism-oracle-2.0` | `33` | `21` | 75.0% (`n=104`) | +0.4401 | 21.4 | `0` |
| `prism-sieve-1.2` | `33` | `21` | 79.3% (`n=104`) | +0.5187 | 23.4 | `0` |

## Track 5 & 6 — Ecosystem Health & Promotion Gates

* **Prism Reply 1.0:** Target Scorer 5-Fold AUC = `0.7661` · Reply Ranker OOF Acc = `0.5769` (`owner=0.875`).
* **Prism Cutter 1.0:** `24` clips audited (`80.0%` toward `Prism Cutter 1.1` auto-learning threshold).
* **Prism Judge 1.0:** `170` active human judgments across `3` learned weight versions (`{'clip_ab': 10, 'reply_ab': 103, 'worth_reply': 57}`).
* **Safety & Integrity:** Registry models = `8` · Missing artifacts = `0` · Residual media = `0`.

### Promotion Gate Checklist

- [x] `zero_data_leakage`
- [x] `beats_duration_baseline_by_2pp`
- [x] `monetizable_ge60_non_regression`
- [x] `blind_temporal_above_chance`
- [x] `calibration_ece_ok`
- [x] `calibration_brier_ok`
- [x] `zero_retained_media`
- [x] `registry_artifacts_present`
