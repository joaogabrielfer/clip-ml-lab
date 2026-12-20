# Lume Bench 1.0 — Official Multi-Track Leaderboard

**Generated:** `2026-12-16T18:41:06.390261+00:00` · **Active Champion:** `lume-farol-3.1` · **Promotion Gates:** `ALL PASSED`

---

## Track 1 & 2 — Primary Channel Ranking (5-Fold Source-Grouped CV & Blind Temporal Hold-out)

| Model ID | 5-Fold CV Acc (95% CI) | CV `>=60s` | CV EVQA (`0.6·ρ+0.4·r`) | CV Comments `ρ` | CV ECE / Brier | Blind Temporal (`id/src overlap=0`) | Blind `>=60s` | Tier A/B vs C Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lume-farol-3.1` | **69.08%** [67.7%, 70.5%] | 74.70% | +0.3985 | +0.2691 | 0.0217 / 0.2025 | **62.77%** (`n=137`) | 80.00% | 22.0× |
| `lume-farol-3.0` | 68.00% [66.7%, 69.4%] | 76.83% | +0.3735 | +0.2400 | 0.0117 / 0.2026 | 48.91% (`n=137`) | 76.36% | 21.8× |
| `lume-farol-2.3` | 65.39% [63.9%, 66.8%] | 74.47% | +0.3385 | +0.2191 | 0.0271 / 0.2146 | 51.09% (`n=137`) | 78.18% | 21.8× |
| `lume-farol-2.2` | 64.07% [62.6%, 65.5%] | 71.06% | +0.3392 | +0.2191 | 0.0344 / 0.2208 | 56.93% (`n=137`) | 76.36% | 21.7× |
| `lume-farol-2.1` | 61.28% [59.8%, 62.9%] | 66.67% | +0.2917 | +0.2106 | 0.0539 / 0.2346 | 64.23% (`n=137`) | 76.36% | 23.0× |
| `lume-farol-2.0` | 61.37% [59.9%, 63.0%] | 65.57% | +0.2760 | +0.1719 | 0.0571 / 0.2386 | 61.31% (`n=137`) | 70.91% | 21.3× |
| `lume-farol-2.0-pca16` | 63.72% [62.3%, 65.2%] | 69.27% | +0.2797 | +0.1551 | 0.0499 / 0.2326 | 51.09% (`n=137`) | 80.00% | 12.6× |
| `lume-bateia-1.2` | 59.10% [57.6%, 60.6%] | 65.34% | +0.2404 | +0.1808 | 0.0818 / 0.249 | 68.61% (`n=137`) | 74.55% | 9.7× |
| `lume-bateia-1.0` | 59.03% [57.5%, 60.6%] | 65.45% | +0.2456 | +0.1934 | 0.0792 / 0.249 | 67.15% (`n=137`) | 74.55% | 4.5× |
| `baseline-duration-only` | 50.53% [48.9%, 52.0%] | 54.71% | +0.2421 | +0.0783 | 0.0632 / 0.2562 | 45.26% (`n=137`) | 52.73% | 7.0× |
| `lume-quilate-1.0` | — | — | — | — | — | 51.14% (`n=88`) | 60.00% | — |
| `lume-quilate-1.0-qlora` | — | — | — | — | — | 48.86% (`n=88`) | 45.00% | — |

## Track 3 — Channel-Disjoint Unseen External Creators

| Model ID | All Pairs (`>=3.2×`) | High-Contrast (`>=10×`) | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: |
| `lume-bateia-1.2` | 56.35% (`n=252`) | 58.73% (`n=126`) | 0.2666 | 0.102 |
| `lume-farol-2.0` | 49.21% (`n=252`) | 47.62% (`n=126`) | 0.2966 | 0.156 |
| `lume-farol-2.0-pca16` | 50.00% (`n=252`) | 46.83% (`n=126`) | 0.2837 | 0.1727 |
| `lume-farol-2.1` | 59.52% (`n=252`) | 61.11% (`n=126`) | 0.2685 | 0.1452 |
| `lume-farol-2.2` | 60.32% (`n=252`) | 58.73% (`n=126`) | 0.2649 | 0.1353 |
| `lume-farol-2.3` | 57.94% (`n=252`) | 53.17% (`n=126`) | 0.2633 | 0.1305 |
| `lume-farol-3.0` | 59.52% (`n=252`) | 55.56% (`n=126`) | 0.2651 | 0.1253 |
| `lume-farol-3.1` | 61.11% (`n=252`) | 61.11% (`n=126`) | 0.2268 | 0.0609 |
| `lume-quilate-1.0` | 52.00% (`n=150`) | — | 0.2766 | — |
| `lume-quilate-1.0-qlora` | 50.67% (`n=150`) | — | 0.3148 | — |

## Track 4 — Live Prospective Pre-Publication Reality (`1d` / `1w`)

| Model ID | Logged | Locked `1d` | `1d` Pairwise (`>=2×`) | `1d` EVQA (`0.6·ρ+0.4·r`) | `1d` MAE (pct) | Locked `1w` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `lume-bateia-1.2` | `37` | `36` | 62.1% (`n=352`) | +0.2485 | 25.6 | `36` |
| `lume-bateia-1.3` | `77` | `46` | 64.8% (`n=352`) | +0.2235 | 36.4 | `1` |
| `lume-farol-2.0` | `33` | `32` | 71.6% (`n=271`) | +0.4060 | 22.2 | `32` |
| `lume-farol-2.1` | `4` | `4` | 0.0% (`n=3`) | -0.4740 | 25.4 | `4` |
| `lume-farol-2.3` | `18` | `18` | 41.5% (`n=41`) | -0.0899 | 33.6 | `1` |
| `lume-farol-3.0` | `59` | `28` | 61.2% (`n=139`) | +0.2421 | 37.1 | `0` |
| `lume-quilate-1.0` | `9` | `9` | 77.3% (`n=11`) | +0.4261 | 19.6 | `9` |
| `v2.0_embedding_probe` | `3` | `3` | — | +0.9094 | 9.9 | `3` |

## Track 5 — Companion Models & Human Judging (`Faísca`, `Talhe`, `Lapida`, Judging)

| Model / Component | Primary Metric | Baseline / Reference | Sample / Readiness | Status |
| :--- | :--- | :--- | :--- | :---: |
| `lume-faisca-target-1.0` | AUC `≥1` = `0.7403` · PR-AUC `≥3` = `0.4842` · Low-likes AUC = `0.6036` | Heuristic AUC `0.7399` / PR-AUC `≥3` `0.3204` | `466` comments / `54` clips | `PROMOTED` |
| `lume-faisca-ranker-1.0` | OOF All = `0.6004` · Engagement = `0.5981` · **Owner = `0.6863`** | Heuristic All `0.5883` / Owner `0.6078` | `1987` pairs (`51` owner) | `PROMOTED` |
| `lume-talhe-1.1` | Median score = `82.0` · Dead air = `0.05s` · Cuts/min = `9.3` | `ρ(cuts/min, views)` = `0.1643` · `ρ(score, comments)` = `-0.0037` (`n=82`) | `174` clips audited (learned policy) | `ACTIVE` |
| `lume-lapida-1.2` | Factual-overlap gate = `91.7%` · Median latency = `4.6s` | `Farol 3.0` lift = `+8.4` · Triage JSON = `100%` | Warm `Qwen3-4B` worker (0 extra VRAM) | `ACTIVE` |
| `human_judging` | Active judgments = `271` · Weight ver = `jw-20261211T200256-9594b1` (`31` versions) | Tasks: `{'reply_ab': 137, 'worth_reply': 109, 'clip_ab': 25}` | Faísca exp arms: `{'control_holdout': 2, 'treated': 4}` | `ACTIVE` |

## Track 6 — Ops, Safety & Promotion Gates

* **Safety & Integrity:** Registry models = `14` · Missing artifacts = `0` · Residual media = `0`.

### Promotion Gate Checklist

- [x] `zero_data_leakage`
- [x] `beats_duration_baseline_by_2pp`
- [x] `monetizable_ge60_non_regression`
- [x] `blind_temporal_above_chance`
- [x] `calibration_ece_ok`
- [x] `calibration_brier_ok`
- [x] `zero_retained_media`
- [x] `registry_artifacts_present`
- [x] `unseen_br_left_generalization`
