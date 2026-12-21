# PrismBench 2.1 — Official Multi-Track Leaderboard

**Generated:** `2026-12-21T23:09:25.585555+00:00` · **Active Champion:** `lume-farol-3.1` · **Promotion Gates:** `ACTION REQUIRED`

---

## Track 1 & 2 — Primary Channel Ranking (5-Fold Source-Grouped CV & Blind Temporal Hold-out)

| Model ID | 5-Fold CV Acc (95% CI) | CV `>=60s` | CV EVQA (`0.6·ρ+0.4·r`) | CV Comments `ρ` | CV ECE / Brier | Blind Temporal (`id/src overlap=0`) | Blind `>=60s` | Tier A/B vs C Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lume-farol-3.1` | **69.45%** [67.8%, 71.2%] | 76.80% | +0.3874 | +0.2394 | 0.0221 / 0.1998 | **40.14%** (`n=284`) | 43.37% | 19.7× |
| `lume-farol-3.0` | 68.46% [66.9%, 70.2%] | 78.88% | +0.3608 | +0.2125 | 0.0116 / 0.2013 | 35.21% (`n=284`) | 40.96% | 19.5× |
| `lume-farol-2.3` | 65.92% [64.3%, 67.7%] | 77.00% | +0.3260 | +0.1899 | 0.0231 / 0.2118 | 36.97% (`n=284`) | 42.17% | 18.3× |
| `lume-farol-2.2` | 65.07% [63.4%, 66.9%] | 72.96% | +0.3283 | +0.1981 | 0.0276 / 0.2142 | 39.79% (`n=284`) | 38.55% | 18.5× |
| `lume-farol-2.1` | 62.78% [61.1%, 64.5%] | 68.48% | +0.2837 | +0.1904 | 0.0403 / 0.228 | 41.20% (`n=284`) | 34.94% | 8.9× |
| `lume-farol-2.0` | 62.03% [60.4%, 63.8%] | 68.20% | +0.2583 | +0.1618 | 0.0438 / 0.2326 | 41.20% (`n=284`) | 33.73% | 15.3× |
| `lume-farol-2.0-pca16` | 65.30% [63.7%, 67.0%] | 73.52% | +0.2861 | +0.1449 | 0.0403 / 0.2235 | 40.85% (`n=284`) | 40.96% | 19.0× |
| `lume-bateia-1.2` | 59.70% [58.1%, 61.4%] | 66.32% | +0.2360 | +0.1638 | 0.0724 / 0.246 | 39.79% (`n=284`) | 27.71% | 8.7× |
| `lume-bateia-1.0` | 59.58% [58.0%, 61.2%] | 66.40% | +0.2445 | +0.1779 | 0.0723 / 0.2423 | 44.37% (`n=284`) | 34.94% | 4.5× |
| `baseline-duration-only` | 50.86% [49.0%, 52.4%] | 53.04% | +0.2322 | +0.0894 | 0.06 / 0.2561 | 48.06% (`n=284`) | 40.36% | 6.1× |
| `lume-quilate-1.0` | — | — | — | — | — | 51.14% (`n=88`) | 60.00% | — |
| `lume-quilate-1.0-qlora` | — | — | — | — | — | 48.86% (`n=88`) | 45.00% | — |

## Track 2B — Expanding-Window Walk-Forward Temporal CV (Source-Disjoint)

| Model ID | Pooled WF Acc (Cluster 95% CI) | WF `>=60s` | NDCG@5 | Top-20% Lift | Recall@Top-20% (`>=3k`) | AURC | Conformal (85%) | Exploit Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline-duration-only` | 50.77% [47.4%, 53.9%] | 50.00% | 0.492 | 1.36× | 0.0% | 0.502 | not emitted | 49.4% |
| `lume-bateia-1.2` | 57.69% [54.2%, 61.2%] | 63.07% | 0.414 | 1.11× | 33.3% | 0.3914 | not emitted | 61.5% |
| `lume-farol-3.0` | 61.03% [57.0%, 65.0%] | 71.60% | 0.439 | 1.36× | 33.3% | 0.2586 | not emitted | 69.6% |
| `lume-farol-3.1` | 62.57% [58.8%, 66.3%] | 68.82% | 0.475 | 1.38× | 33.3% | 0.2479 | not emitted | 72.3% |

## Track 2C — TikTok Studio Retention & High-Taste Multi-Objective Alignment

| Model ID | Matched Clips | 5s Hold `ρ` | Completion `ρ` | Avg Watch `ρ` | Survival C-Index | Saves+Follows `ρ` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline-duration-only` | `269` | `0.1605` | `0.6627` | `-0.2209` | `0.42` | `0.0152` |
| `lume-bateia-1.0` | `269` | `0.2625` | `0.5069` | `0.2269` | `0.5754` | `-0.0658` |
| `lume-bateia-1.2` | `269` | `0.2432` | `0.4687` | `0.2412` | `0.5812` | `-0.058` |
| `lume-farol-3.1` | `269` | `0.1619` | `0.5785` | `0.2293` | `0.5759` | `-0.1013` |
| `lume-farol-3.0` | `269` | `0.0656` | `0.4907` | `0.2527` | `0.5864` | `-0.14` |

## Track 3 — Channel-Disjoint Unseen External Creators

| Model ID | All Pairs (`>=3.2×`) | High-Contrast (`>=10×`) | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: |
| `lume-bateia-1.2` | 59.52% (`n=252`) | 58.73% (`n=126`) | 0.2561 | 0.1033 |
| `lume-farol-2.0` | 48.02% (`n=252`) | 48.41% (`n=126`) | 0.2877 | 0.172 |
| `lume-farol-2.0-pca16` | 54.76% (`n=252`) | 54.76% (`n=126`) | 0.2582 | 0.0693 |
| `lume-farol-2.1` | 58.33% (`n=252`) | 56.35% (`n=126`) | 0.2596 | 0.0883 |
| `lume-farol-2.2` | 60.32% (`n=252`) | 60.32% (`n=126`) | 0.2537 | 0.0857 |
| `lume-farol-2.3` | 58.33% (`n=252`) | 54.76% (`n=126`) | 0.2575 | 0.1053 |
| `lume-farol-3.0` | 57.14% (`n=252`) | 52.38% (`n=126`) | 0.2675 | 0.1107 |
| `lume-farol-3.1` | 61.51% (`n=252`) | 61.90% (`n=126`) | 0.2247 | 0.061 |
| `lume-quilate-1.0` | 52.00% (`n=150`) | — | 0.2766 | — |
| `lume-quilate-1.0-qlora` | 50.67% (`n=150`) | — | 0.3148 | — |

## Track 4 — Live Prospective Matched Reality (`1d` / `3d` / `1w`, SQLite Unified)

| Model ID | Logged (SQLite) | Locked `1d` | `1d` Matched Pairwise (`>=2×`) | `1d` EVQA | `1d` Top-20% Lift | Locked `3d` | Locked `1w` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lume-bateia-1.2` | `37` (`37`) | `36` | 62.6% (`n=182`) | +0.2485 | 0.97× | `0` | `36` |
| `lume-bateia-1.3` | `317` (`308`) | `182` | 62.6% (`n=5482`) | +0.3486 | 1.50× | `0` | `36` |
| `lume-farol-2.0` | `33` (`33`) | `32` | 65.0% (`n=137`) | +0.4060 | 1.57× | `0` | `32` |
| `lume-farol-2.1` | `4` (`4`) | `4` | 0.0% (`n=1`) | -0.4740 | — | `0` | `4` |
| `lume-farol-2.3` | `28` (`28`) | `18` | 30.4% (`n=23`) | -0.0899 | 1.04× | `0` | `18` |
| `lume-farol-3.0` | `142` (`142`) | `102` | 55.5% (`n=1667`) | +0.1864 | 3.97× | `0` | `18` |
| `lume-farol-3.1` | `147` (`143`) | `62` | 41.1% (`n=586`) | -0.1357 | 0.87× | `0` | `0` |
| `lume-farol-4.0` | `1` (`1`) | `0` | — | — | — | `0` | `0` |
| `lume-quilate-1.0` | `9` (`9`) | `9` | 75.0% (`n=6`) | +0.4261 | 1.66× | `0` | `9` |
| `v2.0_embedding_probe` | `3` (`3`) | `3` | — | +0.9094 | — | `0` | `3` |

## Track 5 — Companion Models & Human Judging (`Faísca`, `Talhe`, `Lapida`, `Propose`, `Veio`, Judging)

| Model / Component | Primary Metric | Baseline / Reference | Sample / Readiness | Status |
| :--- | :--- | :--- | :--- | :---: |
| `lume-faisca-target-1.0` | AUC `≥1` = `0.7285` · PR-AUC `≥3` = `0.4841` · Low-likes AUC = `0.5871` | Heuristic AUC `0.7399` / PR-AUC `≥3` `0.3204` | `469` comments / `56` clips | `PROMOTED` |
| `lume-faisca-ranker-1.0` | OOF All = `0.5979` · Engagement = `0.594` · **Owner = `0.7451`** | Heuristic All `0.5896` / Owner `0.5882` | `1987` pairs (`51` owner) | `PROMOTED` |
| `lume-talhe-1.1` | Median score = `82.0` · Dead air = `0.05s` · Drop-off `ρ` = `-0.4387` (`n=10`) | `ρ(cuts/min, views)` = `0.1374` · `ρ(score, comments)` = `0.0169` (`n=125`) | `291` clips audited (learned policy) | `ACTIVE` |
| `lume-lapida-1.2` | Factual-overlap gate = `91.7%` · Median latency = `4.6s` · Human pref = `None` | `Farol` lift = `+8.4` · 5s-hold Δ = `None` (`n=0`) | Warm `Qwen3-4B` worker (0 extra VRAM) | `ACTIVE` |
| `lume-propose-1.0` | Oracle Recall@5 = `0.0` · Tier-A rate = `0.4889` · Intra-slate cos = `0.0053` | Backlog total = `225` | Oracle matched clips = `17` | `ACTIVE` |
| `lume-veio-2.0` | Clips/src-hr = `None` · PU Top-20% hit rate = `None` | Published clips = `0` / `0`h | `0` discoveries tracked | `ACTIVE` |
| `human_judging` | Active judgments = `271` · Weight ver = `jw-20261211T200256-9594b1` (`31` versions) | Tasks: `{'reply_ab': 137, 'worth_reply': 109, 'clip_ab': 25}` | Faísca exp arms: `{'control_holdout': 2, 'treated': 6}` | `ACTIVE` |

## Track 6 — Ops, Safety & Promotion Gates

* **Safety & Integrity:** Registry models = `15` · Missing artifacts = `0` · Residual media = `0`.

### Promotion Gate Checklist

- [x] `zero_data_leakage`
- [x] `zero_retained_media`
- [x] `registry_artifacts_present`
- [x] `beats_duration_baseline_by_2pp`
- [x] `beats_bateia_on_walkforward_blind`
- [ ] `generalization_gap_ok`
- [ ] `monetizable_ge60_non_regression`
- [x] `calibration_ece_ok`
- [x] `calibration_brier_ok`
- [x] `topk_breakout_lift_non_regression`
- [x] `studio_retention_alignment_ok`
- [x] `conformal_coverage_ok`
- [ ] `unseen_br_left_generalization`
