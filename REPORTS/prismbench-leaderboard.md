# PrismBench 2.0 — Official Multi-Track Leaderboard

**Generated:** `2026-12-20T16:39:23.613995+00:00` · **Active Champion:** `lume-farol-3.1` · **Promotion Gates:** `ACTION REQUIRED`

---

## Track 1 & 2 — Primary Channel Ranking (5-Fold Source-Grouped CV & Blind Temporal Hold-out)

| Model ID | 5-Fold CV Acc (95% CI) | CV `>=60s` | CV EVQA (`0.6·ρ+0.4·r`) | CV Comments `ρ` | CV ECE / Brier | Blind Temporal (`id/src overlap=0`) | Blind `>=60s` | Tier A/B vs C Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lume-farol-3.1` | **69.80%** [67.8%, 71.7%] | 74.89% | +0.4072 | +0.2672 | 0.0254 / 0.1999 | **66.27%** (`n=169`) | 75.00% | 23.5× |
| `lume-farol-3.0` | 68.06% [66.1%, 70.0%] | 75.84% | +0.3812 | +0.2387 | 0.0118 / 0.2011 | 55.03% (`n=169`) | 71.67% | 23.2× |
| `lume-farol-2.3` | 64.82% [62.8%, 67.0%] | 74.10% | +0.3416 | +0.2160 | 0.0271 / 0.214 | 52.07% (`n=169`) | 66.67% | 22.9× |
| `lume-farol-2.2` | 64.90% [62.7%, 67.1%] | 70.52% | +0.3467 | +0.2162 | 0.0279 / 0.2179 | 59.76% (`n=169`) | 66.67% | 22.7× |
| `lume-farol-2.1` | 62.42% [60.4%, 64.5%] | 67.43% | +0.3030 | +0.2150 | 0.0413 / 0.2306 | 63.31% (`n=169`) | 66.67% | 23.8× |
| `lume-farol-2.0` | 61.97% [59.7%, 64.2%] | 65.75% | +0.2813 | +0.1723 | 0.0489 / 0.2365 | 60.95% (`n=169`) | 60.00% | 22.4× |
| `lume-farol-2.0-pca16` | 63.18% [61.1%, 65.1%] | 67.94% | +0.2752 | +0.1457 | 0.0545 / 0.234 | 53.85% (`n=169`) | 73.33% | 12.9× |
| `lume-bateia-1.2` | 60.20% [58.4%, 62.1%] | 65.70% | +0.2438 | +0.1708 | 0.0687 / 0.2438 | 43.80% (`n=274`) | 28.99% | 9.1× |
| `lume-bateia-1.0` | 61.76% [60.1%, 63.6%] | 67.49% | +0.2639 | +0.2085 | 0.0502 / 0.2362 | 46.72% (`n=274`) | 33.33% | 20.4× |
| `baseline-duration-only` | 51.14% [49.5%, 52.8%] | 53.53% | +0.2405 | +0.0985 | 0.0571 / 0.2553 | 47.45% (`n=274`) | 41.30% | 6.5× |
| `lume-quilate-1.0` | — | — | — | — | — | 51.14% (`n=88`) | 60.00% | — |
| `lume-quilate-1.0-qlora` | — | — | — | — | — | 48.86% (`n=88`) | 45.00% | — |

## Track 2B — Expanding-Window Walk-Forward Temporal CV (Source-Disjoint)

| Model ID | Pooled WF Acc (Cluster 95% CI) | WF `>=60s` | NDCG@5 | Top-20% Lift | Recall@Top-20% (`>=3k`) | AURC | Conformal (85%) | Exploit Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline-duration-only` | 51.60% [48.5%, 54.9%] | 50.35% | 0.499 | 1.13× | 0.0% | 0.4869 | not emitted | 50.7% |
| `lume-bateia-1.2` | 57.89% [54.3%, 61.3%] | 60.74% | 0.424 | 1.22× | 50.0% | 0.3867 | not emitted | 63.7% |
| `lume-farol-3.0` | 67.31% [63.2%, 71.4%] | 79.30% | 0.525 | 1.22× | 50.0% | 0.207 | not emitted | 78.8% |
| `lume-farol-3.1` | 69.66% [65.5%, 73.7%] | 79.03% | 0.523 | 1.40× | 50.0% | 0.1624 | not emitted | 82.1% |

## Track 2C — TikTok Studio Retention & High-Taste Multi-Objective Alignment

| Model ID | Matched Clips | 5s Hold `ρ` | Completion `ρ` | Avg Watch `ρ` | Survival C-Index | Saves+Follows `ρ` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline-duration-only` | `269` | `0.1605` | `0.6627` | `-0.2209` | `0.42` | `-0.0767` |
| `lume-bateia-1.0` | `269` | `0.2417` | `0.5054` | `0.2396` | `0.58` | `-0.1619` |
| `lume-bateia-1.2` | `269` | `0.2407` | `0.4382` | `0.2482` | `0.583` | `-0.1528` |
| `lume-farol-3.1` | `262` | `0.0862` | `0.5927` | `0.1927` | `0.5622` | `-0.2406` |
| `lume-farol-3.0` | `262` | `0.0315` | `0.5064` | `0.2216` | `0.5735` | `-0.2554` |

## Track 3 — Channel-Disjoint Unseen External Creators

| Model ID | All Pairs (`>=3.2×`) | High-Contrast (`>=10×`) | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: |
| `lume-bateia-1.2` | 58.73% (`n=252`) | 58.73% (`n=126`) | 0.2572 | 0.1021 |
| `lume-farol-2.0` | 50.00% (`n=252`) | 49.21% (`n=126`) | 0.2968 | 0.1477 |
| `lume-farol-2.0-pca16` | 51.19% (`n=252`) | 48.41% (`n=126`) | 0.2828 | 0.1604 |
| `lume-farol-2.1` | 59.13% (`n=252`) | 60.32% (`n=126`) | 0.2686 | 0.139 |
| `lume-farol-2.2` | 60.32% (`n=252`) | 58.73% (`n=126`) | 0.2648 | 0.1383 |
| `lume-farol-2.3` | 59.92% (`n=252`) | 56.35% (`n=126`) | 0.2623 | 0.144 |
| `lume-farol-3.0` | 59.13% (`n=252`) | 54.76% (`n=126`) | 0.2641 | 0.1213 |
| `lume-farol-3.1` | 61.11% (`n=252`) | 61.11% (`n=126`) | 0.2268 | 0.0609 |
| `lume-quilate-1.0` | 52.00% (`n=150`) | — | 0.2766 | — |
| `lume-quilate-1.0-qlora` | 50.67% (`n=150`) | — | 0.3148 | — |

## Track 4 — Live Prospective Matched Reality (`1d` / `3d` / `1w`, SQLite Unified)

| Model ID | Logged (SQLite) | Locked `1d` | `1d` Matched Pairwise (`>=2×`) | `1d` EVQA | `1d` Top-20% Lift | Locked `3d` | Locked `1w` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lume-bateia-1.2` | `37` (`37`) | `36` | 62.6% (`n=182`) | +0.2485 | 0.97× | `0` | `36` |
| `lume-bateia-1.3` | `273` (`265`) | `160` | 63.9% (`n=4223`) | +0.3755 | 2.19× | `0` | `27` |
| `lume-farol-2.0` | `33` (`33`) | `32` | 65.0% (`n=137`) | +0.4060 | 1.57× | `0` | `32` |
| `lume-farol-2.1` | `4` (`4`) | `4` | 0.0% (`n=1`) | -0.4740 | — | `0` | `4` |
| `lume-farol-2.3` | `28` (`28`) | `18` | 30.4% (`n=23`) | -0.0899 | 1.04× | `0` | `18` |
| `lume-farol-3.0` | `142` (`142`) | `102` | 55.5% (`n=1667`) | +0.1864 | 3.97× | `0` | `9` |
| `lume-farol-3.1` | `103` (`95`) | `40` | 46.9% (`n=245`) | -0.0075 | 1.62× | `0` | `0` |
| `lume-quilate-1.0` | `9` (`9`) | `9` | 75.0% (`n=6`) | +0.4261 | 1.66× | `0` | `9` |
| `v2.0_embedding_probe` | `3` (`3`) | `3` | — | +0.9094 | — | `0` | `3` |

## Track 5 — Companion Models & Human Judging (`Faísca`, `Talhe`, `Lapida`, `Propose`, `Veio`, Judging)

| Model / Component | Primary Metric | Baseline / Reference | Sample / Readiness | Status |
| :--- | :--- | :--- | :--- | :---: |
| `lume-faisca-target-1.0` | AUC `≥1` = `0.7285` · PR-AUC `≥3` = `0.4841` · Low-likes AUC = `0.5871` | Heuristic AUC `0.7399` / PR-AUC `≥3` `0.3204` | `469` comments / `56` clips | `PROMOTED` |
| `lume-faisca-ranker-1.0` | OOF All = `0.6004` · Engagement = `0.5981` · **Owner = `0.6863`** | Heuristic All `0.5896` / Owner `0.5882` | `1987` pairs (`51` owner) | `PROMOTED` |
| `lume-talhe-1.1` | Median score = `82.0` · Dead air = `0.05s` · Drop-off `ρ` = `-0.4387` (`n=10`) | `ρ(cuts/min, views)` = `0.148` · `ρ(score, comments)` = `0.0578` (`n=116`) | `258` clips audited (learned policy) | `ACTIVE` |
| `lume-lapida-1.2` | Factual-overlap gate = `91.7%` · Median latency = `4.6s` · Human pref = `None` | `Farol` lift = `+8.4` · 5s-hold Δ = `None` (`n=0`) | Warm `Qwen3-4B` worker (0 extra VRAM) | `ACTIVE` |
| `lume-propose-1.0` | Oracle Recall@5 = `0.0` · Tier-A rate = `0.4444` · Intra-slate cos = `0.0073` | Backlog total = `144` | Oracle matched clips = `16` | `ACTIVE` |
| `lume-veio-2.0` | Clips/src-hr = `None` · PU Top-20% hit rate = `None` | Published clips = `0` / `0`h | `0` discoveries tracked | `ACTIVE` |
| `human_judging` | Active judgments = `271` · Weight ver = `jw-20261211T200256-9594b1` (`31` versions) | Tasks: `{'reply_ab': 137, 'worth_reply': 109, 'clip_ab': 25}` | Faísca exp arms: `{'control_holdout': 2, 'treated': 5}` | `ACTIVE` |

## Track 6 — Ops, Safety & Promotion Gates

* **Safety & Integrity:** Registry models = `15` · Missing artifacts = `0` · Residual media = `0`.

### Promotion Gate Checklist

- [x] `zero_data_leakage`
- [x] `zero_retained_media`
- [x] `registry_artifacts_present`
- [x] `beats_duration_baseline_by_2pp`
- [x] `beats_bateia_on_walkforward_blind`
- [x] `generalization_gap_ok`
- [x] `monetizable_ge60_non_regression`
- [x] `calibration_ece_ok`
- [x] `calibration_brier_ok`
- [x] `topk_breakout_lift_non_regression`
- [ ] `studio_retention_alignment_ok`
- [x] `conformal_coverage_ok`
- [ ] `unseen_br_left_generalization`
