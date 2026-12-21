# Lume Farol 4.0.2 — Staged Challenger Benchmark (2026-12-21)

**Generated:** `2026-12-21T22:46:31+00:00` · **Staged artifact:** `lume_farol_4_0.json` · **Backbone:** `Qwen/Qwen3-4B-Instruct-2507` (local inference)

Every walk-forward window and the blind split tunes its stacker weights and conformal radii inside its own training clips, and fits external creators' clips only up to its newest training clip. Head-to-head numbers against the champion come from `prism_bench.py --challenger`.

| Track | Metric | Value |
| :--- | :--- | :---: |
| 5-fold episode-grouped CV (`n=306`) | Overall / `<60s` / `>=60s` | `0.7064` / `0.6707` / `0.7528` |
| CV calibration & lift | ECE / Brier / top-20% lift | `0.0311` / `0.1958` / `1.519×` |
| 3-window walk-forward (`n=153`) | Overall / `<60s` / `>=60s` | `0.6700` / `0.5714` / `0.7613` |
| Blind newest 25% (`n=76`) | Overall / `>=60s` | `0.6182` / `0.6627` |
| TikTok Studio | 5s hold `ρ` / avg watch `ρ` / C-index | `0.2283` / `0.2724` / `0.5898` |
| Locally weighted conformal (85% nominal) | Walk-forward coverage | `87.6%` |
| Unseen BR Left (story-arc + creator disjoint) | `3×` / `>=60s` / `10×` | `0.6408` / `0.6327` / `0.677` |
| Stage-2 AV fusion (`n=125`, nested) | Stage 1 → Stage 2 (`w_av=0.0`) | `0.6652` → `0.6340` |

## Walk-forward routing

| Bucket | Route | n | Coverage | Mean width | Mean actual percentile | Pair accuracy (pairs) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `all` | `exploit` | 43 | 0.7907 | 0.6316 | 0.619 | 0.5323 (124) |
| `all` | `explore` | 101 | 0.9109 | 0.8784 | 0.5013 | 0.601 (386) |
| `all` | `reject` | 9 | 0.8889 | 0.5997 | 0.2775 | None (7) |
| `lt60` | `exploit` | 23 | 0.7391 | 0.6722 | 0.5757 | 0.7436 (39) |
| `lt60` | `explore` | 72 | 0.9167 | 0.9024 | 0.5023 | 0.5093 (269) |
| `lt60` | `reject` | 1 | 1.0 | 0.6426 | 0.3043 | None (0) |
| `ge60` | `exploit` | 20 | 0.85 | 0.5849 | 0.6688 | 0.4353 (85) |
| `ge60` | `explore` | 29 | 0.8966 | 0.8188 | 0.4989 | 0.812 (117) |
| `ge60` | `reject` | 8 | 0.875 | 0.5943 | 0.2741 | None (7) |

**Production weights:** `{"viral_k": 0.13714, "hook_body_k": 0.02143, "distill_k": 0.22714, "distill_kl": 0.05143, "ext_distill_k": 0.27857, "bateia_core": 0.08, "survival": 0.09143, "br_gen": 0.11286}`
