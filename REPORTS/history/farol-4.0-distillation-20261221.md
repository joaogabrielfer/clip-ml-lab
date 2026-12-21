# Lume Farol 4.0 — M4 Cross-Family Cloud Distillation Benchmark (2026-12-21)

**Generated:** `2026-12-21T21:46:56+00:00` · **Staged Artifact:** `lume_farol_4_0.json` · **Local Backbone:** `Qwen/Qwen3-4B-Instruct-2507` (100% local inference)

## Cross-Family Cloud Teachers & 7-Day Story-Arc Deduplication

- **BR Left 7-day Story-Arc Dedup:** `531` clips → `524` clusters (`7` multi-creator arcs, compression `0.9868`)
- **External Pool 7-day Story-Arc Dedup:** `2199` clips → `2170` clusters (`29` multi-creator arcs)
- **Disagreement Dampener:** `1 / (1 + sigma_teachers)` (mean `sigma=0.6998`, mean `damp=0.5987`)
- **Distillation Loss:** Pairwise Ranking Margin (`margin=0.5, eta=0.35`) + Temperature-Scaled KL (`tau=1.5`) on matched duration buckets (`<60s` / `>=60s`)

| Teacher | Family | Dim | Clips Cached | Non-Truncated M4 (2400c/768t) |
| :--- | :--- | :---: | :---: | :---: |
| `muse_30b` | `meta_dense_30b` | `6656` | `2505` | `yes` |
| `muse_30b_hook` | `meta_dense_30b_hook` | `6656` | `306` | `yes` |
| `qwen3_8b` | `qwen3_emb_8b` | `4096` | `2505` | `yes` |
| `qwen3_8b_hook` | `qwen3_emb_8b_hook` | `4096` | `306` | `yes` |
| `qwen4_35b` | `qwen4_moe_35b` | `2048` | `1867` | `legacy` |
| `muse_vit_g` | `meta_vit_g_14_video` | `13312` | `325` | `legacy` |

## Performance Summary (`n=306` Mature Primary + `n=531` Story-Arc-Disjoint BR Left)

| Track | Metric | Farol 4.0 (M4 Distilled) |
| :--- | :--- | :---: |
| **5-Fold Source-Grouped CV** | Overall / `<60s` / `>=60s` | **`0.7076`** / `0.6657` / **`0.7620`** |
| **5-Fold CV Calibration & Lift** | ECE / Brier / Top-20% Lift | `0.0255` / `0.1941` / `1.763×` |
| **3-Window Expanding Walk-Forward** | Overall / `<60s` / `>=60s` | **`0.6646`** / `0.5733` / **`0.7491`** |
| **Source-Disjoint Blind (Newest 25%)** | Overall / `>=60s` | `0.6327` / `0.6627` |
| **TikTok Studio Retention** | 5s Hold `ρ` / Avg Watch `ρ` / Survival C-Index | `0.2441` / `0.248` / `0.5815` |
| **Split-Conformal (85% Nominal)** | Empirical Coverage | `85.6%` |
| **Unseen BR Left (Story-Arc+Creator Disjoint)** | `3×` / `>=60s` / `10×` | `0.6377` / `0.6339` / `0.669` |
| **Stage-2 AV Physical Fusion (`n=125`)** | Stage-1 → Stage-2 (`w_av=0.0`) | `0.6525` → **`0.6525`** |
| **Episode-Cluster Bootstrap vs 4.0-alpha** | CV Δ / WF Δ (95% CI) | `+1.23 pp` `[-0.79, 2.79]` (`p=0.8375`) / `+2.35 pp` `[-1.47, 6.37]` (`p=0.8775`) |
| **Apples-to-Apples `n=263` Cohort (vs Farol 3.1)** | CV / WF / Blind / Blind `>=60s` | `0.7161` / **`0.7186`** / **`0.7427`** / **`0.7705`** (`gap=-0.25 pp`) |

**Tuned Primary Weights:** `{"viral_k": 0.16, "hook_body_k": 0.06, "distill_k": 0.24, "distill_kl": 0.12, "ext_distill_k": 0.16, "bateia_core": 0.08, "survival": 0.08, "br_gen": 0.1}`
