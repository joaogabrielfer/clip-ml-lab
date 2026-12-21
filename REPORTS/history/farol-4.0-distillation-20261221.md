# Lume Farol 4.0 — M4 Cross-Family Cloud Distillation Benchmark (2026-12-21)

**Generated:** `2026-12-21T20:23:59+00:00` · **Staged Artifact:** `lume_farol_4_0.json` · **Local Backbone:** `Qwen/Qwen3-4B-Instruct-2507` (100% local inference)

## Cross-Family Cloud Teachers & 7-Day Story-Arc Deduplication

- **BR Left 7-day Story-Arc Dedup:** `531` clips → `523` clusters (`8` multi-creator arcs, compression `0.9849`)
- **External Pool 7-day Story-Arc Dedup:** `2199` clips → `2170` clusters (`29` multi-creator arcs)
- **Disagreement Dampener:** `1 / (1 + sigma_teachers)` (mean `sigma=0.6902`, mean `damp=0.6017`)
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
| **5-Fold Source-Grouped CV** | Overall / `<60s` / `>=60s` | **`0.6991`** / `0.6562` / **`0.7548`** |
| **5-Fold CV Calibration & Lift** | ECE / Brier / Top-20% Lift | `0.016` / `0.1987` / `1.763×` |
| **3-Window Expanding Walk-Forward** | Overall / `<60s` / `>=60s` | **`0.6465`** / `0.5620` / **`0.7247`** |
| **Source-Disjoint Blind (Newest 25%)** | Overall / `>=60s` | `0.6218` / `0.6506` |
| **TikTok Studio Retention** | 5s Hold `ρ` / Avg Watch `ρ` / Survival C-Index | `0.1894` / `0.2496` / `0.5815` |
| **Split-Conformal (85% Nominal)** | Empirical Coverage | `85.6%` |
| **Unseen BR Left (Story-Arc+Creator Disjoint)** | `3×` / `>=60s` / `10×` | `0.6387` / `0.6133` / `0.6832` |
| **Stage-2 AV Physical Fusion (`n=125`)** | Stage-1 → Stage-2 (`w_av=0.2`) | `0.6468` → **`0.6525`** |
| **Episode-Cluster Bootstrap vs 4.0-alpha** | CV Δ / WF Δ (95% CI) | `+1.10 pp` `[-1.26, 2.83]` (`p=0.825`) / `+1.72 pp` `[-3.14, 6.61]` (`p=0.745`) |
| **Apples-to-Apples `n=263` Cohort (vs Farol 3.1)** | CV / WF / Blind / Blind `>=60s` | `0.7099` / **`0.7008`** / **`0.7485`** / **`0.7213`** (`gap=+0.91 pp`) |

**Tuned Primary Weights:** `{"viral_k": 0.18, "hook_body_k": 0.06, "distill_k": 0.3, "distill_kl": 0.0, "ext_distill_k": 0.16, "bateia_core": 0.08, "survival": 0.12, "br_gen": 0.1}`
