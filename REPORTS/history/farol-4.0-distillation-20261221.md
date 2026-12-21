# Lume Farol 4.0 — M4 Cross-Family Cloud Distillation Benchmark (2026-12-21)

**Generated:** `2026-12-21T17:05:31+00:00` · **Staged Artifact:** `lume_farol_4_0.json` · **Local Backbone:** `Qwen/Qwen3-4B-Instruct-2507` (100% local inference)

## Cross-Family Cloud Teachers & 7-Day Story-Arc Deduplication

- **BR Left 7-day Story-Arc Dedup:** `531` clips → `523` clusters (`8` multi-creator arcs, compression `0.9849`)
- **External Pool 7-day Story-Arc Dedup:** `2199` clips → `2170` clusters (`29` multi-creator arcs)
- **Disagreement Dampener:** `1 / (1 + sigma_teachers)` (mean `sigma=0.6959`, mean `damp=0.5999`)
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
| **5-Fold Source-Grouped CV** | Overall / `<60s` / `>=60s` | **`0.6935`** / `0.6522` / **`0.7472`** |
| **5-Fold CV Calibration & Lift** | ECE / Brier / Top-20% Lift | `0.0205` / `0.2012` / `1.763×` |
| **3-Window Expanding Walk-Forward** | Overall / `<60s` / `>=60s` | **`0.6591`** / `0.5977` / **`0.7160`** |
| **Source-Disjoint Blind (Newest 25%)** | Overall / `>=60s` | `0.6291` / `0.6265` |
| **TikTok Studio Retention** | 5s Hold `ρ` / Avg Watch `ρ` / Survival C-Index | `0.1786` / `0.2281` / `0.5745` |
| **Split-Conformal (85% Nominal)** | Empirical Coverage | `85.0%` |
| **Unseen BR Left (Story-Arc+Creator Disjoint)** | `3×` / `>=60s` / `10×` | `0.653` / `0.6242` / `0.6939` |
| **Stage-2 AV Physical Fusion (`n=125`)** | Stage-1 → Stage-2 (`w_av=0.15`) | `0.6511` → **`0.6553`** |
| **Episode-Cluster Bootstrap vs 4.0-alpha** | CV Δ / WF Δ (95% CI) | `+0.52 pp` `[-1.7, 2.66]` (`p=0.665`) / `+3.44 pp` `[-2.76, 9.17]` (`p=0.8725`) |
| **Apples-to-Apples `n=263` Cohort (vs Farol 3.1)** | CV / WF / Blind / Blind `>=60s` | `0.7025` / **`0.7090`** / **`0.7661`** / **`0.7049`** (`gap=-0.65 pp`) |

**Tuned Primary Weights:** `{"viral_k": 0.16, "hook_body_k": 0.0, "distill_k": 0.3, "distill_kl": 0.0, "ext_distill_k": 0.2, "bateia_core": 0.14, "survival": 0.08, "br_gen": 0.12}`
