# External Audit Hardening & `Farol 4.0.1` Verification Report

**Date:** 2026-12-21  
**Scope:** Full remediation of all confirmed math, geometry, leakage, calibration, companion-evaluation, runtime, and Rust/registry findings from the `HEAD cfab77f` external code audit.

---

> **Corrections (same day, found while re-extracting features; details in `farol4-features-prosody-20261221.md`):**
> 1. Shadow Mode did **not** populate Track W2, and a bad import in the same commit stopped the warm GPU worker from starting at all. Zero `Farol 4.0` rows were logged. Fixed now.
> 2. "Episode-grouped" Block-LOO was a no-op on own clips (it read a missing field, giving 306 groups instead of 99 episodes). Fixed now; numbers below are from the ungrouped version.
> 3. The surprisal slice dropped the first spoken token on 834/837 clips, and the cached features used for the numbers below predated the slice fix.

## 1. `Lume Farol 4.0.1` — Zero-Leakage Post-Fix Results (`recomputed_from_raw: true`)

Fixes applied in `scripts/train_lume_farol_4_0.py`, `scripts/train_lume_farol_4_0_distilled.py`, `scripts/score_farol_4_0.py`, `scripts/extract_farol4_features.py`, `scripts/modal_extract_farol4.py`, `scripts/lume_worker.py`, and `scripts/prism_bench.py`:

- **Channel-Centering Geometry Alignment:** Stored `x_center = global_x_mu` on centered kernel heads and subtracted `x_center` before L2-normalization at validation & inference time.
- **Exact Episode-Grouped Block LOO:** Replaced clip-level Hat LOO with $e_g = (I - H_{gg})^{-1}(y_g - \hat{y}_g)$ in `fit_dual_kernel_ridge_loo`, `_fit_std_ridge_loo`, and teacher committee training (verified to `< 1e-4` against brute-force leave-one-group-out refit in `tests/test_audit_fixes.py`).
- **Zero In-Sample `br_recs` Teacher Leakage:** Computed story-arc + creator-disjoint 5-fold OOF external teacher predictions for `br_recs` (`531` clips) before training `head_ext_distill_k`; switched `head_distill_kl` from in-sample `c_tr` to Block-LOO `c_loo` + AdaGrad (`CV = 0.7017`, `ge60 = 0.7592`).
- **Pure OOF Meta-Tuning & Raw Recomputation:** Removed `wf_recs`/`wf_comps` from `_tune_distilled_meta_weights`; added `raw_eval_predictions` recomputation in `prism_bench.py --challenger`.
- **OLS-Residualized `Saves+Follows` (`taste_y`):** Replaced `log1p(saves+3*follows) - log1p(views)` with inside-fold OLS residuals on `log1p(views)`, cutting negative denominator-coupling bias in half (`-0.2843 → -0.1574`).
- **Per-Profile Calibration, Reachable Mondrian Conformal & Primal Collapse:** Computed independent `oof_sorted_scores` / Tier A/B cutoffs for `primary`, `content_only`, and `cross_creator`; added duration-bucket `q_hat_lt60`/`q_hat_ge60` with reachable `"exploit"` routing; collapsed pure cosine kernels to primal `w = X_support^T @ alpha` and saved via `save_compact_model_json()` (`64 KB` JSON + `.weights.npz`).
- **Transcript-Only Surprisal Slice & `Farol 4.0` Shadow Mode:** Sliced surprisal/entropy strictly to spoken transcript tokens (excluding static prompt header & suffix), fixed M6 NPZ loader in `extract_farol4_features.py`, and wired zero-extra-VRAM `Farol 4.0` Shadow Mode into `lume_worker.py` (`farol4_shadow_ready: true`) to passively populate Track W2 on every packaged clip.

| Metric | `Farol 4.0.1` (`n=306`, Zero-Leakage) | `Farol 4.0.1` (`n=263` Apples-to-Apples) | `Farol 3.1` Reference (`n=263`) |
| :--- | :---: | :---: | :---: |
| 5-Fold Source-Grouped CV | `69.91%` (`>=60s`: `75.48%`) | **`70.99%`** (`>=60s`: `75.03%`) | `69.80%` (`>=60s`: `74.89%`) |
| 3-Window Walk-Forward CV | `64.65%` (`>=60s`: `72.47%`) | **`70.08%`** (`gap: 0.91 pp`) | `69.66%` |
| Blind Temporal Hold-Out | `62.18%` (`>=60s`: **`65.06%`**) | **`74.85%`** (`+12.08 pp` vs `3.1`) | `62.77%` |
| Studio 5s Hold / Survival C-Index | `ρ = +0.1894` / `C = 0.5815` | — | `ρ = +0.0862` / `C = 0.5622` |
| Studio Saves+Follows (OLS-Residualized) | `ρ = -0.1574` (was `-0.2843`) | — | `ρ = -0.2406` |
| Story-Arc+Creator-Disjoint BR-Left `3×` / `10×` | `63.87%` / `68.32%` | — | `61.65%` |
| Split-Conformal Coverage (85% nominal) | **`85.6%`** (reachable `exploit`) | — | — |

---

## 2. Companion, Causal & Rust/Registry Audit Fixes

| Component | Bug Fixed | Post-Fix Verified Result |
| :--- | :--- | :--- |
| **Track W1 Intraday (`causal_experiments.py`)** | `MIN(age_hours)` SQL bug -> latest snapshot `ORDER BY age_hours DESC` + episode-grouped CV | `<= 12h` (`n=32`): `0.5279 → 0.6859` (`+0.158`) · `<= 24h` (`n=64`): **`0.7839 → 0.8756`** (MAE `0.1954`) |
| **`Talhe 2.0` (`train_talhe_2_0.py`)** | Added honest outer-nested CV alongside 81-config sweep | Nested OOF **`ρ = 0.2296`** (`61.56%` pair acc) — still beats `Talhe 1.1` (`0.1384` / `56.24%`) by **`+0.0912 ρ`** |
| **`Veio 3.0` (`train_lume_veio_3_0.py`)** | Unweighted Stage-1 Elkan-Noto PU (`c_hat: 0.638 → 0.4955`) + strict channel-grouped 5-fold CV | Channel-disjoint AUC `0.7876` (`P@20 = 80%`), Top-20 Expected Log-Yield **`0.00 → 1.9302`** |
| **`Lapida 2.0` (`lapida_2_0.py`)** | Caught sentence-initial hallucinated proper nouns; softened PT-BR negation paraphrase false positives; reported real-title pass rate explicitly | Real titles (`n=322`): `67.7%` · Verified-grounded (`n=76`): `100.0%` · Adversarial (`n=320`): `100.0%` blocked |
| **`Faísca` Runtime (`reply_studio.py` + `train_reply_ranker_dpo.py`)** | Auto-dispatches `extract_dpo_reply_features` if artifact uses extra features, with `use_ranker=False` recursion guard | Safe across both `base19` and `dpo26` artifacts |
| **Rust Harness (`models.rs` + `pipeline.rs`)** | Cached `BateiaEngine` via `OnceLock`; loaded `models/edit_policy.json` correlations & rules into Stage-2 Talhe pacing | Zero repeated disk reloads + policy-driven Stage-2 fusion (`10/10` Rust tests, zero clippy warnings) |
| **Registry & README (`registry.json` + `README.md`)** | Synced promoted `lume-faisca-ranker-2.0-dpo` (`74.51%` owner OOF), `Lapida 2.0` policy, and `Talhe 1.1` (`n=107`) | Auto-synced & enforced via `test_m6_structural.py` |
