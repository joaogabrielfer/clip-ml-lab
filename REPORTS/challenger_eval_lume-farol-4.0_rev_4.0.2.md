# Challenger Evaluation — `lume-farol-4.0 (rev 4.0.2)` vs `lume-farol-3.1`

**Generated:** `2026-12-21T23:02:28.489553+00:00` · **PrismBench:** `PrismBench 2.1` · **Artifact:** `lume_farol_4_0.json` · **Gates:** `PASS` (16/16)

Both models were scored on the same `306` clips, folds and windows. Deltas are challenger minus champion, with episode-cluster bootstrap intervals (2,000 resamples).

| Split | Clips | Pairs | Champion | Challenger | Δ (pp) | 80% CI | 95% CI | P(better) | Sign-flip p |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| cv (`n=306`) | overall | 5752 | 0.6945 | 0.7064 | +1.18 | [-1.42, 4.46] | [-2.81, 6.13] | 0.7255 | 0.2664 |
| cv (`n=306`) | ge60 | 2500 | 0.7680 | 0.7528 | -1.52 | [-4.65, 1.8] | [-6.59, 3.72] | 0.2835 | 0.2104 |
| walk_forward (`n=153`) | overall | 1106 | 0.6248 | 0.6700 | +4.52 | [-1.0, 10.12] | [-4.15, 13.05] | 0.856 | 0.0425 |
| walk_forward (`n=153`) | ge60 | 574 | 0.6864 | 0.7613 | +7.49 | [1.22, 14.29] | [-2.1, 18.85] | 0.9355 | 0.004 |
| blind (`n=76`) | overall | 275 | 0.4145 | 0.6182 | +20.36 | [10.6, 30.15] | [5.36, 35.55] | 0.9965 | 0.0005 |
| blind (`n=76`) | ge60 | 83 | 0.4337 | 0.6627 | +22.89 | [12.08, 33.97] | [3.85, 41.03] | 0.9825 | 0.0005 |

### Walk-forward by window

A gain that lives in one window is a regime effect, not a general one. A small spread of log views means few comparable pairs.

| Window | Validation dates | Train clips | SD log views | Pairs | Champion | Challenger | Δ (pp) | 95% CI |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 2026-12-02 → 2026-12-08 | 60 | 1.033 | 177 | 0.7910 | 0.7740 | -1.69 | [-19.6, 17.31] |
| 2 | 2026-12-08 → 2026-12-14 | 152 | 0.54 | 64 | 0.8438 | 0.7812 | -6.25 | [-32.71, 10.81] |
| 3 | 2026-12-14 → 2026-12-20 | 186 | 0.723 | 84 | 0.4286 | 0.6310 | +20.24 | [0.0, 46.43] |

| Other metric | Champion | Challenger |
| :--- | :---: | :---: |
| CV ECE / Brier | `0.0221` / `0.1998` | `0.0311` / `0.1958` |
| CV top-20% view lift | `1.5460` | `1.5190` |
| Studio 5s hold `ρ` | `0.1619` | `0.2283` |
| Survival C-index | `0.5759` | `0.5898` |
| Saves+follows `ρ` | `-0.1013` | `-0.1373` |
| Unseen BR-Left `3×` | `0.6165` | `0.6408` |

### Promotion gates

- [x] `zero_data_leakage`
- [x] `zero_retained_media`
- [x] `registry_artifacts_present`
- [x] `beats_duration_baseline_by_2pp`
- [x] `beats_bateia_on_walkforward_blind`
- [x] `calibration_ece_ok`
- [x] `calibration_brier_ok`
- [x] `topk_breakout_lift_non_regression`
- [x] `studio_retention_alignment_ok`
- [x] `conformal_coverage_ok`
- [x] `unseen_br_left_generalization`
- [x] `matched_cohort_recomputed`
- [x] `wf_non_inferior_or_better`
- [x] `wf_ge60_non_inferior_or_better`
- [x] `cv_gain_positive`
- [x] `generalization_gap_relative`

### Previous absolute gates (for reference)

- [x] `zero_data_leakage`
- [x] `zero_retained_media`
- [x] `registry_artifacts_present`
- [x] `beats_duration_baseline_by_2pp`
- [x] `beats_bateia_on_walkforward_blind`
- [x] `generalization_gap_ok`
- [ ] `monetizable_ge60_non_regression`
- [x] `calibration_ece_ok`
- [x] `calibration_brier_ok`
- [x] `topk_breakout_lift_non_regression`
- [x] `studio_retention_alignment_ok`
- [x] `conformal_coverage_ok`
- [x] `unseen_br_left_generalization`
