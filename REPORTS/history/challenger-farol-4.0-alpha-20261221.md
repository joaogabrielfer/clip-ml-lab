# Challenger Evaluation — `lume-farol-4.0-alpha` vs `lume-farol-3.1`

**Generated:** `2026-12-21T15:48:53.454661+00:00` · **Artifact:** `lume_farol_4_0_alpha.json` · **Gates:** `FAIL`

| Metric | Reference Champion | Challenger |
| :--- | :---: | :---: |
| 5-Fold CV Acc | `0.6980` | `0.6954` |
| 3-Window WF Acc | `0.6966` | `0.6184` |
| Studio 5s Hold `ρ` | `0.0862` | `0.1897` |
| Survival C-Index | `0.5622` | `0.5852` |
| Saves+Follows `ρ` | `-0.2406` | `-0.2870` |
| Unseen BR-Left `3×` | `0.6165` | `0.6456` |

### Promotion Gates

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
- [x] `unseen_br_left_generalization`
