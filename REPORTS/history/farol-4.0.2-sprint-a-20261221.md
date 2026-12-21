# `Farol 4.0.2` & `PrismBench 2.1` — Benchmark Integrity Sprint

**Date:** 2026-12-21 · **Champion unchanged:** `lume-farol-3.1` · **Challenger:** `lume-farol-4.0` revision `4.0.2`, staged, shadow only

## Verdict

`4.0.2` passes all 16 matched promotion gates. **It is not promoted, and the pass should not be read as proof that it is better.**

- The walk-forward gain (`+4.52 pp`, 95% CI `[-4.15, 13.05]`) comes from one window. The champion is ahead in windows 1 and 2 (`-1.69`, `-6.25 pp`); window 3 (Dec 14–20) contributes `+20.24 pp` on 84 pairs.
- The `>=60s` CV difference is negative (`-1.52 pp`, 95% CI `[-6.59, 3.72]`).
- The blind split starts on 2026-12-11, the day `Farol 3.0` went live, so it consists of clips published while a Farol model was in use. The spread of log views fell from `1.9` (oldest 76 clips) to `0.56` (newest 43), and the spread of the champion's own out-of-fold scores from `0.85` to `0.44`. A model that helps choose what gets published looks worse on the survivors, so this split may favor any challenger. How much is not known.
- Live shadow predictions (Track W2) are the fair test: 1 logged so far, `n >= 30` needed.

## Matched comparison (same 306 clips, folds, windows)

| Split | Pairs | `3.1` | `4.0.2` | Δ pp | 95% CI |
| :--- | ---: | ---: | ---: | ---: | :---: |
| CV | 5,752 | 69.45 | 70.64 | +1.18 | [-2.81, 6.13] |
| CV `>=60s` | 2,500 | 76.80 | 75.28 | -1.52 | [-6.59, 3.72] |
| Walk-forward | 1,106 | 62.48 | 67.00 | +4.52 | [-4.15, 13.05] |
| Walk-forward `>=60s` | 574 | 68.64 | 76.13 | +7.49 | [-2.10, 18.85] |
| Blind | 275 | 41.45 | 61.82 | +20.36 | [5.36, 35.55] |

The champion scored `66%` blind on its original 263-clip cohort. The drop is not a feature problem: 12 old clips re-extracted today are identical. The refreshed leaderboard shows the drop.

## What changed

| Item | Change | Measured effect (paired, 95% CI) |
| :--- | :--- | :--- |
| A1 | `--challenger` refits the champion on the challenger's own clips and splits; paired gates; no raw predictions means no promotion | table above |
| A2 | External clips limited to `published_at <=` newest training clip; the 1 clip sharing a story arc with own clips removed | WF `+0.81 pp` `[-0.26, 2.80]` vs no cutoff. The leak was small and did not inflate scores |
| A3 | Stacker weights tuned inside each training window; best 5% of the grid averaged | part of the total below |
| A4 | Mean + top-PC removal in every own-trained embedding kernel | CV `-0.07` `[-1.31, 1.35]`, WF `-0.36` `[-3.28, 2.94]`: **no gain** |
| A5 | Out-of-fold norms, weighted intercept, proportional-hazards retention head | CV `+0.17`, WF `-0.45` for the retention data fix |
| A6 | Locally weighted conformal intervals and routing | coverage `87.6%` at `85%` nominal |
| **Total** | `4.0.2` vs previous `4.0` | CV `-0.12` `[-1.48, 1.37]`, WF `+0.54` `[-2.83, 4.33]`: **no measurable change** |

A6 routing separates outcomes: `exploit` clips landed at the 62nd percentile on average, `explore` at the 50th, `reject` at the 28th (43 / 101 / 9 clips). Coverage is uneven: `exploit` clips under 60s are covered only `73.9%` of the time (23 clips). Pair accuracy inside `exploit` is lower than inside `explore` (`53%` vs `60%`), so routing ranks groups, not clips within a group.

Stage-2 audiovisual fusion, with its weight chosen on other folds, lowers accuracy (`66.5% → 63.4%`, 125 clips). Its weight stays `0.0`.

## Defects the audit did not list

1. **The retention head was trained on zero clips in every `4.0` artifact.** Studio stores one percentage per second; the parser only accepted `{sec, pct}` objects, so all hazards were a constant `0.12`. Now 46 curves load (list index = second, matching Studio's 2s and 5s figures exactly). Head CV accuracy `54.4% → 63.8%`, watch-time C-index `0.594 → 0.632`. An unreadable format now raises an error.
2. **Train/serve skew in the opening-5s text, champion included.** Training uses the words spoken in the first 5s; the worker assumes the first 18 words. On 80 clips this moves `Farol 3.1` by a median of `4.9` points (p90 `14.5`, max `35.4`). `/score` now accepts `first_5s_text`; no caller sends it yet, so production scores are unchanged.
3. **External YouTube transcripts come from AI dubs.** 876 of 890 Whisper-transcribed Shorts carry dubbed tracks. All 10 re-transcribed and compared so far match the dub, not the original. Dropping all 890 changes little (CV `-0.16`, WF `-0.90 pp`, both CIs include 0). Own clips are unaffected.

## Runtime parity

20 own clips through the worker's shadow path vs the offline scorer, both given the same first-5s text: maximum raw difference `0.0`, tiers and routes identical, peak `2,769 MiB`. The full worker startup test passed on the GPU.
