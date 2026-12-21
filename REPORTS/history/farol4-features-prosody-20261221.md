# `Farol 4.0` Clean Features, Pre-Edit Prosody & Shadow-Mode Repair

**Date:** 2026-12-21 · **Champion unchanged:** `lume-farol-3.1` · **Challenger:** `lume-farol-4.0`, `11/13` gates, staged

## 1. Re-extracted features (`farol4-packed-v3`, 837 clips)

One shared implementation (`scripts/farol4_forward.py`) now serves the local extractor, the worker and Modal.

- **Speed:** six rubric questions packed in one sequence with a branch mask: `1.84 → 1.31 s/clip` (`-29%`, same run), `3,725 → 2,802 MB` peak. Not the `~5×` the blueprint estimated. The full 837-clip run averaged `1.38 s/clip`.
- **Rejected:** also sharing one header between the analysis and rubric prompts (`0.88 s/clip`) dropped rubric-only Block-LOO `63.1% → 53.5%`.
- **Data bugs fixed:** the surprisal slice dropped the first spoken token on 834/837 clips; truncation at 768 tokens removed the final cue on 16 BR-Left clips and cut 52 BR-Left rubric prompts (0 own clips).
- **Block-LOO grouping fixed:** own clips were grouped by a missing field (306 groups instead of 99 episodes).

| Metric | Committed (`26dac81`) | Grouping fix only | + new features |
| :--- | :---: | :---: | :---: |
| CV / `>=60s` | `69.91` / `75.48` | `70.20` / `75.88` | **`70.76` / `76.20`** |
| Walk-forward / `>=60s` | `64.65` / `72.47` | `65.10` / `71.78` | **`66.46` / `74.91`** |
| Blind / `>=60s` | `62.18` / `65.06` | `61.82` / `63.86` | **`63.27` / `66.27`** |
| Studio 5s hold `ρ` (`n=46`) | `0.189` | `0.182` | `0.244` |
| Unseen BR-Left `3×` / `10×` | `63.87` / `68.32` | `63.87` / `68.32` | `63.77` / `66.90` |
| `n=263` CV / WF / Blind | `70.99` / `70.08` / `74.85` | `71.32` / `70.22` / `72.51` | `71.61` / `71.86` / `74.27` |

Episode-cluster bootstrap, new vs committed: CV `+0.85 pp` `[-0.24, 1.98]`, walk-forward `+1.81 pp` `[-0.48, 4.37]`. Likely but not established. BR-Left `10×` fell `1.4 pp`. Still failing: `generalization_gap_ok` (`4.3 pp`) and `monetizable_ge60_non_regression`.

The `+0.42 pp` Stage-2 AV fusion gain reported for M4 disappears with the corrected grouping (selected weight is now `0.0`).

## 2. Pre-edit 5s audio prosody: measured, not fused

`scripts/source_prosody.py` streams only the needed window of the original-language track and computes 8 level-invariant scalars (258/259 clips, 85 episodes, zero media on disk). `scripts/evaluate_source_prosody.py` is the reproducible gate.

- Fusion at a fixed `w=0.10`: `+0.50 pp`, 95% CI `[-0.52, 1.86]`, permutation `p = 0.16` → **rejected**, and not wired into `Propose` or `Farol`.
- Seven of eight scalars have no relation with views. Dynamic range does (`ρ = +0.217`), but `87%` of its variance is explained by the episode and it falls to `+0.073` within an episode: it mostly identifies the recording chain.
- Dynamic range vs 5s hold is `+0.342`, on only 46 labelled clips. Re-test at `>=125` clips with 5s-hold labels.

## 3. The warm worker and Shadow Mode were broken

Commit `26dac81` left four independent faults, each hidden by the previous one. No CI test imported the worker or ran the scorer on a real artifact.

1. `lume_worker.py` imported a name `storage_guard` does not define: **the warm GPU worker could not start at all**, so scoring used the slow cold path and warm-only features were unavailable.
2. The worker passed an argument the `Farol 4.0` scorer did not accept.
3. `model.model._full_causal_lm = model` created a module cycle, so any hidden-state pass hit `RecursionError`.
4. The scorer read `a`/`b` where the trainer writes `slope`/`intercept`.

Faults 3 and 4 would also have broken `Farol 4.0` on promotion. Shadow errors are now printed and returned instead of swallowed, and only `./lume package` requests shadow scoring.

**Verified on the GPU:** worker starts, Champion score identical with and without shadow, `Farol 4.0` row written to `predictions`, `Lapida` JSON generation works, `~+1.0 s` per packaged clip, no extra VRAM. On all 306 own clips the runtime scorer ranks like the out-of-fold scores (`ρ = 0.96`) with a matching score distribution.

**Regression tests:** every local import in `scripts/` and `lume_core/` must resolve (`test_script_imports.py`), breakout calibration is built by the trainer's own fitter, and the packed-forward test attaches the model the way the worker does.

## 4. Follow-up: wrong-language transcripts

- **Audio:** the Whisper fallback asked yt-dlp for `worstaudio`. yt-dlp ranks language first, so on auto-dubbed videos that is always an AI dub: the old selector picked a dub on 5/5 dubbed episodes checked, the new one (`lang,+size,+br`) the original on all of them. Single-language and TikTok videos resolve as before.
- **Captions:** the miner requested `pt,pt-BR,en` and took the first file alphabetically, so `en` beat `pt`. 1 of 55 cached episode transcripts was English and produced 4 Tier-A backlog ideas. Scored on the Portuguese text of the same windows, 3 of the 4 are Tier C (`98.5 → 24.3`, `97.3 → 22.8`, `78.3 → 35.0`; the fourth `100.0 → 76.8`, still A). Only Portuguese captions are accepted now; otherwise Whisper transcribes the original track.
- **Lesson:** `Farol` gives machine-translated English very high scores. It has no language guard.
