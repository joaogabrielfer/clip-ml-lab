# Pre-Edit Source Prosody — Stage-1 Fusion Gate

**Generated:** `2026-12-21T21:47:08+00:00` · **Base score:** `lume_farol_4_0.json` out-of-fold · **Data:** `258` clips / `85` episodes, `46` with 5s hold

Verdict: **NOT FUSED** — no measurable gain over Farol; the features stay measured but carry zero weight.

- Farol alone `0.7233` → with prosody (`w=0.1`) `0.7282`: `+0.50 pp`, episode-cluster 95% CI `[-0.52, 1.86]`
- Permutation test: `p = 0.16`
- Gate: bootstrap CI lower bound `> 0` **and** permutation `p < 0.05`, at a fusion weight fixed in advance.

| Feature | ρ views | ρ views within episode | Variance explained by episode | ρ 5s hold |
| :--- | :---: | :---: | :---: | :---: |
| `open5_energy_rel_db` | `+0.010` | `-0.063` | `24%` | `-0.022` |
| `open5_silence_ratio` | `+0.038` | `+0.043` | `33%` | `+0.267` |
| `speech_onset_delay_sec` | `+0.035` | `-0.041` | `30%` | `+0.171` |
| `open5_pitch_rel_st` | `+0.084` | `+0.172` | `27%` | `-0.022` |
| `open5_pitch_std_st` | `-0.008` | `+0.134` | `34%` | `-0.127` |
| `open5_syllable_rate_hz` | `-0.011` | `+0.014` | `42%` | `+0.042` |
| `window_pitch_std_st` | `+0.073` | `+0.135` | `44%` | `+0.202` |
| `window_dynamic_range_db` | `+0.217` | `+0.073` | `87%` | `+0.342` |

A feature whose signal vanishes within an episode is describing the recording chain (microphone, compressor, live vs studio), not the delivery of the moment being cut.
