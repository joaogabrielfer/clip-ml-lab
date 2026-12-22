# Why `Farol 4.0` did not improve, and where reach comes from

**Date:** 2026-12-21 · **Data:** 306 mature own clips, 99 episodes, Nov 9 – Dec 20 · **No model promoted or changed**

Exploratory analysis: many cuts were tried on one small channel. Intervals are 95% cluster bootstraps (by episode, or by day where noted) and are not corrected for multiple tests. Views are log-scaled unless stated.

## Verdict

1. `4.0` recombined the information `3.1` already had: frozen embeddings of the same transcripts. The scores correlate `0.75`, and larger text backbones do not help (table below).
2. The benchmark resolves about `±4.5 pp`. Smaller gains are invisible at this sample size.
3. Reach is decided mostly outside the text model: which episodes get clipped, and how the channel is doing at posting time.

## Reach is concentrated

- 13 of 306 clips passed 3,000 views and hold `90%` of all views. They come from 7 episodes (`11.5` expected by chance, permutation `p = 0.001`). Two guest episodes hold `82%`.
- 10 of the 13 were posted by Nov 23, the first 15 days. The four weeks since have three.

## Findings that change decisions

| Question | Result | Use |
| :--- | :--- | :--- |
| Guest episodes vs the speaker's own channel | Guest `+0.42` log views (`[0.18, 0.63]`, week and duration adjusted, since Nov 23), about `+50%`. Holds without the top two episodes (`+0.47 [0.22, 0.71]`). Own channel since Nov 23: 70 clips, none above 1,000 views, while its share of posts rose from `22%` in weeks 2–3 to `38%` in week 6 (it was `50%` in week 1) | Source mix |
| Channel heat: age-adjusted early views of clips posted in the previous 24h, known at posting time | Spearman `0.47` (`[0.22, 0.59]`, by day) with the next clip's result, vs `0.33` for `4.0.2` on the same 161 clips. Pair accuracy `64.0 → 73.7%` when added to `4.0.2` (`+3.3` to `+14.3 pp`, by day). Same-day pairs: heat alone `48.7%`, so it does not help choose between candidates | Timing and forecasts, not selection |
| Filtering by Farol score | The top half by out-of-fold score within each week keeps 13 of 13 breakouts and `96%` of views; the top third keeps 12 and `92–94%`. Scores are cross-validated, so they use later clips | Post fewer, better candidates |
| Fixed clip cap per episode (3/5/8) | A cap of 8 would have blocked 3 breakouts (`23%` of views), all in episodes that had already hit. Clips from an episode with an earlier 1,000+ view clip reach 1,000 views `11.3%` of the time, others `2.0%` (5 episodes, so weak) | Lift the cap for proven episodes |
| Early views | `3h → 24h` correlation `0.96` (93 clips), `6h → 168h` `0.98` (45 clips) | Track W1 is ready to build |
| More data | Halving the training episodes costs `1.4 pp` (4B), `3.2 pp` (30B) and `4.2 pp` (30B hook) | Accuracy still grows with clips |

## Tested and rejected

| Idea | Result |
| :--- | :--- |
| YouTube "most replayed" curve to pick moments | 124 clips, 46 episodes: Spearman `-0.06 [-0.21, 0.10]`, within-episode correlation `0.01`, pair accuracy `45.6%` vs `71.9%` for `4.0.2`. `Propose 2.0` still gives crowd peaks a share of its slate |
| Source video popularity, subscribers, like and comment rates | No reliable link to clip views (`|ρ| < 0.15`) |
| Waiting longer for labels | 24h views already match 168h views (`0.993`) |
| Ranking episodes by expected views (added later on Dec 21) | 80 episodes, walk-forward. Spearman with mean clip views: `0.09` for a per-channel views model, `0.26` for a plain guest flag. `Veio 2.0` was not retrained |
| Bigger text models | Simple ridge, CV: 4B `65.8%`, 8B `60.0%`, 30B `63.5%`, all joined `64.4%`. Only the 30B opening-line embedding is better (`69.0%`) |

An early draft of this analysis reported that channel momentum alone scored `70.5%`. That was a leak: it used final views of clips posted hours earlier. The heat result above uses only observations made before each post.

## Follow-up on channel heat (Dec 21, after the first version of this report)

- The production version of heat reads each clip's packaging row and imported row as one clip. On 198 clips over 29 days, heat alone reaches `70.9%` pair accuracy (`[61.7, 77.1]` by day). Resampling blocks of 3 or 7 days instead of single days moves the lower bound to between `57%` and `61%`.
- **It fails on the only clips with a live `Farol 3.1` score.** On 29 clips from Dec 17–20, adding heat lowers pair accuracy from `52.7%` to `38.5%` (CI of the change `-34.6` to `-2.0 pp`). All 4 days were hot, so heat had almost nothing to separate, and it does not order clips inside a day. On past data `29%` of 4-day windows read below chance and none of the ten 20-day windows did, though those windows overlap.
- Two changes followed, before any test data existed: the registered test is read after 20 days instead of 60 clips, and heat is shown as information only. Holding strong clips for a hot day is untested and would also disturb the volume test.

## Collection defects fixed

1. **Guest channels were never searched.** The weekly audit stored the episode link as the channel, so 21 of 22 guest-channel seeds were single videos and returned nothing. Real channels are now required, and each is searched for the speaker by name.
2. **Older seeds never ran.** Only the newest 6 queries and 12 videos were used and `times_used` was never written. Seeds now rotate, least used first.
3. **The "recently shown" cooldown was dead.** It read a column that does not exist and the error was swallowed.
4. **The speaker's own channel was not recognised**, because channel pages name the channel once and not per video.

Live dry run, same day: ready candidates `85 → 131`, guest-channel candidates `1 → 50`. The guest channels hold 53 long episodes featuring the speaker, 25 of them never clipped (about 26 hours). Whether this raises views is not measured yet.

## Known limit of `Veio 2.0`

`Veio 2.0` ranks episodes `75%` by "would the editor pick it" and `25%` by expected views. Its `0.886` AUC measures agreement with past picks. The selection head rewards fresh own-channel uploads (`+0.47`) while the views head does not (`-0.07`). Retraining on views was tested and rejected (table above), so the own-channel limit is a rule on top of the model.
