# Report 09 — Prism Judge 1.0: human-in-the-loop judging with learned trust

**Date:** 2026-12-05 · **Tool:** `prism-judge-1.0` · **Status:** shipped (local only)

## Why

Prism Reply 1.1 (learned Best-of-N ranker) and the Target Scorer need far more labelled pairs than the
3–5 real replies per day can produce. The owner can judge ~50 items/day at ~5 s each. Prism Judge turns that
time into training signal, while treating it as **one signal among others whose weight is measured, not assumed**.

## What shipped

| Piece | File | Notes |
| :--- | :--- | :--- |
| Server (stdlib) | `scripts/judge_app.py` | Serves `web/dist` + JSON API; `127.0.0.1` by default, `--lan` binds `0.0.0.0` and requires a stable per-machine access key (`data/judge_lan_key`) for other devices. `./judge` launcher rebuilds a stale UI, starts local Ollama and runs a background pool keeper (refills below low-water marks, and at once when a queue runs dry). Never posts anything. |
| Pool builder | `scripts/judge_pool.py` | Reply pairs from the existing Prism Reply pipeline (`generate_replies` → `reply_drafts`, status `judge_pool`, never on `control_holdout` clips), worth-replying singles, blind known-outcome clip pairs, scout imports + later grading. |
| Serving / logging / stats / export | `scripts/judge_db.py` | Active selection, side randomization, ~5% swapped repeats, format experiments, append-only judgments, weighted + group-folded exports. |
| Learned weights | `scripts/judge_weights.py` | Beta-binomial shrinkage per task and confidence level; versioned in `judge_weight_versions`. |
| Feedback loop | `scripts/judge_feedback.py` | "Nenhuma presta" reasons + free text + owner rewrites → prompt block for the next reply batch. |
| Task registry | `models/judge_tasks.json` | Tasks, formats, scales, actions, reason tags, priors, selection weights. Versioned (`config_version`). |
| UI | `web/` (Svelte 5 + Vite) | Julgar (judging), Números (stats & weights), Bancada (the old `docs/index.html` demo, now Prism Sieve 1.2 server-side). |
| Tests | `tests/test_prism_judge.py` | Weight math on synthetic judges (strong/weak/below-chance, level shrinkage, CI coverage, balanced accuracy), canonicalization, serving, repeats, undo, versioning, feedback. |

Storage is the existing `data/clip_telemetry.db` (`judge_items`, `human_judgments`, `judge_weight_versions`, schema in
`telemetry_db.py`). Comment text stays in `data/comments_telemetry.db` and is read read-only at serve time; items hold pointers.

Initial pool (2026-12-05): 114 reply pairs (39 drafts, 30 new from local `qwen2.5:3b`), 724 worth-replying comments,
60 clip pairs (21 own-channel, 39 public PT-BR Shorts within-channel).

## Data-quality mechanics

* **Blindness.** Model scores and outcomes never leave the server. Worth-replying hides likes / reply counts. Clip pairs show
  title + content summary + duration only (no channel, no views, hashtags stripped).
* **Position.** Left/right (top/bottom on phones) and the canonical A/B are both randomized; position bias is reported with a
  Wilson CI.
* **Self-consistency.** `repeat_rate` (5%) re-serves an item judged ≥8 judgments ago with sides swapped (same format).
* **Latency.** Visible time only (hidden-tab time subtracted). Answers under 1.2 s are down-weighted linearly to 0.3, never dropped.
* **Active learning.** Softmax over `uncertainty` (heuristic p≈0.5 for reply pairs; distance to the Target Scorer queue bar for
  comments; Sieve percentile gap for clips), `disagreement` (Sieve vs Oracle on clips; low-value rule vs scorer on comments) and
  `novelty` (penalizes the same clip twice in a day). Weights + temperature per task in the registry.
* **Formats.** Each serve samples a format from the task mix (reply: 5-point 80%, 3-point 10%, single 1–5 rating 10%;
  worth: ternary 85% / binary 15%). The stats page compares decisive rate, decisions/min, median time and repeat agreement.

## Learned trust (the core rule)

Prior weights: replies 1.0, worth-replying 0.7, clips 0.3. A weight `w` maps to an accuracy via
`p = sigmoid(w · logit(0.8))` (0.8 accuracy = weight 1.0), with 20 pseudo-observations. Outcome resolvers produce evidence:

| Task | Ground truth | Evidence unit |
| :--- | :--- | :--- |
| `clip_ab` | higher mature `log1p(views)` in the same duration stratum (gap ≥2× own, ≥3× public within-channel) | first judgment per item |
| `worth_reply` | ≥1 viewer reply within 72 h (untreated clips, observed ≥72 h; the Target Scorer label) | class-balanced, so "always no" scores 50% |
| `reply_ab` | posted reply's 72 h thread outcome minus base rate | Mann–Whitney concordance between posted candidates the owner preferred vs did not, effective n = harmonic group size |

The posterior mean maps back to a weight clamped to `[0, 1.5]`; ≤50% accuracy gives 0. Confidence levels (strong/weak,
yes/no) shrink toward the task posterior with 10 pseudo-observations. Every change in evidence writes a new version with n, k,
raw accuracy, posterior mean, 95% credible interval and an evidence summary (judgment ids, per-source counts, no text).
Exports (`judge_db.py --export TASK`) carry `weight` = level weight × latency factor and a deterministic `fold` hashed from
the item's group key (clip / clip pair), so any model trained on judgments is evaluated on other groups.

## Owner feedback loop & Reply Quality Upgrade (2026-12-07)

"Nenhuma presta" opens a reason sheet (8 configurable tags + free text). Rewrites ("Reescrever") are stored as gold SFT
examples, checked against the Prism Reply hard gates (informational, never blocking). `judge_feedback.py` condenses tags
(14-day half-life), recent notes and **(comment → owner rewrite)** pairs into a short prompt block that `judge_pool.py --replies`
passes to `generate_replies(feedback=...)`; drafts are tagged `|fb:<hash>` in `reply_drafts.llm_backend` so the rejection rate
of batches with vs without each feedback version can be compared. Marking `no_reply` on a `reply_ab` item automatically closes
sibling unjudged pairs for the same comment (undo reopens them), and `pick_reply_comments` skips previously marked `no_reply`
comments.

After the first 54 owner judgments revealed severe quality issues in the initial `qwen2.5:3b` drafts (copied robotic templates,
strangled `light_banter` via blanket word-whitelist grounding, and `46%` `no_reply` queue noise), we ran a 7-model local PT-BR
bake-off (`qwen2.5:3b`, `gemma3:4b`, `Gemma-3-Gaia-PT-BR-4b`, `Qwen3-4B-Instruct`, `qwen2.5:7b`, `qwen3:8b`, `gemma2:9b`),
harvested 1,906 additional external YouTube Shorts comments (4,132 total comments, 1,441 clean reply threads), promoted
`gemma2:9b` as default generator, added subtext-first prompting (`leitura` → `respostas`) + PT-BR creator reply tips + anti-template
gates + an LLM relevance/fluency critic, and trained `prism-reply-ranker-1.0` (`scripts/train_reply_ranker.py` →
`models/reply_ranker.json`, `57.7%` clip-grouped OOF / `87.5%` owner held-out vs `42.8%` / `12.5%` heuristic).

## Known limitations & open questions

1. **Reply accuracy needs exploration.** Only the posted candidate's outcome is observable. Without posting some
   non-preferred candidates (e.g. 10–20% of posts, randomized), `reply_ab` evidence stays at n = 0 and the 1.0 prior holds.
   Deciding whether to run that exploration arm is an owner call (it costs some reply quality).
2. **Own-clip memory.** Own-channel known-outcome pairs may be remembered; accuracy is reported per source
   (`own_known` vs `public_known`) and the public set should be trusted more.
3. **Clip summaries are extractive by default** (`--summary llm` uses local Ollama). Extractive openings may favour clips
   with strong first sentences; compare per method once n is large.
4. **"Worth replying" ≠ "will get viewer replies".** The resolver uses the Target Scorer's label; a page reply can create a
   conversation that would not happen organically. Revisit once treated-clip outcomes accumulate.
5. **Rating vs pairwise.** The single 1–5 rating format is converted to preferences only within a draft; whether it yields
   more information per minute than pairwise is exactly what the format table should answer after ~300 judgments.
6. **Feedback overfitting.** The feedback block could push the 3B model toward one phrasing. Watch draft diversity and
   gate pass rate per `fb:` hash.

## Evolution path

* After ~300 reply judgments: train the Prism Reply 1.1 pairwise probe on exported judgments (weights + group folds), compare
  against the heuristic picker on held-out clips.
* After ~100 matured worth labels: add the owner's yes/no as a feature-free prior or ensemble member for the Target Scorer,
  gated by the usual clip-grouped CV.
* Add tasks via the registry: Prism Quill hook/title A/B and covers (renderer + pool source only).
* Weight model v2: per-category / per-format levels and a time-decay so a drifting judge is re-estimated.
