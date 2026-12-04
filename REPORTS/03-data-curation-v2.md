# Report 03 — v2 Data Curation Audit, Domain Alignment & Monetizable (`>=60s`) Expansion

> **Scope:** v2 data-quality audit, noise pruning, domain-relevance rebalancing (`>=60%` core-pillar rule), verified channel expansion, bounded high-view `>=60s` monetizable collection, and empirical comment-engagement analysis across `data/viral_public.jsonl` (PT-BR) and `data/viral_en_public.jsonl` (EN).  
> **Compliance & Safety:** Pre-flight disk/RAM verified via `scripts/storage_guard.py`; strictly `yt-dlp --skip-download` (zero video/audio downloads, zero cookies, zero proxies); single polite subtitle probe respected active YouTube `timedtext` `HTTP 429` (`--skip-subs` used cleanly); zero residual media verified via `scripts/cleanup_media.py`.

---

## 1. Executive Summary (Before vs. After v2 Curation)

| Metric | Track B PT-BR (Before) | Track B PT-BR (After v2) | Track B EN (Before) | Track B EN (After v2) |
| :--- | ---: | ---: | ---: | ---: |
| **Total clean clips (`N`)** | `148` | **`139`** (`-27` pruned, `+18` added) | `35` | **`50`** (`-5` pruned, `+20` added) |
| **Unique channels** | `26` | **`30`** (`+4` net after leakage removal) | `10` | **`22`** (`+12` new channels) |
| **Core domain relevance (`>=60%` rule)** | `~75%` *(with leakage & B-roll)* | **`83.5%`** (`116/139` core · `16.5%` adjacent) | `45.7%` *(below threshold)* | **`72.0%`** (`36/50` core · `28.0%` adjacent) |
| **Monetizable `>=60s` clips (`60–115s`)** | `82` (`55.4%`) | **`87` (`62.6%`)** | `22` (`62.9%`) | **`40` (`80.0%`)** |
| **Short `<60s` clips** | `66` (`44.6%`) | **`52` (`37.4%`)** | `13` (`37.1%`) | **`10` (`20.0%`)** |
| **Median duration (s)** | `64.5s` | **`68.0s`** | `70.0s` | **`73.0s`** |
| **Median views** | `112,600` | **`170,869`** (`+51.7%`) | `3,975,040` | **`1,968,261`** *(broader debate/podcast mix)* |
| **Views range (min – max)** | `2.1K – 5.70M` | **`2.1K – 5.70M`** | `164.9K – 13.41M` | **`158.2K – 13.49M`** |
| **Duplicate / non-target-lang / off-format** | `27` noisy/leaked items | **`0`** | `5` off-domain items | **`0`** |
| **Full transcripts available** | `34` *(incl. 1 leaked, 2 noisy)* | **`31`** *(100% external & clean)* | `0` *(429 active)* | **`0`** *(50 ready for spaced backfill)* |

**Core Domain Relevance Definition:** Grounded in Track A's observed content pillars (`data/own_channel.jsonl`), core domain niches cover **political commentary & debates** (labor, inequality, public policy, geopolitics, media criticism), **economics/law & history/philosophy explainers**, and **podcast interviews / conversational humor cuts** (`politica_debate`, `politica_economia`, `educativo_historia`, `podcast_entrevista`, `podcast_humor` in PT-BR; `en_politics_debate`, `en_econ_politics`, `en_history_geo`, `en_podcast_cuts` in EN). Adjacent analytical science explainers (`educativo_ciencia`, `en_edu_explainer`) are capped well below `40%`, with **zero** DIY craft, pet/lifestyle, or ambient B-roll filler.

---

## 2. Dataset Audit & Pruned Noise

Every record in both local JSONL corpora was inspected across title, description, channel, language, duration, view/comment metrics, and transcript availability.

### 2.1 PT-BR (`data/viral_public.jsonl`) — `27` Items Pruned (`148 -> 121` before expansion)
| Pruning Category | Count | Rationale |
| :--- | ---: | :--- |
| **Cross-track same-creator leakage** | `7` | Leftover YouTube Shorts from the Track A primary creator's own channel (already removed from source lists). Pruning guarantees strict creator-disjoint zero-shot external validation (`evaluate_unseen.py`). |
| **Ambient visual news B-roll & off-domain filler** | `9` | Non-commentary visual clips (snow shoveling, CCTV train near-miss, wildlife rescue, silent UAP footage, asteroid visual clip, street flood footage, bird-nest human-interest vlog, music event B-roll, local crime blotter). |
| **Repetitive campaign mobilization flyers** | `5` | Five near-identical event-endorsement callouts (`~2.2K` views each) from a single channel that distorted intra-channel baselines without representing commentary/explainer content. |
| **Off-domain DIY crafts, gadgets, merch & stunts** | `5` | DIY craft/toy builds (homemade squishy, bird whistle, joystick gadget), collectible merch pre-order ad, and a non-verbal studio backflip stunt. |
| **Livestream schedule announcement** | `1` | Short reminder announcing an upcoming livestream (`"live por aqui"`). |

### 2.2 EN (`data/viral_en_public.jsonl`) — `5` Items Pruned (`35 -> 30` before expansion)
| Pruning Category | Count | Rationale |
| :--- | ---: | :--- |
| **Off-domain pet lifestyle & STEM trivia** | `5` | Pet-food lifestyle explainer (`"The Science Behind My Dog's Food"`), weather/astronomy trivia, and abstract math/physics riddles pruned to rebalance EN away from `54.3%` pure science toward `>=60%` core politics, economics, history, and podcast cuts. |

### 2.3 Collector Guardrails Hardened
* Updated `OFF_FORMAT_TITLE_MARKERS` in `scripts/collect_viral_public.py` (blocking livestream reminders, pre-order/merch tags, DIY squishy/toy terms, and repetitive mobilization flyers) and removed pure DIY/ambient-B-roll channels from default collection.
* Added `EN_OFF_FORMAT_TITLE_MARKERS` in `scripts/collect_viral_en_public.py`.
* Added an optional `--niches` CLI flag to both collectors to run targeted pillar-rebalancing batches cleanly.

---

## 3. Verified v2 Channel Roster & Bounded `>=60s` Expansion

Candidate handles were verified strictly via `yt-dlp --flat-playlist --playlist-end 5 --skip-download` (zero cookies, zero downloads).

### 3.1 Newly Verified & Added Channels (`>=60s` Storytelling & Commentary Focus)
* **PT-BR (`scripts/collect_viral_public.py` — `13` verified additions):**
  * **Politics / Geopolitics / Sociology:** `@ProfessorHOC` (geopolitics & international relations, `>=60s` cuts up to `1.64M` views), `@normose_` (media & sociology video essays).
  * **Economics / Markets / Everyday Law:** `@InvestidorSardinha` (`1.8M` flat peak, `104s` macro/payment-system explainers), `@PrimoRico` (`77–112s` macro/market explainers), `@brunoperini`, `@doutorfran` (labor & consumer rights explainers), `@EconomistaSincero`, `@AndreRoncaglia`.
  * **History / Philosophy Essays:** `@BuenasIdeias`, `@nostalgia`, `@EpifaniaExperiencia` (`107s` narrative philosophy/history essays).
  * **Podcast Cuts:** `@CortesdoInteligencia`, `@ossocios`.
* **EN (`scripts/collect_viral_en_public.py` — `13` verified additions):**
  * **Political Commentary & Debate:** `@LastWeekTonight` (`4.10M` views, `78s`), `@TheDailyShow` (`1.82M–2.31M` views, `77–105s`), `@HasanAbi` (`1.19M` views, `108s`), `@SecularTalk` (`210K` views, `99s`).
  * **Economics & Policy:** `@GoodWorkMB` (`13.49M` views, `99s`), `@RBReich` (`284K` views, `79s`), `@EconomicsExplained` (`346K–464K` views, `60s`), `@HowMoneyWorks`, `@TheEconomist` (`1.69M` views, `97s`, `9.4K` comments).
  * **History & Geopolitics:** `@Knowledgia` (`6.14M–11.06M` views, `60s`, up to `24K` comments), `@RealLifeLore` (`2.24M–5.38M` views, `60s`).
  * **Podcast Interview Cuts:** `@TheDiaryOfACEO` (`1.63M–1.94M` views, `97–102s`), `@lexfridman` (`158K` views, `111s`).

### 3.2 Subtitle Rate-Limit Probe & Collection Pass
* **Single Polite Probe:** Testing 1 PT-BR and 1 EN video confirmed YouTube's unauthenticated `timedtext` endpoint is still enforcing `HTTP Error 429: Too Many Requests`. In strict compliance with rate-limit hygiene, both expansion passes ran with `--skip-subs` (metadata-only, `transcript_source="pending_rate_limit"`).
* **Bounded `>=60s` Monetizable Collection (`60–115s`, `>=150K` views, core niches only):**
  * **PT-BR:** Added **`+18`** high-view `>=60s` clips (`151K–1.64M` views; `60–112s`). Final duration buckets: `lt_35s`: `16` · `35s_59s`: `36` · **`60s_90s`: `53` · `gt_90s`: `34`** (`62.6%` monetizable `>=60s`).
  * **PT-BR Final Niche Mix (`N=139`):** `podcast_entrevista`: `43` (`30.9%`) · `politica_debate`: `24` (`17.3%`) · `educativo_historia`: `23` (`16.5%`) · `podcast_humor`: `15` (`10.8%`) · `politica_economia`: `11` (`7.9%`) → **`83.5%` Core**; `educativo_ciencia`: `23` (`16.5%`) Adjacent.
  * **EN:** Added **`+20`** high-view `>=60s` clips (`158K–13.49M` views; `60–111s`). Final duration buckets: `35s_59s`: `10` · **`60s_90s`: `25` · `gt_90s`: `15`** (`80.0%` monetizable `>=60s`).
  * **EN Final Niche Mix (`N=50`):** `en_politics_debate`: `15` (`30.0%`) · `en_econ_politics`: `13` (`26.0%`) · `en_history_geo`: `5` (`10.0%`) · `en_podcast_cuts`: `3` (`6.0%`) → **`72.0%` Core**; `en_edu_explainer`: `14` (`28.0%`) Adjacent.

---

## 4. Empirical Audit: Comment-Sparking & Debate-Trigger Signals

A central hypothesis for v2 is that **breakout short-form reach is heavily driven by comment-sparking framing** — binary *"X vs Y"* debates, surprising personal or cultural takes, identity/ideology contrasts, and provocative open questions that compel viewers to argue or share their own opinion. We tested this empirically across all three corpora:

| Corpus | `Spearman(views, comments)` | High-Comment vs. Low-Comment View Lift | Highest Comment-Density Niches (Median Comments / `1K` Views) |
| :--- | ---: | :--- | :--- |
| **Track A (Primary TikTok Channel)** | **`0.584`** | `>=5` comments avg **`18,132`** views vs **`114`** for `0` comments (**`159×`** lift) | Pop-culture debates, everyday binary choices, labor/policy hot takes |
| **Track B PT-BR (`N=137` w/ comments)** | **`0.811`** | Above-median comments (`>=157`) median **`338.6K`** vs **`32.7K`** (**`10.4×`** lift) | **`politica_debate` (`2.29`)**, **`politica_economia` (`1.99`)**, **`educativo_historia` (`1.72`)** vs `educativo_ciencia` (`0.59`), `podcast_entrevista` (`0.41`) |
| **Track B EN (`N=50` w/ comments)** | **`0.664`** | Above-median comments (`>=2,200`) median **`4.10M`** vs **`523.0K`** (**`7.9×`** lift) | **`en_politics_debate` (`2.91`)**, **`en_econ_politics` (`2.09`)**, **`en_podcast_cuts` (`1.60`)** vs `en_edu_explainer` (`0.74`) |

### Pre-Publication Title Debate Triggers Observed in Track B
* **Question Framing (`?` in title):**
  * **PT-BR (`N=36` vs `101`):** **`283.3K`** median views & **`233`** median comments vs `154.5K` views & `115` comments (**`1.83×` views, `2.03×` comments**).
  * **EN (`N=13` vs `37`):** **`4.19M`** median views vs `1.82M` views (**`2.31×` views**).
* **Binary / Contrast Markers (`vs`, `ou`, `mas`, `contra`, `não é` / `not`, `but`, `vs`):**
  * **PT-BR (`N=8` vs `129`):** **`503`** median comments vs `144` (**`3.49×` comments**) and `266.9K` vs `170.9K` median views.
  * **EN (`N=3` vs `47`):** **`5,600`** median comments vs `2,200` (**`2.55×` comments**) and `3.98M` vs `1.94M` median views.

> **Leakage Warning:** Post-publication `comment_count` and `comment_rate` must **never** enter the pre-publication feature vector. Instead, v2 should engineer **pre-publication comment-sparking text features** (debate/contrast cues, binary choices, provocative questions, opinion-taking stance) and optionally test an auxiliary **comment-propensity ranking target** strictly within held-out folds.

---

## 5. Concrete v2 Feature, Modeling & Curation Recommendations

1. **Tighten `MONEY_RE` in `scripts/stylometry.py` (Immediate Bug Fix):**
   * Auditing current `MONEY_RE` against cleaned `data/viral_public.jsonl` revealed a **`57%` false-positive rate (`4/7` hits)** caused by two over-broad tokens:
     1. Bare scale words (`milhão`, `bilhão`) matching non-monetary magnitudes (e.g., *"1 million km/h"*).
     2. Bare `reais` matching the common Portuguese adjective *"real"* (e.g., *"pessoas reais"* = *"real people"*).
   * **Fix:** Restrict `MONEY_RE` to explicit currency expressions (`R$`, `US$`, numeric + `reais/dólares/euros`, `milhões/bilhões de reais`) plus explicit economic terms (`salário mínimo`, `imposto`, `taxa de juros`, `inflação`), eliminating all non-financial false penalties.
2. **Add Pre-Publication "Comment-Spark / Debate-Trigger" Features for Ranker v2:**
   * `has_binary_choice_or_contrast`: explicit *"X vs Y"*, *"X ou Y"*, *"por cima ou por baixo"*, or contrast markers in title or first 5 seconds.
   * `has_provocative_stance_marker`: imperative/normative or contrarian framing (*"pare de"*, *"ninguém fala"*, *"o erro de"*, *"a verdade sobre"*, *"você está errado"*).
   * `has_everyday_debate_anchor`: intersection of concrete daily-life nouns (work, housing, food, football, media) with a question or second-person address (`você`, `a gente`), which consistently sparks viewer self-insert comments on Track A.
   * `title_has_question` + `title_has_contrast_marker` (already extracted in `stylometry.py`, ready for v2 regularized ablation alongside `core8`).
3. **Duration-Balanced `>=60s` Monetizable Scoring:**
   * Keep scoring and ranking strictly **intra-stratum** (`<60s` discovery pool vs `>=60s` Creator Rewards pool) so a global negative `duration_sec` slope never penalizes high-retention `60–115s` explainers.
   * Evaluate a `>=60s`-specific feature interaction (opening question + early concrete number + sustained narrative density in `0–15s` and `60–115s` payoff) as `>=60s` mature Track A and transcribed Track B samples grow.
4. **Spaced Subtitle Backfill & Next Curation Pass:**
   * `108` PT-BR and `50` EN high-view clips (heavily weighted toward `>=60s` core pillars) now hold clean metadata awaiting subtitle backfill once YouTube's `timedtext` `429` window resets.
   * Run spaced micro-batches (`--backfill-subs --backfill-limit 15 --sleep-subs 3.0`) via `scripts/auto_improve.py --collect-v2` after a single probe confirms `429` has cleared, prioritizing `>=60s` core-pillar clips first to unlock cross-creator transfer learning on monetizable short-form narration.
