# Report 01 — Dataset Kickoff, Architecture & Initial Stylometric Findings

> **Scope:** Phase 1 kickoff — unified data schema, Track A (primary TikTok commentary channel) ingestion, Track B (public PT-BR short-form pilot) collection, and exploratory pre-publication stylometric analysis.  
> **Methodological note:** All metrics come from observed local records or public metadata/subtitles collected strictly via `--skip-download` without cookies. Observational patterns generate testable hypotheses rather than standalone causal claims.

---

## 1. Initial Deliverables

* **Architecture & Validation Protocol:** [`ARCHITECTURE.md`](../ARCHITECTURE.md) — canonical JSONL schemas, duration-stratified normalization, leak-free validation (`GroupKFold` by source episode + temporal hold-out), and anti-reward-hacking rules.
* **Reproducible Pipeline (`scripts/`):**
  * `storage_guard.py` & `cleanup_media.py` — pre-flight disk/RAM checks, ephemeral `/tmp` isolation, and zero-media audits.
  * `stylometry.py` — SRT/WebVTT parser (with YouTube roll-up deduplication) and unified 33-feature pre-publication extractor.
  * `ingest_own_channel.py` — read-only ingestion pipeline for Track A.
  * `collect_viral_public.py` — public metadata + subtitle collector for Track B (`--skip-download`, zero cookies, `HTTP 429` handling).
  * `analyze_kickoff.py` — comparative summary statistics and intra-stratum pair generation.

---

## 2. Kickoff Dataset Snapshot

### 2.1 Track A — Primary Short-Form Channel (Initial Archive)
* **Total produced clips ingested:** `168` (`100%` with timestamped transcripts and captions).
* **Observed at kickoff:** `119` (`56` mature `>= 24h`, `15` with full retention/share/save/follower analytics), `44` pending live readings, `5` unpublished drafts.
* **Duration buckets:** `<35s`: `44` · `35–59s`: `54` · `60–90s`: `64` · `>90s`: `6` (`98` short `<60s` vs `70` long `>=60s`).
* **Top observed patterns:** Ultra-short (`21–27s`) conversational/pop-culture/everyday-story clips reached `23K–233K` views (`27%–52%` completion), while top `>=60s` narrative clips reached `12K+` views with high follower conversion (`9.3` new followers per `1K` views).

### 2.2 Track B — Public PT-BR Viral Pilot
* **Initial clean pilot:** `44` public YouTube Shorts across `17` channels and `7` niches (`24` with full PT transcripts; `20` metadata-only due to YouTube `HTTP 429` subtitle throttling).
* **Views range:** `55.8K` min · `228.3K` median · `5.55M` max.
* **Initial intra-stratum pairs:** `310` total (`228` Track A + `82` Track B).

---

## 3. Exploratory Stylometric Signals (Pre-Publication)

*Speech/hook features computed strictly over transcribed items (`N=119` Track A; `N=24` Track B).*

| Pre-Publication Feature | Track A Top `>=1K` (`N=14`) | Track A Low `<300` (`N=89`) | Track A Short Top (`N=11`) | Track A Short `<300` (`N=46`) | Public Virals PT-BR (`N=44` / `24` tr.) | Public Virals `>=60s` (`N=20` / `10` tr.) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Median duration (s)** | `39.1` | `56.9` | `27.3` | `36.0` | `57.5` | `89.0` |
| **Median pace (words/s)** | **`3.26`** | `3.01` | **`3.25`** | `3.10` | `2.89` | `2.87` |
| **Words in 0–5s (median)** | **`24.0`** | `19.0` | **`24.0`** | `20.0` | `21.0` | `21.5` |
| **Speech density (median)** | **`99.4%`** | `94.5%` | **`97.8%`** | `93.6%` | `95.0%` | `95.6%` |
| **Question in 0–5s (%)** | **`35.7%`** | `28.1%` | **`45.5%`** | `23.9%` | `29.2%` | **`40.0%`** |
| **Starts with filler (%)** | `28.6%` | `22.5%` | `36.4%` | `28.3%` | **`8.3%`** | **`10.0%`** |
| **Number/data in 0–5s (%)** | **`21.4%`** | `13.5%` | **`18.2%`** | `10.9%` | **`25.0%`** | **`30.0%`** |
| **Dry legislative/fiscal jargon (mean)** | **`0.00`** | **`0.38`** | **`0.00`** | `0.17` | **`0.04`** | **`0.10`** |
| **Pop-culture anchors (mean)** | **`0.79`** | `0.33` | **`1.00`** | `0.41` | `0.29` | `0.00` |
| **Title↔transcript overlap (med.)** | `0.64` | `0.75` | `0.60` | `0.67` | `0.21` | **`0.67`** |

### Key Initial Takeaways
1. **Zero dry bureaucratic jargon in top performers:** Among `>=1K` Track A clips, dry legislative/fiscal jargon averaged **`0.00`** versus **`0.38`** in `<300` clips (and `0.04` in public virals).
2. **Immediate 0–5s verbal density:** Top clips delivered higher opening density (`24` vs `19` words in 0–5s) with zero initial dead air.
3. **Questions + concrete numbers early:** Especially strong in `<60s` channel winners (`45.5%` question in 0–5s) and `>=60s` public explainers (`50%` interrogative opening, `30%` concrete number in 0–5s).
4. **Immediate editing opportunity — trimming 0.0s verbal fillers:** Only `8.3%` of public virals opened with verbal fillers (*"so"*, *"well"*, *"look"*) versus `21.0%` in Track A.

---

## 4. Kickoff Limitations & Next Steps
* **Track A maturity gap:** `44` posts lacked observed metrics and `63` had `<24h` readings; resolved in Report 02 via public metric refresh (`56 -> 160` mature clips).
* **Track B noise & rate limits:** Pilot searches admitted off-format clips and hit YouTube `timedtext` `429` throttling; addressed in Report 02 with curated channel feeds, off-format filtering, and stratified within-channel sampling.
