# Clip ML Lab — `Lume` Short-Form Video ML Ecosystem

A local-first, leak-free ML ecosystem and unified **Rust CLI harness (`./lume`)** for discovering, ranking, packaging, post-edit auditing, and longitudinally tracking short-form video clips across TikTok and YouTube Shorts — with **zero raw media retained on disk**.

All interactive dashboards, benchmarks, logs, human judging, and roadmap live in the local web UI:

```bash
./lume web          # http://127.0.0.1:8765 (Benchmarks, Models, Logs, Roadmap, Julgar, Bancada)
./lume web --lan    # also accessible on your phone (same Wi-Fi, stable local key)
```

---

## The `Lume` Model Family ([`models/registry.json`](models/registry.json))

Only ML models carry archetypes (`Lume <Archetype> <MAJOR>.<MINOR>`); everything runs through `./lume` (auto-synced via `python3 -m lume_core.readme_sync --write`):

<!-- LUME:MODELS:START -->
| Model (`id`) | Status | Role | Verified Performance | CLI |
| :--- | :--- | :--- | :--- | :--- |
| **Lume Farol 3.1** (`lume-farol-3.1`) | **Champion** | flagship 7-branch channel-conditioned local 4B viral predictor with noise-robust TikTok Stud... | CV `69.08%` · `>=60s`: `74.70%` · EVQA `+0.3985` · Blind `62.77%` · `P>=3k` AUC `0.8373` · BR-Left `61.56%` | `./lume score · ./lume package` |
| **Lume Bateia 1.3** (`lume-bateia-1.3`) | `active_fast_filter` | teacher-distilled ultra-fast CPU coarse filter (<0.1ms native Rust) that sifts out Tier C gr... | CV `59.81%` · `>=60s`: `68.30%` · Blind `81.90%` | `./lume fast-score · ./lume sieve` |
| **Lume Quilate 1.1** (`lume-quilate-1.1`) | `active_tie_breaker` | head-to-head A-vs-B semantic tie-breaker upgraded to local Qwen3.5-4B (position-debiased log... | Blind `51.14%` | `./lume duel` |
| **Lume Lapida 1.2** (`lume-lapida-1.2`) | `active_studio` | $0 grounded hook/title studio & strict-JSON transcript triage reusing warm Qwen3-4B in ./lum... | Factual gate `91.70%` | `./lume hook · ./lume package --rewrite-titles` |
| **Lume Talhe 1.1** (`lume-talhe-1.1`) | `active_post_edit_critic` | data-learned post-edit film critic & Stage-2 Multimodal Fusion engine (dead air, loudness, j... | `clips_audited=107` · `spearman_energy_boost_vs_views=0.2297` · `spearman_vpm_vs_views=0.13` | `./lume inspect · ./lume cut` |
| **Lume Faisca 1.0** (`lume-faisca-1.0`) | `draft_mode_human_review` | calm, ultra-natural PT-BR comment replies (3-5/day) + Target Scorer + KL-Anchored DPO Qualit... | `target_auc_ge1=0.7661` · `ranker_oof_owner=0.7451` | `./lume reply` |
| **Lume Veio 2.0** (`lume-veio-2.0`) | `active_discovery_engine` | learned dual-head episode selection & viral-yield ranker with Hybrid Sonnet Seed Absorption,... | P@20 `95.00%` | `./lume scout` |
<!-- LUME:MODELS:END -->

<!-- LUME:LEADERBOARD:START -->
> Auto-synced from `models/prismbench_leaderboard.json` (**PrismBench 2.0**, Champion `lume-farol-3.1`, `n=297` mature clips, gates `11/13`):
> Own 5-Fold CV `69.80%` (`>=60s`: `74.89%`) · Blind Temporal Holdout `66.27%` · Zero leakage (`id_overlap=0`, `source_overlap=0`).
<!-- LUME:LEADERBOARD:END -->

---

## Quick Start (`./lume`)

```bash
./lume status           # instant overview of Champion, promotion gates & environment
./lume web              # open local web dashboard (Benchmarks, Models, Logs, Roadmap, Julgar)
./lume plan --mine-top 3        # warm GPU worker -> Lume Veio 2.0 discovery + peak mining -> Vault
./lume package --clip-id post-210 --title "..." --transcript-file clip.txt --duration 68 [--rewrite-titles]
./lume inspect rendered.mp4 --clip-id post-210   # Lume Talhe 1.1 + Stage-2 Multimodal Fusion + Vault
./lume publish --clip-id post-210 --remote-id <id>   # link platform ID + close Vault + Veio feedback
./lume studio-ingest data/staging/studio_daily.json  # ingest TikTok Studio retention & active hours
./lume curves           # weekly views trajectory, retention coverage & audience peak hours
./lume fast-score --title "..." --transcript "..." --duration 68   # <0.1ms native Rust Bateia 1.3
./lume bench            # run PrismBench 2.0 multi-track benchmark & verify 12 strict promotion gates
./lume cloud --model Qwen/Qwen3-Embedding-8B --gpu L40S   # free $30/mo Modal cloud extraction
./lume cloud-eval --slug qwen3-embedding-8b               # zero-leakage bake-off & distillation
./lume self-improve     # gated continuous improvement + PMDC disagreement sampling
./lume check            # full CI suite (repo audit + pytest + cargo test + GPU worker startup)
```

---

## Repository Layout

```text
clip-ml-lab/
├── lume                 # Single unified Rust CLI launcher (auto-builds harness/target/release/lume)
├── harness/             # Rust CLI control plane & native sub-ms Bateia scorer
├── AGENTS.md            # Operating rules & scientific invariants for autonomous agents
├── ARCHITECTURE.md      # Data schemas, normalization, and validation protocol
├── docs/                # Agent integration playbook
├── lume_core/           # Shared Python core (compact NPZ artifact loader, metrics, README sync)
├── scripts/             # Python ML kernels, telemetry DB, local web server & benchmark runner
├── models/              # Authoritative registry.json, compact metadata JSON + .weights.npz sidecars
├── web/                 # Minimal Svelte 5 local web dashboard (./lume web)
├── tests/               # Pytest unit & contract tests
└── REPORTS/             # Frontier benchmark blueprint & auto-generated leaderboard
```
