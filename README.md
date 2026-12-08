# Clip ML Lab — `Lume` Short-Form Video ML Ecosystem

A local-first, leak-free ML ecosystem and unified **Rust CLI harness (`./lume`)** for discovering, ranking, packaging, post-edit auditing, and longitudinally tracking short-form video clips across TikTok and YouTube Shorts — with **zero raw media retained on disk**.

All interactive dashboards, benchmarks, logs, human judging, and roadmap live in the local web UI:

```bash
./lume web          # http://127.0.0.1:8765 (Benchmarks, Models, Logs, Roadmap, Julgar, Bancada)
./lume web --lan    # also accessible on your phone (same Wi-Fi, stable local key)
```

---

## The `Lume` Model Family ([`models/registry.json`](models/registry.json))

Only ML models carry archetypes (`Lume <Archetype> <MAJOR>.<MINOR>`); everything runs through `./lume`:

| Model | Role | Verified Performance | CLI |
| :--- | :--- | :--- | :--- |
| **Lume Farol 2.2** | Flagship dual-embedding (opening-5s hook + full clip) tri-branch predictor (Champion) | **`67.93%`** 5-Fold CV · **`73.84%`** `>=60s` · EVQA **`+0.402`** · ECE **`0.019`** · **`33.2×`** lift · **`82.76%`** blind (`>=60s: 88.00%`) | `./lume score` |
| **Lume Bateia 1.2** | Sub-millisecond CPU coarse filter (`<0.1 ms` native Rust) | `57.39%` CV · `80.17%` blind · **`79.3%`** live `1d` prospective | `./lume fast-score` · `./lume sieve` |
| **Lume Quilate 1.0** | Symmetric head-to-head A/B semantic tie-breaker | `60.0%` blind `>=60s` · **`77.3%`** live `1d` prospective (`1.0-qlora` rejected) | `./lume duel` |
| **Lume Lapida 1.0** | Grounded Best-of-N hook/title writer & EN-export advisor | `92.0%` factual-overlap gate pass · `0.0` title inflation | `./lume hook` |
| **Lume Talhe 1.0** | Post-edit `.mp4` QA critic (dead air, loudness, jump-cuts, UI safe zones) | **`ρ=+0.634`** cuts/min vs views · **`ρ=+0.592`** score vs comments (`24/30` to `1.1`) | `./lume cut` |
| **Lume Faísca 1.0** | Natural PT-BR comment replies + Target Scorer + causal holdout | Target AUC `0.766` (PR-AUC `>=3`: `0.530` vs `0.379`) · Ranker owner OOF `63.9%` vs `38.9%` | `./lume reply` |
| **Lume Veio 1.0** | Adaptive video discovery (channels, catalog, date search, social buzz) & caption miner | Zero-download `yt-dlp` + Google News/Bluesky buzz radar + UCB1 lane bandit | `./lume scout` |

---

## Quick Start (`./lume`)

```bash
./lume status           # instant overview of Champion, promotion gates & environment
./lume web              # open local web dashboard (Benchmarks, Models, Logs, Roadmap, Julgar)
./lume worker           # optional: keep Qwen3-4B warm in GPU VRAM (~200ms/clip scoring)
./lume scout --mine-top 3   # Lume Veio 1.0: discover episodes & mine peak timestamps
./lume fast-score --title "..." --transcript "..." --duration 68   # <0.1ms native Rust Bateia
./lume score --clip-id post-210 --title "..." --transcript-file clip.txt --duration 68 --log-prediction
./lume cut rendered.mp4 --clip-id post-210 --log-db
./lume bench            # run 6-track zero-leakage benchmark & verify 8 promotion gates
./lume cloud --model Qwen/Qwen3-Embedding-8B --gpu L40S   # free $30/mo Modal cloud extraction
./lume cloud-eval --slug qwen3-embedding-8b               # zero-leakage bake-off & distillation
./lume self-improve     # gated continuous improvement + PMDC disagreement sampling
./lume check            # full CI suite (repo audit + pytest + cargo test)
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
├── scripts/             # Python ML kernels, telemetry DB, local web server & benchmark runner
├── models/              # Authoritative registry.json, lightweight probe artifacts & leaderboard JSON
├── web/                 # Minimal Svelte 5 local web dashboard (./lume web)
├── tests/               # Pytest unit & contract tests
└── REPORTS/             # Frontier benchmark blueprint & auto-generated leaderboard
```
