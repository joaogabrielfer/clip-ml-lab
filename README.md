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
| **Lume Farol 3.1** | Flagship 7-branch channel-conditioned local 4B viral predictor (noise-robust TikTok Studio FYP Gate + 34-channel BR Radical Left Specialist + `4-Beat Arc` + `5-Dim Rubric` + Tail-Weighted `P>=3k`) (**Champion**) | **`69.08%`** 5-Fold CV · **`74.70%`** `>=60s` · EVQA **`+0.3985`** · ECE **`0.0217`** · **`22.0×`** lift · **`62.77%`** blind (`>=60s: 80.00%`) · unseen BR Left **`61.56%`** · `P>=3k` AUC **`0.8373`** | `./lume score` · `./lume package` |
| **Lume Bateia 1.3** | Teacher-distilled sub-millisecond CPU coarse filter (`<0.1 ms` native Rust, single-source-of-truth contract with golden parity tests) | `61.65%` CV · `69.25%` `>=60s` · **`79.3%`** live `1d` prospective | `./lume fast-score` · `./lume sieve` |
| **Lume Quilate 1.1** | Symmetric head-to-head A/B semantic tie-breaker upgraded to local `Qwen3.5-4B` | `60.0%` blind `>=60s` (`1.0-qlora` rejected & gated off) | `./lume duel` |
| **Lume Lapida 1.2** | Grounded Best-of-N hook/title studio & strict-JSON triage reusing warm `Qwen3-4B` in `./lume worker` (zero extra VRAM), reranked by `Farol 3.1` | **`91.7%`** factual gate · **`+8.40`** `Farol` lift · **`100%`** triage JSON · `4.6s`/clip | `./lume hook` |
| **Lume Talhe 1.1** | Data-learned post-edit `.mp4` QA critic (`n=107` policy) + opening-5s prosody + native Rust Stage-2 Multimodal Fusion (`70/30` `Farol` + `Talhe`) | Attenuated on flat cuts/min as N grew (`ρ=+0.164` at `n=82` vs `+0.378` at `n=37`); `Talhe 2.0` shifts to cut-to-prosody phase alignment | `./lume inspect` · `./lume cut` |
| **Lume Faísca 1.0** | Natural PT-BR comment replies + Target Scorer + Quality Ranker + causal holdout | Target AUC `0.766` (PR-AUC `>=3`: `0.530` vs `0.379`) · Ranker owner OOF `63.9%` vs `38.9%` | `./lume engage` · `./lume reply` |
| **Lume Veio 2.0** | Learned dual-head episode selection & viral-yield ranker (`P(select)` + `E[1w_yield]`) with Empirical Bayes channel priors & Whisper fallback | **`0.8863`** 5-Fold CV AUC (`+0.271` vs `1.1`) · **`95.0%`** Precision@20 · **`3.79`** expected log-yield (`n=154`) | `./lume plan` · `./lume scout` |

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
