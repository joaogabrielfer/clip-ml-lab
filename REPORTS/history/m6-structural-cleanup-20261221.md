# M6 Structural Cleanup Report — Compact NPZ Artifacts, `lume_core/`, README Sync & `clap` CLI

**Date:** 2026-12-21  
**Milestone:** M6 (Structural Cleanup)  
**Zero-Leakage & Sterilization Status:** Strictly verified (`audit_repo.py` 4/4, zero media, zero PII, full Python + Rust + Svelte CI green).

---

## 1. Compact Binary `.weights.npz` Sidecars (`lume_core/artifacts.py`)

Extracted dense float arrays (`>= 64` scalars) out of all 6 large `models/*.json` probe artifacts into compressed `.weights.npz` sidecars (`allow_pickle=False`, automatic `float32` downcast only when max absolute error `<= 1e-5`, else `float64`), keeping all human-readable metadata, hyperparameters, feature lists, and `eval_summary` inline in JSON. Transparent hydration wired into `score_v2_0.py`, `lume_disagreement.py`, `prism_bench.py`, and `tests/test_farol_3_1.py`.

| Model Artifact | Before JSON Lines | After JSON Lines | LOC Reduction | Before Size | After (JSON + NPZ) | Max Abs Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `models/lume_farol_3_1.json` | `170,659` | `862` | **`-99.49%`** | `3.02 MB` | `0.61 MB` | `6.08e-8` |
| `models/lume_farol_3_0.json` | `136,507` | `574` | **`-99.58%`** | `2.40 MB` | `0.49 MB` | `5.68e-8` |
| `models/lume_farol_2_3.json` | `105,593` | `403` | **`-99.62%`** | `1.84 MB` | `0.38 MB` | `9.18e-8` |
| `models/lume_farol_2_2.json` | `105,553` | `363` | **`-99.66%`** | `1.84 MB` | `0.37 MB` | `8.45e-8` |
| `models/lume_farol_2_1.json` | `43,973` | `245` | **`-99.44%`** | `0.71 MB` | `0.16 MB` | `1.11e-7` |
| `models/v2_0_probe.json` | `1` (single-line) | `201` | — | `0.67 MB` | `0.23 MB` | `2.65e-8` |
| **All `models/*.json` combined** | **`572,204`** | **`12,566`** | **`-97.80%`** | **`10.47 MB`** | **`2.24 MB`** (`-78.6%`) | **`<= 1.11e-7`** |

---

## 2. Shared `lume_core/` Python Package & Dead Script Retirement

- Created `lume_core/` (avoiding root-level filename collision with the `./lume` CLI launcher):
  - `lume_core/artifacts.py` — `compact_model_json`, `save_compact_model_json`, `load_model_artifact`
  - `lume_core/metrics.py` — `sigmoid`, `zscore_safe`, `spearman_rho`, `pairwise_accuracy`, `roc_auc`
  - `lume_core/storage.py` — canonical `PROJECT_ROOT`, `DATA_DIR`, `MODELS_DIR`, `TMP_ROOT`, `FORBIDDEN_MEDIA_EXTS`
  - `lume_core/readme_sync.py` — automated `README.md` table/leaderboard synchronizer
- Updated `pyproject.toml` (`pythonpath = [".", "scripts"]`, Lume package description) and `.github/workflows/ci.yml` (`ruff check lume_core scripts tests`).
- Retired 4 genuinely unreferenced legacy scripts (`0` callers across `scripts/`, `tests/`, `harness/`, `docs/`, `models/registry.json`, `web/`):
  - `scripts/benchmark_phase2.py`
  - `scripts/evaluate_unseen.py`
  - `scripts/train_v2_embedding_probe.py`
  - `scripts/train_lume_farol_2_1.py`

---

## 3. Automated `README.md` Sync (`lume_core/readme_sync.py`)

- Added `<!-- LUME:MODELS:START -->` / `<!-- LUME:MODELS:END -->` and `<!-- LUME:LEADERBOARD:START -->` / `<!-- LUME:LEADERBOARD:END -->` markers to `README.md`.
- Hooked `--sync-readme` into `scripts/prism_bench.py` and enforced in-sync verification inside `tests/test_m6_structural.py`.

---

## 4. Rust `harness/src/main.rs` Migration to `clap v4`

- Added `clap = { version = "4", features = ["derive"] }` to `harness/Cargo.toml`.
- Replaced all 9 hand-rolled `while i < args.len()` CLI parsing loops with strongly typed `clap` derive structs (`PlanArgs`, `PackageArgs`, `InspectArgs`, `PublishArgs`, `EngageArgs`, `VaultArgs`, `FastScoreArgs`, `SelfImproveArgs`) plus clean passthrough subcommands preserving every command alias (`farol`, `bateia`, `veio`, `quilate`, `lapida`, `talhe`, `faisca`, `prova`, `lab`, `crivo`, `pmdc`).
- Verified `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` (`10/10` passing including `clap_parses_typed_and_passthrough_subcommands`), and release build.
