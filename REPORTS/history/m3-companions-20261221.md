# M3 Offline Companions Benchmark Report (2026-12-21)

Archived snapshot of `REPORTS/m3_companions_benchmark.md` (commit M3).

| Companion | Baseline | M3 Result | Status |
| :--- | :---: | :---: | :--- |
| **Propose 2.0** (1D DP + LOCO + DPP) | R@10 `41.46%` / R@20 `47.56%` / Full `47.56%` | **`48.78%` / `64.63%` / `71.95%`** | Active |
| **Veio 3.0** (Elkan-Noto PU + LinUCB + YT TS) | P@20 `85.0%` / Log-Yield `1.332` / AUC `0.8643` | **`90.0%` / `5.0234`** / `0.8549` (PU LL `0.5436`) | Staged (`data/challengers/lume_veio_3_0.json`) |
| **Talhe 2.0** (Phase + Hook/Body + Dissonance) | `ρ=0.1384`, Pair `56.24%` (`n=125`) | **`ρ=0.2427`**, Pair **`62.84%`**, `>=60s` **`66.36%`** | Staged (`data/challengers/lume_talhe_2_0.json`) |
| **Quilate 2.0** (Conformal Gate + Micro-Rubric + BT) | `0%` GPU savings | **`64.19%`** skipped (`±0.10` tie band, `46,665` pairs) | Active |
| **Bateia 2.0** (Char-Ngram FastLinear + Rust) | CV `59.34%` / `>=60s` `66.24%` / Blind `44.36%` | **`60.12%` / `67.12%`** / `44.00%`, Parity **`<1e-4`** | Staged (`data/challengers/lume_bateia_2_0.json`); Rust parity live |
