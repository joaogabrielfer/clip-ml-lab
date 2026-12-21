# Lume Farol 4.0-alpha — Local Qwen3-4B Ablation Study

**Generated:** `2026-12-21T15:48:45.835492+00:00` · **Own Mature `n`:** `306` · **BR Left `n`:** `531` · **Winning Layers:** `['l70']`

## Ablation Sweep (5-Fold Source-Grouped CV)

| Experiment | CV Acc | CV `>=60s` | EVQA | 5s Hold `ρ` | Survival C-Index | Saves+Follows `ρ` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| A1: 0.60L cosine | `0.6678` | `0.7100` | `0.3544` | `0.2677` | `0.5339` | `-0.229` |
| A2: 0.70L cosine | `0.6843` | `0.7200` | `0.3709` | `0.2687` | `0.5544` | `-0.2721` |
| A3: 0.80L cosine | `0.6678` | `0.7272` | `0.3348` | `0.2841` | `0.5578` | `-0.2729` |
| A4: 0.60+0.70+0.80L hybrid | `0.6732` | `0.7336` | `0.3481` | `0.3202` | `0.5556` | `-0.2538` |
| A5: 0.70L +surprisal 18d | `0.6871` | `0.7308` | `0.3772` | `0.2078` | `0.5534` | `-0.2737` |
| A6: 0.70L +cal rubric 6d | `0.6897` | `0.7272` | `0.3814` | `0.2084` | `0.5538` | `-0.2716` |
| A7: +hook_body +hazard +br | `0.7039` | `0.7592` | `0.3833` | `0.1708` | `0.5824` | `-0.2884` |

## Tuned `lume-farol-4.0-alpha` Summary

- **Primary Blend Weights:** `{'viral_k': 0.42, 'hook_body_k': 0.24, 'compact': 0.04, 'bateia_core': 0.14, 'survival': 0.1, 'br_gen': 0.06}`
- **5-Fold CV:** `0.6954` (`>=60s`: `0.7524`)
- **3-Window Walk-Forward:** `0.6184` (`>=60s`: `0.7195`, Gap: `7.70 pp`)
- **Blind Temporal:** `0.5636` (`>=60s`: `0.5904`, `id_overlap=0`, `src_overlap=0`)
- **Studio Track 2C:** `5s Hold ρ=0.1897`, `C-Index=0.5852`, `Saves+Follows ρ=-0.287`
- **Split-Conformal (85%):** `WF empirical=0.8627`, `width=0.7974`, `exploit_acc=None`
- **Unseen BR Left (34 ch):** `{'n_clips': 531, 'n_channels': 34, 'acc_3x': 0.6456, 'n_3x': 2167, 'acc_3x_ge60': 0.6412, 'n_3x_ge60': 825, 'acc_10x': 0.6894, 'n_10x': 1127}`

## Apples-to-Apples Comparison on Exact `Farol 3.1` Cohort (`n=263`)

| Metric | `lume-farol-3.1` (Cloud-Distilled) | `lume-farol-4.0-alpha` (100% Local 4B) |
| :--- | :---: | :---: |
| 5-Fold CV Acc | `0.6980` | **`0.7054`** |
| 5-Fold CV `>=60s` | `0.7489` | `0.7436` |
| 3-Window Walk-Forward | `0.6966` | **`0.7063`** |
| Walk-Forward `>=60s` | `0.7903` | `0.7653` |
| Blind Temporal | `0.6627` | **`0.6959`** |
| Top-20% Median Lift | `1.75×` | `1.73×` |
| Survival C-Index | `0.5622` | **`0.5836`** |
| Unseen BR Left `3×` / `10×` | `0.6165` / `0.6389` | **`0.6456`** / **`0.6894`** |

## Local 6 GB GPU Latency & Peak VRAM Benchmark (20 Clips, 4-bit NF4 `Qwen3-4B`)

| Metric | `lume-farol-3.1` (Truncated `420–520` ch, 5 rubric) | `lume-farol-4.0-alpha` (Full `2,400` ch + 18d Surprisal + 6 KV-Cached Rubric) |
| :--- | :---: | :---: |
| Wall Time (20 clips) | `43.59 s` (`2.18 s/clip`) | **`30.77 s` (`1.54 s/clip`)** |
| Wall-Clock Speedup | `1.00×` | **`1.42×`** (~`4.5×` faster per processed token) |
| Peak Allocated VRAM | `<= 6 GB` | **`3,679.7 MB` (`3.59 GiB`, well under `6 GB`)** |
| Next Latency Win (M4) | — | Merge full-card prefill + rubric prefix into one shared `DynamicCache` to push wall speedup `>2.5–3×`. |

