# Lume Propose 2.0 vs 1.0 — Historical Oracle Recall Benchmark

**Generated:** `2026-12-21T16:11:25.186283+00:00` · **Episodes:** `17` · **Localized Ground-Truth Clips:** `82` (`12` with `>=500` views)

| Metric | `Propose 1.0` (`8+8` Bateia) | `Propose 2.0` (`20+20` Multi-Signal + Rhetorical) | Delta |
| :--- | :---: | :---: | :---: |
| Oracle Recall@5 | `28.1%` | **`31.7%`** | `+3.7 pp` |
| Oracle Recall@10 | `41.5%` | **`46.3%`** | `+4.9 pp` |
| Oracle Recall@20 | `47.6%` | **`63.4%`** | `+15.8 pp` |
| Full-Pool Stage-1 Oracle Recall | `47.6%` | **`70.7%`** | **`+23.2 pp`** |
| Breakout (`>=500` views) Full Recall | `66.7%` | **`75.0%`** | **`+8.3 pp`** |
| Mean Candidates / Episode | `11.9` | `26.3` | `+14.4` |
| Mean Boundary Score (`0–100`) | `76.7` | **`76.67`** | `-0.03` |
| Mean Intra-Slate Cosine (lower = more diverse) | `0.042` | `0.0488` | `+0.0068` |
| `cold_open_question` Detection Rate | `0.0%` | **`26.2%`** | — |

**Propose 2.0 Candidate Pool Breakdown:** `{'novelty': 136, 'bateia': 311}`

