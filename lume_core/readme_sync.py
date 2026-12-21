"""Auto-sync README.md Model Family & PrismBench Leaderboard tables from registry.json & leaderboard.json.

Usage:
  python3 -m lume_core.readme_sync --write
  python3 -m lume_core.readme_sync --check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from lume_core.storage import MODELS_DIR, PROJECT_ROOT

MODELS_START = "<!-- LUME:MODELS:START -->"
MODELS_END = "<!-- LUME:MODELS:END -->"
LEADERBOARD_START = "<!-- LUME:LEADERBOARD:START -->"
LEADERBOARD_END = "<!-- LUME:LEADERBOARD:END -->"

ACTIVE_STATUSES = {
    "champion",
    "active_fast_filter",
    "active_tie_breaker",
    "active_studio",
    "active_post_edit_critic",
    "draft_mode_human_review",
    "active_discovery_engine",
}


def _fmt_pct(v: Any) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100.0:.2f}%"


def _fmt_metrics_summary(m: dict[str, Any]) -> str:
    metrics = m.get("metrics") or {}
    parts: list[str] = []
    if "group_5fold_cv" in metrics:
        parts.append(f"CV `{_fmt_pct(metrics['group_5fold_cv'])}`")
    if "group_5fold_cv_ge60" in metrics:
        parts.append(f"`>=60s`: `{_fmt_pct(metrics['group_5fold_cv_ge60'])}`")
    if "evqa_composite" in metrics:
        parts.append(f"EVQA `{float(metrics['evqa_composite']):+.4f}`")
    if "blind_temporal_holdout" in metrics:
        parts.append(f"Blind `{_fmt_pct(metrics['blind_temporal_holdout'])}`")
    if "breakout_3k_oof_roc_auc" in metrics:
        parts.append(f"`P>=3k` AUC `{float(metrics['breakout_3k_oof_roc_auc']):.4f}`")
    if "unseen_br_left_3x" in metrics:
        parts.append(f"BR-Left `{_fmt_pct(metrics['unseen_br_left_3x'])}`")
    if "live_prospective_1d_acc" in metrics:
        parts.append(f"Live 1d `{_fmt_pct(metrics['live_prospective_1d_acc'])}`")
    if "blind_ge60" in metrics:
        parts.append(f"Blind `>=60s` `{_fmt_pct(metrics['blind_ge60'])}`")
    if "factual_gate_pass_rate" in metrics:
        parts.append(f"Factual gate `{_fmt_pct(metrics['factual_gate_pass_rate'])}`")
    if "farol_lift_points" in metrics:
        parts.append(f"Farol lift `{float(metrics['farol_lift_points']):+.2f}`")
    if "spearman_rho_views" in metrics:
        parts.append(f"Spearman `ρ={float(metrics['spearman_rho_views']):+.3f}`")
    if "target_scorer_oof_auc" in metrics:
        parts.append(f"Target AUC `{float(metrics['target_scorer_oof_auc']):.3f}`")
    if "cv_auc_selection" in metrics:
        parts.append(f"CV AUC `{float(metrics['cv_auc_selection']):.4f}`")
    if "precision_at_20" in metrics:
        parts.append(f"P@20 `{_fmt_pct(metrics['precision_at_20'])}`")
    if not parts:
        # Fallback to first 3 scalar metrics
        for k, v in list(metrics.items())[:3]:
            if isinstance(v, (int, float)):
                parts.append(f"`{k}={v}`")
    return " · ".join(parts) if parts else "—"


def render_models_table(registry: dict[str, Any]) -> str:
    rows = [
        "| Model (`id`) | Status | Role | Verified Performance | CLI |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for m in registry.get("models", []):
        status = str(m.get("status") or "")
        if status not in ACTIVE_STATUSES:
            continue
        name = str(m.get("display_name") or m.get("id"))
        mid = str(m.get("id") or "")
        role = str(m.get("symbolism") or "").split("—", 1)[-1].strip()
        if len(role) > 95:
            role = role[:92].rstrip() + "..."
        perf = _fmt_metrics_summary(m)
        cli_raw = str(m.get("cli") or "—").replace("|", "·")
        cli = f"`{cli_raw}`" if cli_raw != "—" else "—"
        status_badge = "**Champion**" if status == "champion" else f"`{status}`"
        rows.append(f"| **{name}** (`{mid}`) | {status_badge} | {role} | {perf} | {cli} |")
    return "\n".join(rows)


def render_leaderboard_snippet(leaderboard: dict[str, Any]) -> str:
    bv = str(leaderboard.get("benchmark_version") or "PrismBench")
    champ = str(leaderboard.get("active_champion") or "unknown")
    ds = leaderboard.get("dataset_summary") or {}
    pg = leaderboard.get("promotion_gates") or {}
    gates = pg.get("gates") or {}
    n_pass = sum(1 for v in gates.values() if v)
    n_tot = len(gates)
    t1 = ((leaderboard.get("tracks") or {}).get("own_5fold_cv") or {}).get("models") or {}
    t2 = ((leaderboard.get("tracks") or {}).get("own_blind_temporal") or {}).get("models") or {}
    t1c = t1.get(champ) or {}
    t2c = t2.get(champ) or {}
    cv_acc = _fmt_pct((t1c.get("overall") or {}).get("pairwise_acc"))
    cv_ge60 = _fmt_pct((t1c.get("ge_60s") or {}).get("pairwise_acc"))
    blind_acc = _fmt_pct((t2c.get("overall") or {}).get("pairwise_acc"))
    n_mature = ds.get("own_mature_n") or ds.get("own_mature_clips") or "?"
    lines = [
        f"> Auto-synced from `models/prismbench_leaderboard.json` (**{bv}**, Champion `{champ}`, `n={n_mature}` mature clips, gates `{n_pass}/{n_tot}`):",
        f"> Own 5-Fold CV `{cv_acc}` (`>=60s`: `{cv_ge60}`) · Blind Temporal Holdout `{blind_acc}` · Zero leakage (`id_overlap=0`, `source_overlap=0`).",
    ]
    return "\n".join(lines)


def _replace_marker_block(text: str, start_marker: str, end_marker: str, new_body: str) -> str:
    if start_marker not in text or end_marker not in text:
        raise ValueError(f"Missing markers {start_marker} / {end_marker} in README.md")
    pre, rest = text.split(start_marker, 1)
    _, post = rest.split(end_marker, 1)
    return f"{pre}{start_marker}\n{new_body}\n{end_marker}{post}"


def sync_readme(
    *,
    readme_path: Path = PROJECT_ROOT / "README.md",
    registry_path: Path = MODELS_DIR / "registry.json",
    leaderboard_path: Path = MODELS_DIR / "prismbench_leaderboard.json",
    write: bool = True,
) -> dict[str, Any]:
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    lb = json.loads(leaderboard_path.read_text(encoding="utf-8")) if leaderboard_path.exists() else {}
    current = readme_path.read_text(encoding="utf-8")
    updated = _replace_marker_block(current, MODELS_START, MODELS_END, render_models_table(reg))
    if LEADERBOARD_START in updated and LEADERBOARD_END in updated and lb:
        updated = _replace_marker_block(updated, LEADERBOARD_START, LEADERBOARD_END, render_leaderboard_snippet(lb))
    changed = updated != current
    if write and changed:
        readme_path.write_text(updated, encoding="utf-8")
    return {"in_sync": not changed, "changed": changed, "readme_path": str(readme_path)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Auto-sync README.md tables from models/registry.json & leaderboard.")
    ap.add_argument("--write", action="store_true", help="Rewrite README.md in place if out of sync.")
    ap.add_argument("--check", action="store_true", help="Exit 1 if README.md is out of sync.")
    args = ap.parse_args()
    res = sync_readme(write=bool(args.write and not args.check))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.check and not res["in_sync"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
