#!/usr/bin/env python3
"""Análise comparativa de kickoff (Frente A vs Frente B) e geração inicial de pairs.jsonl.

Separa rigorosamente estatísticas de metadados/título (sobre todos os itens) das estatísticas
de fala/transcrição (calculadas apenas sobre itens com has_transcript=True).
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from storage_guard import PROJECT_ROOT, get_disk_status, scan_forbidden_media

DATA_DIR = PROJECT_ROOT / "data"
OWN_PATH = DATA_DIR / "own_channel.jsonl"
VIRAL_PATH = DATA_DIR / "viral_public.jsonl"
PAIRS_PATH = DATA_DIR / "pairs.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_stylometry(records: list[dict], dur_getter) -> dict[str, Any]:
    if not records:
        return {"n_total": 0, "n_with_transcript": 0}
    styls_all = [r["stylometry"] for r in records]
    styls_tr = [r["stylometry"] for r in records if r["stylometry"].get("has_transcript")]
    durs = [dur_getter(r) for r in records if dur_getter(r) is not None]

    def med(lst: list[dict], key: str) -> float | None:
        vals = [s[key] for s in lst if s.get(key) is not None]
        return round(statistics.median(vals), 3) if vals else None

    def mean(lst: list[dict], key: str) -> float | None:
        vals = [s[key] for s in lst if s.get(key) is not None]
        return round(statistics.mean(vals), 3) if vals else None

    def pct_true(lst: list[dict], key: str) -> float | None:
        if not lst:
            return None
        return round(100.0 * sum(1 for s in lst if s.get(key)) / len(lst), 1)

    return {
        "n_total": len(records),
        "n_with_transcript": len(styls_tr),
        # Metadados & título (sobre n_total)
        "median_duration_sec": round(statistics.median(durs), 1) if durs else None,
        "pct_lt_60s": round(100.0 * sum(1 for d in durs if d < 60.0) / len(durs), 1) if durs else None,
        "median_title_words": med(styls_all, "title_word_count"),
        "median_title_chars": med(styls_all, "title_char_len"),
        "pct_title_has_question": pct_true(styls_all, "title_has_question"),
        "pct_direct_quote_title": pct_true(styls_all, "has_direct_quote_title"),
        "pct_title_contrast": pct_true(styls_all, "title_has_contrast_marker"),
        "median_title_all_caps_ratio": med(styls_all, "title_all_caps_ratio"),
        "median_hashtags": med(styls_all, "hashtag_count"),
        # Fala & gancho inicial (estritamente sobre n_with_transcript)
        "median_words_per_sec": med(styls_tr, "words_per_sec"),
        "median_first_3s_words": med(styls_tr, "first_3s_word_count"),
        "median_first_5s_words": med(styls_tr, "first_5s_word_count"),
        "median_first_cue_start_sec": med(styls_tr, "first_cue_start_sec"),
        "median_speech_density": med(styls_tr, "speech_density_ratio"),
        "pct_starts_with_filler": pct_true(styls_tr, "starts_with_filler"),
        "pct_starts_with_question": pct_true(styls_tr, "starts_with_question"),
        "pct_has_question_first_5s": pct_true(styls_tr, "has_question_first_5s"),
        "pct_direct_quote_hook": pct_true(styls_tr, "has_direct_quote_hook"),
        "pct_starts_first_person": pct_true(styls_tr, "starts_with_first_person"),
        "pct_starts_second_person": pct_true(styls_tr, "starts_with_second_person"),
        "pct_number_first_5s": pct_true(styls_tr, "has_number_first_5s"),
        "mean_everyday_hits": mean(styls_tr, "everyday_concrete_hits"),
        "mean_pop_hits": mean(styls_tr, "pop_culture_hits"),
        "mean_dry_jargon_hits": mean(styls_tr, "dry_jargon_hits"),
        "median_title_transcript_overlap": med(styls_tr, "title_transcript_overlap"),
    }


def build_initial_pairs(own_recs: list[dict], viral_recs: list[dict]) -> list[dict]:
    """Gera pares comparáveis intra-estrato respeitando ARCHITECTURE.md (sem misturar <60s vs >=60s)."""
    pairs: list[dict] = []

    own_mature = [
        r for r in own_recs
        if r.get("metrics_status") == "observed"
        and (r.get("latest_metrics") or {}).get("is_mature")
        and (r.get("norm_metrics") or {}).get("log1p_views_per_day_adj") is not None
    ]
    by_bkt: dict[str, list[dict]] = {}
    for r in own_mature:
        by_bkt.setdefault(r["production"]["duration_bucket"], []).append(r)

    for bkt, items in sorted(by_bkt.items()):
        items.sort(key=lambda x: x["norm_metrics"]["log1p_views_per_day_adj"], reverse=True)
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                hi, lo = items[i], items[j]
                age_hi = hi["latest_metrics"]["age_hours_at_obs"]
                age_lo = lo["latest_metrics"]["age_hours_at_obs"]
                if not age_hi or not age_lo:
                    continue
                ratio = max(age_hi, age_lo) / max(min(age_hi, age_lo), 1.0)
                if ratio > 6.0:
                    continue
                margin_vpd = hi["norm_metrics"]["log1p_views_per_day_adj"] - lo["norm_metrics"]["log1p_views_per_day_adj"]
                margin_raw = hi["norm_metrics"]["log1p_views"] - lo["norm_metrics"]["log1p_views"]
                if margin_vpd >= 1.10 and margin_raw >= 0.90:
                    pairs.append({
                        "pair_id": f"own_{bkt}_{hi['post_num']:03d}_vs_{lo['post_num']:03d}",
                        "domain": "own_channel",
                        "stratum": bkt,
                        "winner_id": hi["clip_id"],
                        "loser_id": lo["clip_id"],
                        "winner_source_group": hi["source"]["source_group"],
                        "loser_source_group": lo["source"]["source_group"],
                        "same_source_group": hi["source"]["source_group"] == lo["source"]["source_group"],
                        "both_have_transcript": bool(hi["stylometry"].get("has_transcript") and lo["stylometry"].get("has_transcript")),
                        "margin_log_views": round(margin_raw, 4),
                        "margin_log_vpd": round(margin_vpd, 4),
                        "label_confidence": "high" if margin_vpd >= 2.0 else "medium",
                    })

    viral_mature = [
        r for r in viral_recs
        if (r.get("age_hours_at_collection") or 0) >= 48.0
        and (r.get("norm_metrics") or {}).get("log1p_views_per_day_adj") is not None
    ]
    v_by_bkt: dict[str, list[dict]] = {}
    for r in viral_mature:
        v_by_bkt.setdefault(r["duration_bucket"], []).append(r)

    for bkt, items in sorted(v_by_bkt.items()):
        items.sort(key=lambda x: x["norm_metrics"]["log1p_views_per_day_adj"], reverse=True)
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                hi, lo = items[i], items[j]
                margin_vpd = hi["norm_metrics"]["log1p_views_per_day_adj"] - lo["norm_metrics"]["log1p_views_per_day_adj"]
                margin_raw = hi["norm_metrics"]["log1p_views"] - lo["norm_metrics"]["log1p_views"]
                if margin_vpd >= 1.50 and margin_raw >= 1.10:
                    pairs.append({
                        "pair_id": f"viral_{bkt}_{hi['video_id']}_vs_{lo['video_id']}",
                        "domain": "viral_public",
                        "stratum": bkt,
                        "winner_id": hi["clip_id"],
                        "loser_id": lo["clip_id"],
                        "winner_source_group": hi.get("channel_id") or hi.get("channel"),
                        "loser_source_group": lo.get("channel_id") or lo.get("channel"),
                        "same_source_group": (hi.get("channel_id") or hi.get("channel")) == (lo.get("channel_id") or lo.get("channel")),
                        "both_have_transcript": bool(hi["stylometry"].get("has_transcript") and lo["stylometry"].get("has_transcript")),
                        "margin_log_views": round(margin_raw, 4),
                        "margin_log_vpd": round(margin_vpd, 4),
                        "label_confidence": "high" if margin_vpd >= 2.5 else "medium",
                    })

    return pairs


def main() -> None:
    own = load_jsonl(OWN_PATH)
    viral = load_jsonl(VIRAL_PATH)

    own_obs = [r for r in own if r["metrics_status"] == "observed"]
    own_top = [r for r in own_obs if r["latest_metrics"]["views"] >= 1000]
    own_low = [r for r in own_obs if r["latest_metrics"]["views"] < 300]
    own_short_top = [r for r in own_top if (r["production"]["duration_sec"] or 999) < 60]
    own_short_low = [r for r in own_low if (r["production"]["duration_sec"] or 999) < 60]
    own_long = [r for r in own_obs if (r["production"]["duration_sec"] or 0) >= 60]
    own_short = [r for r in own_obs if (r["production"]["duration_sec"] or 999) < 60]

    viral_short = [r for r in viral if r["duration_sec"] < 60]
    viral_long = [r for r in viral if r["duration_sec"] >= 60]

    pairs = build_initial_pairs(own, viral)
    with open(PAIRS_PATH, "w", encoding="utf-8") as fp:
        for p in pairs:
            fp.write(json.dumps(p, ensure_ascii=False) + "\n")

    summary = {
        "own_channel_all_observed": summarize_stylometry(own_obs, lambda r: r["production"]["duration_sec"]),
        "own_channel_top_ge_1k": summarize_stylometry(own_top, lambda r: r["production"]["duration_sec"]),
        "own_channel_low_lt_300": summarize_stylometry(own_low, lambda r: r["production"]["duration_sec"]),
        "own_short_top_ge_1k": summarize_stylometry(own_short_top, lambda r: r["production"]["duration_sec"]),
        "own_short_low_lt_300": summarize_stylometry(own_short_low, lambda r: r["production"]["duration_sec"]),
        "own_channel_lt_60s": summarize_stylometry(own_short, lambda r: r["production"]["duration_sec"]),
        "own_channel_ge_60s": summarize_stylometry(own_long, lambda r: r["production"]["duration_sec"]),
        "viral_public_all": summarize_stylometry(viral, lambda r: r["duration_sec"]),
        "viral_public_lt_60s": summarize_stylometry(viral_short, lambda r: r["duration_sec"]),
        "viral_public_ge_60s": summarize_stylometry(viral_long, lambda r: r["duration_sec"]),
        "pairs_generated": {
            "total": len(pairs),
            "own_channel": sum(1 for p in pairs if p["domain"] == "own_channel"),
            "viral_public": sum(1 for p in pairs if p["domain"] == "viral_public"),
            "own_by_stratum": {
                b: sum(1 for p in pairs if p["domain"] == "own_channel" and p["stratum"] == b)
                for b in sorted({p["stratum"] for p in pairs if p["domain"] == "own_channel"})
            },
            "viral_by_stratum": {
                b: sum(1 for p in pairs if p["domain"] == "viral_public" and p["stratum"] == b)
                for b in sorted({p["stratum"] for p in pairs if p["domain"] == "viral_public"})
            },
        },
        "viral_stats": {
            "n": len(viral),
            "unique_channels": len({r["channel"] for r in viral}),
            "views_min": min(r["metrics"]["views"] for r in viral) if viral else 0,
            "views_median": int(statistics.median(r["metrics"]["views"] for r in viral)) if viral else 0,
            "views_max": max(r["metrics"]["views"] for r in viral) if viral else 0,
            "niches": {k: sum(1 for r in viral if r["niche_tag"] == k) for k in sorted({r["niche_tag"] for r in viral})},
            "buckets": {k: sum(1 for r in viral if r["duration_bucket"] == k) for k in sorted({r["duration_bucket"] for r in viral})},
        },
        "disk_status": get_disk_status().to_dict(),
        "forbidden_media_found": [str(p) for p in scan_forbidden_media()],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
