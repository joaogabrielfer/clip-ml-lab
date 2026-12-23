#!/usr/bin/env python3
"""Weekly zero-token automated clip harvest & own-channel behavior tracker.

Designed to run unattended via systemd user timer (or cron) with ZERO LLM token cost:
  1. Disk & RAM safety gate (`storage_guard.py`).
  2. Refreshes primary channel archive & public metrics (`ingest_own_channel.py` +
     `refresh_own_tiktok_metrics.py`) and appends a weekly longitudinal behavior snapshot
     to `data/own_channel_weekly_snapshots.jsonl`.
  3. Incrementally harvests new public clips across YouTube Shorts (PT-BR & EN) and TikTok
     (`--skip-download`, zero cookies, deduplicated by clip ID).
  4. Runs bounded ephemeral `/tmp` local `faster-whisper` ASR (`transcribe_ephemeral.py`)
     on untranscribed external clips (audio deleted immediately in `finally:`).
  5. Recomputes pre-publication stylometry (`refresh_stylometry.py`) and verifies zero
     residual media files (`cleanup_media.py`).
  6. Prism Reply: harvests public external YouTube Shorts comments + creator replies into
     `data/comments_telemetry.db` (`harvest_external_comments.py`, zero cookies) and refreshes the
     Step-1 analyzer / few-shot anchors (`analyze_comments.py`) and re-fits the Prism Reply Target Scorer
     (`train_reply_target.py`) that decides which comments are worth replying to.
  7. Appends a compact audit entry to `REPORTS/weekly_harvest_log.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any

from storage_guard import PROJECT_ROOT, assert_storage_ok, purge_forbidden_media

DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "REPORTS"
WEEKLY_LOG = REPORTS_DIR / "weekly_harvest_log.jsonl"
OWN_SNAPSHOT_LOG = DATA_DIR / "own_channel_weekly_snapshots.jsonl"


def _asr_python() -> str:
    venv_py = PROJECT_ROOT / ".venv" / "bin" / "python"
    return str(venv_py) if venv_py.exists() else sys.executable


def _run_step(cmd: list[str], timeout: int = 900) -> dict[str, Any]:
    t0 = datetime.now(timezone.utc)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        rc = proc.returncode
        stdout_tail = (proc.stdout or "")[-600:].strip()
        stderr_tail = (proc.stderr or "")[-400:].strip()
    except subprocess.TimeoutExpired:
        rc = 124
        stdout_tail = ""
        stderr_tail = f"timeout after {timeout}s"
    dt = round((datetime.now(timezone.utc) - t0).total_seconds(), 2)
    return {"cmd": " ".join(cmd), "rc": rc, "elapsed_sec": dt, "stdout_tail": stdout_tail, "stderr_tail": stderr_tail}


def _corpus_stats() -> dict[str, Any]:
    datasets = [
        "own_channel.jsonl",
        "viral_public.jsonl",
        "viral_tiktok_public.jsonl",
        "viral_en_public.jsonl",
    ]
    out: dict[str, Any] = {}
    tot_n = tot_tx = tot_ge60 = 0
    for name in datasets:
        p = DATA_DIR / name
        if not p.exists():
            out[name] = {"n": 0, "transcribed": 0, "ge_60s": 0, "channels": 0}
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        tx = sum(1 for r in rows if ((r.get("text") or {}).get("transcript") or "").strip())
        ge60 = 0
        chs = set()
        for r in rows:
            dur = r.get("duration_sec") or (r.get("production") or {}).get("duration_sec") or 0
            if float(dur or 0) >= 60.0:
                ge60 += 1
            chs.add(r.get("channel_handle") or r.get("channel") or r.get("uploader_id") or "primary")
        out[name] = {"n": len(rows), "transcribed": tx, "ge_60s": ge60, "channels": len(chs)}
        tot_n += len(rows)
        tot_tx += tx
        tot_ge60 += ge60
    out["combined"] = {
        "n": tot_n,
        "transcribed": tot_tx,
        "transcribed_pct": round(100.0 * tot_tx / tot_n, 1) if tot_n else 0.0,
        "ge_60s": tot_ge60,
        "ge_60s_pct": round(100.0 * tot_ge60 / tot_n, 1) if tot_n else 0.0,
    }
    return out


def _record_own_behavior_snapshot() -> dict[str, Any]:
    p = DATA_DIR / "own_channel.jsonl"
    if not p.exists():
        return {"status": "missing"}
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    observed = [r for r in rows if r.get("metrics_status") == "observed" and (r.get("latest_metrics") or {}).get("views") is not None]
    mature = [
        r for r in observed
        if (r.get("latest_metrics") or {}).get("is_mature") is True
        or float((r.get("latest_metrics") or {}).get("age_hours_at_obs") or 0) >= 24.0
    ]

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        views = [int((r.get("latest_metrics") or {}).get("views") or 0) for r in subset]
        comments = [int((r.get("latest_metrics") or {}).get("comments") or 0) for r in subset]
        likes = [int((r.get("latest_metrics") or {}).get("likes") or 0) for r in subset]
        return {
            "n": len(subset),
            "median_views": round(statistics.median(views), 1),
            "mean_views": round(sum(views) / len(views), 1),
            "total_views": sum(views),
            "median_comments": round(statistics.median(comments), 1),
            "mean_comments": round(sum(comments) / len(comments), 2),
            "mean_likes": round(sum(likes) / len(likes), 1),
            "hit_rate_ge_1k": round(sum(1 for v in views if v >= 1000) / len(views), 4),
        }

    lt60 = [r for r in mature if float((r.get("production") or {}).get("duration_sec") or 0) < 60.0]
    ge60 = [r for r in mature if float((r.get("production") or {}).get("duration_sec") or 0) >= 60.0]
    snap = {
        "snapshot_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_records": len(rows),
        "observed_n": len(observed),
        "mature_ge_24h_n": len(mature),
        "mature_all": _agg(mature),
        "mature_lt_60s": _agg(lt60),
        "mature_ge_60s": _agg(ge60),
    }
    OWN_SNAPSHOT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with OWN_SNAPSHOT_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(snap, ensure_ascii=False) + "\n")
    return snap


def main() -> int:
    parser = argparse.ArgumentParser(description="Weekly zero-token clip harvest & own-channel metrics sync.")
    parser.add_argument("--yt-pt-max-new", type=int, default=60, help="Max new PT-BR YouTube Shorts per run.")
    parser.add_argument("--yt-en-max-new", type=int, default=35, help="Max new EN YouTube Shorts per run.")
    parser.add_argument("--tiktok-max-per-channel", type=int, default=22, help="Max clips per TikTok handle.")
    parser.add_argument("--asr-limit-pt", type=int, default=35, help="Max PT-BR YT Shorts to transcribe via ephemeral ASR.")
    parser.add_argument("--asr-limit-tt", type=int, default=35, help="Max TikTok clips to transcribe via ephemeral ASR.")
    parser.add_argument("--asr-limit-en", type=int, default=20, help="Max EN YT Shorts to transcribe via ephemeral ASR.")
    parser.add_argument("--skip-asr", action="store_true", help="Skip ephemeral Whisper transcription.")
    parser.add_argument("--skip-external", action="store_true", help="Only refresh primary channel metrics.")
    parser.add_argument("--asr-model", type=str, default="small", help="faster-whisper model size.")
    parser.add_argument("--comments-max-videos", type=int, default=24, help="Max external Shorts for comment harvest.")
    parser.add_argument("--skip-comments", action="store_true", help="Skip the external comment harvest.")
    args = parser.parse_args()

    # 1. Disk/RAM pre-flight gate
    disk_before = assert_storage_ok(min_root_free_gb=5.0, min_tmp_free_gb=1.0)
    before_stats = _corpus_stats()
    py = sys.executable
    asr_py = _asr_python()

    steps: dict[str, Any] = {}

    # 2. Primary channel archive & behavior metrics refresh
    steps["ingest_own"] = _run_step([py, "scripts/ingest_own_channel.py"], timeout=180)
    steps["refresh_own_metrics"] = _run_step([py, "scripts/refresh_own_tiktok_metrics.py"], timeout=240)
    own_snapshot = _record_own_behavior_snapshot()

    # 3. Incremental external multi-platform harvest (--skip-download, zero cookies)
    if not args.skip_external:
        steps["collect_yt_pt"] = _run_step(
            [
                py, "scripts/collect_viral_public.py",
                "--append", "--skip-subs",
                "--target", "2500",
                "--max-new", str(args.yt_pt_max_new),
                "--max-per-channel", "28",
                "--per-source", "80",
                "--min-views", "1500",
                "--min-dur", "15",
                "--max-dur", "120",
                "--sampling-mode", "stratified",
            ],
            timeout=600,
        )
        steps["collect_tiktok"] = _run_step(
            [
                py, "scripts/collect_tiktok_public.py",
                "--append",
                "--max-per-channel", str(args.tiktok_max_per_channel),
                "--per-source", "80",
                "--min-views", "10000",
                "--min-dur", "18",
                "--max-dur", "120",
                "--sampling-mode", "stratified",
            ],
            timeout=600,
        )
        steps["collect_yt_en"] = _run_step(
            [
                py, "scripts/collect_viral_en_public.py",
                "--append", "--skip-subs",
                "--target", "1200",
                "--max-new", str(args.yt_en_max_new),
                "--max-per-channel", "24",
                "--per-source", "75",
                "--min-views", "40000",
                "--min-dur", "15",
                "--max-dur", "120",
            ],
            timeout=600,
        )

    # 4. Ephemeral /tmp Whisper ASR (audio deleted immediately per clip)
    if not args.skip_asr:
        if args.asr_limit_tt > 0:
            steps["asr_tiktok"] = _run_step(
                [asr_py, "scripts/transcribe_ephemeral.py", "data/viral_tiktok_public.jsonl", "--limit", str(args.asr_limit_tt), "--model-size", args.asr_model],
                timeout=1800,
            )
        if args.asr_limit_pt > 0:
            steps["asr_yt_pt"] = _run_step(
                [asr_py, "scripts/transcribe_ephemeral.py", "data/viral_public.jsonl", "--limit", str(args.asr_limit_pt), "--lang", "pt", "--model-size", args.asr_model],
                timeout=1800,
            )
        if args.asr_limit_en > 0:
            steps["asr_yt_en"] = _run_step(
                [asr_py, "scripts/transcribe_ephemeral.py", "data/viral_en_public.jsonl", "--limit", str(args.asr_limit_en), "--lang", "en", "--model-size", args.asr_model],
                timeout=1800,
            )

    # 5. Recompute stylometry, sync SQLite telemetry DB, update edit policy & zero-media cleanup audit
    steps["refresh_stylometry"] = _run_step([py, "scripts/refresh_stylometry.py"], timeout=180)
    steps["sync_telemetry_db"] = _run_step([py, "scripts/telemetry_db.py", "--sync"], timeout=60)
    steps["learn_edit_policy"] = _run_step([py, "scripts/analyze_edit.py", "--learn-policy"], timeout=60)
    if not args.skip_comments and not args.skip_external:
        steps["harvest_external_comments"] = _run_step(
            [py, "scripts/harvest_external_comments.py", "--max-videos", str(args.comments_max_videos)],
            timeout=1500,
        )
    steps["analyze_comments"] = _run_step([py, "scripts/analyze_comments.py"], timeout=120)
    # Lume Faísca Target Scorer & KL-DPO Reply Quality Ranker (strict non-regression gate; zero comment text stored).
    steps["train_reply_target"] = _run_step([py, "scripts/train_reply_target.py"], timeout=180)
    steps["train_reply_ranker"] = _run_step([py, "scripts/train_reply_ranker_dpo.py", "--promote"], timeout=180)
    cleanup_audit = purge_forbidden_media(dry_run=False)
    after_stats = _corpus_stats()

    summary = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "disk_before_root_free_gb": getattr(disk_before, "root_free_gb", None),
        "corpus_before": before_stats["combined"],
        "corpus_after": after_stats["combined"],
        "by_dataset": {k: v for k, v in after_stats.items() if k != "combined"},
        "net_new_clips": after_stats["combined"]["n"] - before_stats["combined"]["n"],
        "net_new_transcribed": after_stats["combined"]["transcribed"] - before_stats["combined"]["transcribed"],
        "own_channel_snapshot": own_snapshot,
        "cleanup_found": cleanup_audit.get("found_count", 0),
        "step_rcs": {k: v["rc"] for k, v in steps.items()},
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with WEEKLY_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary, ensure_ascii=False) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
