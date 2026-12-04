#!/usr/bin/env python3
"""Loop fechado de auto-melhoria contínua (Champion vs Challenger) do Clip ML Lab.

Projetado para ser executado periodicamente pelos agentes ou por tarefa agendada:
  1. Verifica orçamento de disco/RAM (storage_guard.py — aborta se / < 5 GB ou /tmp < 1 GB).
  2. Re-ingests new post-* folders from CLIP_ML_ARCHIVE_DIR (100% READ-ONLY).
  3. Refreshes public TikTok metrics via CLIP_ML_TIKTOK_PROFILE_URL (--skip-download, zero cookies).
  4. Avalia predições pré-publicação registradas em data/prediction_log.jsonl assim que os clipes
     amadurecem (>=24h), gravando REPORTS/prediction_tracking.json.
  5. Reconstrói data/pairs.jsonl e treina um modelo Challenger em scripts/train_ranker_v1.py.
  6. Gate anti-regressão: só promove o Challenger para models/ranker_v1.json se:
       - bater Baseline 1 (Só Duração) por >= +1.0 pp no 5-Fold GroupKFold; E
       - não regredir mais de 1.0 pp em relação ao Champion anterior.
     Caso contrário, restaura o Champion automaticamente e registra a rejeição.
  7. Opcionalmente (--collect-v2), executa backfill educado de legendas PT/EN (<= 15 por rodada)
     e coleta um pequeno lote de novos Shorts virais (>=150K views) rumo ao dataset v2.
  8. Audita mídia proibida via cleanup_media.py e grava registro em REPORTS/auto_improve_log.jsonl.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from storage_guard import PROJECT_ROOT, assert_storage_ok, get_disk_status, purge_forbidden_media

PY = sys.executable
SCRIPTS = PROJECT_ROOT / "scripts"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
HISTORY_DIR = MODELS_DIR / "history"
REPORTS_DIR = PROJECT_ROOT / "REPORTS"
TZ_RECIFE = timezone(timedelta(hours=-3))


def run_step(args: list[str], timeout: int = 300) -> dict[str, Any]:
    proc = subprocess.run(args, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=timeout)
    out = (proc.stdout or "").strip()
    parsed = None
    if out:
        try:
            parsed = json.loads(out)
        except json.JSONDecodeError:
            # Tenta o último bloco JSON se houve linhas de progresso antes
            idx = out.rfind("\n{")
            if idx != -1:
                try:
                    parsed = json.loads(out[idx + 1:])
                except json.JSONDecodeError:
                    pass
    return {
        "cmd": " ".join(args),
        "rc": proc.returncode,
        "parsed": parsed,
        "stderr_tail": (proc.stderr or "")[-300:].strip(),
    }


def grade_prediction_log() -> dict[str, Any]:
    pred_path = DATA_DIR / "prediction_log.jsonl"
    own_path = DATA_DIR / "own_channel.jsonl"
    if not pred_path.exists() or not own_path.exists():
        return {"logged_total": 0, "matched_mature": 0, "by_tier": {}}

    own_by_id: dict[str, dict] = {}
    own_by_title: dict[str, dict] = {}
    for line in own_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("metrics_status") == "observed" and (r.get("latest_metrics") or {}).get("is_mature"):
            own_by_id[r["clip_id"]] = r
            own_by_id[r["folder"]] = r
            t_key = (r["text"].get("title") or "").strip().lower()
            if t_key:
                own_by_title[t_key] = r

    preds = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Mantém primeira predição pré-publicação por clip_id/título
    seen: set[str] = set()
    graded: list[dict[str, Any]] = []
    for p in preds:
        key = p.get("clip_id") or p.get("title", "").strip().lower()
        if key in seen:
            continue
        seen.add(key)
        match = own_by_id.get(p.get("clip_id", "")) or own_by_title.get((p.get("title") or "").strip().lower())
        if not match:
            continue
        lm = match["latest_metrics"]
        graded.append({
            "clip_id": match["clip_id"],
            "title": p.get("title"),
            "predicted_score": p.get("viral_score_0_100"),
            "predicted_tier": p.get("tier"),
            "realized_views": lm["views"],
            "realized_likes": lm.get("likes"),
            "realized_shares": lm.get("shares"),
            "age_hours": lm.get("age_hours_at_obs"),
        })

    by_tier: dict[str, Any] = {}
    for t in ("A", "B", "C"):
        sub = [g["realized_views"] for g in graded if g["predicted_tier"] == t]
        if sub:
            by_tier[t] = {
                "n": len(sub),
                "median_views": int(statistics.median(sub)),
                "mean_views": int(statistics.mean(sub)),
                "hit_rate_ge_1k": round(sum(1 for v in sub if v >= 1000) / len(sub), 4),
            }

    tracking = {
        "updated_at": datetime.now(TZ_RECIFE).isoformat(),
        "logged_total": len(preds),
        "matched_mature": len(graded),
        "by_tier": by_tier,
        "recent_graded": graded[-15:],
    }
    (REPORTS_DIR / "prediction_tracking.json").write_text(
        json.dumps(tracking, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return tracking


def main() -> None:
    parser = argparse.ArgumentParser(description="Ciclo fechado de auto-melhoria segura do Clip ML Lab.")
    parser.add_argument("--skip-ingest", action="store_true", help="Skip archive re-ingestion (use current data/own_channel.jsonl).")
    parser.add_argument("--skip-tiktok", action="store_true", help="Skip public TikTok metric refresh.")
    parser.add_argument("--collect-v2", action="store_true", help="Also run bounded subtitle backfill and v2 data collection.")
    parser.add_argument("--backfill-limit", type=int, default=15, help="Max subtitle backfill attempts per run.")
    parser.add_argument("--v2-max-new", type=int, default=10, help="New PT-BR viral Shorts added per cycle.")
    parser.add_argument("--v2-en-max-new", type=int, default=5, help="New EN viral Shorts added per cycle.")
    args = parser.parse_args()

    assert_storage_ok()
    now_iso = datetime.now(TZ_RECIFE).isoformat()
    stamp = datetime.now(TZ_RECIFE).strftime("%Y%m%d_%H%M%S")
    log_entry: dict[str, Any] = {"run_at": now_iso, "steps": {}}

    # 1. Read-only archive re-ingestion
    if not args.skip_ingest:
        log_entry["steps"]["ingest_own"] = run_step([PY, str(SCRIPTS / "ingest_own_channel.py")], timeout=120)

    # 2. Refresh público TikTok (zero cookies, zero downloads)
    if not args.skip_tiktok:
        log_entry["steps"]["refresh_tiktok"] = run_step([PY, str(SCRIPTS / "refresh_own_tiktok_metrics.py")], timeout=120)

    # 3. Gradeamento de predições logadas
    log_entry["prediction_tracking"] = grade_prediction_log()

    # 4. Coleta incremental v2 + backfill educado de legendas (se ativado)
    if args.collect_v2:
        log_entry["steps"]["collect_pt_v2"] = run_step([
            PY, str(SCRIPTS / "collect_viral_public.py"),
            "--append", "--backfill-subs",
            "--backfill-limit", str(args.backfill_limit),
            "--allow-metadata-fallback",
            "--target", "400",
            "--max-new", str(args.v2_max_new),
            "--min-views", "150000",
            "--max-per-channel", "16",
            "--per-source", "80",
            "--sleep-subs", "3.0",
            "--sampling-mode", "stratified",
        ], timeout=420)
        log_entry["steps"]["collect_en_v2"] = run_step([
            PY, str(SCRIPTS / "collect_viral_en_public.py"),
            "--append", "--backfill-subs",
            "--backfill-limit", str(max(5, args.backfill_limit // 2)),
            "--target", "120",
            "--max-new", str(args.v2_en_max_new),
            "--min-views", "150000",
            "--max-per-channel", "10",
            "--per-source", "60",
            "--sleep-subs", "3.0",
        ], timeout=300)

    # 5. Reconstruir pairs.jsonl
    log_entry["steps"]["rebuild_pairs"] = run_step([PY, str(SCRIPTS / "analyze_kickoff.py")], timeout=90)

    # 6. Champion vs Challenger retraining com gate anti-regressão
    model_path = MODELS_DIR / "ranker_v1.json"
    eval_path = MODELS_DIR / "ranker_v1_eval.json"
    prev_model_bytes = model_path.read_bytes() if model_path.exists() else None
    prev_eval_bytes = eval_path.read_bytes() if eval_path.exists() else None

    champion_cv = None
    if prev_eval_bytes:
        try:
            pe = json.loads(prev_eval_bytes.decode("utf-8"))
            sel = pe.get("selected_model")
            champion_cv = pe["group_5fold_cv"][sel]["overall"]["pairwise_acc"]
        except Exception:
            champion_cv = None

    train_res = run_step([PY, str(SCRIPTS / "train_ranker_v1.py")], timeout=120)
    log_entry["steps"]["train_challenger"] = {"rc": train_res["rc"], "stderr_tail": train_res["stderr_tail"]}

    decision = "failed_train"
    challenger_cv = None
    dur_cv = None
    if train_res["rc"] == 0 and train_res["parsed"]:
        ne = train_res["parsed"]
        sel = ne["selected_model"]
        challenger_cv = ne["group_5fold_cv"][sel]["overall"]["pairwise_acc"]
        dur_cv = ne["group_5fold_cv"]["baseline_duration_only"]["overall"]["pairwise_acc"]
        beats_dur = (challenger_cv is not None and dur_cv is not None and challenger_cv >= dur_cv + 0.01)
        no_regress = (champion_cv is None or (challenger_cv is not None and challenger_cv >= champion_cv - 0.01))

        if beats_dur and no_regress:
            decision = "promoted_new_champion"
            if prev_model_bytes:
                HISTORY_DIR.mkdir(parents=True, exist_ok=True)
                (HISTORY_DIR / f"ranker_v1_prev_{stamp}.json").write_bytes(prev_model_bytes)
        else:
            decision = "rejected_kept_champion"
            if prev_model_bytes:
                model_path.write_bytes(prev_model_bytes)
            if prev_eval_bytes:
                eval_path.write_bytes(prev_eval_bytes)

    log_entry["promotion"] = {
        "decision": decision,
        "champion_cv_acc": champion_cv,
        "challenger_cv_acc": challenger_cv,
        "duration_baseline_cv_acc": dur_cv,
    }

    # 7. Re-avaliar cego em externos + auditoria de mídia/disco
    log_entry["steps"]["evaluate_unseen"] = {"rc": run_step([PY, str(SCRIPTS / "evaluate_unseen.py")], timeout=60)["rc"]}
    log_entry["cleanup_audit"] = purge_forbidden_media(dry_run=False)
    log_entry["disk_status"] = get_disk_status().to_dict()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "auto_improve_log.jsonl", "a", encoding="utf-8") as fp:
        fp.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(json.dumps({
        "run_at": now_iso,
        "promotion": log_entry["promotion"],
        "prediction_tracking": {
            "logged_total": log_entry["prediction_tracking"]["logged_total"],
            "matched_mature": log_entry["prediction_tracking"]["matched_mature"],
        },
        "cleanup_found": log_entry["cleanup_audit"]["found_count"],
        "disk": log_entry["disk_status"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
