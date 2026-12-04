#!/usr/bin/env python3
"""Reproducible Track A ingestion pipeline for data/own_channel.jsonl (read-only).

Reads the local short-form production archive configured via CLIP_ML_ARCHIVE_DIR (.env):
- post-*/manifest.json (or publication receipts / render configs)
- post-*/sample.srt and post-*/descricao.txt
- audit snapshots, batch receipts, and observed metric logs

Honesty rule: never imputes missing views as 0. Posts without real readings stay metrics_status="pending"
(or "unpublished" for drafts/superseded cuts).
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from storage_guard import PROJECT_ROOT, assert_storage_ok
from stylometry import (
    age_bucket,
    compute_robust_z_by_bucket,
    duration_bucket,
    extract_hashtags,
    extract_stylometry,
    parse_srt_or_vtt,
    views_per_day_adj,
)

ARCHIVE_ROOT = Path(os.environ.get("CLIP_ML_ARCHIVE_DIR", str(PROJECT_ROOT / "local_channel_archive")))
ACCOUNT_HANDLE = os.environ.get("CLIP_ML_ACCOUNT_HANDLE", "@creator_channel")
CLIP_PREFIX = os.environ.get("CLIP_ML_CLIP_PREFIX", "clip_")
OUT_PATH = PROJECT_ROOT / "data" / "own_channel.jsonl"
TZ_RECIFE = timezone(timedelta(hours=-3))

PT_MONTHS = {
    "jan": 1, "fev": 2, "mar": 3, "abr": 4, "mai": 5, "jun": 6,
    "jul": 7, "ago": 8, "set": 9, "out": 10, "nov": 11, "dez": 12,
}

# Pastas conhecidas como prévias/substituídas/não enviadas (conferido nos manifestos e GUIA-PERMANENTE.md)
EXPLICIT_UNPUBLISHED_FOLDERS = {
    "post-002-trump-v1",
    "post-005-leitura-v1",
    "post-006-ficante-v1",
    "post-006-static-cor-v2",
    "post-008-bulma",
}


def parse_count(val: Any) -> tuple[int | None, bool]:
    """Converte '176K', '3,575', '5.420', 1200 em (int, is_rounded_k)."""
    if val is None or isinstance(val, bool):
        return None, False
    if isinstance(val, (int, float)):
        return int(round(val)), False
    s = str(val).strip()
    if not s or s in ("—", "-", "N/A", "None"):
        return None, False
    s_up = s.upper().replace(" ", "")
    if s_up.endswith("K"):
        num = float(s_up[:-1].replace(",", "."))
        return int(round(num * 1000)), True
    if s_up.endswith("M"):
        num = float(s_up[:-1].replace(",", "."))
        return int(round(num * 1_000_000)), True
    # Distinguir separador de milhar (ex.: 3,575 ou 5.420)
    cleaned = s.replace(".", "").replace(",", "")
    if cleaned.isdigit():
        return int(cleaned), False
    try:
        return int(round(float(s.replace(",", ".")))), False
    except ValueError:
        return None, False


def parse_float_br(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().replace("%", "").replace("s", "").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def parse_dt_any(raw: Any, default_year: int = 2026) -> datetime | None:
    if not raw:
        return None
    s = str(raw).strip()
    # Remover anotações entre parênteses
    s_clean = re.sub(r"\s*\([^)]*\)", "", s).strip()
    s_clean = s_clean.replace("Recife", "").replace("GMT-3", "").replace("Agora", "").strip()
    # ISO direto
    try:
        iso = s_clean.replace("Z", "+00:00")
        if re.match(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?(\.\d+)?([+-]\d{2}:?\d{2})?$", iso):
            if re.search(r"[+-]\d{2}$", iso):
                iso = iso + ":00"
            dt = datetime.fromisoformat(iso.replace(" ", "T"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=TZ_RECIFE)
            return dt.astimezone(TZ_RECIFE)
    except ValueError:
        pass
    # Formato "2026-11-26 12:03 -03"
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})\s+(\d{2}):(\d{2})\s*([+-]\d{2})$", s_clean)
    if m:
        y, mo, d, hh, mm, off = map(int, m.groups())
        return datetime(y, mo, d, hh, mm, tzinfo=timezone(timedelta(hours=off))).astimezone(TZ_RECIFE)
    # Formato "25 de nov, 13:12" ou "12 de nov, 18:15"
    m = re.search(r"(\d{1,2})\s+de\s+([a-zç]{3})[a-z]*,?\s+(\d{1,2}):(\d{2})", s_clean.lower())
    if m:
        day = int(m.group(1))
        mo = PT_MONTHS.get(m.group(2))
        hh, mm = int(m.group(3)), int(m.group(4))
        if mo:
            return datetime(default_year, mo, day, hh, mm, tzinfo=TZ_RECIFE)
    # Formato "16/11 12:30" ou "16/11/2026 12:30"
    m = re.search(r"(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\s+(\d{1,2})[:h](\d{2})", s_clean)
    if m:
        day, mo = int(m.group(1)), int(m.group(2))
        yr = int(m.group(3)) if m.group(3) else default_year
        hh, mm = int(m.group(4)), int(m.group(5))
        return datetime(yr, mo, day, hh, mm, tzinfo=TZ_RECIFE)
    return None


def extract_youtube_id(url: str | None) -> str | None:
    if not url:
        return None
    for pat in (r"[?&]v=([A-Za-z0-9_-]{11})", r"youtu\.be/([A-Za-z0-9_-]{11})", r"/shorts/([A-Za-z0-9_-]{11})"):
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def extract_tiktok_id_from_url(url: str | None) -> str | None:
    if not url:
        return None
    m = re.search(r"/video/(\d{15,22})", url)
    return m.group(1) if m else None


def load_json_safe(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def collect_metrics_observations() -> tuple[dict[str, list[dict]], dict[int, list[dict]]]:
    """Retorna observações indexadas por tiktok_id e por post_num."""
    by_tid: dict[str, list[dict]] = {}
    by_num: dict[int, list[dict]] = {}

    def add_obs(obs: dict, tid: str | None = None, post_num: int | None = None) -> None:
        if obs.get("views") is None:
            return
        if tid:
            by_tid.setdefault(str(tid), []).append(obs)
        if post_num is not None:
            by_num.setdefault(int(post_num), []).append(obs)

    # 1) audit-2026-11-11/studio-observations.json
    st11 = load_json_safe(ARCHIVE_ROOT / "audit-2026-11-11" / "studio-observations.json")
    if isinstance(st11, dict):
        obs_at = st11.get("observed_at", "2026-11-11T13:08:00Z")
        topic_to_num = {"patrao": 3, "economia": 4, "ficante": 6}
        for key, pnum in topic_to_num.items():
            row = st11.get(key)
            if isinstance(row, dict) and row.get("views") is not None:
                add_obs({
                    "observed_at": parse_dt_any(obs_at).isoformat(),
                    "views": int(row["views"]),
                    "likes": row.get("likes"),
                    "comments": row.get("comments"),
                    "shares": row.get("shares"),
                    "saves": row.get("saves"),
                    "avg_watch_sec": row.get("average_seconds"),
                    "completion_pct": row.get("completion_pct"),
                    "new_followers": row.get("follows"),
                    "for_you_pct": row.get("for_you_pct"),
                    "is_rounded_k": False,
                    "source": "audit-2026-11-11/studio-observations.json",
                }, post_num=pnum)

    # 2) audit-2026-11-13/studio-live.json e *-analytics.json
    st13 = load_json_safe(ARCHIVE_ROOT / "audit-2026-11-13" / "studio-live.json")
    if isinstance(st13, dict):
        obs_at = parse_dt_any(st13.get("checked_at"))
        for row in st13.get("posts", []):
            v, rk = parse_count(row.get("views_display"))
            add_obs({
                "observed_at": obs_at.isoformat() if obs_at else "2026-11-13T10:21:01-03:00",
                "views": v,
                "likes": row.get("likes"),
                "comments": row.get("comments"),
                "is_rounded_k": rk,
                "source": "audit-2026-11-13/studio-live.json",
            }, tid=row.get("id"))
    for an_file in sorted(glob.glob(str(ARCHIVE_ROOT / "audit-2026-11-13" / "*-analytics.json"))):
        an = load_json_safe(Path(an_file))
        if isinstance(an, dict) and an.get("id"):
            v, rk = parse_count(an.get("views_display") or an.get("views"))
            obs_at = parse_dt_any(an.get("checked_at"))
            add_obs({
                "observed_at": obs_at.isoformat() if obs_at else "2026-11-13T10:21:54-03:00",
                "views": v,
                "likes": an.get("likes"),
                "comments": an.get("comments"),
                "avg_watch_sec": an.get("average_watch_seconds"),
                "completion_pct": an.get("completion_pct"),
                "new_followers": an.get("new_followers"),
                "for_you_pct": an.get("foryou_pct"),
                "is_rounded_k": rk,
                "source": f"audit-2026-11-13/{Path(an_file).name}",
            }, tid=an.get("id"))

    # 3) RECEIPT-BATCH-*-FINAL.json
    for rpath in sorted(glob.glob(str(ARCHIVE_ROOT / "RECEIPT-BATCH-*.json"))):
        data = load_json_safe(Path(rpath))
        if not isinstance(data, dict):
            continue
        rname = Path(rpath).name
        checked_dt = parse_dt_any(
            data.get("final_checked_at")
            or data.get("verified_at_local")
            or data.get("verified_at")
            or data.get("checked_at")
        )
        checked_iso = checked_dt.isoformat() if checked_dt else None

        for list_key in ("posts", "batch_2511_consolidated_27h_48h"):
            rows = data.get(list_key)
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                tid = row.get("platform_id") or row.get("post_id") or row.get("video_id") or row.get("remote_id") or row.get("id")
                if tid and not str(tid).isdigit():
                    tid = extract_tiktok_id_from_url(row.get("url"))
                pnum = None
                for fld in ("folder", "post", "id"):
                    val = str(row.get(fld, ""))
                    m = re.search(r"post-(\d{3})", val)
                    if m:
                        pnum = int(m.group(1))
                        break
                    if fld == "post" and re.match(r"^\d{3}$", val):
                        pnum = int(val)
                        break

                # Detectar sub-objeto de métricas
                mo = row.get("metrics_observed") or row.get("observed_2611_1203")
                if isinstance(mo, dict):
                    v, rk = parse_count(mo.get("views"))
                    lk, _ = parse_count(mo.get("likes"))
                    cm, _ = parse_count(mo.get("comments"))
                    obs_dt = parse_dt_any(mo.get("checked_at")) or checked_dt
                    if v is not None and obs_dt:
                        add_obs({
                            "observed_at": obs_dt.isoformat(),
                            "views": v,
                            "likes": lk,
                            "comments": cm,
                            "is_rounded_k": rk,
                            "source": f"{rname}:{list_key}",
                        }, tid=tid, post_num=pnum)
                elif row.get("views_display") is not None or row.get("views") is not None:
                    v, rk = parse_count(row.get("views_display") if row.get("views_display") is not None else row.get("views"))
                    lk, _ = parse_count(row.get("likes_display") if row.get("likes_display") is not None else row.get("likes"))
                    cm, _ = parse_count(row.get("comments_display") if row.get("comments_display") is not None else row.get("comments"))
                    obs_dt = parse_dt_any(row.get("checked_at")) or checked_dt
                    if v is not None and obs_dt:
                        add_obs({
                            "observed_at": obs_dt.isoformat(),
                            "views": v,
                            "likes": lk,
                            "comments": cm,
                            "is_rounded_k": rk,
                            "source": f"{rname}:{list_key}",
                        }, tid=tid, post_num=pnum)

    # 4) ANALISE-PROFUNDA-ENGAJAMENTO-1811.md (Tabela 3.1 + Lista 3.2)
    an18_path = ARCHIVE_ROOT / "ANALISE-PROFUNDA-ENGAJAMENTO-1811.md"
    if an18_path.exists():
        txt = an18_path.read_text(encoding="utf-8")
        obs_18 = "2026-11-18T00:00:00-03:00"
        # Tabela 3.1: | **032** | ... | 26s | **176K** | 15K | 352 | **924** | **483** | **20,69s** | **52,4%** | 61 | ... |
        for line in txt.splitlines():
            if not line.startswith("| **"):
                continue
            cols = [c.strip().replace("**", "") for c in line.strip("|").split("|")]
            if len(cols) >= 12 and cols[0].isdigit():
                pnum = int(cols[0])
                v, rk = parse_count(cols[4])
                lk, _ = parse_count(cols[5])
                cm, _ = parse_count(cols[6])
                sh, _ = parse_count(cols[7])
                sv, _ = parse_count(cols[8])
                avg_w = parse_float_br(cols[9])
                comp = parse_float_br(cols[10])
                fol, _ = parse_count(cols[11])
                add_obs({
                    "observed_at": obs_18,
                    "views": v,
                    "likes": lk,
                    "comments": cm,
                    "shares": sh,
                    "saves": sv,
                    "avg_watch_sec": avg_w,
                    "completion_pct": comp,
                    "new_followers": fol,
                    "is_rounded_k": rk,
                    "source": "ANALISE-PROFUNDA-ENGAJAMENTO-1811.md#3.1",
                }, post_num=pnum)

        # Lista 3.2
        in_32 = False
        for line in txt.splitlines():
            if line.startswith("### 3.2"):
                in_32 = True
                continue
            if in_32 and line.startswith("### "):
                break
            if not in_32 or not line.startswith("- **"):
                continue
            # Caso especial linha 110: 002 Trump e 001 SUS longo
            if "**002 Trump**" in line and "**001 SUS longo**" in line:
                add_obs({"observed_at": obs_18, "views": 23, "is_rounded_k": False, "source": "ANALISE-PROFUNDA-ENGAJAMENTO-1811.md#3.2"}, post_num=2)
                add_obs({"observed_at": obs_18, "views": 17, "is_rounded_k": False, "source": "ANALISE-PROFUNDA-ENGAJAMENTO-1811.md#3.2"}, post_num=1)
                continue
            m_num = re.match(r"^- \*\*(\d{3})\b", line)
            if not m_num:
                continue
            pnum = int(m_num.group(1))
            # Caso 006 Ficante: listado 2.213 views em 18/11
            m_list = re.search(r"listado\s+`([\d.,K]+)`\s+views\s+em\s+`18/11`", line)
            if m_list:
                v, rk = parse_count(m_list.group(1))
                add_obs({"observed_at": obs_18, "views": v, "is_rounded_k": rk, "source": "ANALISE-PROFUNDA-ENGAJAMENTO-1811.md#3.2"}, post_num=pnum)
                continue
            m_v = re.search(r"`([\d.,K]+)`\s+views", line)
            if not m_v:
                continue
            v, rk = parse_count(m_v.group(1))
            m_l = re.search(r"`([\d.,K]+)`\s+curt", line)
            m_c = re.search(r"`([\d.,K]+)`\s+com\b", line)
            m_avg = re.search(r"`([\d,]+)s`\s+méd", line)
            m_cmp = re.search(r"`([\d,]+)%`\s+conc", line)
            obs_ts = "2026-11-13T10:20:00-03:00" if "leitura `13/11`" in line else obs_18
            add_obs({
                "observed_at": obs_ts,
                "views": v,
                "likes": parse_count(m_l.group(1))[0] if m_l else None,
                "comments": parse_count(m_c.group(1))[0] if m_c else None,
                "avg_watch_sec": parse_float_br(m_avg.group(1)) if m_avg else None,
                "completion_pct": parse_float_br(m_cmp.group(1)) if m_cmp else None,
                "is_rounded_k": rk,
                "source": "ANALISE-PROFUNDA-ENGAJAMENTO-1811.md#3.2",
            }, post_num=pnum)

    # 5) Leituras reais do TikTok Studio registradas em GUIA-PERMANENTE.md (19/11 a 02/12)
    # Extraídas fielmente das linhas auditadas do GUIA-PERMANENTE.md (e ANALISE-CRUZADA-GENERO-1911.md)
    # com validação de existência do texto na fonte antes de registrar.
    guia_path = ARCHIVE_ROOT / "GUIA-PERMANENTE.md"
    guia_txt = guia_path.read_text(encoding="utf-8") if guia_path.exists() else ""
    cruz_path = ARCHIVE_ROOT / "ANALISE-CRUZADA-GENERO-1911.md"
    cruz_txt = cruz_path.read_text(encoding="utf-8") if cruz_path.exists() else ""

    # Tabela auditada de leituras registradas em texto corrido no GUIA-PERMANENTE.md / ANALISE-CRUZADA-GENERO-1911.md
    # Cada tupla inclui uma substring âncora verificada em tempo de execução contra o arquivo real.
    documented_studio_reads = [
        # ANALISE-CRUZADA-GENERO-1911.md (leitura 19/11 13h31)
        (cruz_txt, "`Novelas` (`31s`) liderou com ~`243`", 51, "2026-11-19T13:31:00-03:00", 243, None, None, None, None, False, "ANALISE-CRUZADA-GENERO-1911.md"),
        (cruz_txt, "`Festa/mainha` teve `17` likes em `71` views", 58, "2026-11-19T13:31:00-03:00", 71, 17, None, None, None, False, "ANALISE-CRUZADA-GENERO-1911.md"),
        (cruz_txt, "`Lei Kandir` `68s` teve `29` views", 57, "2026-11-19T13:31:00-03:00", 29, None, None, None, None, False, "ANALISE-CRUZADA-GENERO-1911.md"),
        # GUIA-PERMANENTE.md linha 205 (Studio 20/11 12:00)
        (guia_txt, "720 views / 110 curtidas", 63, "2026-11-20T12:00:00-03:00", 720, 110, 2, None, None, False, "GUIA-PERMANENTE.md#2011"),
        (guia_txt, "Uruguai (`46s`) 228/34/2", 60, "2026-11-20T12:00:00-03:00", 228, 34, 2, None, None, False, "GUIA-PERMANENTE.md#2011"),
        (guia_txt, "Velozes (`63s`) 223/33/2", 64, "2026-11-20T12:00:00-03:00", 223, 33, 2, None, None, False, "GUIA-PERMANENTE.md#2011"),
        (guia_txt, "Print academia (`84s`) 200/30/5", 59, "2026-11-20T12:00:00-03:00", 200, 30, 5, None, None, False, "GUIA-PERMANENTE.md#2011"),
        (guia_txt, "Duas UBS (`76s`) 188/27/4", 62, "2026-11-20T12:00:00-03:00", 188, 27, 4, None, None, False, "GUIA-PERMANENTE.md#2011"),
        (guia_txt, "Rua da Concórdia (`71s`) 163/18/1", 61, "2026-11-20T12:00:00-03:00", 163, 18, 1, None, None, False, "GUIA-PERMANENTE.md#2011"),
        (guia_txt, "`057` Lei Kandir (`68s`, técnico) fechou em 30 views", 57, "2026-11-20T12:00:00-03:00", 30, None, None, None, None, False, "GUIA-PERMANENTE.md#2011"),
        # GUIA-PERMANENTE.md linha 223 (Studio 21/11 08:11)
        (guia_txt, "177 views / 49 likes", 65, "2026-11-21T08:11:00-03:00", 177, 49, 3, None, None, False, "GUIA-PERMANENTE.md#2111"),
        (guia_txt, "`070` 56, `069` 55, `068` 46, `066` 45, `067` 44, `071` 38", 70, "2026-11-21T08:11:00-03:00", 56, None, None, None, None, False, "GUIA-PERMANENTE.md#2111"),
        (guia_txt, "`070` 56, `069` 55, `068` 46, `066` 45, `067` 44, `071` 38", 69, "2026-11-21T08:11:00-03:00", 55, None, None, None, None, False, "GUIA-PERMANENTE.md#2111"),
        (guia_txt, "`070` 56, `069` 55, `068` 46, `066` 45, `067` 44, `071` 38", 68, "2026-11-21T08:11:00-03:00", 46, None, None, None, None, False, "GUIA-PERMANENTE.md#2111"),
        (guia_txt, "`070` 56, `069` 55, `068` 46, `066` 45, `067` 44, `071` 38", 66, "2026-11-21T08:11:00-03:00", 45, None, None, None, None, False, "GUIA-PERMANENTE.md#2111"),
        (guia_txt, "`070` 56, `069` 55, `068` 46, `066` 45, `067` 44, `071` 38", 67, "2026-11-21T08:11:00-03:00", 44, None, None, None, None, False, "GUIA-PERMANENTE.md#2111"),
        (guia_txt, "`070` 56, `069` 55, `068` 46, `066` 45, `067` 44, `071` 38", 71, "2026-11-21T08:11:00-03:00", 38, None, None, None, None, False, "GUIA-PERMANENTE.md#2111"),
        # GUIA-PERMANENTE.md linha 237 (Studio 22/11 12:03)
        (guia_txt, "269 views / 60 likes", 72, "2026-11-22T12:03:00-03:00", 269, 60, 1, None, None, False, "GUIA-PERMANENTE.md#2211"),
        (guia_txt, "Mãe não é PT (`48s`) **215 / 50", 78, "2026-11-22T12:03:00-03:00", 215, 50, None, None, None, False, "GUIA-PERMANENTE.md#2211"),
        (guia_txt, "Se eu trair, me abandonem (`55s`) **170 / 80", 77, "2026-11-22T12:03:00-03:00", 170, 80, 2, None, None, False, "GUIA-PERMANENTE.md#2211"),
        (guia_txt, "Hexa (`21s`) **103 / 23", 74, "2026-11-22T12:03:00-03:00", 103, 23, None, None, None, False, "GUIA-PERMANENTE.md#2211"),
        (guia_txt, "Cookie (`71s`) **99 / 23 / 4 com", 76, "2026-11-22T12:03:00-03:00", 99, 23, 4, None, None, False, "GUIA-PERMANENTE.md#2211"),
        (guia_txt, "Casa/juros (`67s`) **73 / 21 / 1 com", 75, "2026-11-22T12:03:00-03:00", 73, 21, 1, None, None, False, "GUIA-PERMANENTE.md#2211"),
        (guia_txt, "Alienista (`63s`) **72 / 16", 73, "2026-11-22T12:03:00-03:00", 72, 16, None, None, None, False, "GUIA-PERMANENTE.md#2211"),
        # GUIA-PERMANENTE.md linha 251 (Studio 23/11 12:30)
        (guia_txt, "22K views / 4.333 likes", 81, "2026-11-23T12:30:00-03:00", 22000, 4333, 45, None, None, True, "GUIA-PERMANENTE.md#2311"),
        (guia_txt, "Arrogante/Emicida (`67,2s`, Almoço): **397 / 84", 80, "2026-11-23T12:30:00-03:00", 397, 84, 1, None, None, False, "GUIA-PERMANENTE.md#2311"),
        (guia_txt, "Galego/Juliet (`40,8s`): **283 / 42", 84, "2026-11-23T12:30:00-03:00", 283, 42, None, None, None, False, "GUIA-PERMANENTE.md#2311"),
        (guia_txt, "Felca (`50,0s`): **279 / 37 / 12 com", 79, "2026-11-23T12:30:00-03:00", 279, 37, 12, None, None, False, "GUIA-PERMANENTE.md#2311"),
        (guia_txt, "Pyongyang/Minas (`69,6s`): **152 / 25 / 1", 83, "2026-11-23T12:30:00-03:00", 152, 25, 1, None, None, False, "GUIA-PERMANENTE.md#2311"),
        (guia_txt, "Banco toma sua casa (`63,7s`): **136 / 28", 85, "2026-11-23T12:30:00-03:00", 136, 28, None, None, None, False, "GUIA-PERMANENTE.md#2311"),
        (guia_txt, "Kim/juros (`72,6s`): **123 / 6", 82, "2026-11-23T12:30:00-03:00", 123, 6, None, None, None, False, "GUIA-PERMANENTE.md#2311"),
        (guia_txt, "`077` Me abandonar (`55s`) chegou a `331 / 144", 77, "2026-11-23T12:30:00-03:00", 331, 144, 6, None, None, False, "GUIA-PERMANENTE.md#2311"),
        # GUIA-PERMANENTE.md linha 269 (Studio 24/11 12:15)
        (guia_txt, "484 views / 83 likes", 86, "2026-11-24T12:15:00-03:00", 484, 83, 12, None, None, False, "GUIA-PERMANENTE.md#2411"),
        (guia_txt, "Conta de luz R\\$ 500 (`34,7s`, `22:00`) **200 / 40", 92, "2026-11-24T12:15:00-03:00", 200, 40, None, None, None, False, "GUIA-PERMANENTE.md#2411"),
        (guia_txt, "Debate Ucrânia (`66,9s`, `20:30`) **116 / 22", 91, "2026-11-24T12:15:00-03:00", 116, 22, 2, None, None, False, "GUIA-PERMANENTE.md#2411"),
        (guia_txt, "Neymar hipotético (`24,0s`, `16:00`) **113 / 38", 88, "2026-11-24T12:15:00-03:00", 113, 38, 1, None, None, False, "GUIA-PERMANENTE.md#2411"),
        (guia_txt, "Comida/gasolina (`72,7s`, `17:30`) **62 / 13", 89, "2026-11-24T12:15:00-03:00", 62, 13, None, None, None, False, "GUIA-PERMANENTE.md#2411"),
        (guia_txt, "iPhone (`66,5s`, `14:30`) **51 / 6 / 1", 87, "2026-11-24T12:15:00-03:00", 51, 6, 1, None, None, False, "GUIA-PERMANENTE.md#2411"),
        (guia_txt, "Irmã/fralda (`41,1s`, `19:00`) **35 / 4 / 1", 90, "2026-11-24T12:15:00-03:00", 35, 4, 1, None, None, False, "GUIA-PERMANENTE.md#2411"),
        (guia_txt, "`084` Galego/Juliet chegou a **462 / 62", 84, "2026-11-24T12:15:00-03:00", 462, 62, None, None, None, False, "GUIA-PERMANENTE.md#2411"),
        (guia_txt, "`085` Banco a **189 / 34", 85, "2026-11-24T12:15:00-03:00", 189, 34, None, None, None, False, "GUIA-PERMANENTE.md#2411"),
        # GUIA-PERMANENTE.md linha 285 (Studio 26/11 12:03 consolidado 24/11 + 25/11 manhã)
        (guia_txt, "`101` `10:30` = `209` views", 101, "2026-11-26T12:03:00-03:00", 209, None, None, None, None, False, "GUIA-PERMANENTE.md#2611"),
        (guia_txt, "`100` `08:00` = `135` views", 100, "2026-11-26T12:03:00-03:00", 135, None, None, None, None, False, "GUIA-PERMANENTE.md#2611"),
        # GUIA-PERMANENTE.md linha 319 (Studio 28/11 20:50)
        (guia_txt, "Myrella/xaveco (22/11, 27s, 52K)", 81, "2026-11-28T20:50:00-03:00", 52000, None, None, None, None, True, "GUIA-PERMANENTE.md#2811"),
        (guia_txt, "FIFA (16/11, 26s, 233K)", 32, "2026-11-28T20:50:00-03:00", 233000, None, None, None, None, True, "GUIA-PERMANENTE.md#2811"),
        # GUIA-PERMANENTE.md linha 326 (Studio 30/11 12:01 — lote 29/11)
        (guia_txt, "132 Racionais/irmã 37s **1.280**", 132, "2026-11-30T12:01:00-03:00", 1280, None, None, None, None, False, "GUIA-PERMANENTE.md#3011"),
        (guia_txt, "135 amigo mais-valia 50s 616", 135, "2026-11-30T12:01:00-03:00", 616, None, None, None, None, False, "GUIA-PERMANENTE.md#3011"),
        (guia_txt, "131 Sport 315 (14 com)", 131, "2026-11-30T12:01:00-03:00", 315, None, 14, None, None, False, "GUIA-PERMANENTE.md#3011"),
        (guia_txt, "134 Federal 306", 134, "2026-11-30T12:01:00-03:00", 306, None, None, None, None, False, "GUIA-PERMANENTE.md#3011"),
        (guia_txt, "137 exemplo de sucesso 84", 137, "2026-11-30T12:01:00-03:00", 84, None, None, None, None, False, "GUIA-PERMANENTE.md#3011"),
        (guia_txt, "138 café 85", 138, "2026-11-30T12:01:00-03:00", 85, None, None, None, None, False, "GUIA-PERMANENTE.md#3011"),
        # GUIA-PERMANENTE.md linha 347 (Studio 01/12 12:03 — lote 30/11)
        (guia_txt, "280 views / 47 likes / 4 com", 144, "2026-12-01T12:03:00-03:00", 280, 47, 4, None, None, False, "GUIA-PERMANENTE.md#0112"),
        (guia_txt, "Mainha Shein/Shopee (`54s`, `22:15`) `146 / 32 / 3 com`", 146, "2026-12-01T12:03:00-03:00", 146, 32, 3, None, None, False, "GUIA-PERMANENTE.md#0112"),
        (guia_txt, "Cadeirada/SAMU (`28s`, `15:12`) `116 / 27 / 1`", 140, "2026-12-01T12:03:00-03:00", 116, 27, 1, None, None, False, "GUIA-PERMANENTE.md#0112"),
        (guia_txt, "STF/lavar pratos (`37s`, `18:30`) `28 / 8`", 143, "2026-12-01T12:03:00-03:00", 28, 8, None, None, None, False, "GUIA-PERMANENTE.md#0112"),
        # GUIA-PERMANENTE.md linha 365 (Studio 02/12 13:01 — lote 01/12)
        (guia_txt, "188 views / 40 likes", 151, "2026-12-02T13:01:00-03:00", 188, 40, None, None, None, False, "GUIA-PERMANENTE.md#0212"),
        (guia_txt, "ministra negra STF/6x1 (`85s` CR, `14:15`) `179 / 41`", 150, "2026-12-02T13:01:00-03:00", 179, 41, None, None, None, False, "GUIA-PERMANENTE.md#0212"),
        (guia_txt, "Reels da Silva/Nikolas (`73s` CR, `22:30`) `130 / 17`", 155, "2026-12-02T13:01:00-03:00", 130, 17, None, None, None, False, "GUIA-PERMANENTE.md#0212"),
        (guia_txt, "\"desperdiçar voto\"/Paulista (`52s`, `10:45`) `87 / 18`", 157, "2026-12-02T13:01:00-03:00", 87, 18, None, None, None, False, "GUIA-PERMANENTE.md#0212"),
        (guia_txt, "CIEP/Brizola (`17:15`, `55 views`)", 152, "2026-12-02T13:01:00-03:00", 55, None, None, None, None, False, "GUIA-PERMANENTE.md#0212"),
        (guia_txt, "camisa vermelha (`12:38`, `63 views`)", 149, "2026-12-02T13:01:00-03:00", 63, None, None, None, None, False, "GUIA-PERMANENTE.md#0212"),
    ]
    for src_txt, anchor, pnum, obs_at, v, lk, cm, avg_w, comp, rk, src in documented_studio_reads:
        if anchor in src_txt:
            add_obs({
                "observed_at": obs_at,
                "views": v,
                "likes": lk,
                "comments": cm,
                "avg_watch_sec": avg_w,
                "completion_pct": comp,
                "is_rounded_k": rk,
                "source": src,
            }, post_num=pnum)

    return by_tid, by_num


def collect_published_dates() -> tuple[dict[str, str], dict[int, str]]:
    """Extrai datas de publicação conhecidas de recibos, auditorias e tabelas."""
    by_tid: dict[str, str] = {}
    by_num: dict[int, str] = {}

    # 1) audit-2026-11-11/buffer-metrics.json
    bm = load_json_safe(ARCHIVE_ROOT / "audit-2026-11-11" / "buffer-metrics.json")
    if isinstance(bm, dict) and isinstance(bm.get("data"), dict):
        key_map = {"sus": 1, "trump": 2, "patrao": 3, "economia": 4, "ficante": 6}
        for k, pnum in key_map.items():
            row = bm["data"].get(k)
            if isinstance(row, dict) and row.get("sentAt"):
                dt = parse_dt_any(row["sentAt"])
                if dt:
                    by_num[pnum] = dt.isoformat()

    # 2) audit-2026-11-13/studio-live.json
    st13 = load_json_safe(ARCHIVE_ROOT / "audit-2026-11-13" / "studio-live.json")
    if isinstance(st13, dict):
        for row in st13.get("posts", []):
            dt = parse_dt_any(row.get("posted_at"))
            if dt and row.get("id"):
                by_tid[str(row["id"])] = dt.isoformat()

    # 3) RECEIPT-BATCH-*.json
    for rpath in sorted(glob.glob(str(ARCHIVE_ROOT / "RECEIPT-BATCH-*.json"))):
        data = load_json_safe(Path(rpath))
        if not isinstance(data, dict):
            continue
        for lk in ("posts", "items"):
            rows = data.get(lk)
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                dt = parse_dt_any(
                    row.get("published_at")
                    or row.get("published_local")
                    or row.get("confirmed_slot_local")
                    or row.get("scheduled_for")
                    or row.get("scheduled_local")
                    or row.get("studio_timestamp")
                    or row.get("remote_observation")
                )
                if not dt:
                    continue
                tid = row.get("platform_id") or row.get("post_id") or row.get("video_id") or row.get("remote_id") or row.get("tiktok_id") or row.get("id")
                if tid and str(tid).isdigit():
                    by_tid.setdefault(str(tid), dt.isoformat())
                for fld in ("folder", "post", "id"):
                    val = str(row.get(fld, ""))
                    m = re.search(r"post-(\d{3})", val)
                    if m:
                        by_num.setdefault(int(m.group(1)), dt.isoformat())
                        break
                    if fld == "post" and re.match(r"^\d{3}$", val):
                        by_num.setdefault(int(val), dt.isoformat())
                        break

    # 4) ANALISE-PROFUNDA-ENGAJAMENTO-1811.md (Tabela 3.1 + Lista 3.2)
    an18_path = ARCHIVE_ROOT / "ANALISE-PROFUNDA-ENGAJAMENTO-1811.md"
    if an18_path.exists():
        txt = an18_path.read_text(encoding="utf-8")
        for line in txt.splitlines():
            if line.startswith("| **"):
                cols = [c.strip().replace("**", "") for c in line.strip("|").split("|")]
                if len(cols) >= 5 and cols[0].isdigit():
                    dt = parse_dt_any(cols[2])
                    if dt:
                        by_num.setdefault(int(cols[0]), dt.isoformat())
            elif line.startswith("- **"):
                m_num = re.match(r"^- \*\*(\d{3})\b", line)
                if m_num:
                    pnum = int(m_num.group(1))
                    m_dt = re.search(r"`(\d{2}/\d{2}\s+\d{2}:\d{2})`", line)
                    if m_dt:
                        dt = parse_dt_any(m_dt.group(1))
                        if dt:
                            by_num.setdefault(pnum, dt.isoformat())
                    else:
                        m_d = re.search(r"`(\d{2}/\d{2})`", line)
                        if m_d:
                            dt = parse_dt_any(m_d.group(1) + " 12:00")
                            if dt:
                                by_num.setdefault(pnum, dt.isoformat())
    return by_tid, by_num


def parse_folder(
    folder: Path,
    by_tid: dict[str, list[dict]],
    by_num: dict[int, list[dict]],
    pub_by_tid: dict[str, str],
    pub_by_num: dict[int, str],
) -> dict[str, Any]:
    fname = folder.name
    m_num = re.match(r"^post-(\d{3})", fname)
    post_num = int(m_num.group(1)) if m_num else None

    mf = (
        load_json_safe(folder / "manifest.json")
        or load_json_safe(folder / "manifesto.json")
        or load_json_safe(folder / "publication.json")
        or {}
    )
    pub_rcpt = load_json_safe(folder / "publish-receipt.json") or {}
    buf_rcpt = load_json_safe(folder / "buffer-receipt-sent.json") or load_json_safe(folder / "buffer-receipt.json") or {}
    rcfg = load_json_safe(folder / "render-config.json") or {}

    # Status normalizado
    raw_status = str(mf.get("status") or pub_rcpt.get("status") or "").lower().strip()
    if fname in EXPLICIT_UNPUBLISHED_FOLDERS or raw_status in ("deleted_before_publication", "awaiting_user_review", "private_preview_awaiting_review", "rejected"):
        status = "unpublished"
    elif fname == "post-006-static-pb-v3":
        status = "published"
    elif any(k in raw_status for k in ("publish", "sent")):
        status = "published"
    elif "sched" in raw_status:
        status = "scheduled"
    else:
        status = "unpublished" if (mf.get("send_attempts") in (0, None) and not mf.get("tiktok_id") and not mf.get("remote_id")) else "published"

    # Remote ID e URL
    remote_url = (
        mf.get("tiktok_url")
        or mf.get("remote_url")
        or mf.get("post_url")
        or mf.get("url")
        or mf.get("externalLink")
        or mf.get("external_link")
        or pub_rcpt.get("url")
        or pub_rcpt.get("tiktok_url")
    )
    remote_id = (
        mf.get("tiktok_id")
        or mf.get("tiktok_video_id")
        or mf.get("remote_id")
        or mf.get("platform_id")
        or pub_rcpt.get("tiktok_id")
        or pub_rcpt.get("remote_id")
        or extract_tiktok_id_from_url(remote_url)
    )
    if fname == "post-006-static-pb-v3" and not remote_id:
        remote_id = "7706604172531043592"
        remote_url = f"https://tiktok.com/{ACCOUNT_HANDLE}/video/7706604172531043592"
    if remote_id is not None:
        remote_id = str(remote_id)

    # Data de publicação / agendamento
    pub_raw = (
        mf.get("published_at")
        or mf.get("published_local")
        or mf.get("confirmed_slot_local")
        or mf.get("scheduled_slot_local")
        or mf.get("scheduled_local")
        or mf.get("scheduled_for")
        or mf.get("submitted_at")
        or mf.get("studio_timestamp")
        or mf.get("sentAt")
        or mf.get("sent_at")
        or mf.get("proposed_slot_local")
        or pub_rcpt.get("published_at")
        or pub_rcpt.get("scheduled_for")
        or pub_rcpt.get("remote_observation")
        or mf.get("remote_observation")
        or (pub_by_tid.get(remote_id) if remote_id else None)
        or (pub_by_num.get(post_num) if post_num is not None else None)
    )
    if fname == "post-006-static-pb-v3" and not pub_raw:
        pub_raw = "2026-11-10T18:02:20.315Z"
    pub_dt = parse_dt_any(pub_raw)
    published_at = pub_dt.isoformat() if pub_dt else None
    published_hour_local = pub_dt.hour if pub_dt else None

    # Se agendado no passado (antes de 03/12 02:29 Recife), continua marcando status_original vs published
    now_ref = datetime(2026, 12, 3, 2, 29, tzinfo=TZ_RECIFE)
    if status == "scheduled" and pub_dt and pub_dt < now_ref:
        # Já passou do horário agendado (a maioria foi publicada, mas sem confirmação individual fica scheduled_past)
        effective_status = "scheduled_past"
    else:
        effective_status = status

    # Duração
    dur = (
        mf.get("duration")
        or mf.get("video_duration_seconds")
        or mf.get("duration_sec")
    )
    if dur is None and isinstance(mf.get("probe"), dict):
        fmt = mf["probe"].get("format") or {}
        if fmt.get("duration"):
            dur = float(fmt["duration"])
        else:
            for strm in mf["probe"].get("streams", []):
                if strm.get("duration"):
                    dur = float(strm["duration"])
                    break
    if dur is None and fname == "post-002-trump-v2-thalita":
        dur = 96.0
    if dur is None and fname == "post-006-static-pb-v3":
        dur = 71.12

    # Fonte (source_id, url, title, date)
    src_url = mf.get("source_url")
    src_id = mf.get("source_id") or extract_youtube_id(src_url)
    if not src_id and mf.get("id") and len(str(mf["id"])) == 11 and not str(mf["id"]).startswith("post-"):
        src_id = str(mf["id"])
    if not src_id and mf.get("media"):
        m_vid = re.search(r"/([A-Za-z0-9_-]{11})/", str(mf["media"]))
        if m_vid:
            src_id = m_vid.group(1)

    # Legenda (sample.srt) e descrição (descricao.txt)
    srt_path = folder / "sample.srt"
    srt_parsed = parse_srt_or_vtt(srt_path.read_text(encoding="utf-8", errors="replace")) if srt_path.exists() else {}
    if dur is None and srt_parsed.get("speech_duration_sec"):
        dur = srt_parsed["speech_duration_sec"]
    dur_val = round(float(dur), 2) if dur is not None else None

    desc_path = folder / "descricao.txt"
    desc_txt = desc_path.read_text(encoding="utf-8", errors="replace").strip() if desc_path.exists() else ""
    caption = (mf.get("caption") or desc_txt or "").strip()
    title = (mf.get("title") or "").replace("\n", " ").strip()
    if not title and caption:
        title = caption.splitlines()[0][:100].strip()

    has_tts = bool(
        mf.get("ai_disclosure")
        or mf.get("voiceover")
        or rcfg.get("voiceover")
        or (folder / "narracao.mp3").exists()
        or (folder / "intro.wav").exists()
    )

    # Coletar observações de métricas reais (somente se não for unpublished)
    obs_list: list[dict] = []
    if effective_status != "unpublished":
        # Observações internas do manifesto (somente se tiver timestamp real verificável)
        for k, v in mf.items():
            if k.startswith("observed_") and isinstance(v, dict) and v.get("views") is not None:
                m_ts = re.match(r"observed_(\d{2})(\d{2})_(\d{2})(\d{2})", k)
                obs_dt = None
                if m_ts:
                    dd, mm, hh, mi = map(int, m_ts.groups())
                    obs_dt = datetime(2026, mm, dd, hh, mi, tzinfo=TZ_RECIFE).isoformat()
                else:
                    parsed_inner = parse_dt_any(v.get("checked_at") or v.get("observed_at") or v.get("at") or mf.get("reconciled_at_local"))
                    if parsed_inner:
                        obs_dt = parsed_inner.isoformat()
                if obs_dt:
                    obs_list.append({
                        "observed_at": obs_dt,
                        "views": int(v["views"]),
                        "likes": v.get("likes"),
                        "comments": v.get("comments"),
                        "is_rounded_k": False,
                        "source": f"{fname}/manifest.json:{k}",
                    })
        pc = mf.get("publication_confirmation")
        if isinstance(pc, dict) and pc.get("views_display") is not None:
            vv, rk = parse_count(pc.get("views_display"))
            lk, _ = parse_count(pc.get("likes_display"))
            cm, _ = parse_count(pc.get("comments_display"))
            pdt = parse_dt_any(pc.get("checked_at"))
            if vv is not None and pdt:
                obs_list.append({
                    "observed_at": pdt.isoformat(),
                    "views": vv,
                    "likes": lk,
                    "comments": cm,
                    "is_rounded_k": rk,
                    "source": f"{fname}/manifest.json:publication_confirmation",
                })
        # Observações dos recibos / auditorias / guia
        if remote_id and remote_id in by_tid:
            obs_list.extend(by_tid[remote_id])
        if post_num is not None and post_num in by_num:
            obs_list.extend(by_num[post_num])

    # Deduplicar observações por (observed_at[:16], views, source)
    dedup_obs: list[dict] = []
    seen_obs = set()
    for o in obs_list:
        key = (str(o.get("observed_at", ""))[:16], o.get("views"), o.get("source"))
        if key not in seen_obs:
            seen_obs.add(key)
            dedup_obs.append(o)
    dedup_obs.sort(key=lambda x: str(x.get("observed_at", "")))

    latest_metrics = None
    if effective_status == "unpublished":
        metrics_status = "unpublished"
    elif dedup_obs:
        metrics_status = "observed"
        # Última observação cronológica (views no TikTok são monotônicas; em empate, preferir mais rica)
        def obs_rank(o: dict) -> tuple:
            richness = sum(1 for k in ("likes", "comments", "shares", "saves", "avg_watch_sec", "completion_pct", "new_followers") if o.get(k) is not None)
            return (o.get("views") or 0, str(o.get("observed_at", "")), richness)
        best = dict(max(dedup_obs, key=obs_rank))

        # Se houve leitura anterior mais rica (ex.: retenção/shares em 18/11 e views atualizadas em 28/11), anexar campos de retenção anotando a data
        rich_candidates = [o for o in dedup_obs if o.get("completion_pct") is not None or o.get("shares") is not None]
        if rich_candidates and best.get("completion_pct") is None:
            latest_rich = max(rich_candidates, key=lambda o: str(o.get("observed_at", "")))
            for k in ("likes", "comments", "shares", "saves", "avg_watch_sec", "completion_pct", "new_followers", "for_you_pct"):
                if best.get(k) is None and latest_rich.get(k) is not None:
                    best[k] = latest_rich[k]
            best["retention_observed_at"] = latest_rich.get("observed_at")

        # Calcular idade na observação
        obs_dt = parse_dt_any(best.get("observed_at"))
        age_h = None
        if obs_dt and pub_dt:
            diff_h = (obs_dt - pub_dt).total_seconds() / 3600.0
            if diff_h >= 0:
                age_h = round(diff_h, 2)
        best["age_hours_at_obs"] = age_h
        best["age_bucket"] = age_bucket(age_h)
        best["is_mature"] = bool(age_h is not None and age_h >= 24.0)
        latest_metrics = best
        # Se tem observação real, sabemos que foi efetivamente publicado
        if effective_status == "scheduled_past":
            effective_status = "published"
    else:
        metrics_status = "pending"

    styl = extract_stylometry(
        title=title,
        caption=caption,
        transcript=srt_parsed.get("transcript", ""),
        duration_sec=dur_val,
        first_3s_text=srt_parsed.get("first_3s_text", ""),
        first_5s_text=srt_parsed.get("first_5s_text", ""),
        first_cue_start_sec=srt_parsed.get("first_cue_start_sec"),
        speech_duration_sec=srt_parsed.get("speech_duration_sec"),
    )

    return {
        "schema_version": "1.0",
        "clip_id": f"{CLIP_PREFIX}{fname}",
        "post_num": post_num,
        "folder": fname,
        "platform": "tiktok",
        "account": ACCOUNT_HANDLE,
        "status": effective_status,
        "remote_id": remote_id,
        "remote_url": remote_url,
        "published_at": published_at,
        "published_hour_local": published_hour_local,
        "source": {
            "source_id": src_id,
            "source_url": src_url,
            "source_title": mf.get("source_title") or mf.get("credit"),
            "source_date": mf.get("source_date"),
            "source_window": mf.get("source_window"),
            "source_group": src_id or fname,
        },
        "production": {
            "duration_sec": dur_val,
            "duration_bucket": duration_bucket(dur_val),
            "is_creator_rewards_eligible": bool(dur_val is not None and dur_val >= 60.0),
            "layout": mf.get("layout") or mf.get("style"),
            "pillar": mf.get("pillar"),
            "has_tts": has_tts,
        },
        "text": {
            "title": title,
            "caption": caption,
            "hashtags": extract_hashtags(caption),
            "transcript": srt_parsed.get("transcript", ""),
            "transcript_source": "sample.srt" if srt_path.exists() else None,
            "first_3s_text": srt_parsed.get("first_3s_text", ""),
            "first_5s_text": srt_parsed.get("first_5s_text", ""),
            "srt_cues_count": srt_parsed.get("srt_cues_count", 0),
            "first_cue_start_sec": srt_parsed.get("first_cue_start_sec"),
            "speech_duration_sec": srt_parsed.get("speech_duration_sec"),
        },
        "metrics_status": metrics_status,
        "latest_metrics": latest_metrics,
        "metrics_history": dedup_obs,
        "norm_metrics": None,
        "stylometry": styl,
    }


def attach_normalized_metrics(records: list[dict]) -> None:
    """Preenche norm_metrics para registros com métricas observadas."""
    val_map: dict[str, tuple[str, float]] = {}
    for rec in records:
        lm = rec.get("latest_metrics")
        if not lm or lm.get("views") is None:
            continue
        views = lm["views"]
        age_h = lm.get("age_hours_at_obs")
        vpd = views_per_day_adj(views, age_h) if age_h is not None else float(views)
        log_v = math.log1p(views)
        log_vpd = math.log1p(vpd) if vpd is not None else log_v
        bkt = rec["production"]["duration_bucket"]
        val_map[rec["clip_id"]] = (bkt, log_vpd)

        like_rate = round(lm["likes"] / views, 4) if (lm.get("likes") is not None and views > 0) else None
        comment_rate = round(lm["comments"] / views, 5) if (lm.get("comments") is not None and views > 0) else None
        share_rate = round(lm["shares"] / views, 5) if (lm.get("shares") is not None and views > 0) else None
        save_rate = round(lm["saves"] / views, 5) if (lm.get("saves") is not None and views > 0) else None
        follow_per_1k = round((lm["new_followers"] / views) * 1000.0, 2) if (lm.get("new_followers") is not None and views > 0) else None

        rec["norm_metrics"] = {
            "log1p_views": round(log_v, 4),
            "views_per_day_adj": vpd,
            "log1p_views_per_day_adj": round(log_vpd, 4),
            "like_rate": like_rate,
            "comment_rate": comment_rate,
            "share_rate": share_rate,
            "save_rate": save_rate,
            "follow_per_1k": follow_per_1k,
        }

    z_map = compute_robust_z_by_bucket(val_map)
    for rec in records:
        cid = rec["clip_id"]
        if cid in z_map and rec.get("norm_metrics"):
            rec["norm_metrics"].update(z_map[cid])


def main() -> None:
    assert_storage_ok()
    by_tid, by_num = collect_metrics_observations()
    pub_by_tid, pub_by_num = collect_published_dates()
    folders = sorted(Path(p) for p in glob.glob(str(ARCHIVE_ROOT / "post-*")) if Path(p).is_dir())
    records = [parse_folder(f, by_tid, by_num, pub_by_tid, pub_by_num) for f in folders]
    attach_normalized_metrics(records)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fp:
        for rec in records:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Resumo diagnóstico
    counts_ms = {}
    counts_bkt = {}
    mature = 0
    with_ret = 0
    for r in records:
        ms = r["metrics_status"]
        counts_ms[ms] = counts_ms.get(ms, 0) + 1
        b = r["production"]["duration_bucket"]
        counts_bkt[b] = counts_bkt.get(b, 0) + 1
        lm = r.get("latest_metrics") or {}
        if lm.get("is_mature"):
            mature += 1
        if lm.get("completion_pct") is not None:
            with_ret += 1

    obs_recs = [r for r in records if r["metrics_status"] == "observed"]
    obs_recs.sort(key=lambda x: x["latest_metrics"]["views"], reverse=True)
    top5 = [(r["folder"], r["production"]["duration_sec"], r["latest_metrics"]["views"], r["norm_metrics"]["log_views_z_in_bucket"]) for r in obs_recs[:8]]
    bot5 = [(r["folder"], r["production"]["duration_sec"], r["latest_metrics"]["views"], r["norm_metrics"]["log_views_z_in_bucket"]) for r in obs_recs[-5:]]

    print(json.dumps({
        "output": str(OUT_PATH),
        "total_records": len(records),
        "metrics_status": counts_ms,
        "mature_observed_ge_24h": mature,
        "observed_with_retention": with_ret,
        "duration_buckets": counts_bkt,
        "top8_by_views": top5,
        "bottom5_by_views": bot5,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
