#!/usr/bin/env python3
"""Coletor seguro da Frente B (cortes virais públicos em PT-BR) para data/viral_public.jsonl.

Política de segurança e armazenamento:
- Sempre verifica espaço livre em / e /tmp antes de começar (storage_guard).
- Usa estritamente yt-dlp --skip-download (ZERO download de vídeo ou áudio).
- ZERO cookies, proxies ou contorno de bloqueios.
- Respeita HTTP 429 em legendas (timedtext): solicita apenas 1 idioma (pt) e, após 3 respostas
  429 consecutivas, interrompe pedidos de legenda e coleta apenas metadados públicos
  (sinalizando transcript_source="pending_rate_limit").
- Todos os arquivos intermediários (.info.json, .vtt) vivem em /tmp/clip-ml-tmp/<run_id>/
  e são apagados automaticamente em bloco finally.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import statistics
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from storage_guard import PROJECT_ROOT, assert_storage_ok, managed_tmp_dir, purge_forbidden_media
from stylometry import (
    age_bucket,
    compute_robust_z_by_bucket,
    duration_bucket,
    extract_hashtags,
    extract_stylometry,
    parse_srt_or_vtt,
    views_per_day_adj,
)

OUT_PATH = PROJECT_ROOT / "data" / "viral_public.jsonl"
TZ_RECIFE = timezone(timedelta(hours=-3))

CHANNEL_SHORTS_SOURCES: list[tuple[str, str]] = [
    # Core Pillar 1: Political commentary, debate, sociology, and geopolitics (PT-BR)
    ("politica_debate", "https://www.youtube.com/@ICLNoticias/shorts"),
    ("politica_debate", "https://www.youtube.com/@MeteoroBrasil/shorts"),
    ("politica_debate", "https://www.youtube.com/@TemperoDrag/shorts"),
    ("politica_debate", "https://www.youtube.com/@ChavosodaUSP/shorts"),
    ("politica_debate", "https://www.youtube.com/@GalasFeios/shorts"),
    ("politica_debate", "https://www.youtube.com/@CortesdoLuide/shorts"),
    ("politica_debate", "https://www.youtube.com/@ProfessorHOC/shorts"),
    ("politica_debate", "https://www.youtube.com/@normose_/shorts"),
    # Core Pillar 2: Economics, public policy, labor/consumer law, and analytical news
    ("politica_economia", "https://www.youtube.com/@InvestidorSardinha/shorts"),
    ("politica_economia", "https://www.youtube.com/@PrimoRico/shorts"),
    ("politica_economia", "https://www.youtube.com/@brunoperini/shorts"),
    ("politica_economia", "https://www.youtube.com/@doutorfran/shorts"),
    ("politica_economia", "https://www.youtube.com/@EconomistaSincero/shorts"),
    ("politica_economia", "https://www.youtube.com/@AndreRoncaglia/shorts"),
    ("politica_economia", "https://www.youtube.com/@bbcnewsbrasil/shorts"),
    ("politica_economia", "https://www.youtube.com/@uol/shorts"),
    ("politica_economia", "https://www.youtube.com/@BandJornalismo/shorts"),
    # Core Pillar 3: History, philosophy, and narrative cultural essays (>=60s storytelling)
    ("educativo_historia", "https://www.youtube.com/@BuenasIdeias/shorts"),
    ("educativo_historia", "https://www.youtube.com/@nostalgia/shorts"),
    ("educativo_historia", "https://www.youtube.com/@EpifaniaExperiencia/shorts"),
    ("educativo_historia", "https://www.youtube.com/@Nerdologia/shorts"),
    ("educativo_historia", "https://www.youtube.com/@VogalizandoaHistoria/shorts"),
    ("educativo_historia", "https://www.youtube.com/@QuadrinhosnaSarjeta/shorts"),
    ("educativo_historia", "https://www.youtube.com/@LudoViajante/shorts"),
    # Core Pillar 4: Podcast interviews, debates, and talking-head humor cuts
    ("podcast_entrevista", "https://www.youtube.com/@CortesdoInteligencia/shorts"),
    ("podcast_entrevista", "https://www.youtube.com/@ossocios/shorts"),
    ("podcast_entrevista", "https://www.youtube.com/@Podpah/shorts"),
    ("podcast_entrevista", "https://www.youtube.com/@CortesPodpahOFICIAL/shorts"),
    ("podcast_entrevista", "https://www.youtube.com/@FlowPodcast/shorts"),
    ("podcast_entrevista", "https://www.youtube.com/@CortesdoFlow/shorts"),
    ("podcast_entrevista", "https://www.youtube.com/@InteligenciaLtda/shorts"),
    ("podcast_entrevista", "https://www.youtube.com/@Podcast3irmaos/shorts"),
    ("podcast_entrevista", "https://www.youtube.com/@AchismosTV/shorts"),
    ("podcast_humor", "https://www.youtube.com/@broxadasinistra/shorts"),
    ("podcast_humor", "https://www.youtube.com/@CortesdoCasimitoOFICIAL/shorts"),
    # Adjacent Pillar (<40% cap): Spoken science & analytical explainers (no DIY crafts)
    ("educativo_ciencia", "https://www.youtube.com/@CienciaTodoDia/shorts"),
    ("educativo_ciencia", "https://www.youtube.com/@AtilaIamarino/shorts"),
    ("educativo_ciencia", "https://www.youtube.com/@PontoEmComum/shorts"),
]

SHORT_SEARCH_QUERIES: list[tuple[str, str]] = [
    ("politica_debate", "debate politica podcast brasil shorts"),
    ("politica_economia", "economia salario minimo imposto brasil shorts"),
    ("podcast_entrevista", "cortes podcast entrevista historia brasil shorts"),
    ("educativo_historia", "historia politica brasil explicacao shorts"),
]

OFF_FORMAT_TITLE_MARKERS = (
    "estamos ao vivo",
    "assista agora acessando",
    "ao vivo agora",
    "live hoje",
    "live por aqui",
    "pré-venda",
    "pre-venda",
    "#funkopop",
    "#boneco",
    "squishy",
    "miraculous",
    "pinkfong",
    "galinha pintadinha",
    "mundo gloob",
    "pede #justiça",
    "pede #justica",
)

OFF_FORMAT_CHANNELS = {
    "mundo gloob",
    "cazétv",
    "cazetv",
    "pinkfong",
}


def _accept_flat_views(vc: object, min_views: int) -> tuple[bool, int | None]:
    """Accepts candidates when flat-playlist omits view_count (YouTube Dec 2026 change); Phase 2 enforces exact min_views."""
    if vc is None:
        return True, None
    try:
        v = int(vc)
    except (TypeError, ValueError):
        return True, None
    return v >= min_views, v


def is_off_format(title: str, channel: str) -> bool:
    tl = (title or "").lower()
    cl = (channel or "").strip().lower()
    if cl in OFF_FORMAT_CHANNELS:
        return True
    return any(m in tl for m in OFF_FORMAT_TITLE_MARKERS)


def run_ytdlp_flat(target_url: str, playlist_end: int = 30) -> list[dict]:
    cmd = [
        "yt-dlp",
        "--flat-playlist",
        "--playlist-end", str(playlist_end),
        "--dump-json",
        "--no-warnings",
        "--socket-timeout", "15",
        "--add-header", "Accept-Language: pt-BR,pt;q=0.9",
        target_url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    except subprocess.TimeoutExpired:
        return []
    items: list[dict] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return items


def fetch_metadata_and_subs(
    video_id: str,
    work_dir: Path,
    try_subs: bool = True,
) -> tuple[dict | None, str | None, str | None, bool]:
    """Baixa .info.json (e opcionalmente legenda PT única) em work_dir.
    Retorna (info, sub_text, sub_source, hit_sub_429).
    """
    url = f"https://www.youtube.com/watch?v={video_id}"
    out_tmpl = str(work_dir / f"{video_id}.%(ext)s")
    cmd = [
        "yt-dlp",
        "--skip-download",
        "--write-info-json",
        "--add-header", "Accept-Language: pt-BR,pt;q=0.9",
        "--no-warnings",
        "--no-playlist",
        "--socket-timeout", "15",
        "-o", out_tmpl,
    ]
    if try_subs:
        cmd.extend([
            "--write-subs",
            "--write-auto-subs",
            "--sub-langs", "pt",
            "--sub-format", "vtt/srt/best",
            "--ignore-errors",
        ])
    cmd.append(url)

    hit_429 = False
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        combined_err = (proc.stderr or "") + "\n" + (proc.stdout or "")
        if "HTTP Error 429" in combined_err:
            hit_429 = True
    except subprocess.TimeoutExpired:
        return None, None, None, False

    info_path = work_dir / f"{video_id}.info.json"
    # Se o 429 abortou antes de gravar o info.json, buscar somente info.json (sem legendas)
    if not info_path.exists() and try_subs and hit_429:
        cmd_meta = [
            "yt-dlp",
            "--skip-download",
            "--write-info-json",
            "--add-header", "Accept-Language: pt-BR,pt;q=0.9",
            "--no-warnings",
            "--no-playlist",
            "--socket-timeout", "15",
            "-o", out_tmpl,
            url,
        ]
        try:
            subprocess.run(cmd_meta, capture_output=True, text=True, timeout=45)
        except subprocess.TimeoutExpired:
            pass

    if not info_path.exists():
        return None, None, None, hit_429
    try:
        info = json.loads(info_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None, None, None, hit_429

    sub_candidates = sorted(glob.glob(str(work_dir / f"{video_id}.*.vtt"))) + sorted(
        glob.glob(str(work_dir / f"{video_id}.*.srt"))
    )
    sub_text = None
    sub_source = None
    if sub_candidates:
        sub_text = Path(sub_candidates[0]).read_text(encoding="utf-8", errors="replace")
        sub_source = "yt_sub_pt"
    elif not try_subs or hit_429:
        sub_source = "pending_rate_limit"
    else:
        sub_source = "unavailable"

    for f in glob.glob(str(work_dir / f"{video_id}.*")):
        try:
            Path(f).unlink()
        except OSError:
            pass

    return info, sub_text, sub_source, hit_429


def parse_upload_date(info: dict) -> datetime | None:
    ts = info.get("timestamp") or info.get("release_timestamp")
    if isinstance(ts, (int, float)) and ts > 0:
        return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(TZ_RECIFE)
    ud = str(info.get("upload_date") or "")
    if len(ud) == 8 and ud.isdigit():
        return datetime(int(ud[:4]), int(ud[4:6]), int(ud[6:8]), 12, 0, tzinfo=TZ_RECIFE)
    return None


def compute_front_b_norms(records: list[dict]) -> None:
    val_map: dict[str, tuple[str, float]] = {}
    by_channel: dict[str, list[float]] = {}

    for rec in records:
        views = rec["metrics"]["views"]
        age_h = rec.get("age_hours_at_collection")
        vpd = views_per_day_adj(views, age_h) if age_h is not None else float(views)
        log_v = math.log1p(views)
        log_vpd = math.log1p(vpd) if vpd is not None else log_v
        bkt = rec["duration_bucket"]
        val_map[rec["clip_id"]] = (bkt, log_vpd)

        ch_id = rec.get("channel_id") or rec.get("channel") or "unknown"
        by_channel.setdefault(ch_id, []).append(log_v)

        subs = rec.get("channel_subscribers")
        v2s = round(views / max(subs, 1000), 4) if (subs is not None and subs > 0) else None
        log_v2s = round(math.log10(max(v2s, 1e-6)), 4) if v2s is not None else None

        rec["norm_metrics"] = {
            "log1p_views": round(log_v, 4),
            "views_per_day_adj": vpd,
            "log1p_views_per_day_adj": round(log_vpd, 4),
            "view_to_sub_ratio": v2s,
            "log10_view_to_sub": log_v2s,
            "channel_relative_log_views": None,
        }

    z_map = compute_robust_z_by_bucket(val_map)
    for rec in records:
        cid = rec["clip_id"]
        if cid in z_map:
            rec["norm_metrics"].update(z_map[cid])
        ch_id = rec.get("channel_id") or rec.get("channel") or "unknown"
        ch_vals = by_channel.get(ch_id, [])
        if len(ch_vals) >= 3:
            rec["norm_metrics"]["channel_relative_log_views"] = round(
                rec["norm_metrics"]["log1p_views"] - statistics.median(ch_vals), 4
            )


def save_records(records: list[dict]) -> None:
    compute_front_b_norms(records)
    records.sort(key=lambda r: r["clip_id"])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fp:
        for rec in records:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Coletor seguro da Frente B (cortes/shorts PT-BR focados).")
    parser.add_argument("--target", type=int, default=140, help="Alvo total de vídeos no JSONL (padrão: 140).")
    parser.add_argument("--min-views", type=int, default=2000, help="Mínimo de visualizações públicas.")
    parser.add_argument("--min-dur", type=int, default=15, help="Duração mínima em segundos.")
    parser.add_argument("--max-dur", type=int, default=120, help="Duração máxima em segundos.")
    parser.add_argument("--max-per-channel", type=int, default=8, help="Máximo de vídeos por canal.")
    parser.add_argument("--per-source", type=int, default=55, help="Itens flat por canal.")
    parser.add_argument("--sampling-mode", choices=["stratified", "top"], default="stratified",
                        help="stratified intercala top e contraste intra-canal; top prioriza apenas maiores views.")
    parser.add_argument("--use-search", action="store_true", help="Também usa buscas abertas além dos canais curados.")
    parser.add_argument("--append", action="store_true", help="Preserva registros existentes em viral_public.jsonl.")
    parser.add_argument("--backfill-subs", action="store_true",
                        help="Tenta recuperar legendas PT pendentes em registros já salvos antes de coletar novos.")
    parser.add_argument("--backfill-limit", type=int, default=0,
                        help="Máximo de tentativas de backfill de legendas por execução (0 = sem limite).")
    parser.add_argument("--allow-metadata-fallback", action="store_true",
                        help="Permite salvar metadados se legendas sofrerem HTTP 429.")
    parser.add_argument("--skip-subs", action="store_true",
                        help="Coleta apenas metadados públicos (útil durante cooldown de 429 em legendas).")
    parser.add_argument("--max-new", type=int, default=0,
                        help="Limite máximo de novos vídeos adicionados nesta execução (0 = sem limite além de --target).")
    parser.add_argument("--sleep-subs", type=float, default=2.2,
                        help="Pausa (s) entre pedidos de legenda para evitar HTTP 429.")
    parser.add_argument("--niches", type=str, default="",
                        help="Optional comma-separated niche_tag filter for targeted collection passes.")
    args = parser.parse_args()

    assert_storage_ok()

    records: list[dict] = []
    seen_ids: set[str] = set()
    channel_counts: dict[str, int] = {}

    if args.append and OUT_PATH.exists():
        for line in OUT_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if is_off_format(r.get("text", {}).get("title", ""), r.get("channel", "")):
                continue
            records.append(r)
            seen_ids.add(r["video_id"])
            ch_key = (r.get("channel") or "").strip().lower()
            if ch_key:
                channel_counts[ch_key] = channel_counts.get(ch_key, 0) + 1

    consecutive_sub_429 = 0
    subs_disabled_due_to_429 = False
    backfilled_count = 0

    # Fase 0 (opcional): backfill de legendas PT para registros existentes sem transcrição
    if args.backfill_subs and records:
        bf_attempts = 0
        with managed_tmp_dir("viral-backfill") as work_dir:
            for rec in records:
                if subs_disabled_due_to_429:
                    break
                if args.backfill_limit > 0 and bf_attempts >= args.backfill_limit:
                    break
                if rec.get("stylometry", {}).get("has_transcript"):
                    continue
                if rec.get("text", {}).get("transcript_source") == "unavailable":
                    continue
                bf_attempts += 1
                vid = rec["video_id"]
                info, sub_text, sub_source, hit_429 = fetch_metadata_and_subs(vid, work_dir, try_subs=True)
                if hit_429:
                    consecutive_sub_429 += 1
                    time.sleep(6.0 * consecutive_sub_429)
                    if consecutive_sub_429 >= 3:
                        subs_disabled_due_to_429 = True
                elif sub_text:
                    consecutive_sub_429 = 0
                    parsed_sub = parse_srt_or_vtt(sub_text)
                    if len(parsed_sub["transcript"].split()) >= 15:
                        rec["text"].update({
                            "transcript": parsed_sub["transcript"],
                            "transcript_source": sub_source,
                            "first_3s_text": parsed_sub["first_3s_text"],
                            "first_5s_text": parsed_sub["first_5s_text"],
                            "srt_cues_count": parsed_sub["srt_cues_count"],
                            "first_cue_start_sec": parsed_sub["first_cue_start_sec"],
                            "speech_duration_sec": parsed_sub["speech_duration_sec"],
                        })
                        rec["stylometry"] = extract_stylometry(
                            title=rec["text"]["title"],
                            caption=rec["text"]["description"],
                            transcript=parsed_sub["transcript"],
                            duration_sec=rec["duration_sec"],
                            first_3s_text=parsed_sub["first_3s_text"],
                            first_5s_text=parsed_sub["first_5s_text"],
                            first_cue_start_sec=parsed_sub["first_cue_start_sec"],
                            speech_duration_sec=parsed_sub["speech_duration_sec"],
                        )
                        backfilled_count += 1
                else:
                    rec["text"]["transcript_source"] = sub_source or "unavailable"
                time.sleep(args.sleep_subs)
        save_records(records)

    # Fase 1: descoberta rápida via --flat-playlist
    allowed_niches = {n.strip() for n in args.niches.split(",") if n.strip()}
    candidates: list[dict] = []
    for niche_tag, url in CHANNEL_SHORTS_SOURCES:
        if allowed_niches and niche_tag not in allowed_niches:
            continue
        flat_items = run_ytdlp_flat(url, playlist_end=args.per_source)
        for it in flat_items:
            vid = it.get("id")
            if not vid or vid in seen_ids or len(vid) != 11:
                continue
            title_pre = it.get("title") or ""
            ch_pre_name = it.get("channel") or it.get("uploader") or url.split("@")[-1].split("/")[0]
            if is_off_format(title_pre, ch_pre_name):
                continue
            vc_ok, vc_int = _accept_flat_views(it.get("view_count"), args.min_views)
            dur = it.get("duration")
            if not vc_ok:
                continue
            if dur is not None and not (args.min_dur <= float(dur) <= args.max_dur):
                continue
            seen_ids.add(vid)
            candidates.append({
                "video_id": vid,
                "niche_tag": niche_tag,
                "query_origin": url,
                "flat_views": vc_int,
                "flat_duration": float(dur) if dur is not None else None,
                "flat_channel": ch_pre_name,
            })
        time.sleep(0.15)

    if args.use_search:
        for niche_tag, q in SHORT_SEARCH_QUERIES:
            q_enc = q.replace(" ", "+")
            search_url = f"https://www.youtube.com/results?search_query={q_enc}&sp=EgIYAQ%253D%253D"
            flat_items = run_ytdlp_flat(search_url, playlist_end=20)
            for it in flat_items:
                vid = it.get("id")
                if not vid or vid in seen_ids or len(vid) != 11:
                    continue
                title_pre = it.get("title") or ""
                ch_pre_name = it.get("channel") or it.get("uploader") or ""
                if is_off_format(title_pre, ch_pre_name):
                    continue
                vc_ok, vc_int = _accept_flat_views(it.get("view_count"), args.min_views)
                dur = it.get("duration")
                if not vc_ok:
                    continue
                if dur is not None and not (args.min_dur <= float(dur) <= args.max_dur):
                    continue
                seen_ids.add(vid)
                candidates.append({
                    "video_id": vid,
                    "niche_tag": niche_tag,
                    "query_origin": f"search:{q}",
                    "flat_views": vc_int,
                    "flat_duration": float(dur) if dur is not None else None,
                    "flat_channel": ch_pre_name,
                })
            time.sleep(0.15)

    # Ordenação por canal: stratified intercala topo (vencedores) e base/mediana (contrastes)
    by_origin: dict[str, list[dict]] = {}
    for c in candidates:
        by_origin.setdefault(c["query_origin"], []).append(c)

    for ok, lst in list(by_origin.items()):
        lst.sort(key=lambda x: (x["flat_views"] is not None, x["flat_views"] or 0), reverse=True)
        if args.sampling_mode == "stratified" and len(lst) >= 4:
            # Intercala: mais visto, menos visto (mas >= min_views), 2º mais visto, 2º menos visto...
            interleaved: list[dict] = []
            lo_idx, hi_idx = 0, len(lst) - 1
            take_hi = True
            while lo_idx <= hi_idx:
                if take_hi:
                    interleaved.append(lst[lo_idx])
                    lo_idx += 1
                else:
                    interleaved.append(lst[hi_idx])
                    hi_idx -= 1
                take_hi = not take_hi
            by_origin[ok] = interleaved

    ordered_candidates: list[dict] = []
    # Preserva ordem de prioridade de CHANNEL_SHORTS_SOURCES (política/debate e podcasts primeiro)
    source_priority = {url: idx for idx, (_, url) in enumerate(CHANNEL_SHORTS_SOURCES)}
    origin_keys = sorted(by_origin.keys(), key=lambda k: (source_priority.get(k, 999), k))
    idx = 0
    while True:
        added_any = False
        for ok in origin_keys:
            if idx < len(by_origin[ok]):
                ordered_candidates.append(by_origin[ok][idx])
                added_any = True
        if not added_any:
            break
        idx += 1

    # Fase 2: metadados + legendas PT em /tmp/clip-ml-tmp/<run_id>/
    skipped = {"no_subs": 0, "short_text": 0, "channel_cap": 0, "duration": 0, "off_format": 0, "immature": 0, "errors": 0}
    now_dt = datetime.now(TZ_RECIFE)
    newly_added = 0
    if args.skip_subs:
        subs_disabled_due_to_429 = True

    with managed_tmp_dir("viral-collect") as work_dir:
        for cand in ordered_candidates:
            if len(records) >= args.target:
                break
            if args.max_new > 0 and newly_added >= args.max_new:
                break
            if subs_disabled_due_to_429 and not args.allow_metadata_fallback and not args.skip_subs:
                print("[stop] Legendas em cooldown HTTP 429 e --allow-metadata-fallback desligado; encerrando lote.", flush=True)
                break
            ch_pre = (cand.get("flat_channel") or "").strip().lower()
            if ch_pre and channel_counts.get(ch_pre, 0) >= args.max_per_channel:
                skipped["channel_cap"] += 1
                continue

            vid = cand["video_id"]
            try_subs = not subs_disabled_due_to_429
            info, sub_text, sub_source, hit_429 = fetch_metadata_and_subs(vid, work_dir, try_subs=try_subs)

            if hit_429:
                consecutive_sub_429 += 1
                time.sleep(5.0 * consecutive_sub_429)
                if consecutive_sub_429 >= 3:
                    subs_disabled_due_to_429 = True
            elif sub_text:
                consecutive_sub_429 = 0

            if not info:
                skipped["errors"] += 1
                continue

            dur_raw = info.get("duration") or cand.get("flat_duration")
            if dur_raw is None or not (args.min_dur <= float(dur_raw) <= args.max_dur):
                skipped["duration"] += 1
                continue
            dur = float(dur_raw)

            ch_name = info.get("channel") or info.get("uploader") or cand.get("flat_channel") or "unknown"
            title = (info.get("title") or "").strip()
            if is_off_format(title, ch_name):
                skipped["off_format"] += 1
                continue

            ch_key = ch_name.strip().lower()
            if channel_counts.get(ch_key, 0) >= args.max_per_channel:
                skipped["channel_cap"] += 1
                continue

            pub_dt = parse_upload_date(info)
            age_h = round(max(0.0, (now_dt - pub_dt).total_seconds() / 3600.0), 2) if pub_dt else None
            # Evitar vídeos muito recém-postados (<48h) que ainda não estabilizaram views
            if age_h is not None and age_h < 48.0:
                skipped["immature"] += 1
                continue

            parsed_sub = parse_srt_or_vtt(sub_text) if sub_text else {
                "transcript": "",
                "first_3s_text": "",
                "first_5s_text": "",
                "srt_cues_count": 0,
                "first_cue_start_sec": None,
                "speech_duration_sec": None,
            }

            if sub_text and len(parsed_sub["transcript"].split()) < 20:
                skipped["short_text"] += 1
                continue
            if not sub_text and not args.allow_metadata_fallback and not args.skip_subs:
                skipped["no_subs"] += 1
                continue

            views = int(info.get("view_count") or cand.get("flat_views") or 0)
            if views < args.min_views:
                continue

            # Filtrar vídeos claramente fora do idioma PT-BR (quando sem legenda PT)
            raw_lang = str(info.get("language") or "").lower()
            if raw_lang and not raw_lang.startswith("pt") and not sub_text:
                skipped["errors"] += 1
                continue

            likes = info.get("like_count")
            comments = info.get("comment_count")
            subs = info.get("channel_follower_count")
            desc = (info.get("description") or "").strip()
            tags = extract_hashtags(f"{title} {desc}")

            styl = extract_stylometry(
                title=title,
                caption=desc,
                transcript=parsed_sub["transcript"],
                duration_sec=dur,
                first_3s_text=parsed_sub["first_3s_text"],
                first_5s_text=parsed_sub["first_5s_text"],
                first_cue_start_sec=parsed_sub["first_cue_start_sec"],
                speech_duration_sec=parsed_sub["speech_duration_sec"],
            )

            like_rate = round(likes / views, 5) if (likes is not None and views > 0) else None
            comment_rate = round(comments / views, 5) if (comments is not None and views > 0) else None
            is_short_url = "/shorts/" in str(info.get("webpage_url") or "") or (
                (info.get("height") or 0) > (info.get("width") or 0)
            )
            url = f"https://www.youtube.com/shorts/{vid}" if is_short_url else f"https://www.youtube.com/watch?v={vid}"

            records.append({
                "schema_version": "1.0",
                "clip_id": f"yt_{vid}",
                "platform": "youtube_shorts" if is_short_url else "youtube_short_clip",
                "video_id": vid,
                "url": url,
                "channel": ch_name,
                "channel_id": info.get("channel_id"),
                "channel_subscribers": int(subs) if subs is not None else None,
                "published_at": pub_dt.isoformat() if pub_dt else None,
                "collected_at": now_dt.isoformat(),
                "age_hours_at_collection": age_h,
                "age_bucket": age_bucket(age_h),
                "query_origin": cand["query_origin"],
                "niche_tag": cand["niche_tag"],
                "duration_sec": round(dur, 2),
                "duration_bucket": duration_bucket(dur),
                "is_creator_rewards_eligible": bool(dur >= 60.0),
                "text": {
                    "title": title,
                    "description": desc[:1000],
                    "hashtags": tags,
                    "transcript": parsed_sub["transcript"],
                    "transcript_source": sub_source,
                    "language": info.get("language") or "pt",
                    "first_3s_text": parsed_sub["first_3s_text"],
                    "first_5s_text": parsed_sub["first_5s_text"],
                    "srt_cues_count": parsed_sub["srt_cues_count"],
                    "first_cue_start_sec": parsed_sub["first_cue_start_sec"],
                    "speech_duration_sec": parsed_sub["speech_duration_sec"],
                },
                "metrics": {
                    "views": views,
                    "likes": int(likes) if likes is not None else None,
                    "comments": int(comments) if comments is not None else None,
                    "like_rate": like_rate,
                    "comment_rate": comment_rate,
                },
                "norm_metrics": None,
                "stylometry": styl,
            })
            channel_counts[ch_key] = channel_counts.get(ch_key, 0) + 1
            newly_added += 1
            if newly_added % 5 == 0:
                save_records(records)
                print(f"[progress] +{newly_added} novos (total={len(records)}, canal={ch_name}, nicho={cand['niche_tag']}, tr={bool(sub_text)})", flush=True)
            time.sleep(args.sleep_subs if try_subs else 0.4)

    save_records(records)
    cleanup_audit = purge_forbidden_media(dry_run=False)

    niche_dist: dict[str, int] = {}
    bkt_dist: dict[str, int] = {}
    with_trans = sum(1 for r in records if r["stylometry"]["has_transcript"])
    for r in records:
        niche_dist[r["niche_tag"]] = niche_dist.get(r["niche_tag"], 0) + 1
        bkt_dist[r["duration_bucket"]] = bkt_dist.get(r["duration_bucket"], 0) + 1

    print(json.dumps({
        "output": str(OUT_PATH),
        "new_candidates_discovered": len(ordered_candidates),
        "backfilled_subs": backfilled_count,
        "newly_added": newly_added,
        "total_collected": len(records),
        "with_transcript": with_trans,
        "metadata_only_pending_subs": len(records) - with_trans,
        "subs_disabled_due_to_429": subs_disabled_due_to_429,
        "unique_channels": len(channel_counts),
        "skipped": skipped,
        "niche_distribution": niche_dist,
        "duration_buckets": bkt_dist,
        "views_min_median_max": (
            [
                min(r["metrics"]["views"] for r in records),
                int(statistics.median(r["metrics"]["views"] for r in records)),
                max(r["metrics"]["views"] for r in records),
            ]
            if records else []
        ),
        "cleanup_audit": cleanup_audit,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
