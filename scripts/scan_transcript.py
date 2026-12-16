#!/usr/bin/env python3
"""Varredor rápido em CPU de transcrições longas (.clean.txt, .vtt ou .srt) para o Scout.

Lê uma entrevista/podcast inteiro (1–3h) em <0.5s, gera janelas deslizantes na duração desejada
(curta <60s ou Creator Rewards 60–85s), exclui janelas já usadas em USED-WINDOWS.txt (opcional),
pontua cada janela com models/ranker_v1.json e retorna as Top-K janelas não-sobrepostas para
curadoria humana/subagent.

100% somente-leitura, zero download de vídeo, zero tokens de LLM, zero GPU.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from score_candidates import DEFAULT_MODEL, load_model, score_record
from stylometry import duration_bucket, extract_stylometry, parse_srt_or_vtt

CLEAN_LINE_RE = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,3}))?\]\s*(.+)$")
USED_WIN_RE = re.compile(r"(\d{2}:\d{2}:\d{2})\s*[-–]\s*(\d{2}:\d{2}:\d{2})")


def hms_to_sec(hms: str) -> float:
    parts = [int(p) for p in hms.strip().split(":")]
    if len(parts) == 3:
        return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60.0 + parts[1]
    return float(parts[0])


def sec_to_hms(sec: float) -> str:
    s = max(0, int(round(sec)))
    hh = s // 3600
    mm = (s % 3600) // 60
    ss = s % 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def load_transcript_cues(path: Path) -> list[tuple[float, float, str]]:
    """Suporta .clean.txt ([HH:MM:SS.mmm] texto) e .vtt/.srt."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() in (".vtt", ".srt"):
        # Reaproveita parser existente reconstruindo cues básicos
        parsed = parse_srt_or_vtt(raw)
        # Se vier como VTT/SRT, extrair pares timestamp -> texto diretamente
        from stylometry import TIME_RE, _to_seconds, clean_subtitle_line
        lines = raw.replace("\r\n", "\n").split("\n")
        cues: list[tuple[float, float, str]] = []
        i, n = 0, len(lines)
        prev = ""
        prev_lines: list[str] = []
        while i < n:
            m = TIME_RE.search(lines[i])
            if m:
                st = _to_seconds(m.group(1), m.group(2), m.group(3), m.group(4))
                en = _to_seconds(m.group(5), m.group(6), m.group(7), m.group(8))
                i += 1
                buf = []
                while i < n and lines[i].strip() != "":
                    c = clean_subtitle_line(lines[i])
                    if c and not c.startswith(("WEBVTT", "NOTE ")):
                        buf.append(c)
                    i += 1
                # Line-level deduplication for YouTube rolling 2-line VTT cues
                fresh = [ln for ln in buf if ln not in prev_lines]
                txt = " ".join(fresh).strip()
                if txt and txt != prev:
                    if prev and txt.startswith(prev):
                        delta = txt[len(prev):].strip()
                        if delta:
                            cues.append((st, en, delta))
                    else:
                        cues.append((st, en, txt))
                    prev = txt
                if buf:
                    prev_lines = buf[-3:]
            else:
                i += 1
        return cues

    # Formato .clean.txt usado em scouting-DDMM/*.clean.txt
    raw_entries: list[tuple[float, str]] = []
    for line in raw.splitlines():
        m = CLEAN_LINE_RE.match(line.strip())
        if m:
            hh, mm, ss, ms, txt = m.groups()
            t = int(hh) * 3600.0 + int(mm) * 60.0 + int(ss) + (int((ms or "0").ljust(3, "0")[:3]) / 1000.0)
            if txt.strip():
                raw_entries.append((t, txt.strip()))

    cues_out: list[tuple[float, float, str]] = []
    for idx, (st, txt) in enumerate(raw_entries):
        en = raw_entries[idx + 1][0] if idx + 1 < len(raw_entries) else st + 2.5
        en = min(en, st + 8.0)
        cues_out.append((st, max(en, st + 0.5), txt))
    return cues_out


def load_used_windows(used_path: Path | None, video_id_filter: str | None = None) -> list[tuple[float, float]]:
    if not used_path or not used_path.exists():
        return []
    out: list[tuple[float, float]] = []
    for line in used_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if video_id_filter and video_id_filter not in line:
            continue
        for m in USED_WIN_RE.finditer(line):
            out.append((hms_to_sec(m.group(1)), hms_to_sec(m.group(2))))
    return out


def overlaps_any(st: float, en: float, windows: list[tuple[float, float]], min_overlap_sec: float = 8.0) -> bool:
    for ws, we in windows:
        ov = min(en, we) - max(st, ws)
        if ov >= min_overlap_sec:
            return True
    return False


def scan_episode(
    transcript_path: Path,
    model: dict[str, Any],
    window_sec: float = 35.0,
    step_sec: float = 10.0,
    min_words: int = 45,
    top_k: int = 12,
    used_windows: list[tuple[float, float]] | None = None,
    skip_intro_sec: float = 45.0,
) -> list[dict[str, Any]]:
    cues = load_transcript_cues(transcript_path)
    if not cues:
        return []
    used = used_windows or []
    total_end = cues[-1][1]
    scored_windows: list[dict[str, Any]] = []

    t = max(skip_intro_sec, cues[0][0])
    cue_idx = 0
    n_cues = len(cues)

    while t + window_sec <= total_end:
        w_end = t + window_sec
        if overlaps_any(t, w_end, used):
            t += step_sec
            continue

        while cue_idx < n_cues and cues[cue_idx][1] < t:
            cue_idx += 1

        j = cue_idx
        win_texts: list[str] = []
        f3_texts: list[str] = []
        f5_texts: list[str] = []
        first_cue_rel: float | None = None
        speech_sec = 0.0

        while j < n_cues and cues[j][0] < w_end:
            cs, ce, txt = cues[j]
            if ce >= t:
                rel_s = max(0.0, cs - t)
                if first_cue_rel is None:
                    first_cue_rel = rel_s
                win_texts.append(txt)
                if rel_s <= 3.2:
                    f3_texts.append(txt)
                if rel_s <= 5.2:
                    f5_texts.append(txt)
                speech_sec += max(0.0, min(ce, w_end) - max(cs, t))
            j += 1

        full_text = " ".join(win_texts).strip()
        if len(full_text.split()) < min_words:
            t += step_sec
            continue

        f3_str = " ".join(f3_texts).strip()
        f5_str = " ".join(f5_texts).strip()
        pseudo_title = " ".join(f5_str.split()[:10])
        styl = extract_stylometry(
            title=pseudo_title,
            caption="",
            transcript=full_text,
            duration_sec=window_sec,
            first_3s_text=f3_str,
            first_5s_text=f5_str,
            first_cue_start_sec=round(first_cue_rel, 2) if first_cue_rel is not None else 0.0,
            speech_duration_sec=min(window_sec, speech_sec),
        )
        rec = {
            "clip_id": f"{transcript_path.stem}_{sec_to_hms(t)}_{sec_to_hms(w_end)}",
            "production": {"duration_sec": window_sec, "duration_bucket": duration_bucket(window_sec)},
            "text": {
                "title": pseudo_title,
                "caption": "",
                "transcript": full_text,
                "first_3s_text": f3_str,
                "first_5s_text": f5_str,
            },
            "stylometry": styl,
        }
        sc = score_record(rec, model)
        sc.update({
            "window": f"{sec_to_hms(t)}-{sec_to_hms(w_end)}",
            "start_sec": round(t, 1),
            "end_sec": round(w_end, 1),
            "duration_sec": round(window_sec, 1),
            "opening_5s": f5_str[:180],
            "excerpt_preview": full_text[:260],
            "full_transcript": full_text,
        })
        scored_windows.append(sc)
        t += step_sec

    # Non-maximum suppression: retorna Top-K janelas sem sobreposição
    scored_windows.sort(key=lambda r: (r["viral_score_0_100"], r["raw_score"]), reverse=True)
    picked: list[dict[str, Any]] = []
    picked_spans: list[tuple[float, float]] = []
    for item in scored_windows:
        if len(picked) >= top_k:
            break
        if overlaps_any(item["start_sec"], item["end_sec"], picked_spans, min_overlap_sec=5.0):
            continue
        picked.append(item)
        picked_spans.append((item["start_sec"], item["end_sec"]))
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="Varre transcrição longa e sugere Top-K janelas para o Scout.")
    parser.add_argument("transcript", type=Path, help="Caminho para .clean.txt, .vtt ou .srt (somente leitura).")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--window", type=float, default=35.0, help="Tamanho da janela em segundos (ex.: 30 para <60s, 70 para >=60s).")
    parser.add_argument("--step", type=float, default=10.0, help="Passo da janela deslizante em segundos.")
    parser.add_argument("--top", type=int, default=10, help="Quantidade de janelas não-sobrepostas retornadas.")
    parser.add_argument("--used-windows", type=Path, help="Arquivo USED-WINDOWS.txt opcional para pular trechos já cortados.")
    parser.add_argument("--video-id", type=str, help="ID do vídeo para filtrar linhas de USED-WINDOWS.txt.")
    parser.add_argument("--skip-intro", type=float, default=45.0, help="Ignorar primeiros N segundos (vinheta/apoia-se).")
    args = parser.parse_args()

    model = load_model(args.model)
    vid_filter = args.video_id or args.transcript.name.split(".")[0]
    used = load_used_windows(args.used_windows, vid_filter) if args.used_windows else []
    results = scan_episode(
        transcript_path=args.transcript,
        model=model,
        window_sec=args.window,
        step_sec=args.step,
        top_k=args.top,
        used_windows=used,
        skip_intro_sec=args.skip_intro,
    )
    print(json.dumps({
        "source_transcript": str(args.transcript),
        "window_sec": args.window,
        "used_windows_skipped": len(used),
        "top_candidates": results,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
