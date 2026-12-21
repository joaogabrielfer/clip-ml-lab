#!/usr/bin/env python3
"""Pré-triagem calibrada e comparador A/B de candidatos usando models/ranker_v1.json.

Modos de uso (100% somente-leitura, CPU < 0.05s):
  1) Avaliar uma pasta com sample.srt + descricao.txt:
     python3 scripts/score_candidates.py --folder /caminho/para/post-xyz --title "MEU TÍTULO" --duration 35
  2) Score curated Scout proposals directly from a Markdown file:
     python3 scripts/score_candidates.py --scouting-md path/to/proposals.md
  3) Comparar múltiplos títulos/ganchos para o mesmo corte (A/B):
     python3 scripts/score_candidates.py --srt sample.srt --duration 45 --compare "TÍTULO A" "TÍTULO B" "TÍTULO C"
  4) Avaliar um JSONL de candidatos:
     python3 scripts/score_candidates.py --jsonl data/own_channel.jsonl --top 10
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from storage_guard import PROJECT_ROOT
from stylometry import duration_bucket, extract_stylometry, parse_srt_or_vtt
from train_ranker_v1 import clip_text_for_tfidf, extract_raw_features, tokenize_pt

DEFAULT_MODEL = PROJECT_ROOT / "models" / "ranker_v1.json"


def load_model(path: Path = DEFAULT_MODEL) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Modelo {path} não encontrado. Rode scripts/train_ranker_v1.py primeiro.")
    return json.loads(path.read_text(encoding="utf-8"))


def vectorize_candidate(rec: dict[str, Any], model: dict[str, Any]) -> np.ndarray:
    fz = model["featurizer"]
    raw = np.array(
        extract_raw_features(rec, fz["stylometry_features"], include_duration=fz["include_duration"]),
        dtype=np.float64,
    )
    medians = np.array(fz["medians"], dtype=np.float64)
    means = np.array(fz["means"], dtype=np.float64)
    stds = np.array(fz["stds"], dtype=np.float64)
    for j in range(len(raw)):
        if math.isnan(raw[j]):
            raw[j] = medians[j]
    styl_z = np.clip((raw - means) / stds, -4.0, 4.0)

    vocab = fz.get("vocab") or []
    if not fz.get("use_tfidf") or not vocab:
        return styl_z

    idf = np.array(fz["idf"], dtype=np.float64)
    tok_to_idx = {t: i for i, t in enumerate(vocab)}
    toks = tokenize_pt(clip_text_for_tfidf(rec))
    counts = Counter(t for t in toks if t in tok_to_idx)
    vec = np.zeros(len(vocab), dtype=np.float64)
    for t, c in counts.items():
        j = tok_to_idx[t]
        vec[j] = (1.0 + math.log(c)) * idf[j]
    norm = np.linalg.norm(vec)
    if norm > 1e-8:
        vec /= norm
    return np.concatenate([styl_z, vec * 2.0])


def calibrate_score(raw_score: float, model: dict[str, Any]) -> tuple[float, str]:
    cal = model.get("calibration") or {}
    oof_sorted = cal.get("oof_sorted_scores") or []
    if not oof_sorted:
        pct = round(50.0 + 50.0 * math.tanh(raw_score * 10.0), 1)
    else:
        pos = bisect.bisect_right(oof_sorted, raw_score)
        pct = round(100.0 * pos / len(oof_sorted), 1)
    if pct >= cal.get("tier_a_min_pct", 70.0):
        tier = "A"
    elif pct >= cal.get("tier_b_min_pct", 40.0):
        tier = "B"
    else:
        tier = "C"
    return pct, tier


def _fnv1a_32(data: bytes) -> int:
    """Deterministic 32-bit FNV-1a hash matching Rust `fnv1a_32` bit-for-bit."""
    h = 2166136261
    for b in data:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def compute_char_ngram_vector(
    title: str,
    transcript: str,
    *,
    n_buckets: int = 256,
    ngram_min: int = 3,
    ngram_max: int = 5,
    max_chars: int = 800,
    scale: float = 1.0,
) -> np.ndarray:
    """Shared Python/Rust FNV-1a signed-hashed Char-Ngram (3-5g) FastLinear vector."""
    vec = np.zeros(n_buckets, dtype=np.float64)
    if n_buckets <= 0 or scale == 0.0:
        return vec
    combined = f"{(title or '').strip()} {(transcript or '').strip()}".lower()
    norm = " ".join(combined.split())[:max_chars]
    if not norm:
        return vec
    padded = f" {norm} "
    L = len(padded)
    for n in range(ngram_min, ngram_max + 1):
        if L < n:
            continue
        for i in range(L - n + 1):
            gram = padded[i : i + n]
            h = _fnv1a_32(gram.encode("utf-8"))
            bucket = h % n_buckets
            sign = 1.0 if ((h >> 31) == 0) else -1.0
            vec[bucket] += sign
    norm_l2 = float(np.linalg.norm(vec))
    if norm_l2 > 1e-8:
        vec = (vec / norm_l2) * float(scale)
    return vec


def score_record(rec: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    x = vectorize_candidate(rec, model)
    w = np.array(model["weights"], dtype=np.float64)
    raw_score = float(x @ w)
    char_cfg = model.get("char_ngram")
    char_contrib = 0.0
    if isinstance(char_cfg, dict) and char_cfg.get("weights"):
        cw = np.array(char_cfg["weights"], dtype=np.float64)
        txt = rec.get("text") or {}
        cvec = compute_char_ngram_vector(
            str(txt.get("title") or ""),
            str(txt.get("transcript") or ""),
            n_buckets=int(char_cfg.get("n_buckets") or len(cw)),
            ngram_min=int(char_cfg.get("ngram_min") or 3),
            ngram_max=int(char_cfg.get("ngram_max") or 5),
            max_chars=int(char_cfg.get("max_chars") or 800),
            scale=float(char_cfg.get("scale") or 1.0),
        )
        if len(cvec) == len(cw):
            char_contrib = float(cvec @ cw)
            raw_score += char_contrib
    viral_score, tier = calibrate_score(raw_score, model)

    contribs = list(zip(model["featurizer"]["feature_names"], (x * w).tolist()))
    if isinstance(char_cfg, dict) and char_cfg.get("weights"):
        contribs.append(("char_ngram_fastlinear", char_contrib))
    contribs.sort(key=lambda kv: kv[1], reverse=True)

    styl = rec["stylometry"]
    warnings: list[str] = []
    if styl.get("starts_with_filler"):
        warnings.append("abertura com muleta verbal nos 0-3s (considere cortar o preâmbulo)")
    if (styl.get("dry_jargon_hits") or 0) >= 1:
        warnings.append(f"jargão técnico seco detectado ({styl['dry_jargon_hits']} termo(s))")
    ov = styl.get("title_transcript_overlap")
    if ov is not None and ov < 0.20:
        warnings.append(f"baixa ancoragem factual título↔fala ({ov:.2f}; checar clickbait)")
    if (styl.get("first_cue_start_sec") or 0.0) > 0.6:
        warnings.append(f"silêncio inicial de {styl['first_cue_start_sec']:.2f}s antes da 1ª fala")
    if (styl.get("avg_word_len") or 0.0) >= 4.75:
        warnings.append(f"vocabulário denso/acadêmico (avg_word_len={styl['avg_word_len']:.2f})")

    dur = (rec.get("production") or {}).get("duration_sec") or rec.get("duration_sec")
    return {
        "clip_id": rec.get("clip_id") or rec.get("folder") or "candidate",
        "title": rec["text"]["title"],
        "duration_sec": dur,
        "duration_bucket": duration_bucket(dur),
        "viral_score_0_100": viral_score,
        "tier": tier,
        "raw_score": round(raw_score, 4),
        "top_positive_drivers": [(k, round(v, 4)) for k, v in contribs[:4] if v > 0],
        "top_negative_drivers": [(k, round(v, 4)) for k, v in contribs[-4:][::-1] if v < 0],
        "editorial_warnings": warnings,
    }


def build_candidate_from_args(
    title: str,
    transcript: str,
    caption: str,
    duration_sec: float,
    srt_path: Path | None,
    clip_id: str,
    first_5s_override: str | None = None,
) -> dict[str, Any]:
    parsed = {
        "transcript": transcript,
        "first_3s_text": "",
        "first_5s_text": first_5s_override or "",
        "first_cue_start_sec": None,
        "speech_duration_sec": None,
    }
    if srt_path and srt_path.exists():
        parsed = parse_srt_or_vtt(srt_path.read_text(encoding="utf-8", errors="replace"))
    styl = extract_stylometry(
        title=title,
        caption=caption,
        transcript=parsed["transcript"],
        duration_sec=duration_sec,
        first_3s_text=parsed.get("first_3s_text") or (first_5s_override or ""),
        first_5s_text=parsed.get("first_5s_text") or (first_5s_override or ""),
        first_cue_start_sec=parsed.get("first_cue_start_sec"),
        speech_duration_sec=parsed.get("speech_duration_sec"),
    )
    return {
        "clip_id": clip_id,
        "production": {"duration_sec": duration_sec, "duration_bucket": duration_bucket(duration_sec)},
        "text": {
            "title": title,
            "caption": caption,
            "transcript": parsed["transcript"],
            "first_3s_text": parsed.get("first_3s_text", ""),
            "first_5s_text": parsed.get("first_5s_text", ""),
        },
        "stylometry": styl,
    }


def parse_scouting_markdown(md_path: Path) -> list[dict[str, Any]]:
    """Extrai propostas numeradas (## 1. ..., ## 2. ...) de ARCHIVE-*.md / RECENTES-*.md (somente leitura)."""
    text = md_path.read_text(encoding="utf-8", errors="replace")
    sections = re.split(r"(?m)^##\s+(\d+)\.\s+", text)
    candidates: list[dict[str, Any]] = []
    # sections = [preamble, num1, body1, num2, body2, ...]
    for i in range(1, len(sections) - 1, 2):
        num = sections[i]
        body = sections[i + 1]
        lines = body.splitlines()
        title = lines[0].strip() if lines else f"Proposta {num}"

        dur = 45.0
        m_dur = re.search(r"\*\*(\d+(?:[.,]\d+)?)\s*s\b", body)
        if m_dur:
            dur = float(m_dur.group(1).replace(",", "."))

        def grab_quote(label: str) -> str:
            m = re.search(rf"\*\*{label}:\*\*\s*[“\"]?(.+?)[”\"]?\s*$", body, re.M)
            return m.group(1).strip().strip("“”\"") if m else ""

        abertura = grab_quote("Abertura literal")
        meio = grab_quote("Meio literal")
        fecho = grab_quote("Fecho literal")
        transcript = " ".join(x for x in [abertura, meio, fecho] if x)
        candidates.append(
            build_candidate_from_args(
                title=title,
                transcript=transcript,
                caption=title,
                duration_sec=dur,
                srt_path=None,
                clip_id=f"{md_path.stem}_prop_{num}",
                first_5s_override=abertura,
            )
        )
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description="Pontua e compara candidatos a corte com models/ranker_v1.json.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--folder", type=Path, help="Pasta contendo sample.srt e descricao.txt (somente leitura).")
    parser.add_argument("--jsonl", type=Path, help="Arquivo JSONL com candidatos.")
    parser.add_argument("--scouting-md", type=Path, help="Markdown de propostas do scout (ARCHIVE-*.md / RECENTES-*.md).")
    parser.add_argument("--compare", nargs="+", help="Lista de títulos candidatos para comparar A/B no mesmo corte.")
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--caption", type=str, default="")
    parser.add_argument("--transcript", type=str, default="")
    parser.add_argument("--srt", type=Path)
    parser.add_argument("--duration", type=float, default=45.0)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--log-prediction", action="store_true",
                        help="Registra a predição pré-publicação em data/prediction_log.jsonl para avaliação fechada no auto_improve.py.")
    args = parser.parse_args()

    model = load_model(args.model)
    results: list[dict[str, Any]] = []

    if args.scouting_md:
        for rec in parse_scouting_markdown(args.scouting_md):
            results.append(score_record(rec, model))
    elif args.compare:
        for idx, cand_title in enumerate(args.compare, 1):
            rec = build_candidate_from_args(
                title=cand_title,
                transcript=args.transcript,
                caption=args.caption or cand_title,
                duration_sec=args.duration,
                srt_path=args.srt,
                clip_id=f"variant_{idx}",
            )
            results.append(score_record(rec, model))
    elif args.jsonl:
        for idx, line in enumerate(args.jsonl.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            item = json.loads(line)
            if "stylometry" in item and "text" in item:
                rec = item
            else:
                rec = build_candidate_from_args(
                    title=item.get("title", ""),
                    transcript=item.get("transcript", ""),
                    caption=item.get("caption", ""),
                    duration_sec=float(item.get("duration_sec", 45.0)),
                    srt_path=Path(item["srt_path"]) if item.get("srt_path") else None,
                    clip_id=item.get("clip_id", f"cand_{idx+1}"),
                )
            results.append(score_record(rec, model))
    elif args.folder:
        srt_p = args.folder / "sample.srt"
        desc_p = args.folder / "descricao.txt"
        cap = args.caption or (desc_p.read_text(encoding="utf-8", errors="replace").strip() if desc_p.exists() else "")
        title = args.title or (cap.splitlines()[0][:100] if cap else args.folder.name)
        rec = build_candidate_from_args(title, args.transcript, cap, args.duration, srt_p, args.folder.name)
        results.append(score_record(rec, model))
    else:
        rec = build_candidate_from_args(args.title, args.transcript, args.caption, args.duration, args.srt, "cli_candidate")
        results.append(score_record(rec, model))

    results.sort(key=lambda r: (r["viral_score_0_100"], r["raw_score"]), reverse=True)
    top_results = results[: args.top]

    if args.log_prediction and top_results:
        from datetime import datetime, timedelta, timezone
        log_path = PROJECT_ROOT / "data" / "prediction_log.jsonl"
        ts = datetime.now(timezone(timedelta(hours=-3))).isoformat()
        with open(log_path, "a", encoding="utf-8") as fp:
            for item in top_results:
                fp.write(json.dumps({
                    "logged_at": ts,
                    "model_version": model.get("model_version", "ranker_v1"),
                    "clip_id": item["clip_id"],
                    "title": item["title"],
                    "duration_sec": item["duration_sec"],
                    "duration_bucket": item["duration_bucket"],
                    "viral_score_0_100": item["viral_score_0_100"],
                    "tier": item["tier"],
                    "raw_score": item["raw_score"],
                    "warnings_count": len(item["editorial_warnings"]),
                }, ensure_ascii=False) + "\n")

    print(json.dumps(top_results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
