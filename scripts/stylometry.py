#!/usr/bin/env python3
"""Parser de legendas (SRT/VTT), normalização justa e extrator de estilometria/gancho PT-BR.

Todas as features em extract_stylometry() usam estritamente texto/tempo pré-publicação.
"""

from __future__ import annotations

import html
import math
import re
import statistics
from typing import Any

# Palavras-gatilho e dicionários interpretáveis em PT-BR (sem mágica oculta)
FILLER_STARTS = {
    "entao", "então", "bom", "olha", "veja", "assim", "tipo", "eh", "é", "né",
    "ne", "ta", "tá", "certo", "enfim", "aliás", "alias", "portanto", "pois",
    "e", "mas", "aí", "ai", "gente", "pessoal", "galera", "opa", "fala",
}

FIRST_PERSON_STARTS = {
    "eu", "meu", "minha", "meus", "minhas", "comigo", "tô", "to", "estou",
    "fui", "era", "tenho", "tinha", "acho", "odeio", "amo", "nunca",
}

SECOND_PERSON_WORDS = {
    "voce", "você", "voces", "vocês", "tu", "teu", "tua", "seu", "sua",
    "imagina", "pensa", "olha", "sabia", "sabe", "a gente",
}

CONTRAST_MARKERS = [
    " vs ", " x ", " contra ", " mas ", " porém ", " porem ", " ou ",
    " enquanto ", " só que ", " so que ", " ao invés ", " ao inves ",
    " não é ", " nao e ", " nunca ",
]

EVERYDAY_CONCRETE_TERMS = {
    "casa", "aluguel", "feira", "mercado", "salário", "salario", "dinheiro",
    "conta", "luz", "água", "agua", "comida", "arroz", "feijão", "feijao",
    "ônibus", "onibus", "busão", "busao", "carro", "moto", "avião", "aviao",
    "trabalho", "patrão", "patrao", "chefe", "escala", "férias", "ferias",
    "mãe", "mae", "mainha", "pai", "irmã", "irma", "filho", "esposa", "namorada",
    "escola", "faculdade", "professor", "hospital", "remédio", "remedio", "médico", "medico",
    "futebol", "jogo", "time", "gol", "copa", "bar", "cerveja", "banheiro", "louça", "louca",
    "celular", "internet", "telefone", "almoço", "almoco", "janta", "café", "cafe",
    "favela", "rua", "bairro", "cidade", "pobre", "rico", "trabalhador",
}

POP_CULTURE_TERMS = {
    "fifa", "dragon", "bulma", "kuririn", "goku", "anime", "batman", "marvel",
    "herói", "heroi", "filme", "cinema", "série", "serie", "netflix", "novela",
    "tiktok", "instagram", "youtube", "podcast", "stand-up", "standup", "meme",
    "neymar", "flamengo", "palmeiras", "santos", "corinthians", "sport", "romário", "romario",
    "racionais", "emicida", "kendrick", "cazuza", "caetano", "silvio", "shein", "shopee",
    "gta", "videogame", "game", "k-pop", "kpop", "rap", "samba", "funk", "brega",
    "caverna", "nárnia", "narnia", "velozes", "wick", "creed", "ikki", "ganso",
    "iphone", "musk", "elon", "podpah", "flow",
}

DRY_JARGON_TERMS = {
    "plp", "pec", "arcabouço", "arcabouco", "superávit", "superavit", "déficit", "deficit",
    "primário", "primario", "kandir", "selic", "ipca", "copom", "pib", "ocde",
    "desvinculação", "desvinculacao", "teto de gastos", "ajuste fiscal", "lei complementar",
    "orçamento", "orcamento", "previdenciário", "previdenciario", "macroeconômico", "macroeconomico",
    "neoliberalismo", "pejotização", "pejotizacao", "bpc", "stf", "congresso",
    "emenda", "relator", "plenário", "plenario", "alíquota", "aliquota", "tributário", "tributario",
}

STOPWORDS_PT = {
    "a", "o", "as", "os", "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
    "um", "uma", "uns", "umas", "e", "ou", "que", "se", "por", "para", "pra", "com", "sem",
    "é", "e", "foi", "são", "sao", "ser", "está", "esta", "tá", "ta", "tem", "ter",
    "ao", "aos", "à", "às", "como", "mais", "mas", "não", "nao", "sim", "já", "ja",
    "só", "so", "isso", "isto", "esse", "essa", "aquele", "aquela", "ele", "ela", "eles",
    "elas", "eu", "tu", "nós", "nos", "você", "voce", "me", "te", "lhe", "seu", "sua",
    "meu", "minha", "num", "numa", "pelo", "pela", "muito", "muita", "também", "tambem",
    "aqui", "ali", "lá", "la", "aí", "ai", "então", "entao", "quando", "onde", "porque",
    "porquê", "sobre", "entre", "até", "ate", "vai", "vão", "vao", "era", "eram", "pro",
}

TIME_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{1,3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{1,3})"
)
TAG_RE = re.compile(r"<[^>]+>|\{\\[^}]+\}")
WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:-[A-Za-zÀ-ÖØ-öø-ÿ0-9]+)?")
# Currency/financial regex (v2 tightened: avoids matching adjective "reais" in "pessoas reais" or bare "milhão de km/h")
MONEY_RE = re.compile(
    r"(?:r\$|us\$|\$\s*\d|\b\d+(?:[.,]\d+)?\s*(?:mil\s+|milh[õo]es\s+de\s+|bilh[õo]es\s+de\s+)?(?:reais|d[óo]lares|euros)\b"
    r"|\b(?:milh[ãa]o|milh[õo]es|bilh[ãa]o|bilh[õo]es)\s+de\s+(?:reais|d[óo]lares)\b"
    r"|\b(?:sal[áa]rio\s+m[íi]nimo|imposto\s+de\s+renda|or[çc]amento\s+p[úu]blico)\b)",
    re.I,
)
OPINION_STANCE_RE = re.compile(
    r"\b(?:melhor\s+de\s+tod[oa]s|pior\s+de\s+tod[oa]s|melhor\s+filme|eu\s+prefiro|eu\s+escolho|eu\s+odeio|eu\s+adoro"
    r"|ningu[ée]m\s+gosta|todo\s+mundo\s+(?:acha|diz|fala)|[ée]\s+mentira|[ée]\s+mito|absurdo|hip[óo]crita|farsa"
    r"|verdade\s+inc[ôo]moda|ningu[ée]m\s+admite|eu\s+acho\s+que\s+n[ãa]o|n[ãa]o\s+existe\s+livre\s+mercado)\b",
    re.I,
)
BINARY_DEBATE_RE = re.compile(
    r"(?:\bvs\.?\b|\bversus\b|\bcontra\b|\bou\b[^.!?\n]{1,35}\?|\bpor\s+cima\s+ou\s+por\s+baixo\b|\bprefere\b)",
    re.I,
)
NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
HASHTAG_RE = re.compile(r"#[A-Za-zÀ-ÖØ-öø-ÿ0-9_]+")


def _to_seconds(h: str | None, m: str, s: str, ms: str) -> float:
    hh = int(h) if h else 0
    ms_val = int(ms.ljust(3, "0")[:3])
    return hh * 3600.0 + int(m) * 60.0 + int(s) + ms_val / 1000.0


def clean_subtitle_line(line: str) -> str:
    txt = html.unescape(line)
    txt = TAG_RE.sub("", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def parse_srt_or_vtt(content: str) -> dict[str, Any]:
    """Extrai cues com timestamps de SRT ou WebVTT, removendo duplicatas de roll-up do YouTube."""
    lines = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    raw_cues: list[tuple[float, float, str]] = []
    i = 0
    n = len(lines)
    while i < n:
        m = TIME_RE.search(lines[i])
        if m:
            start = _to_seconds(m.group(1), m.group(2), m.group(3), m.group(4))
            end = _to_seconds(m.group(5), m.group(6), m.group(7), m.group(8))
            i += 1
            text_lines: list[str] = []
            while i < n and lines[i].strip() != "":
                cleaned = clean_subtitle_line(lines[i])
                if cleaned and not cleaned.startswith("NOTE ") and not cleaned.startswith("WEBVTT"):
                    text_lines.append(cleaned)
                i += 1
            cue_text = " ".join(text_lines).strip()
            if cue_text:
                raw_cues.append((start, end, cue_text))
        else:
            i += 1

    # Deduplicação de roll-up típica de auto-subs WebVTT do YouTube
    dedup_cues: list[tuple[float, float, str]] = []
    prev_text = ""
    for start, end, txt in raw_cues:
        if txt == prev_text:
            if dedup_cues:
                ps, pe, pt = dedup_cues[-1]
                dedup_cues[-1] = (ps, max(pe, end), pt)
            continue
        # Se o cue atual começa com o texto anterior completo, guarda só o sufixo novo
        if prev_text and txt.startswith(prev_text) and len(txt) > len(prev_text) + 1:
            delta = txt[len(prev_text):].strip()
            if delta:
                dedup_cues.append((start, end, delta))
            prev_text = txt
            continue
        # Se o cue anterior terminou com o início do atual (overlap de linhas no VTT)
        if prev_text:
            prev_lines = prev_text.split()
            curr_lines = txt.split()
            overlap = 0
            max_ov = min(len(prev_lines), len(curr_lines), 12)
            for k in range(max_ov, 1, -1):
                if prev_lines[-k:] == curr_lines[:k]:
                    overlap = k
                    break
            if overlap > 0:
                delta = " ".join(curr_lines[overlap:]).strip()
                if delta:
                    dedup_cues.append((start, end, delta))
                prev_text = txt
                continue
        dedup_cues.append((start, end, txt))
        prev_text = txt

    if not dedup_cues:
        return {
            "transcript": "",
            "first_3s_text": "",
            "first_5s_text": "",
            "srt_cues_count": 0,
            "first_cue_start_sec": None,
            "speech_duration_sec": 0.0,
        }

    transcript = re.sub(r"\s+", " ", " ".join(t for _, _, t in dedup_cues)).strip()
    first_3s = re.sub(r"\s+", " ", " ".join(t for s, _, t in dedup_cues if s <= 3.0)).strip()
    first_5s = re.sub(r"\s+", " ", " ".join(t for s, _, t in dedup_cues if s <= 5.0)).strip()
    # Fallback se primeiro cue começar depois de 3s
    if not first_3s and dedup_cues:
        first_3s = dedup_cues[0][2]
    if not first_5s and dedup_cues:
        first_5s = dedup_cues[0][2]

    # União de intervalos para speech_duration_sec sem dupla contagem
    intervals = sorted((max(0.0, s), max(s, e)) for s, e, _ in raw_cues)
    merged: list[list[float]] = []
    for s, e in intervals:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    speech_dur = sum(e - s for s, e in merged)

    return {
        "transcript": transcript,
        "first_3s_text": first_3s,
        "first_5s_text": first_5s,
        "srt_cues_count": len(dedup_cues),
        "first_cue_start_sec": round(dedup_cues[0][0], 3),
        "speech_duration_sec": round(speech_dur, 2),
    }


def duration_bucket(duration_sec: float | None) -> str:
    if duration_sec is None or duration_sec <= 0:
        return "unknown"
    if duration_sec < 35.0:
        return "lt_35s"
    if duration_sec < 60.0:
        return "35s_59s"
    if duration_sec <= 90.0:
        return "60s_90s"
    return "gt_90s"


def age_bucket(age_hours: float | None) -> str:
    if age_hours is None or age_hours < 0:
        return "unknown"
    if age_hours < 12.0:
        return "lt_12h"
    if age_hours < 36.0:
        return "12h_36h"
    if age_hours < 168.0:
        return "36h_7d"
    if age_hours < 720.0:
        return "7d_30d"
    return "gt_30d"


def views_per_day_adj(views: float | int | None, age_hours: float | None, alpha: float = 0.65) -> float | None:
    if views is None or age_hours is None or views < 0:
        return None
    eff_days = max(age_hours, 2.0) / 24.0
    return round(float(views) / (eff_days ** alpha), 2)


def extract_hashtags(text: str | None) -> list[str]:
    if not text:
        return []
    seen: list[str] = []
    for tag in HASHTAG_RE.findall(text):
        low = tag.lower()
        if low not in seen:
            seen.append(low)
    return seen


def _words(text: str) -> list[str]:
    return WORD_RE.findall(text or "")


def _content_words(text: str) -> set[str]:
    return {w.lower() for w in _words(text) if len(w) >= 3 and w.lower() not in STOPWORDS_PT}


def extract_stylometry(
    title: str | None,
    caption: str | None,
    transcript: str | None,
    duration_sec: float | None,
    first_3s_text: str | None = None,
    first_5s_text: str | None = None,
    first_cue_start_sec: float | None = None,
    speech_duration_sec: float | None = None,
) -> dict[str, Any]:
    """Extrai vetor unificado de estilometria/gancho a partir de inputs pré-publicação."""
    title_s = (title or "").strip()
    caption_s = (caption or "").strip()
    trans_s = (transcript or "").strip()
    f3 = (first_3s_text or "").strip()
    f5 = (first_5s_text or "").strip()

    t_words = _words(trans_s)
    t_lower = [w.lower() for w in t_words]
    f3_words = _words(f3) if f3 else t_words[:8]
    f5_words = _words(f5) if f5 else t_words[:14]
    f5_str = f5 if f5 else " ".join(f5_words)
    f5_low = f5_str.lower()

    title_words = _words(title_s)
    title_low = f" {title_s.lower()} "

    # Fração de letras maiúsculas no título
    alpha_chars = [c for c in title_s if c.isalpha()]
    upper_chars = [c for c in alpha_chars if c.isupper()]
    title_all_caps_ratio = round(len(upper_chars) / len(alpha_chars), 3) if alpha_chars else 0.0

    # Início da fala
    first_tok = f3_words[0].lower() if f3_words else ""
    first_3_toks = [w.lower() for w in f3_words[:3]]
    starts_with_filler = first_tok in FILLER_STARTS
    starts_with_first_person = first_tok in FIRST_PERSON_STARTS
    starts_with_second_person = any(w in SECOND_PERSON_WORDS for w in first_3_toks) or ("a gente" in f5_low[:40])

    # Pergunta e citação direta
    starts_with_question = ("?" in (f3 or f5_str[:60])) or bool(
        re.match(r"^(por que|porquê|como|qual|quem|quando|onde|será|sera|tu |você |voce |já |ja )", f5_low)
    )
    has_question_first_5s = "?" in f5_str
    has_direct_quote_title = ('"' in title_s) or ("“" in title_s) or ("'" in title_s and title_s.count("'") >= 2)
    has_direct_quote_hook = bool(
        re.search(r"\b(falei|disse|falou|perguntei|perguntou|respondi|respondeu|chegou pra mim)\b", f5_low)
        or '"' in f5_str
        or "“" in f5_str
    )

    # Números, dinheiro, concretude, pop culture, jargão seco
    full_low = f"{title_s} {trans_s}".lower()
    full_word_set = set(t_lower) | {w.lower() for w in title_words}

    has_number_first_5s = bool(NUM_RE.search(f5_str))
    has_money_ref = bool(MONEY_RE.search(full_low))
    everyday_hits = sum(1 for term in EVERYDAY_CONCRETE_TERMS if term in full_word_set)
    pop_hits = sum(1 for term in POP_CULTURE_TERMS if term in full_word_set)
    jargon_hits = sum(1 for term in DRY_JARGON_TERMS if (term in full_word_set if " " not in term else term in full_low))
    opinion_stance_hits = len(OPINION_STANCE_RE.findall(full_low))
    binary_debate_marker = bool(BINARY_DEBATE_RE.search(f"{title_s} {f5_str}"))
    title_has_q = "?" in title_s
    title_has_contrast = any(m in title_low for m in CONTRAST_MARKERS)
    comment_spark_proxy = (
        opinion_stance_hits
        + (1 if binary_debate_marker else 0)
        + (1 if title_has_q else 0)
        + (1 if title_has_contrast else 0)
    )

    # Ritmo e densidade verbal
    word_count = len(t_words)
    dur = float(duration_sec) if (duration_sec and duration_sec > 0) else None
    words_per_sec = round(word_count / dur, 3) if (dur and word_count > 0) else None
    avg_word_len = round(sum(len(w) for w in t_words) / word_count, 3) if word_count else None
    lexical_ttr = round(len(set(t_lower)) / word_count, 3) if word_count else None

    # Sentenças (aproximação por pontuação quando disponível)
    sents = [s.strip() for s in re.split(r"[.!?]+", trans_s) if len(_words(s)) >= 2]
    sentence_count = len(sents)
    avg_words_per_sentence = round(word_count / sentence_count, 2) if sentence_count else None

    speech_density_ratio = None
    if dur and speech_duration_sec is not None and speech_duration_sec >= 0:
        speech_density_ratio = round(min(1.0, speech_duration_sec / dur), 3)

    # Sobreposição lexical título <-> transcrição (ancoragem anti-clickbait)
    t_cw = _content_words(title_s)
    tr_cw = _content_words(trans_s)
    if t_cw and tr_cw:
        title_transcript_overlap = round(len(t_cw & tr_cw) / len(t_cw), 3)
    else:
        title_transcript_overlap = None

    hashtags = extract_hashtags(caption_s) or extract_hashtags(title_s)

    return {
        "has_transcript": word_count > 0,
        "word_count": word_count,
        "words_per_sec": words_per_sec,
        "avg_word_len": avg_word_len,
        "lexical_diversity_ttr": lexical_ttr,
        "sentence_count": sentence_count,
        "avg_words_per_sentence": avg_words_per_sentence,
        "question_count": trans_s.count("?"),
        "exclamation_count": trans_s.count("!"),
        "first_3s_word_count": len(f3_words),
        "first_5s_word_count": len(f5_words),
        "first_cue_start_sec": first_cue_start_sec,
        "speech_density_ratio": speech_density_ratio,
        "starts_with_filler": starts_with_filler,
        "starts_with_question": starts_with_question,
        "has_question_first_5s": has_question_first_5s,
        "has_direct_quote_title": has_direct_quote_title,
        "has_direct_quote_hook": has_direct_quote_hook,
        "starts_with_first_person": starts_with_first_person,
        "starts_with_second_person": starts_with_second_person,
        "has_number_first_5s": has_number_first_5s,
        "has_money_ref": has_money_ref,
        "everyday_concrete_hits": everyday_hits,
        "pop_culture_hits": pop_hits,
        "dry_jargon_hits": jargon_hits,
        "title_word_count": len(title_words),
        "title_char_len": len(title_s),
        "title_all_caps_ratio": title_all_caps_ratio,
        "title_has_question": title_has_q,
        "title_has_contrast_marker": title_has_contrast,
        "opinion_stance_hits": opinion_stance_hits,
        "binary_debate_marker": binary_debate_marker,
        "comment_spark_proxy": comment_spark_proxy,
        "title_transcript_overlap": title_transcript_overlap,
        "caption_char_len": len(caption_s),
        "hashtag_count": len(hashtags),
    }


def compute_robust_z_by_bucket(values_by_id: dict[str, tuple[str, float]]) -> dict[str, dict[str, float]]:
    """Calcula z-score robusto (mediana/MAD) e percentil dentro de cada duration_bucket."""
    buckets: dict[str, list[tuple[str, float]]] = {}
    for cid, (bkt, val) in values_by_id.items():
        buckets.setdefault(bkt, []).append((cid, val))

    out: dict[str, dict[str, float]] = {}
    for bkt, items in buckets.items():
        vals = sorted(v for _, v in items)
        n = len(vals)
        med = statistics.median(vals)
        mad = statistics.median([abs(v - med) for v in vals])
        scale = 1.4826 * mad
        if scale < 1e-6:
            scale = statistics.stdev(vals) if n >= 2 else 1.0
        # Piso de escala em log1p para evitar z-scores explosivos em buckets com poucos itens ou MAD ~0
        scale = max(scale, 0.5)
        for cid, v in items:
            rank = sum(1 for x in vals if x <= v)
            pct = round(rank / n, 4) if n else 0.0
            z = round((v - med) / scale, 4)
            out[cid] = {
                "log_views_z_in_bucket": z,
                "bucket_percentile": pct,
                "bucket_n": n,
                "bucket_median_log": round(med, 4),
            }
    return out
