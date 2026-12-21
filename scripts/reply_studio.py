#!/usr/bin/env python3
"""Prism Reply 1.0 — local, grounded, ultra-natural PT-BR comment reply drafts (zero cloud tokens).

Pipeline (Phase 1, no fine-tuning):
  1. Triage / daily queue (`--queue`): picks 3–5 reply-worthy comments/day (questions & constructive
     criticism first), skips noise / insults / own comments / already-answered threads, enforces
     caps (<=5/day, <=2/video, 1/thread) and randomizes each newly reached clip into
     `treated` | `control_holdout` (control clips are never replied to).
  2. Generation: a local LLM (default Ollama `qwen2.5:3b`; optional `--backend transformers` with the
     lab's frozen `Qwen/Qwen3-4B-Instruct-2507` in `.venv`) writes N drafts per style
     (`concrete_question`, `clip_detail_hook`, `light_banter`), prompted with the most relevant
     transcript excerpt + synthetic seed few-shots + optional local style anchors (`data/reply_style_anchors.json`,
     gitignored, from `analyze_comments.py`): creator replies first, calm liked viewer-to-viewer replies as fallback.
  3. Light naturalizer (deterministic): strips quotes / labels / hashtags, swaps dashes for commas,
     drops the trailing period and lowercases the sentence start when it is not a proper noun.
  4. Hard gates (auto-reject, regenerate up to `--rounds`): 20–140 chars, <=2 sentences, PT-BR AI-cliché
     blocklist, formal connectives, em/en dashes & semicolons, emoji/hashtag/mention/URL limits,
     persona boundary (never speak as the clip's speaker), aggression/lecturing, mocking laughter on
     criticism, invented numbers / names / quotes / timecodes vs. the transcript, transcript overlap
     for `clip_detail_hook`, parroting the comment, and near-duplicates of our recent replies.
  5. Heuristic Best-of-N pick per style (placeholder for the future learned Reply Ranker). All
     candidates + rejections are saved to `reply_drafts` (the training pairs for that ranker).

Outputs JSON for a human-reviewed draft mode; this script never posts anything itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from comments_db import (
    CLIP_DB_PATH,
    COMMENTS_DB_PATH,
    DATA_DIR,
    DEFAULT_DAILY_CAP,
    DEFAULT_PER_VIDEO_CAP,
    EMOJI_RE,
    TOXIC_RE,
    REPLY_MODEL_VERSION,
    REPLY_STYLES,
    assign_clip,
    cap_status,
    classify_comment,
    connect,
    connect_clip_db,
    fold,
    iso,
    norm_text,
    parse_ts,
    utc_now,
)
from stylometry import parse_srt_or_vtt

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_LLM = "gemma2:9b"
DEFAULT_HF_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
ANCHORS_PATH = DATA_DIR / "reply_style_anchors.json"
OWN_JSONL = DATA_DIR / "own_channel.jsonl"
RANKER_PATH = DATA_DIR.parent / "models" / "reply_ranker.json"

MIN_CHARS, MAX_CHARS = 20, 140

STYLE_GUIDE = {
    "concrete_question": (
        "uma pergunta curta, esperta e específica sobre a premissa ou o ponto exato do comentário conectada ao "
        "que acontece no corte (devolve a bola pra pessoa explicar a lógica dela). curiosidade real, zero "
        "sermão, zero pergunta genérica tipo 'onde ele fala isso?'"
    ),
    "clip_detail_hook": (
        "aponta um detalhe concreto que está de fato no trecho do corte e que conversa direto com o comentário, "
        "de um jeito que dá vontade de rever ou responder. sem dar aula, sem resumir o vídeo, sem inventar nada"
    ),
    "light_banter": (
        "resposta leve, esperta e natural de quem cuida da página trocando ideia no celular — pode entrar numa "
        "piada ou trocadilho de leve, sem deboche pesado e sem ofender quem fala no vídeo. se o comentário for "
        "crítica séria, nada de risada"
    ),
    "community_handoff": (
        "o trecho e a descrição NÃO respondem essa pergunta, então não invente nada: devolve a pergunta pra "
        "comunidade de um jeito simpático (tipo 'alguém aí de perto sabe ...?'), puxando quem sabe pra responder"
    ),
}
# Category-specific steering appended to the prompt (what a good reply does for each comment type).
CATEGORY_HINT = {
    "provocation": (
        "o comentário é provocação/ironia (ex: apontando suposta contradição ou alfinetada): zero sermão, zero "
        "agressividade, zero defender político. devolva uma pergunta curta e calma que mire na premissa "
        "específica do comentário usando o contexto do corte (ou um comentário leve sobre a ironia)"
    ),
    "side_taking_debate": (
        "o comentário toma lado num debate cotidiano/leve: entre na conversa de leve puxando o outro lado ou "
        "perguntando o porquê, de um jeito que faça mais gente responder"
    ),
    "question": (
        "o comentário é uma pergunta: responda só se o trecho/descrição tiver a resposta; se não tiver, "
        "não chute nem diga 'não tem X', passe a bola pra comunidade"
    ),
    "praise": (
        "o comentário é apoio/elogio/slogan: não concorde nem tome lado, faça uma pergunta aberta e específica "
        "que convide a pessoa a explicar o que ela quis dizer, sem se intrometer na vida pessoal dela"
    ),
    "opinion": (
        "o comentário é uma opinião: não concorde nem discorde, responda ao detalhe exato que a pessoa trouxe "
        "convidando a desenvolver a ideia"
    ),
    "criticism": (
        "o comentário é crítica: calma total, pergunte sobre o ponto específico da crítica ou aponte o que o "
        "corte de fato fala, sem rebater com raiva"
    ),
    "humor": (
        "o comentário é brincadeira/trocadilho/piada: entre na brincadeira de leve em 1 frase curta, NÃO faça "
        "interrogatório sério nem pergunte 'onde ele fala isso?'"
    ),
}
# Default styles routed per comment category (only used when caller requests full default REPLY_STYLES).
CATEGORY_STYLES: dict[str, tuple[str, ...]] = {
    "provocation": ("concrete_question", "light_banter", "clip_detail_hook"),
    "side_taking_debate": ("light_banter", "concrete_question", "clip_detail_hook"),
    "criticism": ("concrete_question", "clip_detail_hook"),
    "question": ("clip_detail_hook", "community_handoff", "concrete_question"),
    "humor": ("light_banter", "clip_detail_hook"),
    "praise": ("concrete_question", "light_banter"),
    "opinion": ("concrete_question", "light_banter", "clip_detail_hook"),
}
# Page/discourse vocabulary a declarative reply may use without it being a factual claim about the world.
META_VOCAB = set(
    "corte cortes video videos trecho parte partes final comeco inicio debate conversa conversas comentario "
    "comentarios pergunta perguntas resposta respostas assunto tema temas galera pessoal alguem sabe sabia acha "
    "achou acham curioso curiosa legal massa demais melhor pior bom boa otimo rende rendeu puxa puxou assistir "
    "assisti assistiu rever repara detalhe detalhes exemplo link descricao fonte completo completa inteiro inteira "
    "episodio programa canal pagina verdade serio juro ainda logo depois antes faltou ficou fala falou falando "
    "disse diz mostra mostrou explica explicou cita citou chega entende entendi entender visao opiniao lado lados "
    "sentido pena risada olha pensa pensando gostei curti curtiu pegou pega tipo coisa coisas saber quer queria "
    "pode poderia seria vale foco focou ponto pontos ideia ideias falar comenta comentou mesmo mesma certeza "
    "nessa nesse desse dessa disso nisso aquela aquele sobre outra outro outras outros".split()
)
POLITICAL_RE = re.compile(
    r"\b(lula|bolsonaro|haddad|moro|dilma|temer|trump|ciro|boulos|tarcisio|marina|pt|psol|pl|mdb|psdb|governo|"
    r"presidente|esquerda|direita|comunis\w*|capitalis\w*|socialis\w*|fascis\w*|partido\w*|deputad\w*|senador\w*|"
    r"stf|ministr\w*|prefeit\w*|governador\w*|candidat\w*|eleic\w*|eleit\w*|petista\w*|bolsonarista\w*|"
    r"liberal\w*|conservador\w*|progressista\w*|politic\w*)\b"
)
FIRST_PLURAL_RE = re.compile(r"\b(a gente|nós|noss[oa]s?|conosco)\b")
COMMUNITY_RE = re.compile(r"\b(algu[eé]m|quem a[ií]|galera|pessoal|gente a[ií]|voc[eê]s)\b")

# Synthetic seed few-shots (topic-neutral, written for this repo; NOT real comments). Real anchors are local-only.
SEED_FEWSHOTS: dict[str, list[tuple[str, str]]] = {
    "concrete_question": [
        ("ah mas o cara acha que todo restaurante é caro", "mas ele falou de todos ou só dos de shopping?"),
        ("esse cara pagando de humilde só porque pega ônibus kkk", "pagar de humilde por pegar ônibus?"),
        ("faltou falar do outro lado da história", "qual ponto você acha que ficou faltando nessa conta?"),
        ("esses números aí não fazem sentido nenhum", "qual dado ali te pareceu fora da realidade?"),
    ],
    "clip_detail_hook": [
        ("ele não explica de onde vem o dinheiro", "ele chega nisso no final, quando fala dos planos mais baratos"),
        ("resumindo: a culpa é só do prefeito", "no corte ele até separa as duas coisas, a fila e o orçamento"),
        ("cadê a fonte disso?", "a conversa inteira tá linkada na descrição, esse trecho vem logo depois da pergunta sobre a fila"),
        ("ele tá exagerando demais", "repara que ele usa o exemplo da consulta, não fala da saúde inteira"),
    ],
    "community_handoff": [
        ("onde compra esse livro?", "alguém aí já achou esse livro pra vender?"),
        ("qual o nome da música do fundo?", "alguém aí reconheceu a música?"),
        ("ele atende em qual bairro?", "quem aí é da região sabe responder?"),
    ],
    "light_banter": [
        ("kkkkk a cara dele no final", "a reação no final entregou tudo kkk"),
        ("assisti três vezes", "na terceira dá pra pegar o detalhe do começo"),
        ("arroz vai por cima do feijão e pronto", "essa briga aí nunca termina em paz kkk"),
        ("finalmente alguém falando disso", "né? esse assunto sempre rende comentário bom aqui"),
    ],
}

# PT-BR "AI voice" & formal-register blocklist (accent-insensitive substring match on folded text).
AI_CLICHES = (
    "otimo ponto", "excelente ponto", "bom ponto", "excelente reflexao", "otima reflexao", "excelente pergunta",
    "otima pergunta", "boa pergunta", "excelente observacao", "otima observacao", "ponto interessante",
    "reflexao interessante", "perspectiva interessante", "observacao interessante", "vale lembrar",
    "vale ressaltar", "vale destacar", "vale mencionar", "de fato", "sem duvida", "sem sombra de duvida",
    "e importante", "e fundamental", "e essencial", "e crucial", "crucial", "primordial", "nesse sentido",
    "neste sentido", "alem disso", "em suma", "em resumo", "por outro lado", "no entanto", "contudo",
    "todavia", "portanto", "dessa forma", "desta forma", "obrigado pelo comentario", "obrigada pelo comentario",
    "agradeco", "agradecemos", "que bom que", "fico feliz", "ficamos felizes", "entendo seu ponto",
    "entendo sua", "compreendo", "concordo plenamente", "concordo totalmente", "espero ter ajudado",
    "fique a vontade", "nao hesite", "convido voce", "convidamos", "debate saudavel", "enriquecedor",
    "certamente", "absolutamente", "prezado", "caro seguidor", "querido seguidor", "em primeiro lugar",
    "vamos refletir", "mergulhar", "jornada", "como modelo de linguagem", "como ia", "assistente virtual",
    "excelente comentario", "otimo comentario", "parabens pelo comentario", "interessante notar",
    "e interessante", "convem", "ademais", "outrossim", "nao obstante", "a saber",
)
AGGRESSION = (
    "burro", "idiota", "ignorante", "imbecil", "lacrou", "mimimi", "chora mais", "se informe", "vai estudar",
    "estuda mais", "pesquisa antes", "aprende a ler", "interpretacao de texto", "voce nao entendeu nada",
    "voce precisa", "voce deveria", "deixa de ser", "cala a boca", "lixo", "otario", "vergonha alheia",
    "babaca", "patetico", "ridiculo",
)
SPEAKER_INSULT_RE = re.compile(r"\b(meio\s+)?(tol[oa]|babaca|bob[oa]|besta|ridicul[oa]|patetic[oa]|palhac[oa])\b")
GENERIC_TEMPLATE_RE = re.compile(
    r"(^(onde|em que parte|em qual parte)\s+(ele|ela)\s+(fala|diz|falou|disse)\s+isso\b|"
    r"^qual parte do video voce (acha que faltou|esta se referindo|gostou mais)\b|"
    r"^qual (lado|parte) voce acha que (ficou de fora|faltou)\b|"
    r"^qual numero voce acha que nao bate\b|"
    r"^como voce chegou a (essa )?conclusao\b|"
    r"^qual ponto especifico voce (quer discutir|discorda)\b)"
)
ABSENCE_CLAIM_RE = re.compile(r"\b(nao tem|nunca teve|so tem)\s+([\wà-öø-ÿ]{3,})")
PERSONA_RE = re.compile(
    r"\b(eu (disse|falei|expliquei|defendo|defendi|quis dizer|argumentei|mencionei|afirmei|acredito que)|"
    r"(meu|minha) (argumento|fala|posicao|ponto|video|live|podcast|entrevista|palestra)|"
    r"como (eu )?(disse|falei) no video|no meu (video|corte))\b"
)
URL_RE = re.compile(r"(https?://|www\.|\.com\b|\.br\b)")
TIMECODE_RE = re.compile(r"\b\d{1,2}:\d{2}\b|\bminuto \d+|\b\d+ ?(min|seg)\b")
DIGIT_RE = re.compile(r"\d+(?:[.,]\d+)?")
QUOTE_RE = re.compile(r"[\"“”']([^\"“”']{3,})[\"“”']")
ATTRIBUTION_RE = re.compile(
    r"\b(?:ele|ela|o cara|o convidado)\s+(?:até\s+|ate\s+|só\s+|so\s+)?(?:fala|falou|diz|disse|cita|citou|explica|"
    r"explicou|mostra|mostrou|comenta|comentou|menciona|mencionou|chama|chamou|defende|defendeu|critica|criticou|"
    r"usa|usou|compara|comparou|separa|separou|expõe|expoe|expôs|expos|aponta|apontou|lembra|lembrou|conta|"
    r"contou|argumenta|argumentou|coloca|colocou|foca|focou|liga|ligou|relaciona|relacionou|destaca|destacou)\b"
    r"([^.!?,;]*)"
)
INTERROGATIVE_RE = re.compile(r"^(onde|aonde|qual|quais|em que|que parte|que trecho|quando|será|sera|cadê|cade|em qual)\b")
CATEGORY_STYLE_PRIOR = {
    "provocation": {"concrete_question": 0.30, "light_banter": 0.15, "clip_detail_hook": 0.05},
    "side_taking_debate": {"light_banter": 0.25, "concrete_question": 0.20, "clip_detail_hook": 0.0},
    "criticism": {"concrete_question": 0.30, "clip_detail_hook": 0.15, "light_banter": -0.20},
    "question": {"clip_detail_hook": 0.30, "community_handoff": 0.25, "concrete_question": -0.20, "light_banter": -0.10},
    "opinion": {"concrete_question": 0.20, "light_banter": 0.15, "clip_detail_hook": 0.0},
    "humor": {"light_banter": 0.35, "clip_detail_hook": 0.0, "concrete_question": -0.20},
    "praise": {"concrete_question": 0.25, "light_banter": 0.15, "clip_detail_hook": -0.20},
}
HANDOFF_CATEGORIES = {"question"}  # community_handoff is only generated for viewer questions
STOPWORDS = set(
    "a o os as um uma uns umas de da do das dos em na no nas nos por pra pro para com sem que se e é ou mas "
    "não nao sim ele ela eles elas isso esse essa este esta aquilo aqui ali la lá tem ter tá ta foi ser era "
    "como mais menos muito pouco quando onde qual quais quem porque pq por que sobre até ate também tambem "
    "então entao já ja só so todo toda tudo nada cara gente você voce vc seu sua dele dela fala falou vídeo "
    "video corte parte coisa assim bem mesmo ainda depois antes agora sempre nunca acho acha ficou".split()
)


# ---------------------------------------------------------------------------
# Context helpers
# ---------------------------------------------------------------------------

def load_clip_context(clip_id: str | None, transcript_file: Path | None = None, title: str = "",
                      transcript: str = "", caption: str = "") -> dict[str, str]:
    if transcript_file and transcript_file.exists():
        raw = transcript_file.read_text(encoding="utf-8", errors="replace")
        if transcript_file.suffix.lower() in (".srt", ".vtt"):
            transcript = parse_srt_or_vtt(raw)["transcript"] or transcript
        else:
            transcript = raw.strip()
    if clip_id and (not transcript or not title) and OWN_JSONL.exists():
        for line in OWN_JSONL.read_text(encoding="utf-8").splitlines():
            if not line.strip() or clip_id not in line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("clip_id") == clip_id:
                txt = rec.get("text") or {}
                transcript = transcript or (txt.get("transcript") or "")
                title = title or (txt.get("title") or "")
                caption = caption or (txt.get("caption") or "")
                break
    return {"transcript": transcript or "", "title": title or "", "caption": caption or ""}


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", fold(text)) if len(w) >= 4 and w not in STOPWORDS}


def relevant_excerpt(transcript: str, comment: str, max_chars: int = 1100) -> str:
    """Opening of the clip + the transcript window most lexically related to the comment."""
    if len(transcript) <= max_chars:
        return transcript
    sents = re.split(r"(?<=[.!?])\s+", transcript)
    cw = content_words(comment)
    best_i, best_s = 0, -1.0
    for i, s in enumerate(sents):
        score = len(content_words(s) & cw)
        if score > best_s:
            best_i, best_s = i, score
    head = transcript[:280]
    window: list[str] = []
    j = max(0, best_i - 2)
    while j < len(sents) and sum(len(x) for x in window) < max_chars - len(head) - 20:
        window.append(sents[j])
        j += 1
    body = " ".join(window)
    return head if body and body in head else f"{head} [...] {body}"


def load_anchors(path: Path = ANCHORS_PATH) -> dict[str, list[dict[str, Any]]]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for a in data.get("anchors", []):
        out.setdefault(a.get("style", "clip_detail_hook"), []).append(a)
    return out


# ---------------------------------------------------------------------------
# Naturalizer + gates + heuristic score
# ---------------------------------------------------------------------------

STARTERS = set(
    "acho ali aliás alias bem boa cara certo como concorda curioso cê ce depois discorda e é ela ele eles "
    "então entao esse essa exato faltou faz fala gente hmm isso já ja juro justamente mano mas mesmo na nao "
    "não né ne nem no nossa o a olha onde os as pior poxa pois porque qual quais quem rapaz repara sério "
    "serio sim só so também tambem tem tipo ué uai uma um verdade vc você voce vish hein aqui esse esses".split()
)


def _common_lower(sources_text: str) -> set[str]:
    words = {fold(w) for w in re.findall(r"\b[a-zà-öø-ÿ][\wà-öø-ÿ]*\b", sources_text or "")}
    return words | {fold(w) for w in STOPWORDS} | {fold(w) for w in STARTERS}


def _proper_nouns(text: str, common: set[str]) -> set[str]:
    """Capitalized tokens / acronyms that are not ordinary lowercase vocabulary."""
    out = set()
    for m in re.finditer(r"\b([A-ZÀ-Ö][a-zà-öø-ÿ]{2,}|[A-Z]{2,6})\b", text or ""):
        w = m.group(1)
        if w.isupper() or fold(w) not in common:
            out.add(fold(w))
    return out


def naturalize(text: str, sources_text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"^(resposta|reply|r)\s*\d*\s*[:\-]\s*", "", t, flags=re.I)
    t = t.strip()
    for q_open, q_close in (('"', '"'), ("“", "”"), ("'", "'"), ("«", "»")):
        if len(t) > 2 and t.startswith(q_open) and t.endswith(q_close):
            t = t[1:-1].strip()
    t = re.sub(r"#\w+", "", t)
    t = re.sub(r"^@\S+\s*", "", t)
    t = re.sub(r"\s*[—–]\s*", ", ", t)
    t = re.sub(r"!{2,}", "!", t)
    t = re.sub(r"\s+", " ", t).strip(" ,")
    if t.endswith(".") and not t.endswith(".."):
        t = t[:-1].rstrip()
    common = _common_lower(sources_text)

    def _lower_start(m: re.Match[str]) -> str:
        word = m.group(2)
        if (word.isupper() and len(word) > 1) or fold(word) not in common:
            return m.group(0)  # acronym or possible proper noun: keep (and let the gate verify it)
        return m.group(1) + word[0].lower() + word[1:]

    return re.sub(r"(^|[.!?]\s+)([A-ZÀ-Ö][\wà-öø-ÿ]*)", _lower_start, t)


def is_laugh_token(w: str) -> bool:
    w = fold(w)
    return bool(
        re.fullmatch(r"k{3,}", w)
        or (len(w) >= 4 and set(w) <= {"h", "a", "u", "s"} and "ha" in w or re.fullmatch(r"(rs){2,}", w))
        or re.fullmatch(r"(ksk|kks|aush|asua|hsua)\w*", w)
    )


DETERMINERS = {"a", "o", "as", "os", "um", "uma", "uns", "umas", "da", "do", "das", "dos", "de", "na", "no",
               "nas", "nos", "ao", "aos", "à", "às", "pela", "pelo", "essa", "esse", "sua", "seu"}
CONTRACTIONS = {"ao", "aos", "à", "às", "do", "da", "dos", "das", "no", "na", "nos", "nas", "pelo", "pela"}


def noun_collage(text: str, transcript: str) -> str | None:
    """Deterministic fluency backstop: 'ao trabalho classe' = contraction + two transcript nouns glued together.

    Flags `<contraction> W1 W2` when both words occur in the transcript as nouns (right after a determiner),
    the bigram itself never occurs there, and W2 is never used after a non-determiner (i.e. not adjective-like).
    """
    toks = re.findall(r"[\wà-öø-ÿ]+", (transcript or "").lower())
    if not toks:
        return None
    after_det: set[str] = set()
    after_other: set[str] = set()
    bigrams = set(zip(toks, toks[1:]))
    for prev, w in zip(toks, toks[1:]):
        (after_det if prev in DETERMINERS else after_other).add(w)
    words = re.findall(r"[\wà-öø-ÿ]+", text.lower())
    for a, w1, w2 in zip(words, words[1:], words[2:]):
        if a in CONTRACTIONS and len(w1) >= 4 and len(w2) >= 4 and (w1, w2) not in bigrams \
                and w1 in after_det and w2 in after_det and w2 not in after_other:
            return f"{w1} {w2}"
    return None


def sentence_count(text: str) -> int:
    return len([s for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()])


def jaccard(a: str, b: str) -> float:
    sa, sb = set(re.findall(r"\w+", fold(a))), set(re.findall(r"\w+", fold(b)))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def gate_reply(
    text: str,
    style: str,
    transcript: str,
    title: str,
    comment: str,
    target_category: str | None = None,
    recent_replies: list[str] | None = None,
    caption: str = "",
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    t = text.strip()
    f = fold(t)
    n = len(t)
    if n < MIN_CHARS:
        reasons.append(f"too_short:{n}")
    if n > MAX_CHARS:
        reasons.append(f"too_long:{n}")
    if sentence_count(t) > 2:
        reasons.append("more_than_2_sentences")
    hits = [c for c in AI_CLICHES if re.search(rf"(^|\W){re.escape(c)}(\W|$)", f)]
    if hits:
        reasons.append(f"ai_cliche:{hits[0]}")
    if re.search(r"[—–;]", t):
        reasons.append("formal_punctuation_dash_or_semicolon")
    if t.count("!") > 1:
        reasons.append("excessive_exclamation")
    if len(EMOJI_RE.findall(t)) > 1:
        reasons.append("too_many_emojis")
    if "#" in t or re.search(r"(^|\s)@\w", t):
        reasons.append("hashtag_or_mention")
    if URL_RE.search(f):
        reasons.append("url")
    if PERSONA_RE.search(f):
        reasons.append("persona_speaks_as_speaker")
    agg = [a for a in AGGRESSION if re.search(rf"(^|\W){re.escape(a)}(\W|$)", f)]
    if agg:
        reasons.append(f"aggressive_or_lecturing:{agg[0]}")
    if SPEAKER_INSULT_RE.search(f):
        reasons.append("insults_speaker")
    if GENERIC_TEMPLATE_RE.search(f):
        reasons.append("generic_template")
    laughs = [w for w in re.findall(r"\w+", f) if is_laugh_token(w)] + re.findall("[😂🤣]", t)
    if target_category == "criticism" and laughs:
        reasons.append("mocking_laughter_on_criticism")
    elif target_category == "question" and laughs:
        reasons.append("laughter_on_question")
    if len(laughs) > 1:
        reasons.append("laughter_spam")
    if target_category == "criticism" and re.search(r"\b(tem razao|concordo|verdade,? ele)\b", f):
        reasons.append("concedes_criticism_premise")
    if TOXIC_RE.search(t.lower()):
        reasons.append("toxic_or_slur_word")
    if re.search(r"(.)\1{5,}", f):
        reasons.append("char_spam")
    real_words = [w for w in re.findall(r"[a-z]+", f) if not is_laugh_token(w)]
    if len(real_words) < 3:
        reasons.append("low_content")
    if re.search(r"\b(prezad|senhor|senhora|vossa)\w*", f):
        reasons.append("formal_register")
    if t[:1].isupper() and t.split()[0].lower() in {"olá", "ola", "oi,", "olá,"}:
        reasons.append("greeting_opener")

    sources = f"{transcript}\n{title}\n{comment}\n{caption}"
    fsrc = fold(sources)
    src_nums = {d.replace(",", ".") for d in DIGIT_RE.findall(sources)}
    invented = sorted({d.replace(",", ".") for d in DIGIT_RE.findall(t)} - src_nums)
    if invented:
        reasons.append(f"invented_number:{','.join(invented)}")
    if TIMECODE_RE.search(f):
        reasons.append("timecode_unverifiable")
    names = [w for w in _proper_nouns(t, _common_lower(sources)) if w not in fsrc]
    if names:
        reasons.append(f"name_not_in_clip:{names[0]}")
    for q in QUOTE_RE.findall(t):
        if norm_text(q) not in norm_text(transcript) and norm_text(q) not in norm_text(comment):
            reasons.append("quote_not_in_transcript")
            break
    if (t.count('"') % 2) or (t.count("“") != t.count("”")) or (len(re.findall(r"(?<!\w)'|'(?!\w)", t)) % 2):
        reasons.append("unbalanced_quote")
    # Claims attributed to the speaker ("ele fala X") must be supported by the transcript.
    tr_stems = {w[:5] for w in content_words(transcript)}
    for sent in re.split(r"(?<=[.!?])\s+", f):
        st = sent.strip()
        if st.endswith("?") and (INTERROGATIVE_RE.search(st) or "," not in st):
            continue  # "onde ele fala isso?" asks, it does not assert ("ele fala X, viu?" still checked)
        for clause in ATTRIBUTION_RE.findall(sent):
            words = content_words(clause)
            if words and sum(1 for w in words if w[:5] in tr_stems) / len(words) < 0.6:
                reasons.append("attributed_claim_not_in_transcript")
                break
        if reasons and reasons[-1] == "attributed_claim_not_in_transcript":
            break

    # Page voice: no first-person plural opinions, no unattributed political evaluations.
    if FIRST_PLURAL_RE.search(t.lower()):
        reasons.append("first_person_plural_page_voice")
    if re.search(r"\b(meu|minha|meus|minhas)\b", f):
        reasons.append("first_person_possessive_page_voice")
    collage = noun_collage(t, transcript)
    if collage:
        reasons.append(f"noun_collage:{collage}")
    src_stems = ({w[:5] for w in content_words(transcript)} | {w[:5] for w in content_words(caption)}
                 | {w[:5] for w in content_words(title)})
    meta_stems = {w[:5] for w in META_VOCAB}
    for sent in re.split(r"(?<=[.!?])\s+|,\s+(?=s[oó] |mas |e )", t):
        st = sent.strip()
        if not st or st.endswith("?"):
            continue  # questions don't assert facts
        fs = fold(st)
        attributed = bool(ATTRIBUTION_RE.search(fs))
        if POLITICAL_RE.search(fs) and not attributed:
            reasons.append("page_political_stance")
        # Catch invented absence claims ("não tem instagram", "só tem X") across ALL styles.
        for _neg, noun in ABSENCE_CLAIM_RE.findall(fs):
            w = re.sub(r"[^a-z0-9]", "", noun)
            if len(w) >= 4 and w not in STOPWORDS and w[:5] not in src_stems and w[:5] not in meta_stems:
                reasons.append(f"ungrounded_claim:{w}")
                break
        # Strict word-by-word clip grounding applies to clip_detail_hook (factual clip assertions) and attributed
        # speaker claims; light_banter is allowed natural PT-BR conversational vocabulary (while still gated on
        # invented numbers, ungrounded names, quotes, absence claims, and political stance).
        if style == "clip_detail_hook" or attributed:
            ungrounded = sorted(w for w in content_words(st) if w[:5] not in src_stems and w[:5] not in meta_stems)
            if ungrounded:
                reasons.append(f"ungrounded_claim:{ungrounded[0]}")
    if style == "community_handoff" and ("?" not in t or not COMMUNITY_RE.search(t.lower())):
        reasons.append("handoff_without_community_question")
    if style == "concrete_question" and "?" not in t:
        reasons.append("style_question_without_question_mark")
    if style == "clip_detail_hook":
        overlap = content_words(t) & (content_words(transcript) | content_words(caption))
        if not overlap:
            reasons.append("hook_not_grounded_in_transcript")
    if comment and jaccard(t, comment) > 0.6:
        reasons.append("parrots_comment")
    for prev in recent_replies or []:
        if jaccard(t, prev) >= 0.8:
            reasons.append("near_duplicate_of_recent_reply")
            break
    return (not reasons), reasons


_RANKER_CACHE: dict[str, Any] | None = None
_RANKER_MTIME: float | None = None


def load_reply_ranker(path: Path = RANKER_PATH) -> dict[str, Any] | None:
    global _RANKER_CACHE, _RANKER_MTIME
    if not path.exists():
        return None
    try:
        mt = path.stat().st_mtime
        if _RANKER_CACHE is not None and _RANKER_MTIME == mt:
            return _RANKER_CACHE
        data = json.loads(path.read_text(encoding="utf-8"))
        _RANKER_CACHE, _RANKER_MTIME = data, mt
        return data
    except (OSError, json.JSONDecodeError):
        return None


def heuristic_score(text: str, style: str, transcript: str, comment: str, target_category: str | None = None,
                    use_ranker: bool = True) -> float:
    t = text.strip()
    n = len(t)
    s = 1.0
    s += 0.30 if 25 <= n <= 85 else (0.10 if n <= 140 else 0.0)
    s += 0.15 if t[:1].islower() else 0.0
    s += 0.05 if not t.endswith(".") else 0.0
    s += 0.10 if sentence_count(t) == 1 else 0.0
    if style == "concrete_question":
        s += 0.20 if t.endswith("?") else 0.05
    if style == "clip_detail_hook":
        s += 0.10 * min(3, len(content_words(t) & content_words(transcript)))
    s -= 0.5 * jaccard(t, comment)
    s -= 0.08 * max(0, len(EMOJI_RE.findall(t)))
    # Topic relevance: a clip detail that shares nothing with the comment is a non-sequitur.
    meta_stems = {w[:5] for w in META_VOCAB}
    # topic words of the comment = content words that are not capitalized entity names ("Tio Fulano")
    entity = {fold(w) for w in re.findall(r"(?<!^)\b[A-ZÀ-Ö][a-zà-öø-ÿ]+", comment or "")}
    topic = {w[:5] for w in content_words(comment) if w not in entity}
    rel = ({w[:5] for w in content_words(t)} - meta_stems) & topic
    if style == "clip_detail_hook" and not rel:
        s -= 0.45
    if style == "concrete_question" and target_category in ("praise", "opinion") and \
            re.search(r"\b(voc[eê]|vc|pra ti|pra voce)\b", t.lower()):
        s += 0.10  # open question that invites the commenter to elaborate
    s += CATEGORY_STYLE_PRIOR.get(target_category or "", {}).get(style, 0.0)
    if use_ranker:
        ranker = load_reply_ranker()
        if ranker and ranker.get("promoted"):
            from train_reply_ranker import REPLY_FEATURES, extract_reply_features, score_reply_features

            req_feats = set(ranker.get("features") or [])
            if req_feats - set(REPLY_FEATURES):
                from train_reply_ranker_dpo import extract_dpo_reply_features

                r_feats = extract_dpo_reply_features(t, comment, target_category)
            else:
                r_feats = extract_reply_features(t, comment, target_category)
            p = score_reply_features(r_feats, ranker)
            s += 0.70 * (p - 0.5)
    return round(s, 4)


# ---------------------------------------------------------------------------
# LLM backends
# ---------------------------------------------------------------------------

def call_ollama(prompt: str, model: str = DEFAULT_LLM, url: str = DEFAULT_OLLAMA_URL,
                temperature: float = 0.85, timeout: int = 180) -> tuple[dict[str, Any] | None, str | None]:
    body_req: dict[str, Any] = {
        "model": model, "prompt": prompt, "format": "json", "stream": False,
        "options": {"temperature": temperature, "top_p": 0.92, "num_ctx": 2048, "num_predict": 320},
    }
    if "qwen3" in (model or "").lower():
        body_req["think"] = False
    payload = json.dumps(body_req).encode("utf-8")
    req = urllib.request.Request(f"{url.rstrip('/')}/api/generate", data=payload,
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return None, f"ollama_unreachable: {exc}"
    return _parse_json_obj(body.get("response") or "")


_HF_CACHE: dict[str, Any] = {}


def call_transformers(prompt: str, model_id: str = DEFAULT_HF_MODEL, temperature: float = 0.85,
                      ) -> tuple[dict[str, Any] | None, str | None]:
    """Optional `.venv` backend reusing the lab's local Qwen3-4B-Instruct (GPU, 4-bit when available)."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        return None, f"transformers_backend_unavailable: {exc} (run with .venv/bin/python)"
    if model_id not in _HF_CACHE:
        kwargs: dict[str, Any] = {"device_map": {"": 0} if torch.cuda.is_available() else "auto",
                                  "torch_dtype": torch.bfloat16}
        try:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
            )
        except Exception:
            pass
        tok = AutoTokenizer.from_pretrained(model_id)
        mdl = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        mdl.eval()
        _HF_CACHE[model_id] = (tok, mdl)
    tok, mdl = _HF_CACHE[model_id]
    msgs = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    ids = tok(text, return_tensors="pt").input_ids.to(mdl.device)
    do_sample = temperature > 0.05
    gen_kwargs: dict[str, Any] = {"max_new_tokens": 320, "do_sample": do_sample, "pad_token_id": tok.eos_token_id}
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=0.92)
    with torch.no_grad():
        gen = mdl.generate(ids, **gen_kwargs)
    return _parse_json_obj(tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True))


def _parse_json_obj(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    raw = (raw or "").strip()
    try:
        return json.loads(raw), None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                return json.loads(m.group(0)), None
            except json.JSONDecodeError:
                pass
    return None, f"invalid_json: {raw[:160]}"


# ---------------------------------------------------------------------------
# Prompt + generation
# ---------------------------------------------------------------------------

def build_prompt(style: str, comment: str, title: str, excerpt: str, n: int,
                 anchors: dict[str, list[dict[str, Any]]], caption: str = "", target_category: str | None = None,
                 feedback: str = "") -> str:
    shots = list(SEED_FEWSHOTS[style])
    ranked = sorted(anchors.get(style, []),
                    key=lambda x: (x.get("source", "creator_reply") != "creator_reply", -(x.get("score") or 0)))
    # Prioritize real creator replies; cap noisy viewer-to-viewer fallback to at most 1 clean anchor.
    creators = [a for a in ranked if a.get("source", "creator_reply") == "creator_reply"][:3]
    viewers = [a for a in ranked if a.get("source") != "creator_reply"][:1]
    for a in creators + viewers:
        if a.get("parent_text") and a.get("reply_text"):
            shots.append((a["parent_text"][:120], a["reply_text"][:140]))
    shot_txt = "\n".join(f'comentário: "{c}"\nresposta: "{r}"' for c, r in shots[-5:])
    return (
        "Você administra os comentários de uma página independente de cortes no TikTok (PT-BR).\n"
        "Você NÃO é a pessoa do vídeo: nunca fale em primeira pessoa como se fosse ela ('eu disse', 'meu', 'a gente').\n\n"
        "DICAS PRÁTICAS PRA UMA RESPOSTA BOA NO TIKTOK:\n"
        "1. Leia a ENTRELINHA do comentário primeiro: é ironia? trocadilho? provocação de suposta contradição? "
        "piada? história pessoal? dúvida prática?\n"
        "2. Responda direto ao ponto específico do comentário conectando com o que aconteceu no corte — como um "
        "brasileiro comum digitando rápido no celular (20 a 85 caracteres, 1 frase só, letra minúscula no começo, "
        "sem ponto final, sem travessão, sem hashtag, de preferência sem emoji).\n"
        "3. Combine com a energia do comentário: em provocação/ironia devolva uma pergunta curta e calma que mire "
        "na lógica específica do comentário (sem brigar nem defender político); em piada/trocadilho entre na "
        "brincadeira de leve (NÃO interrogue uma piada); em dúvida fora do corte passe a bola pra comunidade.\n"
        "4. NUNCA use perguntas genéricas/robóticas ('onde ele fala isso no vídeo?', 'qual parte faltou?', "
        "'como você chegou a essa conclusão?', 'qual ponto específico?', 'ótimo ponto', 'vale lembrar').\n"
        "5. Nunca invente fatos, números, nomes nem diga 'não tem X' se o corte não disser. Nunca ofenda o "
        "comentarista nem chame quem fala no vídeo de bobo/tolo/babaca. Em história pessoal, não se intrometa.\n\n"
        f"ESTILO DESTA VEZ: {STYLE_GUIDE[style]}.\n"
        + (f"SOBRE O COMENTÁRIO: {CATEGORY_HINT[target_category]}.\n" if target_category in CATEGORY_HINT else "")
        + "\n"
        f"exemplos de tom (só referência de ritmo; NUNCA copie palavras ou frases deles):\n{shot_txt}\n\n"
        + (f"{feedback.strip()}\n\n" if feedback else "")
        + f"TÍTULO DO CORTE: {title or '(sem título)'}\n"
        + (f"DESCRIÇÃO DO POST: {caption[:450]}\n" if caption else "")
        + f"TRECHO DO CORTE: {excerpt}\n\n"
        f'COMENTÁRIO PRA RESPONDER: "{comment}"\n\n'
        f"Escreva {n} respostas bem diferentes entre si (curtas, 20 a 110 caracteres, naturais em PT-BR).\n"
        'Retorne só JSON válido: {"leitura": "1 frase curta sobre a intenção/subtexto real do comentário", "respostas": ["...", "..."]}'
    )


def generate_replies(
    comment: str,
    transcript: str,
    title: str = "",
    target_category: str | None = None,
    styles: tuple[str, ...] = REPLY_STYLES,
    n_per_style: int = 3,
    rounds: int = 2,
    llm_call: Callable[[str], tuple[dict[str, Any] | None, str | None]] | None = None,
    recent_replies: list[str] | None = None,
    anchors: dict[str, list[dict[str, Any]]] | None = None,
    caption: str = "",
    fluency_check: bool = True,
    judge_call: Callable[[str], tuple[dict[str, Any] | None, str | None]] | None = None,
    feedback: str = "",
) -> dict[str, Any]:
    """`feedback`: optional owner-feedback block from Prism Judge (judge_feedback.py) appended to every prompt."""
    llm_call = llm_call or (lambda p: call_ollama(p))
    judge_call = judge_call or llm_call
    anchors = anchors if anchors is not None else load_anchors()
    target_category = target_category or classify_comment(comment)["category"]
    excerpt = relevant_excerpt(transcript, comment, max_chars=800)
    sources_text = f"{transcript}\n{title}\n{caption}"
    best: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    passed_all: list[dict[str, Any]] = []
    errors: list[str] = []
    t0 = time.perf_counter()
    seen: set[str] = set()
    # Never allow copying ANY seed few-shot, style anchor, or owner gold-edit example verbatim onto another comment.
    shot_replies = [r for lst in SEED_FEWSHOTS.values() for _c, r in lst]
    shot_replies += [a.get("reply_text", "") for lst in anchors.values() for a in lst]
    if feedback:
        shot_replies += re.findall(r'resposta do dono:\s*"([^"]+)"', feedback)
    if tuple(styles) == tuple(REPLY_STYLES):
        styles = CATEGORY_STYLES.get(target_category, tuple(st for st in styles if st != "community_handoff"))
    elif target_category not in HANDOFF_CATEGORIES:
        styles = tuple(st for st in styles if st != "community_handoff")
    by_style: dict[str, list[dict[str, Any]]] = {}
    for style in styles:
        style_pass: list[dict[str, Any]] = []
        for _round in range(max(1, rounds)):
            out, err = llm_call(build_prompt(style, comment, title, excerpt, n_per_style, anchors, caption,
                                             target_category, feedback))
            if err or not out:
                errors.append(f"{style}:{err}")
                continue
            raw = out.get("respostas") or out.get("replies") or out.get("respostas_curtas") or []
            if isinstance(raw, str):
                raw = [raw]
            for cand in raw:
                txt = naturalize(str(cand), sources_text)
                key = norm_text(txt)
                if not key or key in seen:
                    continue
                seen.add(key)
                ok, reasons = gate_reply(txt, style, transcript, title, comment, target_category, recent_replies,
                                         caption)
                if any(jaccard(txt, sr) >= 0.6 for sr in shot_replies if sr):
                    ok, reasons = False, reasons + ["copied_fewshot_example"]
                item = {"style": style, "text": txt, "chars": len(txt), "raw": str(cand)}
                if ok:
                    item["score"] = heuristic_score(txt, style, transcript, comment, target_category)
                    style_pass.append(item)
                else:
                    item["reasons"] = reasons
                    rejected.append(item)
            if style_pass:
                break
        by_style[style] = style_pass
    if fluency_check:
        # Score first and critique the top 2 per style (keeps latency bounded while still filtering every winner).
        flat = []
        for lst in by_style.values():
            lst.sort(key=lambda x: -x["score"])
            flat.extend(lst[:2])
        verdicts, ferr = judge_fluency([c["text"] for c in flat], judge_call, comment=comment, title=title)
        if ferr:
            errors.append(f"fluency_judge:{ferr}")
        for c, ok_f in zip(flat, verdicts):
            if not ok_f["natural"] or ok_f.get("faz_sentido") is False or (
                ok_f.get("nota") is not None and int(ok_f["nota"]) <= 2
            ):
                by_style[c["style"]].remove(c)
                rejected.append({**c, "reasons": [f"fluency_judge:{ok_f.get('motivo', 'low_quality')}"[:120]]})
            elif ok_f.get("nota") is not None:
                c["critic_score"] = int(ok_f["nota"])
                c["score"] = round(c["score"] + 0.25 * (int(ok_f["nota"]) - 3), 4)
    for style, style_pass in by_style.items():
        style_pass.sort(key=lambda x: -x["score"])
        passed_all.extend(style_pass)
        if style_pass:
            best.append(style_pass[0])
    best.sort(key=lambda x: -x["score"])
    return {
        "target_category": target_category,
        "candidates": best,
        "all_passed": passed_all,
        "rejected": rejected,
        "n_generated": len(passed_all) + len(rejected),
        "gate_pass_rate": round(len(passed_all) / max(1, len(passed_all) + len(rejected)), 3),
        "errors": errors,
        "latency_sec": round(time.perf_counter() - t0, 2),
    }


FLUENCY_PROMPT = (
    "Você é revisor de português do Brasil. Diga se a frase é gramaticalmente aceitável no português falado/informal "
    "de comentário de internet. NÃO conta como erro: começar com minúscula, faltar ponto final, gírias, 'tá', 'né', "
    "'vc', 'pra'. CONTA como erro: palavras juntadas sem preposição, artigo/preposição faltando ou sobrando, "
    "concordância errada, frase cortada ou sem sentido.\n"
    "exemplos:\n"
    "'qual parte do vídeo você achou mais forte?' -> {\"natural\": true}\n"
    "'ele fala da fila do sus no final' -> {\"natural\": true}\n"
    "'onde ele fala isso no vídeo?' -> {\"natural\": true}\n"
    "'qual parte mostra a crítica ao salário classe?' -> {\"natural\": false, \"motivo\": \"'salário classe' sem preposição\"}\n"
    "'ele fala os planos que a fila' -> {\"natural\": false, \"motivo\": \"frase sem sentido\"}\n"
    "'os trabalhador tá pagando' -> {\"natural\": false, \"motivo\": \"concordância\"}\n\n"
    "FRASE: '{text}'\nResponda só o JSON."
)

CRITIC_PROMPT = (
    "Você revisa respostas da página nos comentários de um corte do TikTok (PT-BR).\n"
    "Avalie a FRASE abaixo como resposta ao COMENTÁRIO no vídeo '{title}':\n"
    "1. `natural`: português falado/informal aceitável? (minúscula, 'tá', 'né', 'oxe', sem ponto final são OK; "
    "frase truncada, concordância errada ou palavras coladas sem preposição = false).\n"
    "2. `faz_sentido`: a resposta conversa DE VERDADE com o comentário e entende a ironia/piada/dúvida? "
    "(off-topic, robótica, genérica tipo 'qual parte faltou?', ou sem sentido = false).\n"
    "3. `nota`: 1 (péssima/robô/nada a ver), 2 (fraca/genérica), 3 (ok), 4 (boa e natural), 5 (esperta e puxa conversa).\n\n"
    "COMENTÁRIO: '{comment}'\n"
    "FRASE: '{text}'\n"
    'Responda só JSON válido: {"natural": true, "faz_sentido": true, "nota": 4, "motivo": ""}'
)


CRITIC_BATCH_PROMPT = (
    "Você revisa respostas da página nos comentários de um corte do TikTok (PT-BR).\n"
    "Vídeo: '{title}'\n"
    "COMENTÁRIO: '{comment}'\n\n"
    "Avalie cada opção abaixo:\n"
    "- `natural`: português falado/informal aceitável? (minúscula, 'tá', 'né', 'oxe', sem ponto final são OK; "
    "frase truncada, concordância errada ou palavras coladas = false).\n"
    "- `faz_sentido`: conversa DE VERDADE com o comentário e entende a ironia/piada/dúvida? (off-topic ou robô = false).\n"
    "- `nota`: 1 (péssima/robô/nada a ver), 2 (fraca/genérica), 3 (ok), 4 (boa e natural), 5 (esperta e puxa conversa).\n\n"
    "OPÇÕES:\n{options}\n\n"
    'Responda só JSON válido com a lista na mesma ordem: {"avaliacoes": [{"i": 1, "natural": true, "faz_sentido": true, "nota": 4, "motivo": ""}]}'
)


def judge_fluency(texts: list[str], llm_call: Callable[[str], tuple[dict[str, Any] | None, str | None]],
                  comment: str = "", title: str = "") -> tuple[list[dict[str, Any]], str | None]:
    """LLM grammar + relevance critic (use temperature 0). Casual register is fine.

    When `comment` is provided and there are multiple candidates, tries a single batched critic call first (much
    faster on 7B-9B local models) and falls back to per-sentence checks if the model doesn't return `avaliacoes`.
    Fails open per item when the judge is unavailable or malformed.
    """
    if not texts:
        return [], None
    if comment and len(texts) > 1:
        opts = "\n".join(f"{i}. '{t.replace(chr(39), '’')}'" for i, t in enumerate(texts, 1))
        bprompt = (
            CRITIC_BATCH_PROMPT.replace("{title}", (title or "(sem título)").replace("'", "’")[:120])
            .replace("{comment}", comment.replace("'", "’")[:220])
            .replace("{options}", opts)
        )
        out, err = llm_call(bprompt)
        if not err and isinstance(out, dict) and isinstance(out.get("avaliacoes"), list) and len(out["avaliacoes"]) == len(texts):
            verdicts: list[dict[str, Any]] = []
            for row in out["avaliacoes"]:
                if not isinstance(row, dict):
                    verdicts.append({"natural": True})
                    continue
                nota_raw = row.get("nota")
                nota = int(nota_raw) if isinstance(nota_raw, (int, float)) and 1 <= int(nota_raw) <= 5 else None
                verdicts.append({
                    "natural": row.get("natural") is not False,
                    "faz_sentido": row.get("faz_sentido") is not False,
                    "nota": nota,
                    "motivo": str(row.get("motivo") or ""),
                })
            return verdicts, None
    verdicts = []
    last_err = None
    for t in texts:
        safe_t = t.replace("'", "’")
        if comment:
            prompt = (
                CRITIC_PROMPT.replace("{title}", (title or "(sem título)").replace("'", "’")[:120])
                .replace("{comment}", comment.replace("'", "’")[:220])
                .replace("{text}", safe_t)
            )
        else:
            prompt = FLUENCY_PROMPT.replace("{text}", safe_t)
        out, err = llm_call(prompt)
        if err or not isinstance(out, dict) or "natural" not in out:
            last_err = err or "malformed_judge_output"
            verdicts.append({"natural": True})
            continue
        nota_raw = out.get("nota")
        nota = int(nota_raw) if isinstance(nota_raw, (int, float)) and 1 <= int(nota_raw) <= 5 else None
        verdicts.append({
            "natural": out.get("natural") is not False,
            "faz_sentido": out.get("faz_sentido") is not False,
            "nota": nota,
            "motivo": str(out.get("motivo") or ""),
        })
    return verdicts, last_err


def recent_reply_texts(db_path: Path = COMMENTS_DB_PATH, limit: int = 40) -> list[str]:
    if not db_path.exists():
        return []
    conn = connect(db_path)
    rows = [r[0] for r in conn.execute("SELECT reply_text FROM our_replies ORDER BY replied_at_utc DESC LIMIT ?", (limit,))]
    conn.close()
    return rows


def save_draft(result: dict[str, Any], clip_id: str | None, remote_id: str | None, comment_id: str | None,
               comment: str, backend: str, db_path: Path = COMMENTS_DB_PATH) -> str:
    draft_id = "d_" + hashlib.sha1(f"{clip_id}|{comment_id}|{comment}|{iso(utc_now())}".encode()).hexdigest()[:14]
    conn = connect(db_path)
    with conn:
        conn.execute(
            """
            INSERT INTO reply_drafts (draft_id, created_at_utc, clip_id, remote_id, target_comment_id,
                target_comment_text, target_category, model_version, llm_backend, candidates_json, rejected_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (draft_id, iso(utc_now()), clip_id, remote_id, comment_id, comment, result.get("target_category"),
             REPLY_MODEL_VERSION, backend, json.dumps(result.get("all_passed"), ensure_ascii=False),
             json.dumps(result.get("rejected"), ensure_ascii=False)),
        )
    conn.close()
    return draft_id


# ---------------------------------------------------------------------------
# Daily queue (triage + caps + randomized assignment)
# ---------------------------------------------------------------------------

# Own-channel data: questions average 5.5 thread replies vs 0.7 for opinions and 0.45 for praise/slogans.
CATEGORY_WEIGHT = {"question": 1.0, "criticism": 0.85, "humor": 0.35, "opinion": 0.3, "praise": 0.15}


def build_queue(
    db_path: Path = COMMENTS_DB_PATH,
    clip_db_path: Path = CLIP_DB_PATH,
    limit: int | None = None,
    daily_cap: int = DEFAULT_DAILY_CAP,
    per_video_cap: int = DEFAULT_PER_VIDEO_CAP,
    max_clip_age_h: float = 168.0,
    do_assign: bool = True,
    snapshot_fetcher: Callable[[str], dict[str, Any] | None] | None = None,
    now: Any = None,
    min_score: float | None = None,
    include_low_value: bool = False,
    scorer_path: Path | None = None,
    channel_id: str | None = None,
) -> dict[str, Any]:
    """Data-driven daily queue: Lume Faísca Target Scorer priority + minimum score (queue may be empty)."""
    from channels_config import normalize_channel_id
    from comments_db import DATA_DIR as _CDATA_DIR, import_own_comments
    from reply_target import ARTIFACT_PATH, extract_features, is_low_value, load_artifact, score_features

    cid_filter: str | None = None
    if channel_id and channel_id.strip().lower() != "all":
        cid_filter = normalize_channel_id(channel_id)

    # Auto-ingest any fresh own-comment exports dropped in data/staging/ (idempotent)
    if db_path == COMMENTS_DB_PATH:
        staging_exports = sorted((_CDATA_DIR / "staging").glob("own_comments_*.jsonl"))
        if staging_exports:
            import_own_comments(staging_exports, db_path=db_path, clip_db_path=clip_db_path)

    now = now or utc_now()
    scorer = load_artifact(scorer_path or ARTIFACT_PATH)
    use_scorer = bool(scorer and scorer.get("promoted"))
    threshold = min_score if min_score is not None else (scorer.get("queue_min_score") if use_scorer else None)
    conn = connect(db_path)
    clip_conn = connect_clip_db(clip_db_path)
    clips: dict[str, dict[str, Any]] = {}
    if clip_conn is not None:
        clip_cols = {r[1] for r in clip_conn.execute("PRAGMA table_info(clips)").fetchall()}
        if cid_filter and "channel_id" in clip_cols:
            clips = {
                r["clip_id"]: dict(r)
                for r in clip_conn.execute(
                    "SELECT clip_id, channel_id, remote_id, title, published_at FROM clips WHERE channel_id = ?",
                    (cid_filter,),
                )
            }
        else:
            clips = {r["clip_id"]: dict(r) for r in clip_conn.execute("SELECT clip_id, remote_id, title, published_at FROM clips")}
    status0 = cap_status(conn, "__none__", None, now, daily_cap, per_video_cap)
    remaining = max(0, daily_cap - status0["replies_today"])
    limit = remaining if limit is None else min(limit, remaining)

    rows = conn.execute(
        """
        SELECT c.* FROM comments c
        WHERE c.source_type = 'own' AND c.parent_comment_id IS NULL AND c.author_is_creator = 0
          AND c.is_toxic = 0 AND c.category != 'noise' AND c.clip_id IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM comments k WHERE k.root_comment_id = c.comment_id AND k.author_is_creator = 1)
          AND NOT EXISTS (SELECT 1 FROM our_replies r WHERE r.target_comment_id = c.comment_id
                          OR r.target_root_comment_id = c.comment_id)
        """
    ).fetchall()
    volume = {row[0]: row[1] for row in conn.execute(
        "SELECT clip_id, COUNT(*) FROM comments WHERE source_type='own' AND parent_comment_id IS NULL GROUP BY clip_id")}
    scored = []
    skipped_age = 0
    skipped_low_value: dict[str, int] = {}
    below_threshold: list[dict[str, Any]] = []
    for r in rows:
        if cid_filter and r["clip_id"] not in clips:
            continue
        clip = clips.get(r["clip_id"], {})
        pub = parse_ts(clip.get("published_at"))
        age_h = (now - pub).total_seconds() / 3600 if pub else None
        if age_h is None or age_h > max_clip_age_h:
            skipped_age += 1
            continue
        category = classify_comment(r["text"])["category"]
        low = is_low_value(r["text"], category)
        if low and not include_low_value:
            skipped_low_value[low] = skipped_low_value.get(low, 0) + 1
            continue
        cdt = parse_ts(r["commented_at_utc"])
        c_age = (now - cdt).total_seconds() / 3600 if cdt else 48.0
        extra: dict[str, Any] = {"category": category}
        if use_scorer:
            pub_c = (cdt - pub).total_seconds() / 3600 if (cdt and pub) else None
            feats = extract_features(r["text"], r["likes"], c_age, pub_c, volume.get(r["clip_id"]))
            pr = round(score_features(feats, scorer, "y1"), 4)
            extra["p_ge3_replies"] = round(score_features(feats, scorer, "y3"), 4)
        else:  # fallback: legacy heuristic (category weight x likes x recency)
            recency = 1.0 / (1.0 + max(0.0, c_age) / 24.0)
            pr = CATEGORY_WEIGHT.get(category, 0.3) * (1 + math.log1p(r["likes"] or 0)) * (0.5 + 0.5 * recency)
            pr = round(pr * (1 + 0.1 * min(5, r["reply_count"] or 0) / 5), 4)
        if threshold is not None and pr < threshold:
            below_threshold.append({"score": pr, "category": category, "likes": r["likes"],
                                    "comment_text": r["text"][:120], "clip_id": r["clip_id"]})
            continue
        scored.append((pr, {**dict(r), **extra}, clip, age_h))
    scored.sort(key=lambda x: -x[0])

    picked: list[dict[str, Any]] = []
    per_clip: dict[str, int] = {}
    skipped_control: set[str] = set()
    assignments: list[dict[str, Any]] = []
    for pr, c, clip, age_h in scored:
        if len(picked) >= limit:
            break
        cid = c["clip_id"]
        if cid in skipped_control:
            continue
        caps = cap_status(conn, cid, c["comment_id"], now, daily_cap, per_video_cap)
        group = caps["experiment_group"]
        if group is None and do_assign:
            a = assign_clip(cid, db_path, clip_db_path, trigger_comment_id=c["comment_id"], now=now,
                            snapshot_fetcher=snapshot_fetcher)
            assignments.append({k: a.get(k) for k in ("clip_id", "treatment_group", "stratum", "oracle_score_at_assignment")})
            group = a["treatment_group"]
        if group == "control_holdout":
            skipped_control.add(cid)
            continue
        hard = [x for x in caps["reasons"] if not x.startswith("clip_in_control")]
        if hard or per_clip.get(cid, 0) + caps["replies_on_clip"] >= per_video_cap:
            continue
        per_clip[cid] = per_clip.get(cid, 0) + 1
        picked.append({
            "priority": pr, "clip_id": cid, "remote_id": clip.get("remote_id"), "clip_title": clip.get("title"),
            "clip_age_hours": round(age_h, 1), "experiment_group": group, "comment_id": c["comment_id"],
            "comment_text": c["text"], "category": c["category"], "likes": c["likes"], "reply_count": c["reply_count"],
            "p_ge3_replies": c.get("p_ge3_replies"),
        })
    conn.close()
    if clip_conn:
        clip_conn.close()
    return {
        "generated_at_utc": iso(now),
        "replies_today": status0["replies_today"],
        "daily_cap": daily_cap,
        "remaining_today": remaining,
        "scorer": (scorer or {}).get("model_version") if use_scorer else "fallback_heuristic",
        "priority": "P(>=1 viewer reply in 72h)" if use_scorer else "legacy heuristic",
        "min_score": threshold,
        "eligible_comments": len(scored),
        "skipped_clip_too_old_or_unknown_age": skipped_age,
        "skipped_low_value": skipped_low_value,
        "below_threshold_n": len(below_threshold),
        "best_below_threshold": sorted(below_threshold, key=lambda x: -x["score"])[:3],
        "empty_reason": None if scored else ("no comment passed the minimum score" if below_threshold
                                             else "no eligible comments on clips <= max age"),
        "new_assignments": assignments,
        "control_clips_skipped": sorted(skipped_control),
        "queue": picked,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description="Prism Reply 1.0 — local natural PT-BR comment reply drafts.")
    p.add_argument("--queue", action="store_true", help="Build today's reply queue (triage + caps + randomization).")
    p.add_argument("--generate", action="store_true", help="With --queue: also draft replies for each target.")
    p.add_argument("--check", type=str, default=None, help="Only run the gates on a human-written reply text.")
    p.add_argument("--clip-id", default=None)
    p.add_argument("--comment", default="", help="Target comment text.")
    p.add_argument("--comment-id", default=None)
    p.add_argument("--title", default="")
    p.add_argument("--transcript-file", type=Path, default=None, help="Clip .srt/.vtt/.txt (else own_channel.jsonl).")
    p.add_argument("--style", choices=REPLY_STYLES, default=None, help="Restrict to one style (default: all 3).")
    p.add_argument("--n-per-style", type=int, default=3)
    p.add_argument("--rounds", type=int, default=2, help="Regeneration rounds per style when all drafts fail gates.")
    p.add_argument("--backend", choices=["ollama", "transformers"], default="ollama")
    p.add_argument("--llm", default=DEFAULT_LLM, help=f"Ollama model (default {DEFAULT_LLM}).")
    p.add_argument("--hf-model", default=DEFAULT_HF_MODEL)
    p.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--daily-cap", type=int, default=DEFAULT_DAILY_CAP)
    p.add_argument("--per-video-cap", type=int, default=DEFAULT_PER_VIDEO_CAP)
    p.add_argument("--max-clip-age-hours", type=float, default=168.0)
    p.add_argument("--no-assign", action="store_true", help="Queue without randomizing new clips (dry look).")
    p.add_argument("--no-fetch", action="store_true", help="No yt-dlp snapshot at assignment time.")
    p.add_argument("--no-save", action="store_true", help="Do not persist drafts to reply_drafts.")
    p.add_argument("--no-fluency-check", action="store_true", help="Skip the per-draft LLM grammar judge.")
    p.add_argument("--min-score", type=float, default=None,
                   help="Override the Target Scorer minimum P(>=1 reply) for --queue (default: artifact value).")
    p.add_argument("--include-low-value", action="store_true",
                   help="Do not skip slogans/praise, noise and <25-char comments in --queue.")
    p.add_argument("--channel", type=str, default=None, help="Filter --queue to one channel_id (default: all/primary).")
    p.add_argument("--db", type=Path, default=COMMENTS_DB_PATH)
    p.add_argument("--clip-db", type=Path, default=CLIP_DB_PATH)
    args = p.parse_args()

    if args.backend == "transformers":
        llm_call = lambda pr: call_transformers(pr, args.hf_model, args.temperature)  # noqa: E731
        judge_call = lambda pr: call_transformers(pr, args.hf_model, 0.05)  # noqa: E731
        backend_tag = f"transformers:{args.hf_model}"
    else:
        llm_call = lambda pr: call_ollama(pr, args.llm, args.ollama_url, args.temperature)  # noqa: E731
        judge_call = lambda pr: call_ollama(pr, args.llm, args.ollama_url, 0.0)  # noqa: E731
        backend_tag = f"ollama:{args.llm}"
    styles = (args.style,) if args.style else REPLY_STYLES
    recent = recent_reply_texts(args.db)

    if args.check is not None:
        ctx = load_clip_context(args.clip_id, args.transcript_file, args.title)
        cat = classify_comment(args.comment)["category"] if args.comment else None
        txt = naturalize(args.check, f"{ctx['transcript']}\n{ctx['title']}\n{ctx['caption']}")
        res = {}
        for st in styles:
            ok, reasons = gate_reply(txt, st, ctx["transcript"], ctx["title"], args.comment, cat, recent, ctx["caption"])
            res[st] = {"passed": ok, "reasons": reasons}
        fluency = None if args.no_fluency_check else judge_fluency([txt], judge_call)
        print(json.dumps({"naturalized": txt, "chars": len(txt), "target_category": cat,
                          "transcript_loaded": bool(ctx["transcript"]), "gates": res,
                          "fluency_judge": fluency[0][0] if fluency else None,
                          "fluency_judge_error": fluency[1] if fluency else None}, indent=2, ensure_ascii=False))
        return 0

    if args.queue:
        fetcher = None
        if not args.no_fetch and not args.no_assign:
            from public_metrics import fetch_video_metrics as fetcher  # type: ignore[assignment]
        q = build_queue(args.db, args.clip_db, args.limit, args.daily_cap, args.per_video_cap,
                        args.max_clip_age_hours, do_assign=not args.no_assign, snapshot_fetcher=fetcher,
                        min_score=args.min_score, include_low_value=args.include_low_value,
                        channel_id=args.channel)
        if args.channel:
            q["channel_id"] = args.channel
        if args.generate:
            for item in q["queue"]:
                ctx = load_clip_context(item["clip_id"])
                if not ctx["transcript"]:
                    item["drafts"] = {"error": "no_transcript_for_clip"}
                    continue
                res = generate_replies(item["comment_text"], ctx["transcript"], ctx["title"] or item["clip_title"] or "",
                                       item["category"], styles, args.n_per_style, args.rounds, llm_call, recent,
                                       caption=ctx["caption"], fluency_check=not args.no_fluency_check,
                                       judge_call=judge_call)
                if not args.no_save and res["candidates"]:
                    res["draft_id"] = save_draft(res, item["clip_id"], item["remote_id"], item["comment_id"],
                                                 item["comment_text"], backend_tag, args.db)
                item["drafts"] = {k: res[k] for k in ("draft_id", "candidates", "gate_pass_rate", "errors") if k in res}
        q["review_required"] = True
        print(json.dumps(q, indent=2, ensure_ascii=False))
        return 0

    if not args.comment:
        raise SystemExit("--comment (target comment text) is required (or use --queue / --check)")
    ctx = load_clip_context(args.clip_id, args.transcript_file, args.title)
    if not ctx["transcript"]:
        raise SystemExit("no transcript found: pass --transcript-file or a --clip-id present in own_channel.jsonl")
    cat = classify_comment(args.comment)
    out: dict[str, Any] = {"clip_id": args.clip_id, "comment": args.comment, "comment_triage": cat,
                           "backend": backend_tag, "review_required": True}
    if cat["is_toxic"] or cat["category"] == "noise":
        out["skipped"] = "toxic_or_noise_comment: do not reply"
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    if args.clip_id and args.db.exists():
        conn = connect(args.db)
        out["caps"] = cap_status(conn, args.clip_id, args.comment_id, None, args.daily_cap, args.per_video_cap)
        conn.close()
    res = generate_replies(args.comment, ctx["transcript"], ctx["title"], cat["category"], styles,
                           args.n_per_style, args.rounds, llm_call, recent, caption=ctx["caption"],
                           fluency_check=not args.no_fluency_check, judge_call=judge_call)
    out.update(res)
    if not args.no_save and res["candidates"]:
        remote_id = None
        out["draft_id"] = save_draft(res, args.clip_id, remote_id, args.comment_id, args.comment, backend_tag, args.db)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
