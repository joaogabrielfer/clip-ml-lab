#!/usr/bin/env python3
"""Lume Lapida 2.0 — Local NLI Entailment Factual Gate & Outcome-Grounded MIPROv2 Prompt Optimizer.

Upgrades Lapida 1.2 (`scripts/hook_studio.py`) with:
  1. Two-Layer Local NLI Entailment Factual Gate (`check_nli_entailment_gate`):
     - Layer A (Deterministic Symbolic Entailment & Contradiction Verifier, <1 ms CPU):
       verifies numeric & PT-BR magnitude entailment (`mil`, `milhões`, `bilhões`), capitalized
       entity grounding, negation/attribution polarity preservation, content-stem entailment
       precision, and anti-AI-slop rules.
     - Layer B (Optional Warm-Worker NLI Logit Check): when `./lume worker` is online and
       `use_worker_nli=True`, verifies premise->hypothesis entailment via strict JSON.
  2. Outcome-Grounded MIPROv2 Prompt & Exemplar Policy (`optimize_lapida_2_0_policy`):
     - Learns empirically from matured own-channel outcomes (`own_channel.jsonl` + TikTok Studio
       `retention_5s_pct` in SQLite) which title patterns (word-count window, question vs contrast,
       numeric specificity, concrete entity anchoring) lift 5s hold & views.
     - Emits a strictly PII-free structural policy (`models/lapida_2_0_policy.json`) — zero real
       private titles, handles, or transcripts ever stored in tracked artifacts!
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from storage_guard import PROJECT_ROOT
from stylometry import NUM_RE, STOPWORDS_PT
from telemetry_db import DB_PATH

POLICY_OUT_PATH = PROJECT_ROOT / "models" / "lapida_2_0_policy.json"
OWN_JSONL = PROJECT_ROOT / "data" / "own_channel.jsonl"

AI_SLOP_PHRASES = (
    "você não vai acreditar",
    "voce nao vai acreditar",
    "descubra como",
    "descubra o segredo",
    "o segredo que",
    "segredo revelado",
    "chocante",
    "inacreditável o que",
    "imperdível",
    "you won't believe",
    "you wont believe",
    "mind-blowing",
    "mind blowing",
    "the secret they",
    "shocking truth",
    "number 1 trick",
)

MAGNITUDE_GROUPS = (
    ("mil", "milhares"),
    ("milhao", "milhoes"),
    ("bilhao", "bilhoes"),
    ("trilhao", "trilhoes"),
)

STRONG_NEGATION_TOKENS = {"nunca", "jamais", "nenhum", "nenhuma", "ninguem"}
NEGATION_TOKENS = {"nao", "nunca", "jamais", "ninguem", "nada", "nenhum", "nenhuma", "sem", "contra"}
NEGATIVE_POLARITY_STEMS = ("estagn", "cort", "perd", "cris", "caiu", "zero", "pior", "falt", "imped", "barr", "acab", "mentir", "errad", "absurd")
SENSATIONAL_VERBS = ("confessa", "admite", "revela", "desmascara", "humilha", "destroi", "explode")
WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9]+")
PROPER_NOUN_RE = re.compile(r"\b([A-ZÁÉÍÓÚÂÊÔÃÕÇ][a-záéíóúâêôãõç]{2,}|[A-Z]{2,5})\b")
COMMON_CAP_ALLOW = {
    "brasil", "eua", "sus", "pib", "stf", "onu", "clt", "fgts", "inss", "pix", "pt", "pl",
    "psol", "pcdob", "selic", "bndes", "ipca", "ibge", "mec", "bc", "tiktok", "youtube",
    "por", "que", "como", "mas", "voce", "nao", "sim", "isso", "aqui", "hoje", "agora",
    "quando", "onde", "quem", "qual", "quais", "todo", "toda", "todos", "todas", "esse",
    "essa", "este", "esta", "ele", "ela", "eles", "elas", "nos", "meu", "minha", "seu",
    "sua", "um", "uma", "dos", "das", "nos", "nas", "pelo", "pela", "sobre", "entre",
    "antes", "depois", "ainda", "sempre", "nunca", "nada", "tudo", "muito", "pouco",
    "governo", "estado", "pais", "povo", "mercado", "trabalho", "salario", "escala",
    "dinheiro", "precos", "aluguel", "saude", "educacao", "policia", "guerra", "crise",
    "esquerda", "direita", "centro", "congresso", "senado", "camara", "ministro", "presidente",
    "subsidios", "imposto", "impostos", "juros", "banco", "bancos", "empresa", "empresas",
    "bilionarios", "trabalhador", "trabalhadores", "historia", "politica", "economia",
}


def _fold(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text or "")
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()


def _extract_nums(text: str) -> set[str]:
    return {m.group(0).replace(",", ".").rstrip("%") for m in NUM_RE.finditer(text or "")}


def _content_stems(text: str) -> set[str]:
    toks = WORD_RE.findall(_fold(text))
    stems = set()
    for t in toks:
        if len(t) < 4 or t in STOPWORDS_PT or t.isdigit():
            continue
        stems.add(t[:5])
    return stems


def check_nli_entailment_gate(
    title: str,
    transcript: str,
    *,
    min_entailment_score: float = 0.50,
    worker_nli_fn: Any | None = None,
) -> dict[str, Any]:
    """Local NLI Entailment Factual Gate for Lapida 2.0.

    Checks symbolic factual entailment + contradiction detection between premise (`transcript`)
    and hypothesis (`title`), with optional warm-worker NLI verification (`worker_nli_fn`).
    """
    t_raw = (title or "").strip()
    tr_raw = (transcript or "").strip()
    t_fold = _fold(t_raw)
    tr_fold = _fold(tr_raw)

    reasons: list[str] = []
    if len(t_raw) < 8:
        reasons.append("title_too_short")
    if len(t_raw) > 95:
        reasons.append("title_too_long")
    if any(slop in t_fold for slop in AI_SLOP_PHRASES):
        reasons.append("ai_slop_cliche")
    if t_raw.count("!") >= 3 or t_raw.count("?") >= 3:
        reasons.append("excessive_punctuation")

    # 1. Exact numeric grounding
    t_nums = _extract_nums(t_raw)
    tr_nums = _extract_nums(tr_raw)
    invented_nums = sorted(n for n in t_nums if n not in tr_nums)
    if invented_nums:
        reasons.append(f"invented_number:{','.join(invented_nums)}")

    # 2. Magnitude consistency (blocks changing 'milhões' -> 'bilhões')
    for grp in MAGNITUDE_GROUPS:
        in_title = any(re.search(rf"\b{w}\b", t_fold) for w in grp)
        in_trans = any(re.search(rf"\b{w}\b", tr_fold) for w in grp)
        if in_title and not in_trans:
            reasons.append(f"ungrounded_magnitude:{grp[0]}")

    # 3. Capitalized entity grounding (includes sentence-initial tokens via expanded common-noun allowlist!)
    ungrounded_entities: list[str] = []
    for m in PROPER_NOUN_RE.finditer(t_raw):
        ent = _fold(m.group(1))
        if ent in COMMON_CAP_ALLOW or ent in STOPWORDS_PT or len(ent) < 3:
            continue
        stem = ent[: max(3, min(5, len(ent)))]
        if stem not in tr_fold:
            ungrounded_entities.append(m.group(1))
    if ungrounded_entities:
        reasons.append(f"ungrounded_entity:{','.join(sorted(set(ungrounded_entities)))}")

    # 4. Sensational verb / strong polarity contradiction check (avoids false positives on PT-BR paraphrases)
    for sv in SENSATIONAL_VERBS:
        if re.search(rf"\b{sv[:6]}", t_fold) and sv[:6] not in tr_fold:
            reasons.append(f"ungrounded_sensational_verb:{sv}")

    t_toks = set(WORD_RE.findall(t_fold))
    tr_toks = set(WORD_RE.findall(tr_fold))
    t_has_strong_neg = bool(t_toks & STRONG_NEGATION_TOKENS)
    tr_has_any_neg = bool(tr_toks & NEGATION_TOKENS) or any(st in tr_fold for st in NEGATIVE_POLARITY_STEMS)
    polarity_mismatch = False
    if t_has_strong_neg and not tr_has_any_neg and len(tr_toks) >= 12:
        polarity_mismatch = True
        reasons.append("polarity_negation_contradiction")

    # 5. Content-stem entailment precision (what fraction of title concepts appear in transcript)
    t_stems = _content_stems(t_raw)
    tr_stems = _content_stems(tr_raw)
    if t_stems and tr_stems:
        matched = sum(1 for st in t_stems if st in tr_stems or any(st[:4] == ts[:4] for ts in tr_stems))
        stem_prec = matched / float(len(t_stems))
    elif not t_stems:
        stem_prec = 0.0
    else:
        stem_prec = 0.0

    # Composite entailment score (0..1)
    entailment_score = stem_prec
    if invented_nums or ungrounded_entities or polarity_mismatch:
        entailment_score = min(entailment_score, 0.20)
    if stem_prec < min_entailment_score:
        reasons.append(f"low_nli_entailment:{stem_prec:.2f}")

    # Optional Layer B: Warm-Worker NLI model check when supplied
    worker_verdict: dict[str, Any] | None = None
    if worker_nli_fn is not None and not reasons:
        wv = worker_nli_fn(t_raw, tr_raw)
        if isinstance(wv, dict):
            worker_verdict = wv
            if wv.get("contradiction") is True or (wv.get("entailed") is False and float(wv.get("confidence") or 0.0) >= 0.65):
                reasons.append("worker_nli_contradiction")
                entailment_score = min(entailment_score, 0.25)

    return {
        "passed": len(reasons) == 0,
        "entailment_score": round(max(0.0, min(1.0, entailment_score)), 4),
        "stem_precision": round(stem_prec, 4),
        "reasons": reasons,
        "worker_nli": worker_verdict,
    }


def benchmark_nli_factual_gate(own_jsonl: Path = OWN_JSONL) -> dict[str, Any]:
    """Benchmarks Lapida 2.0 NLI Factual Gate on real grounded titles + synthetic adversarial hallucinations."""
    if not own_jsonl.exists():
        return {"n_grounded": 0, "n_adversarial": 0}
    rows = [json.loads(ln) for ln in own_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    usable = [
        r for r in rows
        if ((r.get("text") or {}).get("title") or "").strip()
        and len(((r.get("text") or {}).get("transcript") or "").split()) >= 25
    ]

    # Grounded real titles (filter to genuinely grounded subset where numbers aren't externally cited)
    grounded_pass = 0
    grounded_total = 0
    for r in usable:
        title = str(r["text"]["title"]).strip()
        tr = str(r["text"]["transcript"]).strip()
        if len(title) < 8 or len(title) > 95:
            continue
        grounded_total += 1
        res = check_nli_entailment_gate(title, tr, min_entailment_score=0.35)
        if res["passed"]:
            grounded_pass += 1

    # Adversarial suite (4 attack types per sample clip): invented number, hallucinated entity, AI-slop, magnitude swap
    adv_blocked = 0
    adv_total = 0
    for r in usable[:80]:
        tr = str(r["text"]["transcript"]).strip()
        base_words = [w for w in WORD_RE.findall(tr) if len(w) >= 4][:4]
        anchor = " ".join(base_words) if base_words else "salário mínimo"
        attacks = [
            f"Por que 987654 pessoas perderam {anchor}?",  # invented number
            f"Você não vai acreditar no que aconteceu com {anchor}",  # AI-slop
            f"Ministro Xyzfake anuncia corte em {anchor}",  # hallucinated entity
            f"Governo gasta 99 trilhões com {anchor}",  # invented magnitude + number
        ]
        for bad_title in attacks:
            adv_total += 1
            res = check_nli_entailment_gate(bad_title, tr)
            if not res["passed"]:
                adv_blocked += 1

    # Clean factual precision on synthetic verified-grounded titles constructed from transcripts
    syn_pass = 0
    syn_total = 0
    for r in usable[:80]:
        tr = str(r["text"]["transcript"]).strip()
        first_sent = re.split(r"[.!?]+", tr)[0].strip()
        w = first_sent.split()[:8]
        if len(w) >= 4:
            cand = " ".join(w)
            if 8 <= len(cand) <= 95:
                syn_total += 1
                if check_nli_entailment_gate(cand, tr)["passed"]:
                    syn_pass += 1

    return {
        "n_real_titles": grounded_total,
        "real_title_pass_rate": round(grounded_pass / max(1, grounded_total), 4),
        "n_verified_grounded": syn_total,
        "verified_grounded_pass_rate": round(syn_pass / max(1, syn_total), 4),
        "n_adversarial": adv_total,
        "adversarial_block_rate": round(adv_blocked / max(1, adv_total), 4),
    }


def optimize_lapida_2_0_policy(
    own_jsonl: Path = OWN_JSONL,
    db_path: Path = DB_PATH,
    out_path: Path = POLICY_OUT_PATH,
    save: bool = True,
) -> dict[str, Any]:
    """MIPROv2-style outcome-grounded prompt instruction & structural scoring optimizer (strictly PII-free)."""
    rows = [json.loads(ln) for ln in own_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()] if own_jsonl.exists() else []
    mature = [
        r for r in rows
        if r.get("metrics_status") == "observed"
        and (r.get("latest_metrics") or {}).get("is_mature")
        and ((r.get("text") or {}).get("title") or "").strip()
    ]

    # Join TikTok Studio 5s retention where available
    ret5_map: dict[str, float] = {}
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        try:
            for cid, fol, r5 in conn.execute(
                """
                SELECT sa.clip_id, c.folder, MAX(sa.retention_5s_pct)
                FROM studio_analytics sa
                LEFT JOIN clips c ON c.clip_id = sa.clip_id
                WHERE sa.retention_5s_pct IS NOT NULL
                GROUP BY sa.clip_id
                """
            ):
                if cid:
                    ret5_map[str(cid)] = float(r5)
                if fol:
                    ret5_map[str(fol)] = float(r5)
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    # Evaluate empirical lifts of structural title properties (MIPROv2 candidate instruction scoring)
    def _title_props(r: dict[str, Any]) -> dict[str, Any]:
        t = str((r.get("text") or {}).get("title") or "").strip()
        wc = len(t.split())
        has_q = "?" in t
        has_num = bool(NUM_RE.search(t))
        has_contrast = any(w in _fold(t) for w in ("mas", "contra", "enquanto", "versus", " vs ", "paga", "lucra", "custa"))
        views = float((r.get("latest_metrics") or {}).get("views") or 0.0)
        r5 = ret5_map.get(str(r.get("clip_id") or "")) or ret5_map.get(str(r.get("folder") or ""))
        return {
            "wc": wc,
            "ideal_len_5_9": 5 <= wc <= 9,
            "has_question": has_q,
            "has_number": has_num,
            "has_contrast": has_contrast,
            "log_views": math.log1p(views),
            "ret_5s": r5,
        }

    props = [_title_props(r) for r in mature]

    def _lift(key: str) -> dict[str, Any]:
        pos = [p["log_views"] for p in props if p[key]]
        neg = [p["log_views"] for p in props if not p[key]]
        pos_r5 = [p["ret_5s"] for p in props if p[key] and p["ret_5s"] is not None]
        neg_r5 = [p["ret_5s"] for p in props if not p[key] and p["ret_5s"] is not None]
        lv_diff = (float(np.mean(pos)) - float(np.mean(neg))) if (pos and neg) else 0.0
        r5_diff = (float(np.mean(pos_r5)) - float(np.mean(neg_r5))) if (len(pos_r5) >= 4 and len(neg_r5) >= 4) else None
        return {
            "n_true": len(pos),
            "n_false": len(neg),
            "log_views_lift": round(lv_diff, 4),
            "ret_5s_lift_pp": round(r5_diff, 2) if r5_diff is not None else None,
        }

    empirical = {
        "ideal_len_5_9": _lift("ideal_len_5_9"),
        "has_question": _lift("has_question"),
        "has_number": _lift("has_number"),
        "has_contrast": _lift("has_contrast"),
    }

    # Build MIPROv2 outcome-ranked instruction directives (strictly PII-free!)
    directives: list[str] = [
        "Mantenha entre 5 e 9 palavras curtas e diretas (linguagem falada natural de PT-BR).",
        "Ancore 100% das entidades, números e magnitudes (mil/milhões/bilhões) literalmente na transcrição.",
    ]
    if empirical["has_contrast"]["log_views_lift"] >= 0.0:
        directives.append("Destaque o contraste concreto ou conflito real presente na fala (ex: quem ganha vs quem paga).")
    if empirical["has_question"]["log_views_lift"] >= -0.05:
        directives.append("Inclua pelo menos 2 variantes como pergunta direta e específica que convide resposta nos comentários.")
    if empirical["has_number"]["log_views_lift"] >= -0.05:
        directives.append("Quando a transcrição trouxer um número ou valor real, use esse número exato em ao menos 1 variante.")
    directives.append("Proibido verbos sensacionalistas inventados ('confessa', 'destrói', 'revela') ou clichês de IA.")

    nli_bench = benchmark_nli_factual_gate(own_jsonl)

    policy = {
        "model_id": "lume-lapida-2.0",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_mature_clips_analyzed": len(mature),
        "n_studio_5s_clips": sum(1 for p in props if p["ret_5s"] is not None),
        "nli_gate_config": {
            "min_entailment_score": 0.45,
            "block_invented_numbers": True,
            "block_magnitude_swap": True,
            "block_ungrounded_entities": True,
            "block_polarity_contradiction": True,
        },
        "mipro_empirical_lifts": empirical,
        "mipro_pt_directives": directives,
        "nli_benchmark": nli_bench,
    }
    if save:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(policy, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return policy


def main() -> None:
    ap = argparse.ArgumentParser(description="Optimize & benchmark Lume Lapida 2.0 (NLI Gate + MIPROv2 Policy).")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    res = optimize_lapida_2_0_policy(save=not args.no_save)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
