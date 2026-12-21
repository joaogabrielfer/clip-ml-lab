#!/usr/bin/env python3
"""Phase 2 — Local Quantized LLM Best-of-N Hook Studio & Narrative Triage (Ollama + Phase 1 Reward Model).

Combines a lightweight local LLM (default: qwen2.5:3b via Ollama on 127.0.0.1:11434) with the
Phase 1 Bradley-Terry pairwise ranker (models/ranker_v1.json) and hard anti-reward-hacking gates:

  1) Best-of-N Title & Hook Studio (--mode rewrite):
     Generates N natural, anti-AI-slop titles grounded strictly in the clip transcript, enforces
     factual anchoring (rejecting invented numbers, AI cliches, and low lexical overlap), and
     ranks surviving candidates with the Phase 1 Reward Model.
  2) Stage-1.5 Narrative Triage (--mode triage):
     Runs scripts/scan_transcript.py (<0.2s CPU) on a long episode transcript (.clean.txt/.vtt/.srt)
     for either short (<60s) or monetizable (>=60s) windows, then uses the local LLM to evaluate
     narrative payoff, standalone clarity, and cut readiness.
  3) English-Subtitled Export Advisor (--mode en-export):
     Scores whether a PT-BR clip translates cleanly to an English-speaking audience without heavy
     domestic context, and drafts natural English hook variants.

Zero external API calls, zero paid tokens, zero media downloads.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from lapida_2_0 import POLICY_OUT_PATH as LAPIDA2_POLICY_PATH, check_nli_entailment_gate
from scan_transcript import load_used_windows, scan_episode
from score_candidates import DEFAULT_MODEL, build_candidate_from_args, load_model, score_record
from stylometry import NUM_RE, parse_srt_or_vtt

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_LLM = "qwen2.5:3b"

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


DEFAULT_WORKER_URL = "http://127.0.0.1:8766"


def call_worker_json(
    prompt: str,
    worker_url: str = DEFAULT_WORKER_URL,
    temperature: float = 0.2,
    max_new_tokens: int = 420,
    timeout: int = 90,
) -> tuple[dict[str, Any] | None, float, str | None, str | None]:
    """Lume Lapida 1.2: route strict-JSON generation to the warm Qwen3-4B GPU worker when online."""
    payload = json.dumps({
        "prompt": prompt,
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{worker_url.rstrip('/')}/generate_json",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return None, round(time.perf_counter() - t0, 2), f"worker_unavailable: {exc}", None

    elapsed = float(body.get("latency_sec") or round(time.perf_counter() - t0, 2))
    parsed = body.get("parsed")
    if isinstance(parsed, dict):
        return parsed, elapsed, None, str(body.get("model") or "warm-worker:Qwen/Qwen3-4B-Instruct-2507")
    return None, elapsed, f"Invalid JSON from warm worker: {str(body.get('raw_text') or '')[:160]}", None


def call_ollama_json(
    prompt: str,
    model_name: str = DEFAULT_LLM,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    temperature: float = 0.6,
    timeout: int = 120,
    prefer_worker: bool = True,
) -> tuple[dict[str, Any] | None, float, str | None]:
    """Calls warm Qwen3-4B GPU worker (Lapida 1.2) first when online, falling back cleanly to Ollama JSON mode."""
    if prefer_worker and ollama_url == DEFAULT_OLLAMA_URL and model_name == DEFAULT_LLM:
        w_out, w_dt, w_err, _w_model = call_worker_json(
            prompt, temperature=min(temperature, 0.35), max_new_tokens=420, timeout=min(timeout, 90)
        )
        if w_out is not None and not w_err:
            return w_out, w_dt, None

    payload = json.dumps({
        "model": model_name,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_ctx": 2048,
            "num_predict": 420,
        },
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return None, round(time.perf_counter() - t0, 2), f"Ollama connection error: {exc}"

    elapsed = round(time.perf_counter() - t0, 2)
    raw_text = (body.get("response") or "").strip()
    try:
        return json.loads(raw_text), elapsed, None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw_text, re.S)
        if m:
            try:
                return json.loads(m.group(0)), elapsed, None
            except json.JSONDecodeError:
                pass
        return None, elapsed, f"Invalid JSON from LLM: {raw_text[:180]}"


def extract_numbers(text: str) -> set[str]:
    return {m.group(0).replace(",", ".").rstrip("%") for m in NUM_RE.finditer(text or "")}


def check_anti_reward_hacking(title: str, transcript: str, overlap: float | None) -> tuple[bool, list[str]]:
    """Hard editorial guardrails + Lapida 2.0 NLI entailment gate (blocks hallucinated numbers/entities/slop)."""
    nli = check_nli_entailment_gate(title, transcript, min_entailment_score=0.35)
    reasons = list(nli["reasons"])
    if overlap is not None and overlap < 0.20 and not any(r.startswith("low_nli_entailment") for r in reasons):
        reasons.append(f"low_factual_overlap:{overlap:.2f}")
    return len(reasons) == 0, reasons


def run_rewrite_best_of_n(
    transcript: str,
    duration_sec: float,
    ranker_model: dict[str, Any],
    llm_model: str = DEFAULT_LLM,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    current_title: str = "",
    lang: str = "pt",
    n_variants: int = 6,
    srt_path: Path | None = None,
) -> dict[str, Any]:
    if srt_path and srt_path.exists():
        parsed = parse_srt_or_vtt(srt_path.read_text(encoding="utf-8", errors="replace"))
        transcript = parsed["transcript"] or transcript

    excerpt = transcript[:1400]
    if lang == "en":
        prompt = (
            f"You are an expert short-form video editor (TikTok / YouTube Shorts).\n"
            f"Read this {duration_sec:.0f}-second spoken clip transcript and write {n_variants} natural, punchy, human-sounding cover titles in English.\n"
            f"STRICT RULES:\n"
            f"- 4 to 10 words per title.\n"
            f"- Ground EVERY word in what is actually said in the transcript.\n"
            f"- NEVER invent numbers, statistics, or names not present in the transcript.\n"
            f"- NO clickbait AI slop ('You won't believe', 'Mind-blowing', 'The secret they').\n"
            f"- Favor concrete, conversational wording, direct questions, or vivid contrast.\n"
            f"- Also give 1 short opening-cut suggestion if the first sentence has filler.\n"
            f'Return strictly valid JSON: {{"titles": ["..."], "opening_cut_tip": "..."}}\n\n'
            f"TRANSCRIPT:\n{excerpt}"
        )
    else:
        mipro_block = ""
        if LAPIDA2_POLICY_PATH.exists():
            try:
                pol = json.loads(LAPIDA2_POLICY_PATH.read_text(encoding="utf-8"))
                dirs = pol.get("mipro_pt_directives") or []
                if dirs:
                    mipro_block = "\nDIRETRIZES EMPÍRICAS (Lapida 2.0 MIPROv2):\n" + "\n".join(f"- {d}" for d in dirs[:5]) + "\n"
            except Exception:
                pass
        prompt = (
            f"Você é um editor experiente de cortes virais curtos (TikTok / YouTube Shorts) em português do Brasil.\n"
            f"Leia esta transcrição de um corte de {duration_sec:.0f} segundos e crie {n_variants} títulos de capa naturais, diretos e humanos em PT-BR.\n"
            f"REGRAS RÍGIDAS:\n"
            f"- Entre 4 e 10 palavras por título.\n"
            f"- Use APENAS fatos, termos e números que realmente aparecem na transcrição (NUNCA invente números ou nomes).\n"
            f"- PROIBIDO clichês com cara de IA ('Você não vai acreditar', 'Descubra como', 'O segredo que', 'Chocante').\n"
            f"- Prefira linguagem falada/concreta, perguntas diretas ou contraste real (evite jargão burocrático seco).\n"
            f"- Dê também 1 dica curta sobre o corte dos primeiros 3 segundos.{mipro_block}\n"
            f'Retorne estritamente JSON válido: {{"titles": ["..."], "opening_cut_tip": "..."}}\n\n'
            f"TRANSCRIÇÃO:\n{excerpt}"
        )

    llm_used = llm_model
    llm_out, elapsed, err = None, 0.0, None
    if ollama_url == DEFAULT_OLLAMA_URL and llm_model == DEFAULT_LLM:
        w_out, w_dt, w_err, w_model = call_worker_json(prompt, temperature=0.25, max_new_tokens=420, timeout=90)
        if w_out is not None and not w_err:
            llm_out, elapsed, err = w_out, w_dt, None
            llm_used = w_model or "warm-worker:Qwen/Qwen3-4B-Instruct-2507"
    if llm_out is None:
        llm_out, elapsed, err = call_ollama_json(prompt, model_name=llm_model, ollama_url=ollama_url, prefer_worker=False)
    if err or not llm_out:
        return {"error": err or "empty_llm_response", "latency_sec": elapsed}

    raw_titles = [str(t).strip().strip('"“”') for t in (llm_out.get("titles") or []) if str(t).strip()]
    # Deduplicate case-insensitively
    seen_t: set[str] = set()
    uniq_titles: list[str] = []
    for t in raw_titles:
        k = t.lower()
        if k not in seen_t:
            seen_t.add(k)
            uniq_titles.append(t)

    def _try_farol_worker(cand_title: str, cid: str) -> dict[str, Any] | None:
        try:
            payload = json.dumps({
                "clip_id": cid,
                "title": cand_title,
                "transcript": transcript,
                "duration_sec": duration_sec,
                "lang": lang,
                "log_prediction": False,
            }).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:8766/score",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None
        return None

    reranker_used = str(ranker_model.get("model_version") or "lume-bateia")
    baseline_eval = None
    if current_title:
        b_rec = build_candidate_from_args(current_title, transcript, current_title, duration_sec, srt_path, "baseline")
        baseline_eval = score_record(b_rec, ranker_model)
        bf = _try_farol_worker(current_title, "baseline")
        if bf:
            baseline_eval = {**baseline_eval, "viral_score_0_100": bf["viral_score_0_100"], "tier": bf["tier"], "raw_score": bf["raw_score"], "p_breakout_3k": bf.get("p_breakout_3k"), "reranked_by": bf.get("model_version")}
            reranker_used = str(bf.get("model_version") or reranker_used)

    evaluated: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    farol_worker_available = True
    for idx, cand_title in enumerate(uniq_titles, 1):
        rec = build_candidate_from_args(cand_title, transcript, cand_title, duration_sec, srt_path, f"gen_{idx}")
        sc = score_record(rec, ranker_model)
        ov = rec["stylometry"].get("title_transcript_overlap")
        passed, gate_reasons = check_anti_reward_hacking(cand_title, transcript, ov)
        item = {
            **sc,
            "title_transcript_overlap": ov,
            "factual_gate_passed": passed,
            "factual_gate_reasons": gate_reasons,
        }
        if passed:
            if farol_worker_available:
                fs = _try_farol_worker(cand_title, f"gen_{idx}")
                if fs:
                    item["bateia_score_0_100"] = item["viral_score_0_100"]
                    item["viral_score_0_100"] = fs["viral_score_0_100"]
                    item["tier"] = fs["tier"]
                    item["raw_score"] = fs["raw_score"]
                    if fs.get("p_breakout_3k") is not None:
                        item["p_breakout_3k"] = fs["p_breakout_3k"]
                    item["reranked_by"] = fs.get("model_version")
                    reranker_used = str(fs.get("model_version") or reranker_used)
                else:
                    farol_worker_available = False
            evaluated.append(item)
        else:
            rejected.append(item)

    evaluated.sort(key=lambda r: (r["viral_score_0_100"], r["raw_score"]), reverse=True)
    rejected.sort(key=lambda r: (r["viral_score_0_100"], r["raw_score"]), reverse=True)

    winner = evaluated[0] if evaluated else (rejected[0] if rejected else None)
    score_lift = None
    if baseline_eval and winner:
        score_lift = round(winner["viral_score_0_100"] - baseline_eval["viral_score_0_100"], 1)

    return {
        "mode": "best_of_n_rewrite",
        "studio_version": "lume-lapida-2.0",
        "llm_model": llm_used,
        "ranker_version": reranker_used,
        "latency_sec": elapsed,
        "n_generated": len(uniq_titles),
        "n_passed_factual_gate": len(evaluated),
        "n_rejected_factual_gate": len(rejected),
        "opening_cut_tip": llm_out.get("opening_cut_tip"),
        "baseline_current_title": baseline_eval,
        "score_lift_vs_baseline": score_lift,
        "best_candidates": evaluated[:3],
        "rejected_candidates": rejected,
    }


def run_stage15_triage(
    transcript_path: Path,
    ranker_model: dict[str, Any],
    window_sec: float = 70.0,
    top_scan: int = 6,
    used_windows_path: Path | None = None,
    llm_model: str = DEFAULT_LLM,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    vid_filter = transcript_path.name.split(".")[0]
    used = load_used_windows(used_windows_path, vid_filter) if used_windows_path else []
    scanned = scan_episode(
        transcript_path=transcript_path,
        model=ranker_model,
        window_sec=window_sec,
        step_sec=10.0,
        top_k=top_scan,
        used_windows=used,
    )
    scan_elapsed = round(time.perf_counter() - t0, 3)

    triaged: list[dict[str, Any]] = []
    llm_total_sec = 0.0
    for win in scanned:
        prompt = (
            f"Avalie este trecho de {window_sec:.0f}s de uma transcrição para virar um corte curto (TikTok/Shorts).\n"
            f"Retorne estritamente JSON válido com:\n"
            f"- narrative_arc: inteiro de 1 a 5 (tem começo, tensão/argumento claro e fechamento/payoff?)\n"
            f"- standalone: inteiro de 1 a 5 (faz sentido sozinho sem assistir 10 minutos antes?)\n"
            f"- comment_spark: inteiro de 1 a 5 (tem opinião forte, preferência surpreendente, escolha binária 'X vs Y', contraste cultural ou provocação genuína que faz o público comentar/debater nos comentários?)\n"
            f"- verdict: 'cut' | 'trim_hook' | 'skip'\n"
            f"- suggested_title: título natural em PT-BR (4-10 palavras, sem clichê de IA, só fatos do trecho)\n"
            f"- reason: 1 frase objetiva explicando o veredito e o potencial de comentários.\n\n"
            f"JANELA {win['window']}:\n{win['excerpt_preview']}"
        )
        llm_out, dt, err = call_ollama_json(prompt, model_name=llm_model, ollama_url=ollama_url, temperature=0.3)
        llm_total_sec += dt
        if err or not llm_out:
            triaged.append({**win, "llm_triage": {"error": err}, "combined_score": win["viral_score_0_100"]})
            continue
        arc = max(1, min(5, int(llm_out.get("narrative_arc", 3))))
        standalone = max(1, min(5, int(llm_out.get("standalone", 3))))
        comment_spark = max(1, min(5, int(llm_out.get("comment_spark", 3))))
        # Combina 40% Phase 1 Reward Model (0-100) + 60% Phase 2 (Narrative + Standalone + Comment Spark)
        llm_pct = ((arc + standalone + 1.5 * comment_spark) / 17.5) * 100.0
        combined = round(0.4 * win["viral_score_0_100"] + 0.6 * llm_pct, 1)
        triaged.append({
            "window": win["window"],
            "duration_sec": win["duration_sec"],
            "duration_bucket": win["duration_bucket"],
            "phase1_viral_score": win["viral_score_0_100"],
            "phase1_tier": win["tier"],
            "llm_narrative_arc": arc,
            "llm_standalone": standalone,
            "llm_comment_spark": comment_spark,
            "llm_verdict": llm_out.get("verdict", "trim_hook"),
            "llm_suggested_title": llm_out.get("suggested_title", ""),
            "llm_reason": llm_out.get("reason", ""),
            "combined_score_0_100": combined,
            "opening_5s": win["opening_5s"],
        })

    triaged.sort(key=lambda r: r.get("combined_score_0_100", 0), reverse=True)
    return {
        "mode": "stage15_narrative_triage",
        "source_transcript": str(transcript_path),
        "window_sec": window_sec,
        "cpu_scan_sec": scan_elapsed,
        "llm_triage_sec": round(llm_total_sec, 2),
        "llm_model": llm_model,
        "shortlist": triaged,
    }


def run_en_export_eval(
    transcript: str,
    duration_sec: float,
    llm_model: str = DEFAULT_LLM,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> dict[str, Any]:
    prompt = (
        f"You are an international short-form content strategist.\n"
        f"Evaluate whether this {duration_sec:.0f}-second Portuguese spoken clip can succeed with English subtitles for a US/UK/global audience.\n"
        f"Flag if it relies heavily on domestic Brazilian laws, acronyms, or local politicians that global viewers won't recognize.\n"
        f"Return strictly valid JSON:\n"
        f'{{"exportable": true/false, "context_barrier": "low"|"medium"|"high", "global_angle": "1 sentence", '
        f'"en_titles": ["3 natural native English short-form titles grounded in the transcript"], '
        f'"en_opening_hook_subtitle": "punchy natural English translation of the opening 3-5s"}}\n\n'
        f"PORTUGUESE TRANSCRIPT:\n{transcript[:1400]}"
    )
    llm_out, elapsed, err = call_ollama_json(prompt, model_name=llm_model, ollama_url=ollama_url, temperature=0.4)
    if err or not llm_out:
        return {"error": err or "empty_llm_response", "latency_sec": elapsed}
    return {
        "mode": "en_export_advisor",
        "llm_model": llm_model,
        "latency_sec": elapsed,
        **llm_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Local LLM Hook Studio & Narrative Triage (Ollama + Ranker v1).")
    parser.add_argument("--mode", choices=["rewrite", "triage", "en-export"], default="rewrite")
    parser.add_argument("--llm", type=str, default=DEFAULT_LLM, help="Local Ollama model name (default: qwen2.5:3b).")
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Phase 1 ranker_v1.json path.")
    parser.add_argument("--transcript-file", type=Path, help="Long episode .clean.txt/.vtt/.srt for --mode triage.")
    parser.add_argument("--used-windows", type=Path, help="Optional USED-WINDOWS.txt for --mode triage.")
    parser.add_argument("--window", type=float, default=70.0, help="Window duration (s) for triage (e.g. 35 or 70).")
    parser.add_argument("--top-scan", type=int, default=5, help="Top CPU-scanned windows to send to local LLM.")
    parser.add_argument("--folder", type=Path, help="Clip folder with sample.srt + descricao.txt (read-only).")
    parser.add_argument("--srt", type=Path, help="Clip .srt/.vtt file.")
    parser.add_argument("--transcript", type=str, default="", help="Inline clip transcript text.")
    parser.add_argument("--current-title", type=str, default="", help="Optional baseline title to benchmark against.")
    parser.add_argument("--duration", type=float, default=45.0)
    parser.add_argument("--lang", choices=["pt", "en"], default="pt")
    parser.add_argument("--n", type=int, default=6, help="Number of Best-of-N candidates to generate.")
    args = parser.parse_args()

    ranker_model = load_model(args.model)

    if args.mode == "triage":
        if not args.transcript_file:
            raise ValueError("--transcript-file is required for --mode triage")
        out = run_stage15_triage(
            transcript_path=args.transcript_file,
            ranker_model=ranker_model,
            window_sec=args.window,
            top_scan=args.top_scan,
            used_windows_path=args.used_windows,
            llm_model=args.llm,
            ollama_url=args.ollama_url,
        )
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    srt_path = args.srt
    transcript = args.transcript
    current_title = args.current_title
    if args.folder:
        cand_srt = args.folder / "sample.srt"
        if cand_srt.exists():
            srt_path = cand_srt
        desc_p = args.folder / "descricao.txt"
        if not current_title and desc_p.exists():
            current_title = desc_p.read_text(encoding="utf-8", errors="replace").strip().splitlines()[0][:100]

    if srt_path and srt_path.exists() and not transcript:
        transcript = parse_srt_or_vtt(srt_path.read_text(encoding="utf-8", errors="replace"))["transcript"]

    if args.mode == "en-export":
        out = run_en_export_eval(transcript, args.duration, llm_model=args.llm, ollama_url=args.ollama_url)
    else:
        out = run_rewrite_best_of_n(
            transcript=transcript,
            duration_sec=args.duration,
            ranker_model=ranker_model,
            llm_model=args.llm,
            ollama_url=args.ollama_url,
            current_title=current_title,
            lang=args.lang,
            n_variants=args.n,
            srt_path=srt_path,
        )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
