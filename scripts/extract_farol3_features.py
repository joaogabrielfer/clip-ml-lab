#!/usr/bin/env python3
"""Extract & incrementally cache local Lume Farol 3.0 features (Qwen3-4B).

Loads `Qwen/Qwen3-4B-Instruct-2507` ONCE on the local 6 GB GPU and incrementally caches:
  1. `data/qwen3_4b_embeddings.npz`       — Full-clip embeddings (100% coverage of mature own clips)
  2. `data/qwen3_4b_hook_embeddings.npz`  — Opening-5s hook embeddings
  3. `data/qwen3_4b_beats_embeddings.npz` — 4-Beat Narrative Trajectory (`mid_embeddings` + `payoff_embeddings`)
  4. `data/qwen3_4b_rubric_features.json` — 6-Dimension Zero-Shot Viral Rubric calibrated Yes/No log-probs

Zero cloud dependency at runtime — every feature here is computable locally in `./lume package`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from build_phase3_dataset import _clip_card
from prism_bench import DATA_DIR, _load_own_mature
from score_v2_0 import _embed_prompt, _hook_prompt

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
FULL_CACHE = DATA_DIR / "qwen3_4b_embeddings.npz"
HOOK_CACHE = DATA_DIR / "qwen3_4b_hook_embeddings.npz"
BEATS_CACHE = DATA_DIR / "qwen3_4b_beats_embeddings.npz"
RUBRIC_CACHE = DATA_DIR / "qwen3_4b_rubric_features.json"

RUBRIC_DIMS: list[tuple[str, str]] = [
    ("scroll_stop_hook", "Os primeiros 5 segundos criam tensão imediata, curiosidade ou provocação que fazem a pessoa parar de rolar o feed?"),
    ("debate_polarity", "O trecho apresenta uma opinião forte, contraste direto ou tese controversa que divide opiniões nos comentários?"),
    ("br_relatability", "O assunto conecta com o cotidiano concreto do brasileiro (salário, trabalho, cultura pop, futebol, preços, política real)?"),
    ("self_contained", "O corte faz sentido completo sozinho, sem depender de contexto externo não explicado no próprio vídeo?"),
    ("comment_bait", "O trecho provoca as pessoas a concordarem, discordarem ou comentarem uma experiência própria?"),
    ("emotional_stakes", "Há carga emocional clara (indignação, ironia, humor afiado, surpresa ou urgência) em vez de tom acadêmico seco?"),
]


def split_transcript_beats(transcript: str, first_5s: str = "") -> tuple[str, str, str]:
    """Splits spoken transcript into (hook, middle_escalation, ending_payoff) beats."""
    words = (transcript or "").strip().split()
    n = len(words)
    hook = (first_5s or "").strip() or " ".join(words[: min(20, n)])
    if n <= 24:
        return hook, " ".join(words), " ".join(words[-min(18, n):])
    s1 = max(12, int(n * 0.22))
    s2 = max(s1 + 8, int(n * 0.78))
    mid = " ".join(words[s1:s2]).strip() or " ".join(words[:n])
    payoff = " ".join(words[s2:]).strip() or " ".join(words[-20:])
    return hook, mid, payoff


def beat_prompts(rec: dict[str, Any]) -> tuple[str, str]:
    txt = rec.get("text") or {}
    title = (txt.get("title") or "").strip()
    _, mid, payoff = split_transcript_beats(txt.get("transcript") or "", txt.get("first_5s_text") or "")
    mid_p = (
        "Analyze the narrative escalation, concrete example, and retention momentum in the middle of this short-form clip:\n"
        f"Title: {title}\nMiddle: {mid[:380]}"
    )
    payoff_p = (
        "Analyze the punchline, resolution, twist, or comment-provoking payoff at the ending of this short-form clip:\n"
        f"Title: {title}\nEnding: {payoff[:260]}"
    )
    return mid_p, payoff_p


def _load_npz_map(path: Path, key: str = "embeddings") -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    z = np.load(path, allow_pickle=False)
    if key not in z:
        return {}
    return {str(c): v.astype(np.float32) for c, v in zip(z["clip_ids"], z[key])}


def _save_npz_map(path: Path, data: dict[str, np.ndarray]) -> None:
    ids = sorted(data.keys())
    np.savez_compressed(path, clip_ids=np.array(ids), embeddings=np.stack([data[k] for k in ids], axis=0))


def main() -> int:
    p = argparse.ArgumentParser(description="Extract Lume Farol 3.0 local embeddings, 4-beat trajectory & 6-dim viral rubric.")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--skip-rubric", action="store_true")
    args = p.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.perf_counter()
    own = _load_own_mature()
    full_map = _load_npz_map(FULL_CACHE)
    hook_map = _load_npz_map(HOOK_CACHE)
    mid_map = _load_npz_map(BEATS_CACHE, "mid_embeddings")
    payoff_map = _load_npz_map(BEATS_CACHE, "payoff_embeddings")
    rubric_map: dict[str, dict[str, float]] = (
        json.loads(RUBRIC_CACHE.read_text(encoding="utf-8")) if RUBRIC_CACHE.exists() else {}
    )

    need_full = [r for r in own if str(r["clip_id"]) not in full_map]
    need_hook = [r for r in own if str(r["clip_id"]) not in hook_map]
    need_beats = [r for r in own if str(r["clip_id"]) not in mid_map or str(r["clip_id"]) not in payoff_map]
    need_rubric = [] if args.skip_rubric else [r for r in own if str(r["clip_id"]) not in rubric_map]

    print(
        f"[farol3-extract] own_mature={len(own)} | need_full={len(need_full)} | need_hook={len(need_hook)} "
        f"| need_beats={len(need_beats)} | need_rubric={len(need_rubric)}",
        flush=True,
    )
    if not (need_full or need_hook or need_beats or need_rubric):
        print("[farol3-extract] Everything already cached 100%!", flush=True)
        return 0

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_cfg,
        device_map={"": 0} if torch.cuda.is_available() else "auto",
        dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
    )
    model.eval()
    backbone = model.model

    def encode_one(text: str, max_len: int) -> np.ndarray:
        inp = tok(text, return_tensors="pt", truncation=True, max_length=max_len).to(backbone.device)
        with torch.no_grad():
            h = backbone(**inp, use_cache=False).last_hidden_state[0].float()
            m = h.mean(dim=0)
            l = h[-1]
            v = 0.5 * (m / (m.norm() + 1e-8) + l / (l.norm() + 1e-8))
            return (v / (v.norm() + 1e-8)).cpu().numpy().astype(np.float32)

    for r in need_full:
        full_map[str(r["clip_id"])] = encode_one(_embed_prompt(r), max_len=256)
    if need_full:
        _save_npz_map(FULL_CACHE, full_map)
        print(f"[farol3-extract] Saved {len(full_map)} full embeddings -> {FULL_CACHE.name}", flush=True)

    for r in need_hook:
        hook_map[str(r["clip_id"])] = encode_one(_hook_prompt(r), max_len=128)
    if need_hook:
        _save_npz_map(HOOK_CACHE, hook_map)
        print(f"[farol3-extract] Saved {len(hook_map)} hook embeddings -> {HOOK_CACHE.name}", flush=True)

    for idx, r in enumerate(need_beats, 1):
        mp, pp = beat_prompts(r)
        cid = str(r["clip_id"])
        mid_map[cid] = encode_one(mp, max_len=160)
        payoff_map[cid] = encode_one(pp, max_len=128)
        if idx % 50 == 0 or idx == len(need_beats):
            print(f"[farol3-extract] beats {idx}/{len(need_beats)}", flush=True)
    if need_beats:
        ids = sorted(set(mid_map.keys()) & set(payoff_map.keys()))
        np.savez_compressed(
            BEATS_CACHE,
            clip_ids=np.array(ids),
            mid_embeddings=np.stack([mid_map[k] for k in ids], axis=0),
            payoff_embeddings=np.stack([payoff_map[k] for k in ids], axis=0),
        )
        print(f"[farol3-extract] Saved {len(ids)} 4-beat embeddings -> {BEATS_CACHE.name}", flush=True)

    if need_rubric:
        yes_ids = [tok.encode(s, add_special_tokens=False)[0] for s in ("Sim", "SIM", "Yes", "YES")]
        no_ids = [tok.encode(s, add_special_tokens=False)[0] for s in ("Não", "Nao", "NÃO", "No", "NO")]
        yes_t = torch.tensor(sorted(set(yes_ids)), device=model.device)
        no_t = torch.tensor(sorted(set(no_ids)), device=model.device)

        for idx, r in enumerate(need_rubric, 1):
            card = _clip_card(r, max_transcript_chars=420)
            scores: dict[str, float] = {}
            for dim_key, question in RUBRIC_DIMS:
                prompt = (
                    "Você é um editor rigoroso de cortes virais curtos em PT-BR.\n"
                    f"{card}\n\n"
                    f"Pergunta: {question}\n"
                    "Responda apenas Sim ou Não: "
                )
                inp = tok(prompt, return_tensors="pt", truncation=True, max_length=320).to(model.device)
                with torch.no_grad():
                    logits = model(**inp, use_cache=False).logits[0, -1, :].float()
                    l_yes = float(torch.logsumexp(logits[yes_t], dim=0).item())
                    l_no = float(torch.logsumexp(logits[no_t], dim=0).item())
                    p_yes = 1.0 / (1.0 + np.exp(-np.clip(l_yes - l_no, -20.0, 20.0)))
                    scores[dim_key] = round(float(p_yes), 5)
            rubric_map[str(r["clip_id"])] = scores
            if idx % 30 == 0 or idx == len(need_rubric):
                RUBRIC_CACHE.write_text(json.dumps(rubric_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                print(f"[farol3-extract] rubric {idx}/{len(need_rubric)}", flush=True)

    print(f"[farol3-extract] DONE in {time.perf_counter() - t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
