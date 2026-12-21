#!/usr/bin/env python3
"""Modal L40S wrapper for isolated Lume Farol 4.0-alpha Qwen3-4B-4bit feature extraction.

Avoids contending with the local 6 GB GPU when a production agent holds `./lume worker`.
Privacy & safety invariants (identical to `scripts/modal_teacher.py`):
  - Sends ONLY anonymized clip records (`clip_id`, `duration_sec`, `text` fields).
  - Zero raw video/audio files, zero SQLite databases, zero `.env` secrets uploaded.
  - Uses exact 4-bit NF4 `Qwen/Qwen3-4B-Instruct-2507` + shared `farol4_features_core` /
    `extract_farol4_features` code so cached vectors match local inference identically.
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import modal

app = modal.App("lume-farol4-extract")
hf_vol = modal.Volume.from_name("lume-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=5.15.0",
        "accelerate>=1.0.0",
        "bitsandbytes>=0.45.0",
        "huggingface_hub>=0.30.0",
        "numpy>=1.26.0",
        "sentencepiece",
        "safetensors",
        "hf_xet",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/hf-cache"})
    .add_local_file(str(SCRIPTS_DIR / "farol4_features_core.py"), "/app/farol4_features_core.py")
    .add_local_file(str(SCRIPTS_DIR / "extract_farol4_features.py"), "/app/extract_farol4_features.py")
)


def _trim_record_for_cloud(rec: dict[str, Any]) -> dict[str, Any]:
    txt = rec.get("text") or {}
    return {
        "clip_id": str(rec["clip_id"]),
        "duration_sec": float(rec.get("duration_sec") or (rec.get("production") or {}).get("duration_sec") or 0.0),
        "text": {
            "title": str(txt.get("title") or ""),
            "first_5s_text": str(txt.get("first_5s_text") or ""),
            "transcript": str(txt.get("transcript") or ""),
            "language": str(txt.get("language") or "pt"),
        },
    }


@app.function(gpu="L40S", memory=32768, timeout=1800, volumes={"/hf-cache": hf_vol}, image=image)
def extract_farol4_remote(
    records: list[dict[str, Any]],
    model_id: str,
    include_title: bool,
    meta: dict[str, Any],
) -> dict[str, Any]:
    import copy
    import os
    import sys

    sys.path.insert(0, "/app")
    os.environ["HF_HOME"] = "/hf-cache"

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from farol4_features_core import (
        DEFAULT_HOOK_MAX_LEN,
        DEFAULT_LAYER_FRACS,
        DEFAULT_MAX_LEN,
        DEFAULT_MAX_TRANSCRIPT_CHARS,
        PROMPT_EOL_SUFFIX,
        RUBRIC_DIMS_6,
        build_farol4_full_prompt,
        build_farol4_hook_prompt,
        build_null_clip_card,
        build_rubric_prefix,
        build_rubric_suffix,
        calibrate_rubric_logits,
        compute_surprisal_features,
        logit_to_prob,
    )

    t0 = time.perf_counter()
    print(f"[modal-farol4] GPU={torch.cuda.get_device_name(0)} | loading {model_id} (4bit NF4)...", flush=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    model.eval()
    backbone = model.model
    dev = next(backbone.parameters()).device

    def _yes_no_tensors():
        yes_raw = [tok.encode(s, add_special_tokens=False)[0] for s in ("Sim", "SIM", "Yes", "YES", " Sim", " Yes") if tok.encode(s, add_special_tokens=False)]
        no_raw = [tok.encode(s, add_special_tokens=False)[0] for s in ("Não", "Nao", "NÃO", "No", "NO", " Não", " Nao", " No") if tok.encode(s, add_special_tokens=False)]
        ys, ns = set(yes_raw), set(no_raw)
        ov = ys & ns
        return torch.tensor(sorted(ys - ov), device=dev), torch.tensor(sorted(ns - ov), device=dev)

    def _clone_cache(past: Any) -> Any:
        if hasattr(past, "key_cache") and hasattr(past, "value_cache"):
            cloned = type(past)()
            for k, v in zip(past.key_cache, past.value_cache):
                cloned.key_cache.append(k.clone())
                cloned.value_cache.append(v.clone())
            if hasattr(past, "_seen_tokens"):
                cloned._seen_tokens = past._seen_tokens
            return cloned
        if hasattr(past, "layers"):
            return copy.deepcopy(past)
        return tuple((k.clone(), v.clone()) for k, v in past)

    def _score_rubric(prefix: str, yes_t: Any, no_t: Any, max_prefix_len: int = 704) -> dict[str, float]:
        pinp = tok(prefix, return_tensors="pt", truncation=True, max_length=max_prefix_len).to(dev)
        p_len = int(pinp["input_ids"].shape[1])
        with torch.no_grad():
            pout = model(**pinp, use_cache=True)
            base_kv = pout.past_key_values
            del pout
        can_crop = bool(hasattr(base_kv, "crop") and getattr(base_kv, "is_croppable", True))
        scores: dict[str, float] = {}
        for dim_key, question in RUBRIC_DIMS_6:
            suf = build_rubric_suffix(question)
            sinp = tok(suf, return_tensors="pt", add_special_tokens=False).to(dev)
            s_len = int(sinp["input_ids"].shape[1])
            attn = torch.ones((1, p_len + s_len), dtype=pinp["attention_mask"].dtype, device=dev)
            cache_pos = torch.arange(p_len, p_len + s_len, dtype=torch.long, device=dev)
            kv_arg = base_kv if can_crop else _clone_cache(base_kv)
            with torch.no_grad():
                try:
                    out = model(
                        input_ids=sinp["input_ids"],
                        attention_mask=attn,
                        past_key_values=kv_arg,
                        cache_position=cache_pos,
                        use_cache=can_crop,
                    )
                except TypeError:
                    out = model(
                        input_ids=sinp["input_ids"],
                        attention_mask=attn,
                        past_key_values=kv_arg,
                        use_cache=can_crop,
                    )
                logits = out.logits[0, -1, :].float()
                l_yes = float(torch.logsumexp(logits[yes_t], dim=0).item())
                l_no = float(torch.logsumexp(logits[no_t], dim=0).item())
                scores[dim_key] = round(l_yes - l_no, 5)
                del out
                if can_crop:
                    try:
                        base_kv.crop(-s_len)
                    except ValueError:
                        base_kv.crop(p_len)
                else:
                    del kv_arg
        del base_kv
        return scores

    yes_t, no_t = _yes_no_tensors()
    null_prefix = f"Você é um editor rigoroso de cortes virais curtos em PT-BR.\n{build_null_clip_card()}\n\n"
    null_logits = _score_rubric(null_prefix, yes_t, no_t, max_prefix_len=256)
    print(f"[modal-farol4] Null logits: {null_logits}", flush=True)

    cids: list[str] = []
    l60_list, l70_list, l80_list, hook_list, surp_list = [], [], [], [], []
    rub_clips: dict[str, Any] = {}

    for idx, r in enumerate(records, 1):
        full_p = build_farol4_full_prompt(r, max_transcript_chars=DEFAULT_MAX_TRANSCRIPT_CHARS, include_title=include_title)
        inp = tok(full_p, return_tensors="pt", truncation=True, max_length=DEFAULT_MAX_LEN).to(dev)
        with torch.no_grad():
            out = model(**inp, use_cache=False, output_hidden_states=True)
            hs = out.hidden_states
            n_st = len(hs)
            idxs = [max(1, min(n_st - 1, round(f * (n_st - 1)))) for f in DEFAULT_LAYER_FRACS]
            vs = []
            for li in idxs:
                v = hs[li][0, -1, :].float()
                vs.append((v / v.norm().clamp(min=1e-8)).cpu().numpy().astype(np.float32))
            seq_len = int(inp["input_ids"].shape[1])
            if seq_len >= 6:
                ls = out.logits[0, :-1, :].float()
                tg = inp["input_ids"][0, 1:]
                t_start = 0
                t_end = seq_len - 1
                if "Transcript: " in full_p:
                    hdr = full_p.split("Transcript: ", 1)[0] + "Transcript: "
                    t_start = max(0, len(tok.encode(hdr, add_special_tokens=True)) - 1)
                if full_p.endswith(PROMPT_EOL_SUFFIX):
                    body_no_suf = full_p[: -len(PROMPT_EOL_SUFFIX)]
                    t_end = min(seq_len - 1, max(t_start + 1, len(tok.encode(body_no_suf, add_special_tokens=True)) - 1))
                if t_end - t_start < 4:
                    t_start, t_end = 0, seq_len - 1
                ls_span = ls[t_start:t_end]
                tg_span = tg[t_start:t_end]
                lse = torch.logsumexp(ls_span, dim=-1)
                tl = ls_span.gather(1, tg_span.unsqueeze(-1)).squeeze(-1)
                surp = (lse - tl).cpu().numpy()
                ent_chunks = []
                for s0 in range(0, ls_span.shape[0], 64):
                    sl = ls_span[s0 : s0 + 64]
                    lp = sl - lse[s0 : s0 + 64].unsqueeze(-1)
                    ent_chunks.append((-(lp.exp() * lp).sum(dim=-1)).cpu().numpy())
                surp_vec = compute_surprisal_features(surp, np.concatenate(ent_chunks, axis=0))
            else:
                surp_vec = np.zeros(18, dtype=np.float32)
            del out, hs

        hp = build_farol4_hook_prompt(r, include_title=include_title)
        hinp = tok(hp, return_tensors="pt", truncation=True, max_length=DEFAULT_HOOK_MAX_LEN).to(dev)
        with torch.no_grad():
            hout = backbone(**hinp, use_cache=False, output_hidden_states=True)
            hi = max(1, min(len(hout.hidden_states) - 1, round(0.70 * (len(hout.hidden_states) - 1))))
            hv = hout.hidden_states[hi][0, -1, :].float()
            hv_np = (hv / hv.norm().clamp(min=1e-8)).cpu().numpy().astype(np.float32)
            del hout

        rpref = build_rubric_prefix(r, max_transcript_chars=DEFAULT_MAX_TRANSCRIPT_CHARS, include_title=include_title)
        raw_r = _score_rubric(rpref, yes_t, no_t, max_prefix_len=DEFAULT_MAX_LEN - 64)
        cal_r = calibrate_rubric_logits(raw_r, null_logits)
        prob_r = {k: round(logit_to_prob(v), 5) for k, v in cal_r.items()}

        cid = str(r["clip_id"])
        cids.append(cid)
        l60_list.append(vs[0]); l70_list.append(vs[1]); l80_list.append(vs[2])
        hook_list.append(hv_np)
        surp_list.append(surp_vec)
        rub_clips[cid] = {"raw": raw_r, "cal": cal_r, "prob": prob_r}

        if idx % 100 == 0 or idx == len(records):
            el = time.perf_counter() - t0
            print(f"[modal-farol4] {idx}/{len(records)} | {el/idx:.3f}s/clip | total={el:.1f}s", flush=True)

    meta_arr = np.array(json.dumps(meta, sort_keys=True))
    cid_arr = np.array(cids)
    bl = io.BytesIO()
    np.savez_compressed(
        bl,
        clip_ids=cid_arr,
        l60=np.stack(l60_list, axis=0),
        l70=np.stack(l70_list, axis=0),
        l80=np.stack(l80_list, axis=0),
        hook_l70=np.stack(hook_list, axis=0),
        meta_json=meta_arr,
    )
    bs = io.BytesIO()
    np.savez_compressed(bs, clip_ids=cid_arr, features=np.stack(surp_list, axis=0), meta_json=meta_arr)
    hf_vol.commit()

    return {
        "n_processed": len(cids),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "layers_bytes": bl.getvalue(),
        "surprisal_bytes": bs.getvalue(),
        "rubric_obj": {"_meta": meta, "null_logits": null_logits, "clips": rub_clips},
    }


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-4B-Instruct-2507", corpus: str = "all", content_only: bool = False) -> None:
    from extract_farol4_features import DEFAULT_MODEL, _load_br_left_records
    from farol4_features_core import expected_meta
    from prism_bench import DATA_DIR, _load_own_mature

    m_id = model or DEFAULT_MODEL
    include_title = not content_only
    suffix = "_content" if content_only else ""
    meta = expected_meta(m_id, include_title=include_title)

    recs: list[dict[str, Any]] = []
    if corpus in ("own", "all"):
        recs.extend(_load_own_mature())
    if corpus in ("br_left", "all"):
        recs.extend(_load_br_left_records())
    seen: set[str] = set()
    payload: list[dict[str, Any]] = []
    for r in recs:
        cid = str(r.get("clip_id") or "")
        if cid and cid not in seen:
            seen.add(cid)
            payload.append(_trim_record_for_cloud(r))

    print(f"[modal-farol4] Sending {len(payload)} anonymized text cards (corpus={corpus}, include_title={include_title})...", flush=True)
    res = extract_farol4_remote.remote(payload, m_id, include_title, meta)

    lp = DATA_DIR / f"farol4_qwen3_4b_layers{suffix}.npz"
    sp = DATA_DIR / f"farol4_surprisal{suffix}.npz"
    rp = DATA_DIR / f"farol4_rubric_calibrated{suffix}.json"
    lp.write_bytes(res["layers_bytes"])
    sp.write_bytes(res["surprisal_bytes"])
    rp.write_text(json.dumps(res["rubric_obj"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[modal-farol4] Saved {res['n_processed']} clips in {res['elapsed_sec']}s -> {lp.name}, {sp.name}, {rp.name}", flush=True)
