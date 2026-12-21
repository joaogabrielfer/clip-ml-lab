#!/usr/bin/env python3
"""Modal L40S wrapper for isolated Lume Farol 4.0-alpha Qwen3-4B-4bit feature extraction.

Avoids contending with the local 6 GB GPU when a production agent holds `./lume worker`.
Privacy & safety invariants (identical to `scripts/modal_teacher.py`):
  - Sends ONLY anonymized clip records (`clip_id`, `duration_sec`, `text` fields).
  - Zero raw video/audio files, zero SQLite databases, zero `.env` secrets uploaded.
  - Uses exact 4-bit NF4 `Qwen/Qwen3-4B-Instruct-2507` + shared `farol4_features_core` /
    `farol4_forward` code so cached vectors match local inference identically.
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
    .add_local_file(str(SCRIPTS_DIR / "farol4_forward.py"), "/app/farol4_forward.py")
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
    import os
    import sys

    sys.path.insert(0, "/app")
    os.environ["HF_HOME"] = "/hf-cache"

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from farol4_forward import extract_single_clip_farol4, get_yes_no_tensors, score_null_rubric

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
    yes_t, no_t = get_yes_no_tensors(tok, next(model.parameters()).device)
    null_logits = score_null_rubric(model, tok, yes_t, no_t)
    print(f"[modal-farol4] Null logits: {null_logits}", flush=True)

    cids: list[str] = []
    l60_list, l70_list, l80_list, hook_list, surp_list = [], [], [], [], []
    rub_clips: dict[str, Any] = {}

    for idx, r in enumerate(records, 1):
        res = extract_single_clip_farol4(model, tok, r, yes_t, no_t, null_logits=null_logits, include_title=include_title)
        vecs = res["layers"]
        cid = str(r["clip_id"])
        cids.append(cid)
        l60_list.append(vecs["l60"]); l70_list.append(vecs["l70"]); l80_list.append(vecs["l80"])
        hook_list.append(vecs["hook_l70"])
        surp_list.append(res["surprisal"])
        rub_clips[cid] = {"raw": res["rubric_raw_logits"], "cal": res["rubric_cal_logits"], "prob": res["rubric_cal_probs"]}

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
