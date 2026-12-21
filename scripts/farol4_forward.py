#!/usr/bin/env python3
"""Packed forwards for Lume Farol 4.0 features (shared by the local extractor, `./lume worker` & Modal).

Each clip needs two transcript prefills: the analysis prompt (PromptEOL layers + surprisal) and the PT-BR editor
prompt (rubric). The six rubric questions are packed behind the second one in a single sequence:

    [ editor role + clip card ][ Q1 ][ Q2 ] ... [ Q6 ]

A 4D attention mask lets each question attend to the card and to itself only, and `position_ids` restart at the
card length for every question, so each one sees exactly what it would see alone. This needs no KV-cache
cloning/cropping and is verified against separate forwards in `tests/test_farol4_forward.py`.

Only `farol4_features_core` is imported at module level (torch stays lazy) so the file can be shipped to Modal.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from farol4_features_core import (
    DEFAULT_HOOK_MAX_LEN,
    DEFAULT_LAYER_FRACS,
    DEFAULT_MAX_LEN,
    DEFAULT_MAX_TRANSCRIPT_CHARS,
    PROMPT_EOL_SUFFIX,
    RUBRIC_DIMS_6,
    SURPRISAL_FEATURE_NAMES,
    build_farol4_hook_prompt,
    build_farol4_prefix,
    build_null_rubric_prefix,
    build_rubric_branch,
    build_rubric_prefix,
    calibrate_rubric_logits,
    compute_surprisal_features,
    logit_to_prob,
)

YES_FORMS = ("Sim", "SIM", "Yes", "YES", " Sim", " Yes")
NO_FORMS = ("Não", "Nao", "NÃO", "No", "NO", " Não", " Nao", " No")


def select_layer_indices(n_states: int, fracs: tuple[float, ...]) -> list[int]:
    return [max(1, min(n_states - 1, round(f * (n_states - 1)))) for f in fracs]


def get_yes_no_tensors(tokenizer: Any, device: Any) -> tuple[Any, Any]:
    import torch

    def _first_ids(forms: tuple[str, ...]) -> set[int]:
        encoded = (tokenizer.encode(s, add_special_tokens=False) for s in forms)
        return {ids[0] for ids in encoded if ids}

    yes, no = _first_ids(YES_FORMS), _first_ids(NO_FORMS)
    overlap = yes & no
    return (
        torch.tensor(sorted(yes - overlap), device=device),
        torch.tensor(sorted(no - overlap), device=device),
    )


def transcript_token_start(offsets: list[tuple[int, int]], char_start: int) -> int:
    """Index of the first token covering transcript text.

    BPE merges the space of `"Transcript: "` into the first spoken word, so re-tokenizing the header alone
    over-counts by one token and silently drops the opening word. Character offsets are exact.
    """
    return next((i for i, (_, end) in enumerate(offsets) if end > char_start), len(offsets))


def pack_branches(
    prefix_ids: list[int], branches: list[list[int]]
) -> tuple[list[int], list[int], np.ndarray, list[int]]:
    """Returns `(input_ids, position_ids, allowed[T, T], last-token index of each branch)`."""
    p = len(prefix_ids)
    ids, positions = list(prefix_ids), list(range(p))
    total = p + sum(len(b) for b in branches)
    allowed = np.zeros((total, total), dtype=bool)
    allowed[:p, :p] = np.tril(np.ones((p, p), dtype=bool))
    ends: list[int] = []
    for branch in branches:
        s, n = len(ids), len(branch)
        ids.extend(branch)
        positions.extend(range(p, p + n))
        allowed[s : s + n, :p] = True
        allowed[s : s + n, s : s + n] = np.tril(np.ones((n, n), dtype=bool))
        ends.append(s + n - 1)
    return ids, positions, allowed, ends


def _unit(v: Any) -> np.ndarray:
    v = v.float()
    return (v / v.norm().clamp(min=1e-8)).cpu().numpy().astype(np.float32)


def _yes_no_logit(logits: Any, yes_t: Any, no_t: Any) -> float:
    import torch

    return round(float((torch.logsumexp(logits[yes_t], 0) - torch.logsumexp(logits[no_t], 0)).item()), 5)


def _token_surprisal_entropy(model: Any, hidden: Any, targets: Any, chunk: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """`S(t)` and `H(t)` from final hidden states, applying `lm_head` in chunks to keep peak VRAM flat."""
    import torch

    surp, ent = [], []
    for s in range(0, int(targets.shape[0]), chunk):
        log_p = torch.log_softmax(model.lm_head(hidden[s : s + chunk]).float(), dim=-1)
        surp.append(-log_p.gather(1, targets[s : s + chunk].unsqueeze(-1)).squeeze(-1))
        ent.append(-(log_p.exp() * log_p).sum(dim=-1))
    return torch.cat(surp).cpu().numpy(), torch.cat(ent).cpu().numpy()


def score_rubric_packed(model: Any, tokenizer: Any, prefix_ids: list[int], yes_t: Any, no_t: Any) -> dict[str, float]:
    """Yes/No logit of all six rubric questions from one packed forward."""
    import torch

    dev = next(model.parameters()).device
    branches = [tokenizer.encode(build_rubric_branch(q), add_special_tokens=False) for _, q in RUBRIC_DIMS_6]
    ids, positions, allowed, ends = pack_branches(prefix_ids, branches)
    with torch.inference_mode():
        out = model.model(
            input_ids=torch.tensor([ids], device=dev),
            attention_mask=torch.from_numpy(allowed).to(dev)[None, None],
            position_ids=torch.tensor([positions], device=dev),
            use_cache=False,
        )
        logits = model.lm_head(out.last_hidden_state[0, ends]).float()
    return {k: _yes_no_logit(logits[i], yes_t, no_t) for i, (k, _) in enumerate(RUBRIC_DIMS_6)}


def score_null_rubric(model: Any, tokenizer: Any, yes_t: Any, no_t: Any) -> dict[str, float]:
    """Empty-clip Yes/No baseline used to remove the backbone's prior skew."""
    return score_rubric_packed(model, tokenizer, tokenizer.encode(build_null_rubric_prefix()), yes_t, no_t)


def extract_single_clip_farol4(
    model: Any,
    tokenizer: Any,
    rec: dict[str, Any],
    yes_t: Any,
    no_t: Any,
    *,
    null_logits: dict[str, float] | None = None,
    layer_fracs: tuple[float, ...] = DEFAULT_LAYER_FRACS,
    max_transcript_chars: int = DEFAULT_MAX_TRANSCRIPT_CHARS,
    max_len: int = DEFAULT_MAX_LEN,
    hook_max_len: int = DEFAULT_HOOK_MAX_LEN,
    include_title: bool = True,
    skip_rubric: bool = False,
) -> dict[str, Any]:
    """Extracts PromptEOL layer vectors, hook vector, 18-dim `S(t)`/`H(t)` and the calibrated 6-dim rubric."""
    import torch

    card_args: dict[str, Any] = {"max_transcript_chars": max_transcript_chars, "include_title": include_title}
    prefix, char_start = build_farol4_prefix(rec, **card_args)
    enc = tokenizer(prefix, return_offsets_mapping=True)
    # Only the transcript tail may be truncated; suffixes are appended afterwards so they are never lost.
    prefix_ids = list(enc["input_ids"])[:max_len]
    t_start = transcript_token_start(list(enc["offset_mapping"])[:max_len], char_start)
    eol_ids = tokenizer.encode(PROMPT_EOL_SUFFIX, add_special_tokens=False)
    dev = next(model.parameters()).device

    with torch.inference_mode():
        ids_t = torch.tensor(prefix_ids + eol_ids, device=dev)
        out = model.model(input_ids=ids_t[None], use_cache=False, output_hidden_states=True)
        l_idxs = select_layer_indices(len(out.hidden_states), layer_fracs)
        layer_vecs = {f"l{int(round(f * 100))}": _unit(out.hidden_states[i][0, -1]) for f, i in zip(layer_fracs, l_idxs)}
        surp_vec = np.zeros(len(SURPRISAL_FEATURE_NAMES), dtype=np.float32)
        if len(prefix_ids) - t_start >= 5 and t_start >= 1:
            surp, ent = _token_surprisal_entropy(
                model, out.last_hidden_state[0, t_start - 1 : len(prefix_ids) - 1], ids_t[t_start : len(prefix_ids)]
            )
            surp_vec = compute_surprisal_features(surp, ent)
        del out

        hook_ids = tokenizer.encode(build_farol4_hook_prompt(rec, include_title=include_title, suffix=""))
        hook_ids = hook_ids[: hook_max_len - len(eol_ids)] + eol_ids
        hout = model.model(input_ids=torch.tensor([hook_ids], device=dev), use_cache=False, output_hidden_states=True)
        h_idx = select_layer_indices(len(hout.hidden_states), (0.70,))[0]
        layer_vecs["hook_l70"] = _unit(hout.hidden_states[h_idx][0, -1])
        del hout

    raw_logits: dict[str, float] = {}
    if not skip_rubric:
        # Trim before the closing blank line, never after it, so the card/question boundary survives truncation.
        rubric_ids = tokenizer.encode(build_rubric_prefix(rec, **card_args))
        if len(rubric_ids) > max_len:
            rubric_ids = rubric_ids[: max_len - 1] + rubric_ids[-1:]
        raw_logits = score_rubric_packed(model, tokenizer, rubric_ids, yes_t, no_t)

    cal_logits = calibrate_rubric_logits(raw_logits, null_logits)
    return {
        "layers": layer_vecs,
        "surprisal": surp_vec,
        "rubric_raw_logits": raw_logits,
        "rubric_cal_logits": cal_logits,
        "rubric_cal_probs": {k: round(logit_to_prob(v), 5) for k, v in cal_logits.items()},
    }
