#!/usr/bin/env python3
"""Packed Farol 4.0 forward: equivalence with separate forwards, token spans & truncation safety."""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import score_farol_4_0  # noqa: E402
from farol4_features_core import (  # noqa: E402
    PROMPT_EOL_SUFFIX,
    RUBRIC_DIMS_6,
    build_farol4_prefix,
    build_rubric_branch,
    build_rubric_prefix,
)
from farol4_forward import extract_single_clip_farol4, pack_branches, transcript_token_start  # noqa: E402
from score_v2_0 import attach_full_causal_lm  # noqa: E402

REC = {
    "clip_id": "c1",
    "duration_sec": 42.0,
    "text": {
        "title": "Quanto custa morar",
        "transcript": "Olha só o que aconteceu ontem. " + "O aluguel subiu de novo na cidade e ninguém explica. " * 6,
        "first_5s_text": "Olha só o que aconteceu ontem.",
        "language": "pt",
    },
}


class ToyTokenizer:
    """Words keep their leading space (like Qwen BPE), so header-only re-tokenization is off by one."""

    _tok = re.compile(r" ?\w+|\n+|[^\w\n]")

    def _ids(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ms = list(self._tok.finditer(text))
        return [3 + sum(m.group().encode()) % 250 for m in ms], [m.span() for m in ms]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self._ids(text)[0]

    def __call__(self, text: str, return_offsets_mapping: bool = False) -> dict[str, list]:
        ids, off = self._ids(text)
        return {"input_ids": ids, "offset_mapping": off}


def test_pack_branches_isolates_branches_and_restarts_positions() -> None:
    ids, pos, allowed, ends = pack_branches([1, 2, 3], [[4, 5], [6]])
    assert ids == [1, 2, 3, 4, 5, 6]
    assert pos == [0, 1, 2, 3, 4, 3]
    assert ends == [4, 5]
    assert allowed[5].tolist() == [True, True, True, False, False, True]  # branch 2 never sees branch 1
    assert not np.triu(allowed, 1).any()


def test_transcript_span_starts_on_the_first_spoken_word() -> None:
    prefix, char_start = build_farol4_prefix(REC)
    assert prefix[char_start:].startswith("Olha só")
    offsets = ToyTokenizer()(prefix)["offset_mapping"]
    a, b = offsets[transcript_token_start(offsets, char_start)]
    assert prefix[a:b].strip() == "Olha"


def test_shadow_scorer_accepts_worker_yes_no_tensors() -> None:
    # The worker passes this kwarg; its absence made every shadow call fail inside a blanket `except`.
    assert "yes_no_tensors" in inspect.signature(score_farol_4_0.score_record_farol_4).parameters


def _tiny_model():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=5,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=4096,
    )
    return torch, transformers.Qwen3ForCausalLM(cfg).eval()


@pytest.mark.parametrize("max_len", [1024, 40])
def test_packed_forward_matches_separate_forwards_even_when_truncated(max_len: int) -> None:
    torch, model = _tiny_model()
    attach_full_causal_lm(model)  # what the worker does: must not create a module cycle
    assert all(name != "_full_causal_lm" for name, _ in model.model.named_children())
    tok = ToyTokenizer()
    yes_t, no_t = torch.tensor([10, 11]), torch.tensor([20, 21])
    got = extract_single_clip_farol4(model, tok, REC, yes_t, no_t, max_len=max_len)

    prefix_ids = tok.encode(build_farol4_prefix(REC)[0])[:max_len]
    with torch.inference_mode():
        eol = model.model(torch.tensor([prefix_ids + tok.encode(PROMPT_EOL_SUFFIX)]), output_hidden_states=True)
        idx = round(0.70 * (len(eol.hidden_states) - 1))
        ref = eol.hidden_states[idx][0, -1]
        np.testing.assert_allclose(got["layers"]["l70"], (ref / ref.norm()).numpy(), atol=1e-5)
        rubric_ids = tok.encode(build_rubric_prefix(REC))
        if len(rubric_ids) > max_len:
            rubric_ids = rubric_ids[: max_len - 1] + rubric_ids[-1:]
        for key, question in RUBRIC_DIMS_6:
            lg = model(torch.tensor([rubric_ids + tok.encode(build_rubric_branch(question))])).logits[0, -1]
            want = float(torch.logsumexp(lg[yes_t], 0) - torch.logsumexp(lg[no_t], 0))
            assert got["rubric_raw_logits"][key] == pytest.approx(want, abs=1e-4)
