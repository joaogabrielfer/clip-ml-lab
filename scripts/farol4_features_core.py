#!/usr/bin/env python3
"""Shared pure-Python/NumPy feature, prompt & calibration helpers for Lume Farol 4.0.

Zero GPU/transformers imports at module top-level so CPU trainers, tests, and Rust harnesses
can reuse exact prompt, surprisal, casing, and cache-compatibility contracts cleanly.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_MAX_TRANSCRIPT_CHARS = 2400
# Token budget for the clip-card prefix (2400 chars of PT-BR needs <=~880 tokens, so nothing is cut today).
DEFAULT_MAX_LEN = 1024
DEFAULT_HOOK_MAX_LEN = 192
DEFAULT_LAYER_FRACS: tuple[float, ...] = (0.60, 0.70, 0.80)
FULL_PROMPT_HEADER = (
    "Analyze the viral hook, narrative escalation, debate polarity, emotional stakes, "
    "and payoff of this short-form clip:\n"
)
PROMPT_EOL_SUFFIX = "\nResumo do potencial viral em uma palavra:"
CONTENT_ONLY_NOTE = "(Sem título definido ainda — avalie apenas o conteúdo falado.)"
RUBRIC_SYSTEM_PREFIX = "Você é um editor rigoroso de cortes virais curtos em PT-BR."
# Intentionally NO trailing space after ':' to prevent subword tokenization skew on Sim/Não logits.
RUBRIC_ANSWER_CUE = "Responda apenas Sim ou Não:"

RUBRIC_DIMS_6: list[tuple[str, str]] = [
    (
        "scroll_stop_hook",
        "Os primeiros 5 segundos criam tensão imediata, curiosidade ou provocação que fazem a pessoa parar de rolar o feed?",
    ),
    (
        "debate_polarity",
        "O trecho apresenta uma opinião forte, contraste direto ou tese controversa que divide opiniões nos comentários?",
    ),
    (
        "br_relatability",
        "O assunto conecta com o cotidiano concreto do brasileiro (salário, trabalho, cultura pop, futebol, preços, política real)?",
    ),
    (
        "self_contained",
        "O corte faz sentido completo sozinho, sem depender de contexto externo não explicado no próprio vídeo?",
    ),
    (
        "comment_bait",
        "O trecho provoca as pessoas a concordarem, discordarem ou comentarem uma experiência própria?",
    ),
    (
        "emotional_stakes",
        "Há carga emocional clara (indignação, ironia, humor afiado, surpresa ou urgência) em vez de tom acadêmico seco?",
    ),
]

RUBRIC_KEYS_6: list[str] = [k for k, _ in RUBRIC_DIMS_6]

SURPRISAL_FEATURE_NAMES: list[str] = [
    "surp_bin0_mean",
    "surp_bin1_mean",
    "surp_bin2_mean",
    "surp_bin3_mean",
    "surp_bin4_mean",
    "ent_bin0_mean",
    "ent_bin1_mean",
    "ent_bin2_mean",
    "ent_bin3_mean",
    "ent_bin4_mean",
    "surp_hook_twist",
    "surp_mid_std",
    "surp_payoff_drop",
    "surp_global_mean",
    "surp_global_p90",
    "ent_global_mean",
    "ent_early_vs_late",
    "surp_peak_pos_frac",
]

# Discrete-time survival bins (seconds) aligned to TikTok Studio retention curves.
SURVIVAL_BIN_EDGES: tuple[float, ...] = (0.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 60.0)


def normalize_cover_title(title: str) -> str:
    """Normalizes ALL-CAPS cover titles to sentence case while preserving short acronyms (PT, EUA, CLT)."""
    clean = " ".join((title or "").strip().split())
    if not clean:
        return ""
    letters = [ch for ch in clean if ch.isalpha()]
    if len(letters) < 6:
        return clean
    upper_frac = sum(1 for ch in letters if ch.isupper()) / len(letters)
    if upper_frac < 0.72:
        return clean
    words = clean.split(" ")
    out_words: list[str] = []
    for idx, w in enumerate(words):
        stripped = w.strip(".,!?;:\"'()[]-")
        if 2 <= len(stripped) <= 4 and stripped.isupper() and stripped.isalpha() and stripped in {
            "EUA", "ONU", "STF", "CLT", "PIB", "SUS", "INSS", "MEC", "PT", "PL", "PSOL", "PCB", "UP", "MST", "BR", "TV", "IA", "IMF", "FMI", "BC", "MP",
        }:
            out_words.append(w)
        else:
            lw = w.lower()
            if idx == 0:
                out_words.append(lw[:1].upper() + lw[1:])
            else:
                out_words.append(lw)
    return " ".join(out_words)


def _trunc_words(text: str, max_chars: int) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    cut = clean[: max_chars - 1].rsplit(" ", 1)[0]
    return (cut if cut else clean[: max_chars - 1]) + "…"


def extract_opening_5s(rec: dict[str, Any]) -> str:
    txt = rec.get("text") or {}
    f5 = (txt.get("first_5s_text") or "").strip()
    if f5:
        return _trunc_words(f5, 220)
    tr = (txt.get("transcript") or "").strip()
    return _trunc_words(" ".join(tr.split()[:22]), 220)


def build_farol4_card(
    rec: dict[str, Any],
    *,
    max_transcript_chars: int = DEFAULT_MAX_TRANSCRIPT_CHARS,
    include_title: bool = True,
    normalize_casing: bool = True,
) -> str:
    """Builds a full-arc clip card without truncating >=60s punchlines."""
    txt = rec.get("text") or {}
    dur = float(rec.get("duration_sec") or (rec.get("production") or {}).get("duration_sec") or 0.0)
    lang = (txt.get("language") or "pt")[:2].upper()
    raw_title = (txt.get("title") or "").strip()
    title = normalize_cover_title(raw_title) if normalize_casing else raw_title
    f5 = extract_opening_5s(rec)
    tr = _trunc_words(txt.get("transcript") or "", max_transcript_chars)

    lines = [f"Duration: {dur:.0f}s | Lang: {lang}"]
    if include_title and title:
        lines.append(f"Title: {_trunc_words(title, 160)}")
    elif not include_title:
        lines.append(f"Title: {CONTENT_ONLY_NOTE}")
    if f5:
        lines.append(f"Opening 5s: {f5}")
    lines.append(f"Transcript: {tr}")
    return "\n".join(lines)


def build_farol4_prefix(
    rec: dict[str, Any],
    *,
    max_transcript_chars: int = DEFAULT_MAX_TRANSCRIPT_CHARS,
    include_title: bool = True,
) -> tuple[str, int]:
    """Header + clip card read by the PromptEOL and surprisal features, plus the transcript's char offset."""
    card = build_farol4_card(rec, max_transcript_chars=max_transcript_chars, include_title=include_title)
    prefix = FULL_PROMPT_HEADER + card
    # The transcript is always the last card line and never contains newlines (whitespace is collapsed).
    marker = "\nTranscript: "
    return prefix, prefix.rindex(marker) + len(marker)


def build_farol4_hook_prompt(
    rec: dict[str, Any],
    *,
    include_title: bool = True,
    suffix: str = PROMPT_EOL_SUFFIX,
) -> str:
    txt = rec.get("text") or {}
    title = normalize_cover_title((txt.get("title") or "").strip())
    f5 = extract_opening_5s(rec)
    if include_title and title:
        head = f"Title: {_trunc_words(title, 160)}\n"
    else:
        head = ""
    return (
        "Analyze the scroll-stopping hook, instant tension, clarity, and curiosity gap of the opening 5 seconds of this short-form clip:\n"
        f"{head}Opening 5s: {f5}"
        + suffix
    )


def _rubric_prefix(card: str) -> str:
    return f"{RUBRIC_SYSTEM_PREFIX}\n{card}\n\n"


def build_rubric_prefix(
    rec: dict[str, Any],
    *,
    max_transcript_chars: int = DEFAULT_MAX_TRANSCRIPT_CHARS,
    include_title: bool = True,
) -> str:
    """Rubric card under its own PT-BR editor role.

    Kept separate from `build_farol4_prefix` on purpose: asking the questions behind the English analysis
    header saves one prefill but dropped rubric-only accuracy from 63.1% to 53.5% (n=306, episode Block-LOO).
    """
    return _rubric_prefix(build_farol4_card(rec, max_transcript_chars=max_transcript_chars, include_title=include_title))


def build_rubric_branch(question: str) -> str:
    return f"Pergunta: {question}\n{RUBRIC_ANSWER_CUE}"


def build_null_clip_card() -> str:
    return "Duration: 60s | Lang: PT\nTitle: Sem título\nOpening 5s: \nTranscript: ."


def build_null_rubric_prefix() -> str:
    return _rubric_prefix(build_null_clip_card())


def calibrate_rubric_logits(
    raw_logits: dict[str, float],
    null_logits: dict[str, float] | None = None,
) -> dict[str, float]:
    """Subtracts empty-clip null-logit baseline to eliminate model prior/sycophancy skew."""
    out: dict[str, float] = {}
    for k, val in raw_logits.items():
        base = float((null_logits or {}).get(k, 0.0))
        out[k] = round(float(val) - base, 5)
    return out


def compute_surprisal_features(
    token_surprisal: np.ndarray,
    token_entropy: np.ndarray,
    n_bins: int = 5,
) -> np.ndarray:
    """Compresses token-level S(t) = -log P(w_t|w_<t) and H(t) into an 18-dim viral information-gap signature."""
    s = np.asarray(token_surprisal, dtype=np.float64)
    h = np.asarray(token_entropy, dtype=np.float64)
    s = s[np.isfinite(s)]
    h = h[np.isfinite(h)]
    if s.size < n_bins or h.size < n_bins:
        return np.zeros(len(SURPRISAL_FEATURE_NAMES), dtype=np.float32)

    # Align lengths defensively
    m = min(s.size, h.size)
    s = s[:m]
    h = h[:m]

    edges = np.linspace(0, m, n_bins + 1, dtype=int)
    s_bins = np.zeros(n_bins, dtype=np.float64)
    h_bins = np.zeros(n_bins, dtype=np.float64)
    for b in range(n_bins):
        lo, hi = int(edges[b]), int(edges[b + 1])
        if hi <= lo:
            hi = min(m, lo + 1)
            lo = max(0, hi - 1)
        s_bins[b] = float(np.mean(s[lo:hi]))
        h_bins[b] = float(np.mean(h[lo:hi]))

    # Hook twist: jump from opening bin to bin 1 (or peak early surprisal vs opening baseline)
    hook_twist = float(s_bins[1] - s_bins[0]) if n_bins >= 2 else 0.0
    # Mid-clip curiosity variance (bins 1..n_bins-2)
    mid_lo = int(edges[1])
    mid_hi = int(edges[max(2, n_bins - 1)])
    mid_std = float(np.std(s[mid_lo:mid_hi])) if mid_hi > mid_lo + 1 else float(np.std(s))
    # Payoff resolution drop (final bin minus penultimate bin)
    payoff_drop = float(s_bins[-2] - s_bins[-1]) if n_bins >= 2 else 0.0
    global_mean = float(np.mean(s))
    global_p90 = float(np.percentile(s, 90))
    ent_global = float(np.mean(h))
    ent_early_vs_late = float(h_bins[0] - h_bins[-1])
    peak_pos_frac = float(np.argmax(s)) / max(float(m - 1), 1.0)

    vec = np.concatenate([
        s_bins,
        h_bins,
        np.array([
            hook_twist,
            mid_std,
            payoff_drop,
            global_mean,
            global_p90,
            ent_global,
            ent_early_vs_late,
            peak_pos_frac,
        ], dtype=np.float64),
    ])
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def expected_meta(
    model_id: str,
    *,
    max_transcript_chars: int = DEFAULT_MAX_TRANSCRIPT_CHARS,
    max_len: int = DEFAULT_MAX_LEN,
    hook_max_len: int = DEFAULT_HOOK_MAX_LEN,
    layer_fracs: tuple[float, ...] = DEFAULT_LAYER_FRACS,
    pooling: str = "prompt_eol",
    include_title: bool = True,
) -> dict[str, Any]:
    return {
        "schema_version": "farol4-packed-v3",
        "model_id": model_id,
        "max_transcript_chars": int(max_transcript_chars),
        "max_len": int(max_len),
        "hook_max_len": int(hook_max_len),
        "layer_fracs": [round(float(x), 4) for x in layer_fracs],
        "pooling": pooling,
        "include_title": bool(include_title),
        "rubric_answer_cue": RUBRIC_ANSWER_CUE,
        "normalize_casing": True,
    }


def check_npz_meta_compatible(
    npz_path: Path,
    meta: dict[str, Any],
    *,
    force_rebuild: bool = False,
) -> None:
    """Fails loudly if incremental merge would mix vectors from incompatible extraction configs."""
    if force_rebuild or not npz_path.exists():
        return
    z = np.load(npz_path, allow_pickle=False)
    if "meta_json" not in z.files:
        raise ValueError(
            f"Refusing incremental merge into legacy cache {npz_path} (missing meta_json). "
            "Pass --force-rebuild to rebuild cleanly."
        )
    raw = z["meta_json"]
    cached = json.loads(str(raw.item() if getattr(raw, "ndim", 0) == 0 else raw[0]))
    keys = ("schema_version", "model_id", "max_transcript_chars", "max_len", "layer_fracs", "pooling", "include_title")
    diffs = {k: (cached.get(k), meta.get(k)) for k in keys if cached.get(k) != meta.get(k)}
    if diffs:
        raise ValueError(
            f"Refusing incremental merge into {npz_path}: extraction config mismatch {diffs}. "
            "Pass --force-rebuild to rebuild cleanly."
        )


def check_json_meta_compatible(
    json_path: Path,
    meta: dict[str, Any],
    *,
    force_rebuild: bool = False,
) -> None:
    if force_rebuild or not json_path.exists():
        return
    obj = json.loads(json_path.read_text(encoding="utf-8"))
    cached = obj.get("_meta") if isinstance(obj, dict) else None
    if not isinstance(cached, dict):
        raise ValueError(f"Refusing incremental merge into {json_path} (missing _meta). Pass --force-rebuild.")
    keys = ("schema_version", "model_id", "max_transcript_chars", "rubric_answer_cue", "include_title")
    diffs = {k: (cached.get(k), meta.get(k)) for k in keys if cached.get(k) != meta.get(k)}
    if diffs:
        raise ValueError(
            f"Refusing incremental merge into {json_path}: rubric config mismatch {diffs}. Pass --force-rebuild."
        )


def logit_to_prob(logit: float) -> float:
    x = float(np.clip(logit, -20.0, 20.0))
    return 1.0 / (1.0 + math.exp(-x))


def fit_isotropic_transform(x: np.ndarray, k_drop: int) -> tuple[np.ndarray, np.ndarray]:
    """"All-but-the-Top" whitening: returns `(x_center [d], top_pcs [k_drop, d])` fitted on `x` only.

    LLM hidden states sit in a narrow cone, so raw cosines between any two transcripts are ~0.95+. Removing the mean and
    the few dominant directions is what makes a cosine kernel see topic differences at all.
    """
    x = np.asarray(x, dtype=np.float64)
    center = x.mean(axis=0)
    k = min(int(k_drop), max(x.shape[0] - 1, 0), x.shape[1])
    if k <= 0:
        return center, np.zeros((0, x.shape[1]), dtype=np.float64)
    xc = x - center
    # eigh of the smaller Gram side: N is a few hundred, d is 2,560-5,120
    if xc.shape[0] <= xc.shape[1]:
        evals, u = np.linalg.eigh(xc @ xc.T)
        pcs = u[:, ::-1][:, :k].T @ xc / np.sqrt(np.maximum(evals[::-1][:k], 1e-12))[:, None]
    else:
        _, v = np.linalg.eigh(xc.T @ xc)
        pcs = v[:, ::-1][:, :k].T
    return center, pcs


def apply_isotropic_transform(x: np.ndarray, center: Any | None, top_pcs: Any | None = None) -> np.ndarray:
    """Applies a fitted `(center, top_pcs)` to one vector or a row matrix. `None` parts are skipped."""
    out = np.asarray(x, dtype=np.float64)
    if center is not None:
        out = out - np.asarray(center, dtype=np.float64)
    if top_pcs is not None and len(top_pcs):
        pcs = np.asarray(top_pcs, dtype=np.float64)
        out = out - (out @ pcs.T) @ pcs
    return out


def hook_body_tension(body: np.ndarray, hook: np.ndarray, tension_tf: dict[str, Any] | None = None) -> np.ndarray:
    """`1 - cos(body, hook)` per row, on fold-centered vectors when `tension_tf` is given."""
    b = np.atleast_2d(np.asarray(body, dtype=np.float64))
    h = np.atleast_2d(np.asarray(hook, dtype=np.float64))
    if tension_tf:
        b = apply_isotropic_transform(b, tension_tf["body_center"])
        h = apply_isotropic_transform(h, tension_tf["hook_center"])
    den = np.maximum(np.linalg.norm(b, axis=1) * np.linalg.norm(h, axis=1), 1e-12)
    return 1.0 - np.sum(b * h, axis=1) / den


CONFORMAL_SPREAD_HEADS = ("viral_k", "hook_body_k", "distill_k", "distill_kl", "ext_distill_k", "bateia_core", "br_gen")
CONFORMAL_KNN = 5


def knn_cosine_distance(x_unit: np.ndarray, support_unit: np.ndarray, k: int = CONFORMAL_KNN) -> np.ndarray:
    """Mean cosine distance to the `k` nearest training clips (both sides already transformed and L2-normalized)."""
    sims = np.atleast_2d(x_unit) @ np.asarray(support_unit, dtype=np.float64).T
    k = min(k, sims.shape[1])
    return 1.0 - np.sort(sims, axis=1)[:, -k:].mean(axis=1)


def conformal_sigma(sigma_model: dict[str, Any], spread: Any, knn: Any, ge60: Any) -> np.ndarray:
    """Predicted `|y - p_hat|` from head disagreement, distance to training support and duration bucket."""
    x = np.column_stack([np.atleast_1d(spread), np.atleast_1d(knn), np.atleast_1d(ge60).astype(np.float64)])
    z = np.clip((x - np.asarray(sigma_model["means"])) / np.asarray(sigma_model["stds"]), -4.0, 4.0)
    return np.maximum(z @ np.asarray(sigma_model["weights"]) + float(sigma_model["intercept"]), float(sigma_model["floor"]))


def conformal_route(p_low: float, p_high: float, conf: dict[str, Any]) -> str:
    """`exploit`: even the pessimistic end is good. `reject`: even the optimistic end is poor. Otherwise `explore`."""
    if p_low >= float(conf["exploit_p_low_min"]):
        return "exploit"
    return "explore" if p_high >= float(conf["explore_p_high_min"]) else "reject"


def extract_survival_hazards_from_curve(
    curve: list[Any] | str | None,
    duration_sec: float,
    edges: tuple[float, ...] = SURVIVAL_BIN_EDGES,
) -> tuple[np.ndarray, np.ndarray]:
    """Converts a TikTok Studio retention curve into discrete-time hazards `h(t)` and valid mask.

    Accepts `[{sec, pct}, ...]` or Studio's own export, a flat list with one `pct` per second starting at 0.

    For interval `[t_{k-1}, t_k]`, survival probability is `S(t) = pct(t) / 100`.
    Exit hazard is `h_k = clip(1 - S(t_k) / max(S(t_{k-1}), 1e-4), 0, 1)`.
    Intervals extending beyond `duration_sec + 1.0` are masked as censored (`mask=0`).
    """
    n_bins = len(edges) - 1
    hazards = np.zeros(n_bins, dtype=np.float64)
    mask = np.zeros(n_bins, dtype=np.float64)
    if not curve:
        return hazards, mask
    pts = json.loads(curve) if isinstance(curve, str) else curve
    if not isinstance(pts, list) or len(pts) < 2:
        return hazards, mask

    clean_pts: list[tuple[float, float]] = []
    for i, p in enumerate(pts):
        if isinstance(p, (int, float)) and not isinstance(p, bool):
            p = {"sec": i, "pct": p}
        if not isinstance(p, dict):
            continue
        sec = p.get("sec")
        pct = p.get("pct")
        if sec is None or pct is None:
            continue
        clean_pts.append((float(sec), float(np.clip(float(pct) / 100.0, 0.0, 1.0))))
    if len(clean_pts) < 2:
        return hazards, mask
    clean_pts.sort(key=lambda x: x[0])
    xs = np.array([p[0] for p in clean_pts], dtype=np.float64)
    ys = np.array([p[1] for p in clean_pts], dtype=np.float64)
    # Enforce monotone non-increasing survival envelope defensively against noisy OCR ticks
    ys = np.minimum.accumulate(ys)
    max_obs_t = float(xs[-1])

    for k in range(n_bins):
        t0, t1 = float(edges[k]), float(edges[k + 1])
        if t1 > max(duration_sec, max_obs_t) + 1.0 or t1 > max_obs_t + 0.5:
            continue
        s0 = float(np.interp(t0, xs, ys))
        s1 = float(np.interp(t1, xs, ys))
        if s0 <= 1e-4:
            continue
        hazards[k] = float(np.clip(1.0 - s1 / s0, 0.0, 1.0))
        mask[k] = 1.0
    return hazards, mask


def survival_expected_watch_sec(
    hazards: np.ndarray,
    duration_sec: float,
    edges: tuple[float, ...] = SURVIVAL_BIN_EDGES,
) -> float:
    """Integrates `E[watch] = sum_k dt_k * (S(t_{k-1}) + S(t_k)) / 2` from discrete hazards up to `duration_sec`."""
    h = np.clip(np.asarray(hazards, dtype=np.float64), 0.0, 0.999)
    s_prev = 1.0
    total = 0.0
    dur = max(float(duration_sec), 1.0)
    for k in range(min(len(h), len(edges) - 1)):
        t0, t1 = float(edges[k]), float(edges[k + 1])
        if t0 >= dur:
            break
        t_end = min(t1, dur)
        dt = t_end - t0
        full_dt = max(t1 - t0, 1e-6)
        s_next = s_prev * (1.0 - h[k] * (dt / full_dt))
        total += 0.5 * (s_prev + s_next) * dt
        s_prev = s_next
    # Extrapolate tail past last edge using final bin hazard rate per second
    last_edge = float(edges[-1])
    if dur > last_edge and len(h) > 0:
        last_dt = max(float(edges[-1] - edges[-2]), 1.0)
        rate = -math.log(max(1.0 - h[-1], 1e-3)) / last_dt
        rem = dur - last_edge
        if rate > 1e-6:
            total += s_prev * (1.0 - math.exp(-rate * rem)) / rate
        else:
            total += s_prev * rem
    return float(total)
