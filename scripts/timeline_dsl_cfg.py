#!/usr/bin/env python3
"""JSON-Schema / CFG Constrained Timeline DSL Validator & Decoder (Lume Lapida 2.0 / Gap 2).

Defines the formal JSON Schema and deterministic CFG-constrained decoder/repairer for
autonomous creative short-form video edit timelines (`data/viral_edit_playbook.jsonl` contract).
Enforces:
  - Strict enum vocabularies for `hook_mechanism`, `pacing_style`, `camera_moves.mode`,
    `audio_rhythm_cues.op`, `graphic_overlays.type`, and mobile safe-zone `placement`
    (ONLY `top_safe | center_safe | lower_safe` — never TikTok bottom-20% or right-rail).
  - Non-negative, duration-bounded, monotonic timestamps (`0 <= t_sec <= duration_sec`).
  - 100% valid Timeline DSL parse rate on raw/fenced/partially malformed LLM outputs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

HOOK_MECHANISMS = ("cold_mid_sentence", "confrontation", "humor_contrast", "provocative_question")
PACING_STYLES = ("calm_authority", "debate_ping_pong", "rapid_punch_in")
CAMERA_MODES = ("wide", "speaker_closeup", "split_2cam", "punch_in", "freeze_frame")
AUDIO_OPS = ("j_cut", "l_cut", "silence_drop", "emphasis_burst")
OVERLAY_TYPES = ("headline_card", "quote_highlight", "stat_callout", "word_pop")
SAFE_PLACEMENTS = ("top_safe", "center_safe", "lower_safe")

TIMELINE_DSL_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "LumeTimelineDSL",
    "type": "object",
    "required": [
        "hook_mechanism",
        "pacing_style",
        "camera_moves",
        "audio_rhythm_cues",
        "graphic_overlays",
        "caption_style",
    ],
    "additionalProperties": False,
    "properties": {
        "hook_mechanism": {"type": "string", "enum": list(HOOK_MECHANISMS)},
        "pacing_style": {"type": "string", "enum": list(PACING_STYLES)},
        "camera_moves": {
            "type": "array",
            "minItems": 1,
            "maxItems": 24,
            "items": {
                "type": "object",
                "required": ["t_sec", "mode", "why"],
                "additionalProperties": False,
                "properties": {
                    "t_sec": {"type": "number", "minimum": 0.0},
                    "mode": {"type": "string", "enum": list(CAMERA_MODES)},
                    "why": {"type": "string", "minLength": 1, "maxLength": 180},
                },
            },
        },
        "audio_rhythm_cues": {
            "type": "array",
            "minItems": 0,
            "maxItems": 24,
            "items": {
                "type": "object",
                "required": ["t_sec", "op", "why"],
                "additionalProperties": False,
                "properties": {
                    "t_sec": {"type": "number", "minimum": 0.0},
                    "op": {"type": "string", "enum": list(AUDIO_OPS)},
                    "why": {"type": "string", "minLength": 1, "maxLength": 180},
                },
            },
        },
        "graphic_overlays": {
            "type": "array",
            "minItems": 0,
            "maxItems": 16,
            "items": {
                "type": "object",
                "required": ["t_sec", "type", "placement", "text_pattern"],
                "additionalProperties": False,
                "properties": {
                    "t_sec": {"type": "number", "minimum": 0.0},
                    "type": {"type": "string", "enum": list(OVERLAY_TYPES)},
                    "placement": {"type": "string", "enum": list(SAFE_PLACEMENTS)},
                    "text_pattern": {"type": "string", "minLength": 1, "maxLength": 140},
                },
            },
        },
        "caption_style": {"type": "string", "minLength": 2, "maxLength": 120},
        "reusable_rule_for_4b_editor": {"type": "string", "maxLength": 240},
        "why_it_worked_editorially": {"type": "string", "maxLength": 280},
    },
}

_MODE_ALIASES = {
    "closeup": "speaker_closeup",
    "close_up": "speaker_closeup",
    "zoom": "punch_in",
    "zoom_in": "punch_in",
    "punch": "punch_in",
    "split": "split_2cam",
    "two_shot": "split_2cam",
    "freeze": "freeze_frame",
    "medium": "wide",
}
_AUDIO_ALIASES = {
    "jcut": "j_cut",
    "lcut": "l_cut",
    "silence": "silence_drop",
    "pause_cut": "silence_drop",
    "emphasis": "emphasis_burst",
    "punch": "emphasis_burst",
}
_OV_ALIASES = {
    "headline": "headline_card",
    "title": "headline_card",
    "quote": "quote_highlight",
    "stat": "stat_callout",
    "number": "stat_callout",
    "caption": "word_pop",
}
_PLACE_ALIASES = {
    "top": "top_safe",
    "upper": "top_safe",
    "center": "center_safe",
    "middle": "center_safe",
    "lower": "lower_safe",
    "bottom": "lower_safe",  # auto-lifted into mobile safe zone!
    "bottom_unsafe": "lower_safe",
    "right_rail": "center_safe",
}


def _snap_enum(raw: Any, allowed: tuple[str, ...], aliases: dict[str, str], default: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", str(raw or "").strip().lower()).strip("_")
    if s in allowed:
        return s
    if s in aliases:
        return aliases[s]
    for k, v in aliases.items():
        if k in s:
            return v
    for a in allowed:
        if a in s or s in a:
            return a
    return default


def validate_timeline_dsl(dsl: Any, *, duration_sec: float | None = None) -> tuple[bool, list[str]]:
    """Strictly validates a Timeline DSL dict against the Lume CFG JSON Schema."""
    errors: list[str] = []
    if not isinstance(dsl, dict):
        return False, ["root_not_object"]

    for req in ("hook_mechanism", "pacing_style", "camera_moves", "audio_rhythm_cues", "graphic_overlays", "caption_style"):
        if req not in dsl:
            errors.append(f"missing_required:{req}")

    if dsl.get("hook_mechanism") not in HOOK_MECHANISMS:
        errors.append(f"invalid_hook_mechanism:{dsl.get('hook_mechanism')}")
    if dsl.get("pacing_style") not in PACING_STYLES:
        errors.append(f"invalid_pacing_style:{dsl.get('pacing_style')}")

    cap = str(dsl.get("caption_style") or "").strip()
    if len(cap) < 2:
        errors.append("empty_caption_style")

    max_t = float(duration_sec) if (duration_sec is not None and duration_sec > 0) else 600.0

    def _check_events(field: str, enum_key: str, allowed: tuple[str, ...], req_keys: tuple[str, ...], min_items: int = 0) -> None:
        arr = dsl.get(field)
        if not isinstance(arr, list):
            errors.append(f"{field}_not_list")
            return
        if len(arr) < min_items:
            errors.append(f"{field}_too_few:{len(arr)}<{min_items}")
        prev_t = -1.0
        for idx, ev in enumerate(arr):
            if not isinstance(ev, dict):
                errors.append(f"{field}[{idx}]_not_object")
                continue
            for rk in req_keys:
                if rk not in ev or ev[rk] is None or (isinstance(ev[rk], str) and not ev[rk].strip()):
                    errors.append(f"{field}[{idx}]_missing:{rk}")
            try:
                t_val = float(ev.get("t_sec", -1.0))
            except (TypeError, ValueError):
                t_val = -1.0
            if t_val < 0.0 or t_val > max_t + 0.5:
                errors.append(f"{field}[{idx}]_t_out_of_range:{t_val}")
            if t_val < prev_t - 1e-6:
                errors.append(f"{field}[{idx}]_non_monotonic:{t_val}<{prev_t}")
            prev_t = max(prev_t, t_val)
            if ev.get(enum_key) not in allowed:
                errors.append(f"{field}[{idx}]_invalid_{enum_key}:{ev.get(enum_key)}")
            if field == "graphic_overlays" and ev.get("placement") not in SAFE_PLACEMENTS:
                errors.append(f"{field}[{idx}]_unsafe_placement:{ev.get('placement')}")

    _check_events("camera_moves", "mode", CAMERA_MODES, ("t_sec", "mode", "why"), min_items=1)
    _check_events("audio_rhythm_cues", "op", AUDIO_OPS, ("t_sec", "op", "why"), min_items=0)
    _check_events("graphic_overlays", "type", OVERLAY_TYPES, ("t_sec", "type", "placement", "text_pattern"), min_items=0)
    return len(errors) == 0, errors


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    s = (raw_text or "").strip()
    if not s:
        return None
    # Strip markdown code fences if present
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Find outermost balanced braces
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for idx in range(start, len(s)):
        if s[idx] == "{":
            depth += 1
        elif s[idx] == "}":
            depth -= 1
            if depth == 0:
                frag = s[start : idx + 1]
                # Remove trailing commas before } or ]
                frag_clean = re.sub(r",\s*([}\]])", r"\1", frag)
                try:
                    obj = json.loads(frag_clean)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    break
    return None


def decode_and_repair_timeline_dsl(
    raw_input: str | dict[str, Any],
    *,
    duration_sec: float = 60.0,
    fallback_headline: str = "Corte direto ao ponto",
) -> dict[str, Any]:
    """CFG-constrained Timeline DSL decoder & schema projector (guarantees 100% valid output)."""
    max_t = max(5.0, float(duration_sec or 60.0))
    if isinstance(raw_input, dict):
        parsed = raw_input.get("timeline_dsl") if isinstance(raw_input.get("timeline_dsl"), dict) else raw_input
    else:
        parsed = _extract_json_object(str(raw_input or "")) or {}

    hook = _snap_enum(parsed.get("hook_mechanism"), HOOK_MECHANISMS, {"question": "provocative_question", "humor": "humor_contrast", "cold": "cold_mid_sentence"}, "provocative_question")
    pace = _snap_enum(parsed.get("pacing_style"), PACING_STYLES, {"fast": "rapid_punch_in", "rapid": "rapid_punch_in", "debate": "debate_ping_pong", "calm": "calm_authority"}, "rapid_punch_in")

    def _clamp_t(val: Any, default_t: float) -> float:
        try:
            f = float(val)
            return round(max(0.0, min(max_t, f)), 2)
        except (TypeError, ValueError):
            return round(max(0.0, min(max_t, default_t)), 2)

    cam_out: list[dict[str, Any]] = []
    for idx, ev in enumerate(parsed.get("camera_moves") or []):
        if not isinstance(ev, dict):
            continue
        cam_out.append({
            "t_sec": _clamp_t(ev.get("t_sec"), idx * 4.0),
            "mode": _snap_enum(ev.get("mode"), CAMERA_MODES, _MODE_ALIASES, "speaker_closeup"),
            "why": str(ev.get("why") or "Rhythm change")[:180].strip() or "Rhythm change",
        })
    if not cam_out:
        # Deterministic safe-pacing fallback (0s hook closeup + 6s punch-in)
        cam_out = [
            {"t_sec": 0.0, "mode": "speaker_closeup", "why": "Direct opening hook framing"},
            {"t_sec": round(min(6.0, max_t * 0.25), 2), "mode": "punch_in", "why": "Opening visual pattern interrupt"},
        ]
    cam_out.sort(key=lambda x: x["t_sec"])
    cam_out = cam_out[:24]

    aud_out: list[dict[str, Any]] = []
    for idx, ev in enumerate(parsed.get("audio_rhythm_cues") or []):
        if not isinstance(ev, dict):
            continue
        aud_out.append({
            "t_sec": _clamp_t(ev.get("t_sec"), idx * 3.0),
            "op": _snap_enum(ev.get("op"), AUDIO_OPS, _AUDIO_ALIASES, "silence_drop"),
            "why": str(ev.get("why") or "Tighten vocal pacing")[:180].strip() or "Tighten vocal pacing",
        })
    aud_out.sort(key=lambda x: x["t_sec"])
    aud_out = aud_out[:24]

    ov_out: list[dict[str, Any]] = []
    for idx, ev in enumerate(parsed.get("graphic_overlays") or []):
        if not isinstance(ev, dict):
            continue
        ov_out.append({
            "t_sec": _clamp_t(ev.get("t_sec"), 0.0 if idx == 0 else idx * 6.0),
            "type": _snap_enum(ev.get("type"), OVERLAY_TYPES, _OV_ALIASES, "headline_card"),
            "placement": _snap_enum(ev.get("placement"), SAFE_PLACEMENTS, _PLACE_ALIASES, "top_safe"),
            "text_pattern": str(ev.get("text_pattern") or fallback_headline)[:140].strip() or fallback_headline,
        })
    ov_out.sort(key=lambda x: x["t_sec"])
    ov_out = ov_out[:16]

    cap_style = str(parsed.get("caption_style") or "bold_word_pop_center_safe").strip()[:120]
    if len(cap_style) < 2:
        cap_style = "bold_word_pop_center_safe"

    out: dict[str, Any] = {
        "hook_mechanism": hook,
        "pacing_style": pace,
        "camera_moves": cam_out,
        "audio_rhythm_cues": aud_out,
        "graphic_overlays": ov_out,
        "caption_style": cap_style,
    }
    if parsed.get("reusable_rule_for_4b_editor"):
        out["reusable_rule_for_4b_editor"] = str(parsed["reusable_rule_for_4b_editor"]).strip()[:240]
    if parsed.get("why_it_worked_editorially"):
        out["why_it_worked_editorially"] = str(parsed["why_it_worked_editorially"]).strip()[:280]
    return out


def benchmark_playbook_parse_rate(playbook_path: Path) -> dict[str, Any]:
    """Benchmarks raw vs CFG-constrained Timeline DSL parse & validation rate on viral playbooks."""
    if not playbook_path.exists():
        return {"n_playbooks": 0, "raw_valid_rate": 0.0, "cfg_valid_rate": 0.0}
    rows = [json.loads(ln) for ln in playbook_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    raw_ok = 0
    cfg_ok = 0
    raw_issues: dict[str, int] = {}
    for r in rows:
        raw_dsl = r.get("timeline_dsl")
        ok_r, errs = validate_timeline_dsl(raw_dsl, duration_sec=120.0)
        if ok_r:
            raw_ok += 1
        else:
            for e in errs:
                tag = e.split(":")[0]
                raw_issues[tag] = raw_issues.get(tag, 0) + 1
        repaired = decode_and_repair_timeline_dsl(r, duration_sec=120.0)
        ok_c, _ = validate_timeline_dsl(repaired, duration_sec=120.0)
        if ok_c:
            cfg_ok += 1
    n = max(1, len(rows))
    return {
        "n_playbooks": len(rows),
        "raw_valid_count": raw_ok,
        "raw_valid_rate": round(raw_ok / n, 4),
        "cfg_valid_count": cfg_ok,
        "cfg_valid_rate": round(cfg_ok / n, 4),
        "raw_issue_counts": raw_issues,
    }
