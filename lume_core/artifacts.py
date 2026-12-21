"""Compact binary NPZ + metadata JSON serialization for Lume model artifacts.

Extracts large numeric arrays (vectors / 2D matrices with >= `min_elements` scalars)
out of tracked `models/*.json` files into compressed sidecar `<stem>.weights.npz` files
(`allow_pickle=False`), keeping all metadata, hyperparameters, feature names, and
`eval_summary` human-readable in small JSON files while cutting JSON LOC by >95%.

`load_model_artifact(path)` transparently hydrates `{"__npz_key__": ...}` references back
to plain Python lists (100% backward compatible with uncompacted JSON artifacts).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

NPZ_REF_FIELD = "__npz_key__"
WEIGHTS_NPZ_FIELD = "_weights_npz"


def _is_numeric_scalar(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _try_numeric_array(obj: Any, min_elements: int) -> np.ndarray | None:
    """Return a float64 ndarray if `obj` is a uniform 1D/2D numeric list with >= `min_elements`."""
    if not isinstance(obj, list) or not obj:
        return None
    first = obj[0]
    if _is_numeric_scalar(first):
        if len(obj) < min_elements:
            return None
        if all(_is_numeric_scalar(x) for x in obj):
            return np.asarray(obj, dtype=np.float64)
        return None
    if isinstance(first, list) and first and _is_numeric_scalar(first[0]):
        row_len = len(first)
        if len(obj) * row_len < min_elements:
            return None
        if all(isinstance(r, list) and len(r) == row_len and all(_is_numeric_scalar(x) for x in r) for r in obj):
            return np.asarray(obj, dtype=np.float64)
    return None


def _choose_compact_dtype(arr: np.ndarray, max_f32_err: float = 1e-5) -> np.ndarray:
    """Downcast to float32 when max absolute quantization error stays < `max_f32_err`, else float64."""
    arr32 = arr.astype(np.float32)
    err = float(np.max(np.abs(arr - arr32.astype(np.float64)))) if arr.size else 0.0
    return arr32 if err <= max_f32_err else arr.astype(np.float64)


def _extract_arrays(
    obj: Any,
    arrays: dict[str, np.ndarray],
    *,
    min_elements: int,
    max_f32_err: float,
) -> Any:
    if isinstance(obj, dict):
        if NPZ_REF_FIELD in obj:
            return obj
        return {
            k: _extract_arrays(v, arrays, min_elements=min_elements, max_f32_err=max_f32_err)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        arr = _try_numeric_array(obj, min_elements=min_elements)
        if arr is not None:
            compact = _choose_compact_dtype(arr, max_f32_err=max_f32_err)
            key = f"w{len(arrays):03d}"
            arrays[key] = compact
            return {
                NPZ_REF_FIELD: key,
                "shape": list(compact.shape),
                "dtype": str(compact.dtype),
            }
        return [
            _extract_arrays(x, arrays, min_elements=min_elements, max_f32_err=max_f32_err)
            for x in obj
        ]
    return obj


def _hydrate_arrays(obj: Any, npz_data: Any) -> Any:
    if isinstance(obj, dict):
        if NPZ_REF_FIELD in obj and len(obj) <= 3:
            key = str(obj[NPZ_REF_FIELD])
            if key not in npz_data:
                raise KeyError(f"Missing compact weight key {key!r} in sidecar NPZ")
            return np.asarray(npz_data[key], dtype=np.float64).tolist()
        return {k: _hydrate_arrays(v, npz_data) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_hydrate_arrays(x, npz_data) for x in obj]
    return obj


def load_model_artifact(path: Path | str) -> dict[str, Any]:
    """Load a Lume JSON model artifact, transparently hydrating sidecar `.weights.npz` if present."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    npz_name = data.get(WEIGHTS_NPZ_FIELD)
    if not npz_name:
        return data
    npz_path = p.parent / str(npz_name)
    if not npz_path.exists():
        raise FileNotFoundError(f"Compact weights sidecar not found: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as z:
        hydrated = _hydrate_arrays(data, z)
    return hydrated


def save_compact_model_json(
    path: Path | str,
    obj: dict[str, Any],
    *,
    min_elements: int = 64,
    max_f32_err: float = 1e-5,
) -> dict[str, Any]:
    """Write `obj` as compact metadata JSON + compressed `<stem>.weights.npz` sidecar."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    clean_obj = {k: v for k, v in obj.items() if k != WEIGHTS_NPZ_FIELD}
    stripped = _extract_arrays(clean_obj, arrays, min_elements=min_elements, max_f32_err=max_f32_err)
    npz_path = p.with_suffix(".weights.npz")
    if arrays:
        np.savez_compressed(npz_path, **arrays)
        stripped[WEIGHTS_NPZ_FIELD] = npz_path.name
    elif npz_path.exists():
        npz_path.unlink()
    text = json.dumps(stripped, indent=2, ensure_ascii=False) + "\n"
    p.write_text(text, encoding="utf-8")
    return {
        "json_path": str(p),
        "npz_path": str(npz_path) if arrays else None,
        "arrays_extracted": len(arrays),
        "json_bytes": p.stat().st_size,
        "json_lines": text.count("\n"),
        "npz_bytes": npz_path.stat().st_size if arrays else 0,
    }


def compact_model_json(
    path: Path | str,
    *,
    min_elements: int = 64,
    max_f32_err: float = 1e-5,
) -> dict[str, Any]:
    """In-place compact an existing JSON model artifact and verify round-trip numeric parity."""
    p = Path(path)
    before_bytes = p.stat().st_size
    before_lines = p.read_text(encoding="utf-8").count("\n") or 1
    orig = load_model_artifact(p)
    stats = save_compact_model_json(p, orig, min_elements=min_elements, max_f32_err=max_f32_err)
    reloaded = load_model_artifact(p)

    # Verify strict numerical parity across all arrays
    max_diff = _max_numeric_diff(orig, reloaded)
    if max_diff > max(max_f32_err * 2.0, 1e-4):
        raise ValueError(f"Compaction parity check failed for {p.name}: max_diff={max_diff}")

    stats.update({
        "before_bytes": before_bytes,
        "before_lines": before_lines,
        "line_reduction_pct": round(100.0 * (1.0 - stats["json_lines"] / max(1, before_lines)), 2),
        "max_abs_diff": float(max_diff),
    })
    return stats


def _max_numeric_diff(a: Any, b: Any) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        mx = 0.0
        for k in a:
            if k == WEIGHTS_NPZ_FIELD:
                continue
            if k not in b:
                raise KeyError(f"Missing key {k!r} after reload")
            mx = max(mx, _max_numeric_diff(a[k], b[k]))
        return mx
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError(f"List length mismatch {len(a)} != {len(b)}")
        if not a:
            return 0.0
        if _is_numeric_scalar(a[0]):
            return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))
        return max((_max_numeric_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if _is_numeric_scalar(a) and _is_numeric_scalar(b):
        return abs(float(a) - float(b))
    if a != b:
        raise ValueError(f"Non-numeric mismatch: {a!r} != {b!r}")
    return 0.0
