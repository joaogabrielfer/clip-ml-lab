"""lume_core — Shared Python package for Clip ML Lab & the Lume Model Family.

Provides clean, zero-chain-import primitives for:
  - Compact binary NPZ + JSON model artifact serialization/loading (`lume_core.artifacts`)
  - Shared ranking, correlation & calibration metrics (`lume_core.metrics`)
  - Workspace path constants & storage guard helpers (`lume_core.storage`)
  - Automated README.md model/leaderboard synchronization (`lume_core.readme_sync`)
"""

from __future__ import annotations

from lume_core.artifacts import (
    compact_model_json,
    load_model_artifact,
    save_compact_model_json,
)
from lume_core.metrics import (
    pairwise_accuracy,
    roc_auc,
    sigmoid,
    spearman_rho,
    zscore_safe,
)
from lume_core.storage import (
    DATA_DIR,
    FORBIDDEN_MEDIA_EXTS,
    MODELS_DIR,
    PROJECT_ROOT,
    TMP_ROOT,
)

__all__ = [
    "DATA_DIR",
    "FORBIDDEN_MEDIA_EXTS",
    "MODELS_DIR",
    "PROJECT_ROOT",
    "TMP_ROOT",
    "compact_model_json",
    "load_model_artifact",
    "pairwise_accuracy",
    "roc_auc",
    "save_compact_model_json",
    "sigmoid",
    "spearman_rho",
    "zscore_safe",
]
