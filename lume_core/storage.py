"""Shared workspace paths & zero-media constants for Clip ML Lab."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "REPORTS"
TMP_ROOT = Path(os.environ.get("CLIP_ML_TMP_DIR", "/tmp/clip-ml-tmp"))

FORBIDDEN_MEDIA_EXTS = {
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".flv", ".ts", ".m4v",
    ".m4a", ".mp3", ".wav", ".opus", ".ogg", ".flac", ".aac", ".part",
}
