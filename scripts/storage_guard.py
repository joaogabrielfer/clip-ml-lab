#!/usr/bin/env python3
"""Guarda de armazenamento e limpeza segura de mídia para o Clip ML Lab.

Regra permanente:
- Monitorar sempre SSD (/) e /tmp (tmpfs em RAM).
- Nunca deixar vídeos (.mp4, .mov, .mkv, .webm, .avi) ou áudios brutos (.wav, .m4a, .mp3, .opus)
  residuais no repositório do projeto ou em /tmp/clip-ml-tmp/.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TMP_BASE = Path("/tmp/clip-ml-tmp")


def load_local_env() -> None:
    """Loads optional local .env key=value pairs without external dependencies."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            os.environ.setdefault(k, v)


load_local_env()

FORBIDDEN_MEDIA_EXTS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".avi",
    ".flv",
    ".ts",
    ".m4v",
    ".m4a",
    ".mp3",
    ".wav",
    ".opus",
    ".ogg",
    ".flac",
    ".part",
    ".ytdl",
}

MIN_ROOT_FREE_GB = 5.0
WARN_ROOT_FREE_GB = 10.0
MIN_TMP_FREE_GB = 1.0


@dataclass
class DiskStatus:
    root_total_gb: float
    root_used_gb: float
    root_free_gb: float
    root_used_pct: float
    tmp_total_gb: float
    tmp_used_gb: float
    tmp_free_gb: float
    tmp_used_pct: float
    project_mb: float

    def to_dict(self) -> dict:
        return {
            "root_total_gb": round(self.root_total_gb, 2),
            "root_used_gb": round(self.root_used_gb, 2),
            "root_free_gb": round(self.root_free_gb, 2),
            "root_used_pct": round(self.root_used_pct, 1),
            "tmp_total_gb": round(self.tmp_total_gb, 2),
            "tmp_used_gb": round(self.tmp_used_gb, 2),
            "tmp_free_gb": round(self.tmp_free_gb, 2),
            "tmp_used_pct": round(self.tmp_used_pct, 1),
            "project_mb": round(self.project_mb, 3),
        }


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                if not os.path.islink(fp):
                    total += os.path.getsize(fp)
            except OSError:
                pass
    return total


def get_disk_status(project_root: Path = PROJECT_ROOT) -> DiskStatus:
    ru = shutil.disk_usage("/")
    tu = shutil.disk_usage("/tmp")
    gb = 1024 ** 3
    mb = 1024 ** 2
    return DiskStatus(
        root_total_gb=ru.total / gb,
        root_used_gb=ru.used / gb,
        root_free_gb=ru.free / gb,
        root_used_pct=(ru.used / ru.total) * 100.0 if ru.total else 0.0,
        tmp_total_gb=tu.total / gb,
        tmp_used_gb=tu.used / gb,
        tmp_free_gb=tu.free / gb,
        tmp_used_pct=(tu.used / tu.total) * 100.0 if tu.total else 0.0,
        project_mb=dir_size_bytes(project_root) / mb,
    )


def assert_storage_ok(
    min_root_free_gb: float = MIN_ROOT_FREE_GB,
    min_tmp_free_gb: float = MIN_TMP_FREE_GB,
) -> DiskStatus:
    st = get_disk_status()
    if st.root_free_gb < min_root_free_gb:
        raise RuntimeError(
            f"ABORTADO: disco / com apenas {st.root_free_gb:.2f} GB livres "
            f"(mínimo seguro: {min_root_free_gb:.2f} GB)."
        )
    if st.tmp_free_gb < min_tmp_free_gb:
        raise RuntimeError(
            f"ABORTADO: /tmp (RAM) com apenas {st.tmp_free_gb:.2f} GB livres "
            f"(mínimo seguro: {min_tmp_free_gb:.2f} GB)."
        )
    return st


@contextlib.contextmanager
def managed_tmp_dir(prefix: str = "run") -> Iterator[Path]:
    """Cria pasta efêmera em /tmp/clip-ml-tmp/<prefix>-<uuid> e apaga ao sair."""
    assert_storage_ok()
    TMP_BASE.mkdir(parents=True, exist_ok=True)
    run_dir = TMP_BASE / f"{prefix}-{uuid.uuid4().hex[:10]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        yield run_dir
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
        # Remove /tmp/clip-ml-tmp se estiver vazio
        try:
            if TMP_BASE.exists() and not any(TMP_BASE.iterdir()):
                TMP_BASE.rmdir()
        except OSError:
            pass


def scan_forbidden_media(roots: list[Path] | None = None) -> list[Path]:
    if roots is None:
        roots = [PROJECT_ROOT, TMP_BASE]
    found: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                ext = Path(fn).suffix.lower()
                if ext in FORBIDDEN_MEDIA_EXTS:
                    found.append(Path(dirpath) / fn)
    return sorted(found)


def purge_forbidden_media(roots: list[Path] | None = None, dry_run: bool = False) -> dict:
    files = scan_forbidden_media(roots)
    removed: list[str] = []
    freed_bytes = 0
    for fp in files:
        try:
            sz = fp.stat().st_size
        except OSError:
            sz = 0
        if not dry_run:
            try:
                fp.unlink()
                removed.append(str(fp))
                freed_bytes += sz
            except OSError:
                pass
        else:
            removed.append(str(fp))
            freed_bytes += sz
    # Também limpar subpastas órfãs dentro de /tmp/clip-ml-tmp/
    if not dry_run and TMP_BASE.exists():
        for child in list(TMP_BASE.iterdir()):
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except OSError:
                    pass
        try:
            TMP_BASE.rmdir()
        except OSError:
            pass
    return {
        "dry_run": dry_run,
        "found_count": len(files),
        "removed_count": len(removed),
        "freed_mb": round(freed_bytes / (1024 ** 2), 3),
        "files": removed,
    }
