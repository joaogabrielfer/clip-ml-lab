#!/usr/bin/env python3
"""Frontier-Lab Repository Integrity, Registry Schema, Zero-Media & Sterilization Gate.

Designed to run identically in local `make audit` and GitHub Actions CI:
  1. Validates `models/registry.json` schema, Prism naming convention, and active artifact presence.
  2. Verifies zero forbidden media files in the repository workspace.
  3. Scans tracked text files for accidental leakage of private local paths, handles, or personal IDs.
  4. Validates `models/prismbench_leaderboard.json` structure & zero-leakage assertions when present.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from storage_guard import FORBIDDEN_MEDIA_EXTS, PROJECT_ROOT

# Generic structural privacy patterns safe to commit in a public repository.
# Private personal/host/channel denylist regexes are loaded strictly from untracked
# `.audit_denylist.local` (one regex per line) or CI secret env var `AUDIT_DENYLIST_B64`.
GENERIC_FORBIDDEN_PATTERNS = [
    re.compile(r"/home/[a-z0-9_.-]+/", re.I),
    re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})\b"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
]

# Files that legitimately contain placeholder/example email or path syntax
STERILE_EXEMPT_FILES = {".env.example", "scripts/audit_repo.py"}


def load_forbidden_patterns() -> list[re.Pattern[str]]:
    patterns = list(GENERIC_FORBIDDEN_PATTERNS)
    raw_lines: list[str] = []
    local_file = PROJECT_ROOT / ".audit_denylist.local"
    if local_file.exists():
        raw_lines.extend(local_file.read_text(encoding="utf-8", errors="ignore").splitlines())
    env_b64 = os.environ.get("AUDIT_DENYLIST_B64", "").strip()
    if env_b64:
        try:
            decoded = base64.b64decode(env_b64).decode("utf-8", errors="ignore")
            raw_lines.extend(decoded.splitlines())
        except Exception:
            pass
    for line in raw_lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        try:
            patterns.append(re.compile(s, re.I))
        except re.error:
            continue
    return patterns


FORBIDDEN_PATTERNS = load_forbidden_patterns()

LUME_ID_RE = re.compile(r"^lume-[a-z0-9-]+-\d+\.\d+(?:-[a-z0-9]+)?$")
LUME_DISPLAY_RE = re.compile(r"^Lume [A-ZÀ-Ý][a-zà-ÿ]+(?: [A-ZÀ-Ý][a-zà-ÿ]+)? \d+\.\d+(?:-[a-z0-9]+)?$")

SKIP_STERILE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".woff", ".woff2", ".ttf", ".pdf", ".npz", ".db"}


def check_registry() -> list[str]:
    errors: list[str] = []
    reg_path = PROJECT_ROOT / "models" / "registry.json"
    if not reg_path.exists():
        return ["Missing models/registry.json"]
    try:
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"Invalid JSON in models/registry.json: {exc}"]

    if reg.get("family") != "Lume":
        errors.append(f"registry.json family must be 'Lume', got {reg.get('family')!r}")

    seen_ids: set[str] = set()
    for entry in reg.get("models", []):
        mid = str(entry.get("id") or "")
        dname = str(entry.get("display_name") or "")
        if not LUME_ID_RE.match(mid):
            errors.append(f"Invalid Lume machine id in models: {mid!r}")
        if not LUME_DISPLAY_RE.match(dname):
            errors.append(f"Invalid Lume display_name in models: {dname!r}")
        if mid in seen_ids:
            errors.append(f"Duplicate id in registry.json: {mid!r}")
        seen_ids.add(mid)

        art = entry.get("artifact")
        if art and not str(art).endswith("/") and entry.get("status") != "rejected_overfit":
            if not (PROJECT_ROOT / art).exists():
                errors.append(f"Missing active artifact for {mid}: {art}")
    return errors


def check_zero_media_in_repo() -> list[str]:
    found: list[str] = []
    for p in PROJECT_ROOT.rglob("*"):
        if ".git" in p.parts or ".venv" in p.parts or "node_modules" in p.parts:
            continue
        if p.is_file() and p.suffix.lower() in FORBIDDEN_MEDIA_EXTS:
            found.append(str(p.relative_to(PROJECT_ROOT)))
    return [f"Forbidden media file in repo: {f}" for f in found]


def check_tracked_sterilization() -> list[str]:
    errors: list[str] = []
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
    )
    if proc.returncode != 0:
        return ["git ls-files failed; cannot verify tracked file sterilization"]

    patterns = load_forbidden_patterns()
    for rel in proc.stdout.splitlines():
        rel = rel.strip()
        if not rel or rel in STERILE_EXEMPT_FILES:
            continue
        p = PROJECT_ROOT / rel
        if not p.exists() or not p.is_file() or p.suffix.lower() in SKIP_STERILE_EXTS:
            continue
        # Ensure private datasets / local DBs are never tracked
        if rel.startswith("data/") and (rel.endswith(".jsonl") or rel.endswith(".db") or rel.endswith(".npz")):
            errors.append(f"Private dataset/db file must not be tracked: {rel}")
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pat in patterns:
            m = pat.search(text)
            if m:
                errors.append(f"Sterilization leak in tracked file {rel}: matched pattern {pat.pattern!r}")
                break
    return errors


def check_prismbench_leaderboard() -> list[str]:
    errors: list[str] = []
    lb_path = PROJECT_ROOT / "models" / "prismbench_leaderboard.json"
    if not lb_path.exists():
        return []
    try:
        lb = json.loads(lb_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"Invalid JSON in prismbench_leaderboard.json: {exc}"]

    lc = (lb.get("tracks") or {}).get("own_blind_temporal", {}).get("leak_check") or {}
    if lc.get("id_overlap", 0) != 0 or lc.get("source_overlap", 0) != 0:
        errors.append(f"PrismBench leaderboard reports non-zero leakage: {lc}")
    return errors


def run_audit() -> dict[str, Any]:
    reg_errs = check_registry()
    media_errs = check_zero_media_in_repo()
    sterile_errs = check_tracked_sterilization()
    bench_errs = check_prismbench_leaderboard()
    all_errs = reg_errs + media_errs + sterile_errs + bench_errs
    return {
        "ok": len(all_errs) == 0,
        "checks": {
            "registry_schema": len(reg_errs) == 0,
            "zero_media_in_repo": len(media_errs) == 0,
            "tracked_sterilization": len(sterile_errs) == 0,
            "prismbench_integrity": len(bench_errs) == 0,
        },
        "errors": all_errs,
    }


def main() -> int:
    res = run_audit()
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
