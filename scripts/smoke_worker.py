#!/usr/bin/env python3
"""Real-GPU startup check for `./lume worker`: load the model, score a clip, run the shadow scorer, generate JSON.

CI has no GPU, so this is the only check that runs the exact process production starts. `./lume check` calls it.
It uses its own port and an anonymous clip, so nothing is written to the database. Skips (exit 0) without a GPU, or
when the VRAM is in use, because a production worker must never be evicted by a test.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = ROOT / ".venv" / "bin" / "python"
# Same lock the Rust harness takes before spawning a worker: a concurrent `./lume package` waits for this check
# instead of loading a second model into the same GPU.
SPAWN_LOCK = Path("/tmp/clip-ml-tmp/lume_worker_8766.lock")
MIN_FREE_VRAM_MB = 4200
STARTUP_TIMEOUT_SEC = 180
CLIP = {
    "clip_id": "candidate",  # the worker never logs this id
    "channel_id": "primary",
    "title": "Por que o aluguel não para de subir",
    "transcript": (
        "Você já reparou que o aluguel sobe todo ano e o salário não? Eu fiz a conta e o resultado assusta. "
        "Quem ganha um salário mínimo gasta quase metade só para morar, e ninguém explica por quê."
    ),
    "duration_sec": 62.0,
    "lang": "pt",
}


def _skip_reason() -> str | None:
    if not VENV_PYTHON.exists():
        return "no GPU virtualenv (.venv)"
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        )
        free_mb = max(int(x) for x in out.stdout.split())
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return "no NVIDIA GPU"
    if free_mb < MIN_FREE_VRAM_MB:
        return f"only {free_mb} MiB of VRAM free (a worker or another GPU job is running)"
    return None


def _call(url: str, payload: dict[str, Any] | None = None, timeout: float = 90.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=timeout) as resp:
        return json.load(resp)


def check_worker(base: str, health: dict[str, Any]) -> list[str]:
    """Exercises every endpoint of a running worker and returns the problems found."""
    problems: list[str] = []
    plain = _call(f"{base}/score", CLIP)
    if not 0.0 <= float(plain.get("viral_score_0_100", -1)) <= 100.0:
        problems.append(f"/score returned no valid score: {plain}")
    if health.get("farol4_shadow_ready"):
        both = _call(f"{base}/score", {**CLIP, "shadow_farol4": True})
        shadow = both.get("shadow_farol_4") or {"error": "missing from the response"}
        if "error" in shadow:
            problems.append(f"Farol 4.0 shadow failed: {shadow['error']}")
        if both.get("viral_score_0_100") != plain.get("viral_score_0_100"):
            problems.append("shadow scoring changed the Champion score")
    if not health.get("lapida_ready"):
        problems.append("generation head missing (lapida_ready is false)")
    elif not _call(f"{base}/generate_json", {"prompt": 'Retorne {"ok": true}', "max_new_tokens": 64}).get("ok"):
        problems.append("/generate_json returned no valid JSON")
    return problems


def run() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    started = time.time()
    with tempfile.TemporaryFile("w+") as log:
        proc = subprocess.Popen(
            [str(VENV_PYTHON), str(ROOT / "scripts" / "lume_worker.py"), "--port", str(port), "--idle-timeout", "300"],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            health: dict[str, Any] | None = None
            while health is None and proc.poll() is None and time.time() - started < STARTUP_TIMEOUT_SEC:
                try:
                    health = _call(f"{base}/health", timeout=2)
                except OSError:
                    time.sleep(0.5)
            startup = time.time() - started
            if health is None:
                problems = [f"worker did not start (exit code {proc.poll()}) after {startup:.0f}s"]
            else:
                try:
                    problems = check_worker(base, health)
                except (OSError, ValueError) as exc:
                    problems = [f"request failed: {type(exc).__name__}: {exc}"]
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if problems:
            log.seek(0)
            print("".join(log.readlines()[-15:]))
            for problem in problems:
                print(f"[smoke-worker] FAIL: {problem}")
            return 1
    assert health is not None
    shadow = "ok" if health.get("farol4_shadow_ready") else "not staged"
    print(f"[smoke-worker] OK: {health['model_version']} up in {startup:.0f}s, score ok, shadow {shadow}, JSON ok")
    return 0


def main() -> int:
    reason = _skip_reason()
    if reason is None:
        SPAWN_LOCK.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.close(os.open(SPAWN_LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            reason = "another worker is starting"
    if reason is not None:
        print(f"[smoke-worker] SKIPPED: {reason}. The real GPU worker was NOT checked.")
        return 0
    try:
        return run()
    finally:
        SPAWN_LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
