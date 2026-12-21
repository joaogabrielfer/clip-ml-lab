"""Starts the real `lume_worker.main()` over HTTP with a stand-in model (no torch, no GPU).

`./lume check` also runs `scripts/smoke_worker.py`, which starts the same process with the real model.
"""

from __future__ import annotations

import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import lume_worker as lw  # noqa: E402
import score_farol_4_0 as f4  # noqa: E402
import smoke_worker as smoke  # noqa: E402
import telemetry_db  # noqa: E402
from test_farol_4_0 import make_toy_farol4  # noqa: E402


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Real server, request handling, Farol 4.0 scoring and SQLite logging. Only the GPU forward passes are faked."""
    art, feats, _ = make_toy_farol4()
    art["model_version"] = "lume-farol-4.0"
    champion = {"model_version": "lume-farol-3.1", "viral_score_0_100": 71.5, "tier": "B"}
    full_lm = SimpleNamespace(device="cpu", parameters=lambda: iter([SimpleNamespace(device="cpu")]))
    staged = tmp_path / "lume_farol_4_0.json"
    staged.write_text("{}")
    db = tmp_path / "telemetry.db"
    real_connect = telemetry_db.connect_db

    monkeypatch.setattr(lw, "load_v2_0_scorer", lambda _p: (dict(champion), SimpleNamespace(_full_causal_lm=full_lm), None))
    monkeypatch.setattr(lw, "score_record_v2_0", lambda *_a, **_k: dict(champion))
    monkeypatch.setattr(lw, "DEFAULT_FAROL4_SHADOW_PATH", staged)
    monkeypatch.setattr(lw, "load_model_artifact", lambda _p: art)
    monkeypatch.setattr(lw.WorkerState, "generate_json", lambda _self, _body: {"ok": True, "parsed": {"ok": True}})
    monkeypatch.setattr(f4, "get_yes_no_tensors", lambda *_a: (None, None))
    monkeypatch.setattr(f4, "extract_single_clip_farol4", lambda *_a, **_k: feats)
    monkeypatch.setattr(telemetry_db, "connect_db", lambda *_a, **_k: real_connect(db))
    monkeypatch.delenv("LUME_FAROL4_SHADOW", raising=False)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setattr(sys, "argv", ["lume_worker.py", "--port", str(port), "--idle-timeout", "0"])
    thread = threading.Thread(target=lw.main, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            health = smoke._call(f"{base}/health", timeout=1)
            break
        except OSError:
            time.sleep(0.05)
    else:
        pytest.fail("worker did not start")
    yield base, health, lambda: real_connect(db).execute("SELECT clip_id, model_version FROM predictions").fetchall()
    smoke._call(f"{base}/shutdown", {})
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_worker_starts_and_passes_the_smoke_check(worker) -> None:
    base, health, rows = worker
    assert health["farol4_shadow_ready"] and health["lapida_ready"]
    assert smoke.check_worker(base, health) == []
    assert rows() == []  # the smoke check must never write predictions


def test_only_packaging_requests_log_a_shadow_prediction(worker) -> None:
    base, _, rows = worker
    clip = {**smoke.CLIP, "clip_id": "clip-1"}
    assert "shadow_farol_4" not in smoke._call(f"{base}/score", clip)
    assert rows() == []
    out = smoke._call(f"{base}/score", {**clip, "shadow_farol4": True})
    assert out["model_version"] == "lume-farol-3.1"
    assert out["shadow_farol_4"]["model_version"] == "lume-farol-4.0"
    assert [tuple(r) for r in rows()] == [("clip-1", "lume-farol-4.0")]


def test_smoke_check_reports_a_broken_shadow_scorer(worker, monkeypatch: pytest.MonkeyPatch) -> None:
    base, health, _ = worker

    def boom(*_a, **_k):
        raise RecursionError("cycle")

    monkeypatch.setattr(f4, "extract_single_clip_farol4", boom)
    assert smoke.check_worker(base, health) == ["Farol 4.0 shadow failed: RecursionError: cycle"]
