#!/usr/bin/env python3
"""Pre-edit source prosody: window parsing, feature validity & level invariance, cache reuse, format safety."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import source_prosody as sp  # noqa: E402
from train_lume_farol_4_0 import _episode_group  # noqa: E402


def _voice(f0: float, sec: float = 20.0) -> np.ndarray:
    t = np.arange(int(sec * sp.SAMPLE_RATE)) / sp.SAMPLE_RATE
    tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 8))
    return (0.1 * tone * (1 + 0.8 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("00:04:10.75-00:05:03.20", (250.75, 303.2)),
        ("02:48:29.38-02:49:36.00 (jump cut 02:49:03.35→02:49:28.65)", (10109.38, 10176.0)),
        (["03:15:09.50", "03:15:40.50"], (11709.5, 11740.5)),
        ([["00:09:51.430", "00:09:55.630"], ["00:10:00.720", "00:10:33.570"]], (591.43, 633.57)),
        (None, None),
        ("sem janela", None),
    ],
)
def test_parse_source_window_formats(raw, want) -> None:
    got = sp.parse_source_window(raw)
    assert got == (pytest.approx(want) if want else None)


@pytest.mark.parametrize("f0", [90.0, 140.0, 260.0])
def test_f0_has_no_octave_errors(f0: float) -> None:
    track = sp._f0_track(sp._frame(_voice(f0).astype(np.float64), 640, 160))
    assert np.nanmax(np.abs(np.log2(track / f0))) < 0.1


def test_features_ignore_recording_gain() -> None:
    pcm = _voice(140.0)
    loud, quiet = sp.compute_source_prosody(pcm), sp.compute_source_prosody(pcm * 0.1)
    assert set(loud) == set(sp.SOURCE_PROSODY_FEATURES)
    for k, v in loud.items():
        assert quiet[k] == pytest.approx(v, abs=0.02), k


def test_onset_delay_and_missing_pitch_are_reported_honestly() -> None:
    pcm = _voice(140.0)
    pcm[: sp.SAMPLE_RATE] = 0.0
    assert sp.compute_source_prosody(pcm)["speech_onset_delay_sec"] == pytest.approx(1.0, abs=0.1)
    noise = np.random.default_rng(0).normal(scale=0.05, size=sp.SAMPLE_RATE * 12).astype(np.float32)
    assert sp.compute_source_prosody(noise)["open5_pitch_std_st"] is None  # not a fake 0.0
    assert sp.compute_source_prosody(np.zeros(sp.SAMPLE_RATE * 12, dtype=np.float32)) == {}


def test_measured_windows_are_cached_and_failures_are_not(tmp_path: Path, monkeypatch) -> None:
    opened: list[str] = []

    def _open(url: str) -> str | None:
        opened.append(url)
        return None if "gone" in url else "stream"

    monkeypatch.setattr(sp, "open_episode_audio", _open)
    monkeypatch.setattr(sp, "read_pcm", lambda *_a, **_k: _voice(140.0))
    windows = [("vidA", "u/a", 10.0, 40.0), ("vidA", "u/a", 50.0, 80.0), ("vidB", "u/gone", 0.0, 30.0)]
    db = tmp_path / "t.db"
    assert len(sp.measure_windows(windows, db_path=db)) == 2
    assert sorted(opened) == ["u/a", "u/gone"]  # one resolve per episode
    opened.clear()
    assert len(sp.measure_windows(windows, db_path=db)) == 2
    assert opened == ["u/gone"]


def test_auto_dubbed_and_drc_tracks_are_never_selected() -> None:
    for selector in (sp.HLS_FORMATS, sp.DIRECT_FORMATS):
        assert "worstaudio" not in selector and "bestaudio" not in selector
        assert selector.rsplit("/", 1)[1].count("[format_note*=original]") == 1
    assert "[format_note!*=DRC]" in sp.DIRECT_FORMATS


def test_block_loo_groups_own_clips_by_episode() -> None:
    # Own records only carry the episode under `source`; reading a top-level key gave one group per clip.
    a = {"clip_id": "c1", "source": {"source_group": "ep1"}}
    b = {"clip_id": "c2", "source": {"source_group": "ep1"}}
    br = {"clip_id": "c3", "_channel": "creator"}
    assert _episode_group(a) == _episode_group(b) == "ep1"
    assert _episode_group(br) == "creator"
