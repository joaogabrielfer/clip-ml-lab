#!/usr/bin/env python3
"""Lume GPU Worker — Persistent localhost JSON-RPC daemon keeping Qwen3-4B warm in VRAM.

Eliminates the ~5-8s cold-boot model load penalty and serves BOTH:
  - `POST /score`         — Lume Farol 3.0 viral & breakout scoring (~350ms/clip)
  - `POST /generate_json` — Lume Lapida 1.2 grounded title rewriting & transcript triage (~4.5s, 0 extra VRAM)
  - `POST /shutdown`      — Clean VRAM release before GPU rendering or Ollama replies

Localhost-only (`127.0.0.1:8766`).

Usage:
  ./lume worker                 # starts warm GPU worker on 127.0.0.1:8766
  ./lume score --clip-id ...    # automatically routes to warm worker when running
  ./lume hook ...               # automatically routes to warm worker (Lapida 1.2) when running
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from prediction_tracker import log_prediction
from score_v2_0 import PROBE_PATH, load_v2_0_scorer, score_record_v2_0
from storage_guard import PROJECT_ROOT
from stylometry import duration_bucket, extract_stylometry

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from lume_core.artifacts import load_model_artifact

DEFAULT_FAROL4_SHADOW_PATH = PROJECT_ROOT / "data" / "challengers" / "lume_farol_4_0.json"

DEFAULT_PORT = 8766
MAX_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB safety cap against oversize payloads
DEFAULT_SYSTEM_PT = (
    "Você é um editor especialista em vídeos curtos virais em português do Brasil (PT-BR). "
    "Responda com rigor factual e retorne APENAS o objeto JSON solicitado, sem texto extra."
)


def _parse_json_output(raw: str) -> dict[str, Any] | None:
    s = (raw or "").strip()
    if "<think>" in s and "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.I | re.S).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


class WorkerState:
    def __init__(self, probe_path: Path, shadow_path: Path | None = None) -> None:
        self.probe_path = probe_path
        self.started_at = time.time()
        self.last_activity = self.started_at
        self.lock = threading.Lock()
        self.requests_served = 0
        self.artifact, self.backbone, self.tokenizer = load_v2_0_scorer(probe_path)
        self.full_lm = getattr(self.backbone, "_full_causal_lm", None)
        self.base_model_id = str(self.artifact.get("base_embedding_model") or "Qwen/Qwen3-4B-Instruct-2507")
        self.model_version = str(self.artifact.get("model_version") or "lume-farol-3.0")
        self.is_farol4_primary = str(self.artifact.get("model_family") or "") == "farol-4"

        # Optional Farol 4.0 Shadow Mode (zero extra VRAM: reuses the exact warm Qwen3-4B model!)
        self.shadow_artifact: dict[str, Any] | None = None
        self.shadow_yes_no: tuple[Any, Any] | None = None
        shadow_enabled = os.environ.get("LUME_FAROL4_SHADOW", "1").strip().lower() not in ("0", "false", "off")
        sp = shadow_path if shadow_path is not None else DEFAULT_FAROL4_SHADOW_PATH
        if shadow_enabled and not self.is_farol4_primary and sp.exists():
            try:
                sa = load_model_artifact(sp)
                if str(sa.get("model_family") or "") == "farol-4":
                    self.shadow_artifact = sa
            except Exception as exc:
                print(f"[lume-worker] Warning: failed to load Farol 4.0 shadow artifact {sp}: {exc}", flush=True)
        if (self.is_farol4_primary or self.shadow_artifact is not None) and self.full_lm is not None:
            try:
                from farol4_forward import get_yes_no_tensors

                dev = next(self.full_lm.parameters()).device
                self.shadow_yes_no = get_yes_no_tensors(self.tokenizer, dev)
            except Exception:
                self.shadow_yes_no = None

    def _log_sqlite_prediction(
        self, clip_id: str, channel_id: str, out: dict[str, Any], *, title: str = "", duration_sec: float = 60.0
    ) -> None:
        try:
            from telemetry_db import connect_db

            conn = connect_db()
            try:
                conn.execute(
                    """
                    INSERT INTO predictions (
                        clip_id, model_version, channel_id, predicted_score_0_100,
                        predicted_tier, predicted_comment_spark, predicted_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(clip_id, model_version) DO UPDATE SET
                        channel_id=excluded.channel_id,
                        predicted_score_0_100=excluded.predicted_score_0_100,
                        predicted_tier=excluded.predicted_tier,
                        predicted_comment_spark=excluded.predicted_comment_spark,
                        predicted_at_utc=excluded.predicted_at_utc
                    """,
                    (
                        clip_id,
                        str(out["model_version"]),
                        channel_id,
                        round(float(out["viral_score_0_100"]), 2),
                        str(out["tier"]),
                        out.get("comment_spark_proxy"),
                        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception:
            log_prediction(
                clip_id=clip_id,
                model_version=str(out["model_version"]),
                predicted_score_0_100=float(out["viral_score_0_100"]),
                predicted_tier=str(out["tier"]),
                predicted_comment_spark=out.get("comment_spark_proxy"),
                title=title,
                duration_sec=duration_sec,
            )

    def touch(self) -> None:
        self.last_activity = time.time()

    def score(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.touch()
        t0 = time.perf_counter()
        title = str(payload.get("title") or "")
        tr = str(payload.get("transcript") or "").strip()
        if not tr:
            raise ValueError("transcript is required")
        dur = float(payload.get("duration_sec") or payload.get("duration") or 60.0)
        clip_id = str(payload.get("clip_id") or "candidate")
        channel_id = str(payload.get("channel_id") or "primary")
        lang = str(payload.get("lang") or "pt")

        f3 = " ".join(tr.split()[:10])
        # Training uses the words actually spoken in the first 5s (subtitle timing). Callers that have timed cues should send
        # them: the 18-word guess moves the hook embedding enough to shift a clip by several points.
        f5 = str(payload.get("first_5s_text") or "").strip() or " ".join(tr.split()[:18])
        sty = extract_stylometry(
            title=title,
            caption=str(payload.get("caption") or ""),
            transcript=tr,
            duration_sec=dur,
            first_3s_text=f3,
            first_5s_text=f5,
        )
        rec = {
            "clip_id": clip_id,
            "channel_id": channel_id,
            "duration_sec": dur,
            "duration_bucket": duration_bucket(dur),
            "text": {"title": title, "transcript": tr, "first_5s_text": f5, "language": lang},
            "stylometry": sty,
        }
        scoring_profile = payload.get("scoring_profile")
        if scoring_profile is not None:
            scoring_profile = str(scoring_profile).strip() or None
        shadow_out: dict[str, Any] | None = None
        with self.lock:
            if self.is_farol4_primary and self.full_lm is not None:
                from score_farol_4_0 import score_record_farol_4

                out = score_record_farol_4(
                    self.artifact,
                    self.full_lm,
                    self.tokenizer,
                    rec,
                    scoring_profile=scoring_profile,
                    yes_no_tensors=self.shadow_yes_no,
                )
            else:
                out = score_record_v2_0(self.artifact, self.backbone, self.tokenizer, rec, scoring_profile=scoring_profile)
                # Track W2: passive Farol 4.0 scoring for clips being packaged. Opt-in per request, because Propose,
                # Veio and Lapida also send clip ids for dozens of windows/titles that will never be published.
                run_shadow = self.full_lm is not None and (payload.get("shadow_farol4") or payload.get("log_prediction"))
                if run_shadow and self.shadow_artifact is not None:
                    try:
                        from score_farol_4_0 import score_record_farol_4

                        shadow_out = score_record_farol_4(
                            self.shadow_artifact,
                            self.full_lm,
                            self.tokenizer,
                            rec,
                            scoring_profile=scoring_profile,
                            yes_no_tensors=self.shadow_yes_no,
                        )
                    except Exception as exc:
                        # Never break the Champion response, but never hide it either: a silent failure here
                        # looks exactly like "no packaged clips yet" in Track W2.
                        shadow_out = {"error": f"{type(exc).__name__}: {exc}"}
                        print(f"[lume-worker] Farol 4.0 shadow failed for {clip_id}: {shadow_out['error']}", flush=True)
            self.requests_served += 1

        out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        out["via_warm_worker"] = True
        if shadow_out is not None and "error" in shadow_out:
            out["shadow_farol_4"] = shadow_out
        elif shadow_out is not None:
            out["shadow_farol_4"] = {
                "model_version": shadow_out["model_version"],
                "viral_score_0_100": shadow_out["viral_score_0_100"],
                "tier": shadow_out["tier"],
                "conformal": shadow_out.get("conformal"),
            }

        if payload.get("log_prediction"):
            self._log_sqlite_prediction(clip_id, channel_id, out, title=title, duration_sec=dur)
        if shadow_out is not None and "error" not in shadow_out and clip_id not in ("", "candidate"):
            self._log_sqlite_prediction(clip_id, channel_id, shadow_out, title=title, duration_sec=dur)
        return out

    def generate_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Lume Lapida 1.2 — $0 strict-JSON generation reusing warm Qwen3-4B in VRAM (zero extra VRAM)."""
        import torch

        self.touch()
        if self.full_lm is None:
            raise RuntimeError("CausalLM head unavailable in worker")
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt is required")
        system_prompt = str(payload.get("system") or DEFAULT_SYSTEM_PT)
        max_new_tokens = max(64, min(768, int(payload.get("max_new_tokens") or 420)))
        max_input_tokens = max(512, min(4096, int(payload.get("max_input_tokens") or 3800)))
        temperature = float(payload.get("temperature") or 0.0)

        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        try:
            formatted = self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except Exception:
            try:
                formatted = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                formatted = prompt

        t0 = time.perf_counter()
        with self.lock:
            inp = self.tokenizer(
                formatted, return_tensors="pt", truncation=True, max_length=max_input_tokens
            ).to(self.full_lm.device)
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": self.tokenizer.pad_token_id,
            }
            if temperature > 0.05:
                gen_kwargs.update({"do_sample": True, "temperature": min(temperature, 1.0), "top_p": 0.9})
            else:
                gen_kwargs["do_sample"] = False
            with torch.no_grad():
                out_ids = self.full_lm.generate(**inp, **gen_kwargs)
            gen_text = self.tokenizer.decode(
                out_ids[0][inp["input_ids"].shape[1]:], skip_special_tokens=True
            ).strip()
            self.requests_served += 1

        elapsed = round(time.perf_counter() - t0, 2)
        parsed = _parse_json_output(gen_text)
        return {
            "ok": parsed is not None,
            "parsed": parsed,
            "raw_text": gen_text,
            "model": f"warm-worker:{self.base_model_id}",
            "latency_sec": elapsed,
            "via_warm_worker": True,
        }


def make_handler(state: WorkerState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                return self._json({
                    "ok": True,
                    "model_version": state.model_version,
                    "base_model": state.base_model_id,
                    "lapida_ready": state.full_lm is not None,
                    "farol4_shadow_ready": state.shadow_artifact is not None,
                    "requests_served": state.requests_served,
                    "uptime_sec": round(time.time() - state.started_at, 1),
                })
            self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/shutdown":
                self._json({"ok": True, "stopping": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            if self.path not in ("/score", "/generate_json"):
                return self._json({"error": "not found"}, 404)
            try:
                raw_cl = self.headers.get("Content-Length") or "0"
                n = int(raw_cl)
                if n < 0 or n > MAX_BODY_BYTES:
                    return self._json({"error": f"payload too large (max {MAX_BODY_BYTES} bytes)"}, 413)
                body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
                if self.path == "/generate_json":
                    return self._json(state.generate_json(body))
                return self._json(state.score(body))
            except ValueError as exc:
                return self._json({"error": str(exc)}, 400)
            except Exception as exc:
                return self._json({"error": str(exc)}, 500)

    return Handler


def main() -> int:
    p = argparse.ArgumentParser(description="Lume GPU Worker — warm localhost server for Lume Farol 3.0 & Lume Lapida 1.2.")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--probe", type=Path, default=PROBE_PATH)
    p.add_argument("--idle-timeout", type=int, default=1200, help="Auto-shutdown after N idle seconds to free VRAM (0=disable)")
    args = p.parse_args()

    print(f"[lume-worker] Loading {args.probe.name} into GPU VRAM...", flush=True)
    state = WorkerState(args.probe)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))

    if args.idle_timeout > 0:
        def _watchdog() -> None:
            while True:
                time.sleep(15)
                if time.time() - state.last_activity >= args.idle_timeout:
                    print(f"[lume-worker] Idle for {args.idle_timeout}s — shutting down to free VRAM.", flush=True)
                    srv.shutdown()
                    break

        threading.Thread(target=_watchdog, daemon=True).start()

    print(
        f"[lume-worker] Ready: {state.model_version} listening on http://127.0.0.1:{args.port} "
        f"(~200ms/clip, idle_timeout={args.idle_timeout}s)",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
