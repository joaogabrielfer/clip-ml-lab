#!/usr/bin/env python3
"""Prism Judge — local human-in-the-loop judging app (stdlib HTTP server + built Svelte UI in web/dist).

  python3 scripts/judge_app.py              # http://127.0.0.1:8765 (this machine only)
  python3 scripts/judge_app.py --lan        # also reachable from the phone on the home network;
                                            # API calls from other devices need the printed access key

Private by design: real comments never leave this machine except to your own devices on the LAN, the app
never posts to TikTok/YouTube, and it must never be deployed to a public host. Judgments go to
`human_judgments` in data/clip_telemetry.db; comments are read (read-only) from data/comments_telemetry.db.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import secrets
import socket
import sqlite3
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import judge_db as jdb
from comments_db import COMMENTS_DB_PATH
from judge_weights import CONFIG_PATH, current_weights, load_config, update_weights
from storage_guard import PROJECT_ROOT
from telemetry_db import DB_PATH, connect_db

DIST_DIR = PROJECT_ROOT / "web" / "dist"
REGISTRY_PATH = PROJECT_ROOT / "models" / "registry.json"
SIEVE_PATH = PROJECT_ROOT / "models" / "ranker_v2.json"
MAX_BODY = 64 * 1024


class AppState:
    def __init__(self, db: Path, comments_db: Path, lan: bool, key: str | None, port: int) -> None:
        self.db = db
        self.comments_db = comments_db
        self.lan = lan
        self.key = key
        self.port = port
        self.clips = jdb.ClipContext()
        self.reserved: dict[str, float] = {}
        self.lock = threading.Lock()
        self.last_weight_update = 0.0

    def cfg(self) -> dict[str, Any]:
        return load_config(CONFIG_PATH)

    def conn(self) -> sqlite3.Connection:
        return connect_db(self.db)

    def reserved_now(self) -> set[str]:
        now = time.time()
        with self.lock:
            for k in [k for k, exp in self.reserved.items() if exp < now]:
                del self.reserved[k]
            return set(self.reserved)

    def reserve(self, item_id: str) -> None:
        with self.lock:
            self.reserved[item_id] = time.time() + jdb.RESERVE_SECONDS

    def release(self, item_id: str) -> None:
        with self.lock:
            self.reserved.pop(item_id, None)

    def maybe_update_weights(self, force: bool = False) -> dict[str, Any] | None:
        if not force and time.time() - self.last_weight_update < 600:
            return None
        conn = self.conn()
        try:
            res = update_weights(conn, self.cfg(), {"comments_db": self.comments_db, "clip_db": self.db})
        finally:
            conn.close()
        self.last_weight_update = time.time()
        return res


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent; just picks the outbound interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def make_handler(state: AppState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "PrismJudge/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet: no request logs with ids/text on disk
            return

        # -- helpers -------------------------------------------------------
        def _is_local(self) -> bool:
            return self.client_address[0] in ("127.0.0.1", "::1", "::ffff:127.0.0.1")

        def _authorized(self, qs: dict[str, list[str]]) -> bool:
            if self._is_local():
                return True
            if not state.lan or not state.key:
                return False
            supplied = self.headers.get("X-Judge-Key") or (qs.get("k") or [""])[0]
            return secrets.compare_digest(supplied, state.key)

        def _json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ValueError("body too large")
            raw = self.rfile.read(n) if n else b"{}"
            return json.loads(raw.decode("utf-8") or "{}")

        def _static(self, path: str) -> None:
            if not DIST_DIR.exists():
                msg = b"Prism Judge UI not built. Run: cd web && npm install && npm run build"
                self.send_response(503)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return
            rel = path.lstrip("/") or "index.html"
            target = (DIST_DIR / rel).resolve()
            if not str(target).startswith(str(DIST_DIR.resolve())) or not target.is_file():
                target = DIST_DIR / "index.html"
            data = target.read_bytes()
            ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text/") or ctype.endswith("javascript") else ""))
            self.send_header("Content-Length", str(len(data)))
            immutable = "/assets/" in path
            self.send_header("Cache-Control", "public, max-age=31536000, immutable" if immutable else "no-cache")
            self.end_headers()
            self.wfile.write(data)

        # -- routes --------------------------------------------------------
        def do_GET(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            if not u.path.startswith("/api/"):
                return self._static(u.path)
            if not self._authorized(qs):
                return self._json({"error": "unauthorized", "hint": "open the URL with ?k=<key> printed by judge_app.py --lan"}, 401)
            try:
                if u.path == "/api/config":
                    cfg = state.cfg()
                    return self._json({"config": cfg, "app_version": jdb.APP_VERSION, "lan": state.lan})
                if u.path == "/api/next":
                    task = (qs.get("task") or ["reply_ab"])[0]
                    conn = state.conn()
                    try:
                        env = jdb.next_item(conn, state.cfg(), task, state.clips, state.reserved_now(),
                                            comments_db=state.comments_db)
                    finally:
                        conn.close()
                    if env is None:
                        return self._json({"empty": True, "task_type": task})
                    state.reserve(env["item_id"])
                    return self._json(env)
                if u.path == "/api/stats":
                    state.maybe_update_weights()
                    conn = state.conn()
                    try:
                        return self._json(jdb.stats(conn, state.cfg()))
                    finally:
                        conn.close()
                if u.path == "/api/weights":
                    conn = state.conn()
                    try:
                        return self._json({"history": jdb.weight_history(conn)})
                    finally:
                        conn.close()
                if u.path == "/api/registry":
                    return self._json(json.loads(REGISTRY_PATH.read_text(encoding="utf-8")))
                if u.path == "/api/sieve-model":
                    return self._json(json.loads(SIEVE_PATH.read_text(encoding="utf-8")))
                if u.path == "/api/lan":
                    if not self._is_local():
                        return self._json({"lan": state.lan})
                    url = f"http://{lan_ip()}:{state.port}/?k={state.key}" if state.lan else None
                    return self._json({"lan": state.lan, "url": url})
                return self._json({"error": "not found"}, 404)
            except Exception as exc:  # pragma: no cover - surfaced to UI
                return self._json({"error": str(exc)}, 500)

        def do_POST(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            if not self._authorized(qs):
                return self._json({"error": "unauthorized"}, 401)
            try:
                body = self._body()
                cfg = state.cfg()
                if u.path == "/api/judgments":
                    conn = state.conn()
                    try:
                        version_id, _w = current_weights(conn, cfg)
                        gate = None
                        if body.get("action") == "edit":
                            gate = check_reply(conn, state, body.get("item_id"), body.get("edited_text") or "", body.get("edit_base"))
                        res = jdb.record_judgment(conn, cfg, body, version_id, gate)
                        st = jdb.stats(conn, cfg)
                    finally:
                        conn.close()
                    state.release(body.get("item_id", ""))
                    return self._json({**res, "today": st["today"], "daily_target": st["daily_target"], "gate": gate})
                if u.path == "/api/undo":
                    conn = state.conn()
                    try:
                        j = jdb.undo_judgment(conn, body.get("judgment_id", ""))
                        env = jdb.reserve_view(conn, j, state.clips, cfg, state.comments_db) if j else None
                        st = jdb.stats(conn, cfg)
                    finally:
                        conn.close()
                    if j is None:
                        return self._json({"error": "nothing to undo"}, 404)
                    if env:
                        state.reserve(env["item_id"])
                    return self._json({"item": env, "today": st["today"]})
                if u.path == "/api/check-reply":
                    conn = state.conn()
                    try:
                        return self._json(check_reply(conn, state, body.get("item_id"), body.get("text") or "", body.get("edit_base")))
                    finally:
                        conn.close()
                if u.path == "/api/lab/score":
                    return self._json(lab_score(body))
                if u.path == "/api/weights/update":
                    return self._json(state.maybe_update_weights(force=True) or {})
                return self._json({"error": "not found"}, 404)
            except ValueError as exc:
                return self._json({"error": str(exc)}, 400)
            except Exception as exc:  # pragma: no cover
                return self._json({"error": str(exc)}, 500)

    return Handler


def lab_score(body: dict[str, Any]) -> dict[str, Any]:
    """Bancada: score one clip (and optional alternative titles) with the exact Prism Sieve 1.2 CLI code path."""
    from score_candidates import build_candidate_from_args, load_model, score_record
    from stylometry import parse_srt_or_vtt

    model = load_model(SIEVE_PATH)
    transcript = (body.get("transcript") or "").strip()
    first5 = None
    first_cue = None
    if body.get("subtitles"):
        parsed = parse_srt_or_vtt(str(body["subtitles"]))
        transcript = parsed.get("transcript") or transcript
        first5 = parsed.get("first_5s_text") or None
        first_cue = parsed.get("first_cue_start_sec")
    duration = float(body.get("duration_sec") or 45)
    titles = [t.strip() for t in ([body.get("title") or ""] + list(body.get("alt_titles") or [])) if t and t.strip()]
    titles = titles or [""]
    out = []
    for i, title in enumerate(titles[:12]):
        rec = build_candidate_from_args(title, transcript, "", duration, None, f"lab-{i}", first5)
        if first_cue is not None:
            rec["stylometry"]["first_cue_start_sec"] = first_cue
        res = score_record(rec, model)
        x_names = model["featurizer"]["feature_names"]
        styl = rec["stylometry"]
        res["features"] = {k: styl.get(k) for k in x_names if k != "duration_sec"}
        res["contributions"] = _contributions(rec, model)
        res["pace_wps"] = styl.get("words_per_sec")
        res["title_overlap"] = styl.get("title_transcript_overlap")
        out.append(res)
    cal = model.get("calibration", {})
    return {"model": "prism-sieve-1.2", "results": out, "tier_stats": cal.get("tier_oof_stats", {}),
            "tier_a_min_pct": cal.get("tier_a_min_pct"), "tier_b_min_pct": cal.get("tier_b_min_pct")}


def _contributions(rec: dict[str, Any], model: dict[str, Any]) -> list[dict[str, Any]]:
    from score_candidates import vectorize_candidate

    x = vectorize_candidate(rec, model)
    return [{"name": n, "contrib": round(float(v) * float(w), 5)}
            for n, v, w in zip(model["featurizer"]["feature_names"], x, model["weights"])]


def check_reply(conn: sqlite3.Connection, state: AppState, item_id: str | None, text: str,
                edit_base: str | None = None) -> dict[str, Any]:
    """Run the Prism Reply hard gates on an owner-written reply (informational; never blocks saving)."""
    import reply_studio as rs

    row = conn.execute("SELECT * FROM judge_items WHERE item_id = ?", (item_id,)).fetchone()
    if row is None or not text.strip():
        return {"passed": None, "reasons": []}
    ref = json.loads(row["ref_json"])
    c = jdb.comments_ro(state.comments_db)
    crow = c.execute("SELECT text, clip_id, category FROM comments WHERE comment_id = ?", (ref.get("comment_id"),)).fetchone() if c else None
    if c:
        c.close()
    if crow is None:
        return {"passed": None, "reasons": ["comment_not_found"]}
    ctx = state.clips.get(crow["clip_id"])
    style = (ref.get("styles") or {}).get(edit_base or "a") or "concrete_question"
    ok, reasons = rs.gate_reply(text.strip(), style, ctx["transcript"], ctx["title"], crow["text"], crow["category"],
                                rs.recent_reply_texts(state.comments_db), ctx["caption"])
    return {"passed": ok, "reasons": reasons, "style": style}


def main() -> int:
    p = argparse.ArgumentParser(description="Prism Judge local web app.")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--lan", action="store_true", help="Bind 0.0.0.0 so your phone on the home network can open it.")
    p.add_argument("--key", default=None, help="Access key for LAN devices (default: random per run).")
    p.add_argument("--db", type=Path, default=DB_PATH)
    p.add_argument("--comments-db", type=Path, default=COMMENTS_DB_PATH)
    args = p.parse_args()
    key = (args.key or secrets.token_urlsafe(9)) if args.lan else None
    state = AppState(args.db, args.comments_db, args.lan, key, args.port)
    try:
        res = state.maybe_update_weights(force=False)
        if res and res.get("written"):
            print(f"weights: new version {res['version_id']}")
    except Exception as exc:  # weights must never block judging
        print(f"weights: update skipped ({exc})", file=sys.stderr)
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    httpd = ThreadingHTTPServer((host, args.port), make_handler(state))
    print(f"Prism Judge on http://127.0.0.1:{args.port}")
    if args.lan:
        print(f"Phone (same Wi-Fi): http://{lan_ip()}:{args.port}/?k={key}")
        print("LAN mode: anyone on this network with the key can read comments. Stop with Ctrl+C when done.")
    if not DIST_DIR.exists():
        print("UI not built yet: cd web && npm install && npm run build", file=sys.stderr)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
