#!/usr/bin/env python3
"""Prism Judge — local human-in-the-loop judging app (stdlib HTTP server + built Svelte UI in web/dist).

  ./judge                                   # = python3 scripts/judge_app.py; http://127.0.0.1:8765, opens the browser
  ./judge --lan                             # also reachable from the phone on the home network;
                                            # API calls from other devices need the access key in the printed URL

One command takes care of everything: it rebuilds the UI when web/ changed, starts a local Ollama if needed, and a
background keeper refreshes outcomes and refills the judging pool (reply pairs, worth-replying, clip pairs) whenever it
runs low. The LAN key is kept in data/judge_lan_key so the phone's saved link keeps working across runs.

Private by design: real comments never leave this machine except to your own devices on the LAN, the app
never posts to TikTok/YouTube, and it must never be deployed to a public host. Judgments go to
`human_judgments` in data/clip_telemetry.db; comments are read (read-only) from data/comments_telemetry.db.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import secrets
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen
import webbrowser

import judge_db as jdb
from comments_db import COMMENTS_DB_PATH
from judge_weights import CONFIG_PATH, current_weights, load_config, update_weights
from storage_guard import PROJECT_ROOT
from telemetry_db import DB_PATH, connect_db

DIST_DIR = PROJECT_ROOT / "web" / "dist"
REGISTRY_PATH = PROJECT_ROOT / "models" / "registry.json"
LEADERBOARD_PATH = PROJECT_ROOT / "models" / "prismbench_leaderboard.json"
SIEVE_PATH = PROJECT_ROOT / "models" / "ranker_v2.json"
MAX_BODY = 64 * 1024
WEB_DIR = PROJECT_ROOT / "web"
KEY_PATH = PROJECT_ROOT / "data" / "judge_lan_key"
OLLAMA_URL = "http://127.0.0.1:11434"
# Refill a task when fewer than `low` unjudged items remain (checked at start and every KEEPER_INTERVAL seconds).
POOL_TARGETS = {"reply_ab": {"low": 40, "new_comments": 20}, "worth_reply": {"low": 80}, "clip_ab": {"low": 25, "pairs": 40}}
KEEPER_INTERVAL = 30 * 60


def ensure_ui(log=print) -> bool:
    """Build web/dist when it is missing or older than any UI source file. Returns True when a UI is available."""
    index = DIST_DIR / "index.html"
    sources = [WEB_DIR / "index.html", WEB_DIR / "package.json", WEB_DIR / "vite.config.js"]
    sources += [f for d in ("src", "public") for f in (WEB_DIR / d).rglob("*") if f.is_file()]
    newest = max((f.stat().st_mtime for f in sources if f.exists()), default=0.0)
    if index.exists() and index.stat().st_mtime >= newest:
        return True
    npm = "npm"
    try:
        if not (WEB_DIR / "node_modules").exists():
            log("UI: installing dependencies (first run, ~1 min)…")
            subprocess.run([npm, "install", "--no-audit", "--no-fund"], cwd=WEB_DIR, check=True,
                           stdout=subprocess.DEVNULL)
        log("UI: building…")
        subprocess.run([npm, "run", "build"], cwd=WEB_DIR, check=True, stdout=subprocess.DEVNULL)
        return True
    except (OSError, subprocess.CalledProcessError) as exc:
        log(f"UI: build failed ({exc}); {'serving the previous build' if index.exists() else 'install Node.js + npm'}")
        return index.exists()


def ollama_up() -> bool:
    try:
        with urlopen(f"{OLLAMA_URL}/api/tags", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def ensure_ollama(log=print) -> subprocess.Popen | None:
    """Start `ollama serve` when it is installed but not running. Returns the process if this app started it."""
    if ollama_up():
        return None
    try:
        proc = subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                start_new_session=True)
    except OSError:
        log("Ollama not installed: new reply pairs won't be generated (worth-replying and clips still refill).")
        return None
    for _ in range(20):
        if ollama_up():
            log("Ollama: started locally for reply drafting.")
            return proc
        time.sleep(0.5)
    return proc


def lan_key() -> str:
    """Stable per-machine LAN key (data/judge_lan_key, gitignored) so the phone's saved link survives restarts."""
    try:
        key = KEY_PATH.read_text().strip()
        if key:
            return key
    except OSError:
        pass
    key = secrets.token_urlsafe(9)
    KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
    KEY_PATH.write_text(key + "\n")
    os.chmod(KEY_PATH, 0o600)
    return key


class PoolKeeper(threading.Thread):
    """Background refills so the queue never runs dry: outcomes first, then any task below its low-water mark."""

    def __init__(self, state: "AppState", log=print) -> None:
        super().__init__(daemon=True, name="pool-keeper")
        self.state = state
        self.log = log
        self.wake = threading.Event()
        self._status_lock = threading.Lock()
        self.status: dict[str, Any] = {"running": False, "last": None, "error": None}

    def snapshot_status(self) -> dict[str, Any]:
        with self._status_lock:
            return dict(self.status)

    def _set_status(self, **kwargs: Any) -> None:
        with self._status_lock:
            self.status.update(kwargs)

    def open_counts(self) -> dict[str, int]:
        conn = self.state.conn()
        try:
            rows = conn.execute("SELECT task_type, SUM(n_judgments=0 AND status='open') FROM judge_items "
                                "GROUP BY task_type").fetchall()
        finally:
            conn.close()
        return {r[0]: int(r[1] or 0) for r in rows}

    def run_once(self) -> dict[str, Any]:
        import judge_pool as jp

        quiet = lambda _msg: None  # noqa: E731
        st, done = self.state, {}
        done["outcomes"] = jp.refresh_outcomes(st.db).get("resolved", 0)
        counts = self.open_counts()
        if counts.get("worth_reply", 0) < POOL_TARGETS["worth_reply"]["low"]:
            done["worth_reply"] = jp.build_worth_items(st.comments_db, st.db)
        if counts.get("clip_ab", 0) < POOL_TARGETS["clip_ab"]["low"]:
            done["clip_ab"] = jp.build_clip_pairs(POOL_TARGETS["clip_ab"]["pairs"], clip_db=st.db, log=quiet)
        if counts.get("reply_ab", 0) < POOL_TARGETS["reply_ab"]["low"]:
            if ollama_up():
                done["reply_ab"] = jp.build_reply_pairs(POOL_TARGETS["reply_ab"]["new_comments"], comments_db=st.comments_db,
                                                        clip_db=st.db, log=quiet)
            else:
                done["reply_ab"] = "skipped: ollama not running"
        st.maybe_update_weights(force=True)
        return {"before": counts, "after": self.open_counts(), "done": done}

    def run(self) -> None:
        while True:
            self._set_status(running=True)
            try:
                res = self.run_once()
                self._set_status(last=time.strftime("%H:%M"), error=None)
                added = {t: res["after"].get(t, 0) - res["before"].get(t, 0) for t in res["after"]}
                if any(v > 0 for v in added.values()):
                    self.log("Pool refilled: " + ", ".join(f"{t} +{v}" for t, v in added.items() if v > 0)
                             + f" (open now: {res['after']})")
            except Exception as exc:  # refills must never break judging
                self._set_status(error=str(exc))
                self.log(f"Pool refill failed: {exc}")
            self._set_status(running=False)
            self.wake.wait(KEEPER_INTERVAL)
            self.wake.clear()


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
        self.keeper: PoolKeeper | None = None
        self.seen_clients: dict[str, dict[str, Any]] = {}  # client_id -> response, so UI retries never double-save
        self.bench_status: dict[str, Any] = {"running": False, "last": None, "error": None}

    def start_bench(self) -> dict[str, Any]:
        with self.lock:
            if self.bench_status.get("running"):
                return {"started": False, "bench": dict(self.bench_status)}
            self.bench_status["running"] = True
            self.bench_status["error"] = None

        def _worker() -> None:
            try:
                proc = subprocess.run(
                    [sys.executable, str(PROJECT_ROOT / "scripts" / "prism_bench.py")],
                    cwd=str(PROJECT_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                with self.lock:
                    if proc.returncode != 0:
                        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()[-1]
                        self.bench_status["error"] = err[:240]
                    else:
                        self.bench_status["last"] = time.strftime("%H:%M")
                        self.bench_status["error"] = None
            except Exception as exc:
                with self.lock:
                    self.bench_status["error"] = str(exc)[:240]
            finally:
                with self.lock:
                    self.bench_status["running"] = False

        threading.Thread(target=_worker, daemon=True, name="prism-bench").start()
        return {"started": True, "bench": dict(self.bench_status)}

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


def _check_warm_worker() -> dict[str, Any]:
    try:
        with urlopen("http://127.0.0.1:8766/health", timeout=0.25) as r:
            if r.status == 200:
                return json.loads(r.read().decode("utf-8"))
    except Exception:
        pass
    return {"ok": False}


def _open_read_conn(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.execute("PRAGMA busy_timeout = 30000")
    try:
        conn.execute("PRAGMA query_only = ON")
    except sqlite3.Error:
        pass
    return conn


def _collect_lab_logs(db_path: Path) -> dict[str, Any]:
    logs: dict[str, Any] = {"harvests": [], "recent_predictions": [], "veio_discoveries": []}
    # 1. Recent weekly harvest logs
    h_path = PROJECT_ROOT / "REPORTS" / "weekly_harvest_log.jsonl"
    if h_path.exists():
        lines = [l for l in h_path.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
        for raw in lines[-8:][::-1]:
            try:
                logs["harvests"].append(json.loads(raw))
            except json.JSONDecodeError:
                pass
    # 2 & 3. Single read-only WAL connection for predictions + Veio discoveries
    if db_path.exists():
        conn = _open_read_conn(db_path)
        try:
            try:
                pcols = {r[1] for r in conn.execute("PRAGMA table_info(predictions)").fetchall()}
                ch_expr = "COALESCE(channel_id, 'primary')" if "channel_id" in pcols else "'primary'"
                prows = conn.execute(
                    f"""
                    SELECT predicted_at_utc, clip_id, model_version, {ch_expr},
                           predicted_score_0_100, predicted_tier, d1_views, d1_comments, d1_error_pct
                    FROM predictions
                    WHERE d1_views IS NOT NULL
                    ORDER BY predicted_at_utc DESC
                    LIMIT 12
                    """
                ).fetchall()
                logs["recent_predictions"] = [
                    {
                        "logged_at": r[0],
                        "clip_id": r[1],
                        "model": r[2],
                        "channel_id": r[3],
                        "pred_score": r[4],
                        "tier": r[5],
                        "actual_views_1d": r[6],
                        "actual_comments_1d": r[7],
                        "error_pct": r[8],
                    }
                    for r in prows
                ]
            except sqlite3.Error:
                pass
            try:
                rows = conn.execute(
                    "SELECT discovered_at_utc, video_id, channel, title, source_lane, discovery_surface, veio_score, views, buzz_matched "
                    "FROM veio_discoveries ORDER BY discovered_at_utc DESC, veio_score DESC LIMIT 12"
                ).fetchall()
                logs["veio_discoveries"] = [
                    {
                        "at": r[0], "video_id": r[1], "channel": r[2], "title": r[3],
                        "lane": r[4], "surface": r[5], "score": r[6], "views": r[7], "buzz": r[8],
                    }
                    for r in rows
                ]
            except sqlite3.Error:
                pass
        finally:
            conn.close()
    if not logs["recent_predictions"]:
        p_path = PROJECT_ROOT / "data" / "prediction_calibration_log.jsonl"
        if p_path.exists():
            lines = [l for l in p_path.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
            parsed = []
            for raw in lines:
                try:
                    r = json.loads(raw)
                    d1 = (r.get("outcomes") or {}).get("d1")
                    if d1:
                        parsed.append({
                            "logged_at": r.get("logged_at_utc"),
                            "clip_id": r.get("clip_id"),
                            "model": r.get("model_version"),
                            "channel_id": r.get("channel_id") or "primary",
                            "pred_score": r.get("predicted_score_0_100"),
                            "tier": r.get("predicted_tier"),
                            "actual_views_1d": d1.get("views"),
                            "actual_comments_1d": d1.get("comments"),
                            "error_pct": d1.get("error_pct"),
                        })
                except json.JSONDecodeError:
                    pass
            logs["recent_predictions"] = parsed[-12:][::-1]
    return logs


def _collect_channels_summary(db_path: Path) -> list[dict[str, Any]]:
    from channels_config import load_channels_registry

    reg = load_channels_registry()
    counts: dict[str, dict[str, int]] = {}
    if db_path.exists():
        conn = _open_read_conn(db_path)
        try:
            clip_cols = {r[1] for r in conn.execute("PRAGMA table_info(clips)").fetchall()}
            if "channel_id" in clip_cols:
                for cid, n in conn.execute("SELECT channel_id, COUNT(*) FROM clips GROUP BY channel_id").fetchall():
                    counts.setdefault(str(cid), {})["clips"] = int(n)
            else:
                n = conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0]
                counts.setdefault("primary", {})["clips"] = int(n)
            sa_cols = {r[1] for r in conn.execute("PRAGMA table_info(studio_analytics)").fetchall()}
            if "channel_id" in sa_cols:
                for cid, n in conn.execute(
                    "SELECT channel_id, COUNT(DISTINCT clip_id) FROM studio_analytics GROUP BY channel_id"
                ).fetchall():
                    counts.setdefault(str(cid), {})["studio_retention_clips"] = int(n)
        except sqlite3.Error:
            pass
        finally:
            conn.close()
    out: list[dict[str, Any]] = []
    for cid, cfg in reg.items():
        st = counts.get(cid, {})
        out.append({
            "channel_id": cid,
            "display_name": cfg.get("display_name") or cid,
            "role": cfg.get("role") or "expansion",
            "platform": cfg.get("platform") or "tiktok",
            "active": bool(cfg.get("active", True)),
            "daily_ceiling": cfg.get("daily_ceiling", 6),
            "min_ge60_share": cfg.get("min_ge60_share", 0.4),
            "n_sources": len(cfg.get("source_channels") or []),
            "clips": st.get("clips", 0),
            "studio_retention_clips": st.get("studio_retention_clips", 0),
        })
    return out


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
            dist_root = DIST_DIR.resolve()
            target = (dist_root / rel).resolve()
            if not target.is_relative_to(dist_root) or not target.is_file():
                target = dist_root / "index.html"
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
                        keeper = state.keeper
                        if keeper is not None:
                            keeper.wake.set()  # queue ran dry: refill now instead of waiting for the next round
                        pool_open = keeper.open_counts() if keeper is not None else {}
                        return self._json({
                            "empty": True,
                            "task_type": task,
                            "refilling": keeper is not None,
                            "keeper_running": bool(keeper and keeper.snapshot_status().get("running")),
                            "pool_open": pool_open,
                        })
                    state.reserve(env["item_id"])
                    return self._json(env)
                if u.path == "/api/stats":
                    state.maybe_update_weights()
                    conn = state.conn()
                    try:
                        st = jdb.stats(conn, state.cfg())
                        st["keeper"] = state.keeper.snapshot_status() if state.keeper else {"running": False, "last": None, "error": None}
                        return self._json(st)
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
                if u.path == "/api/overview":
                    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8")) if REGISTRY_PATH.exists() else {}
                    lb = json.loads(LEADERBOARD_PATH.read_text(encoding="utf-8")) if LEADERBOARD_PATH.exists() else None
                    return self._json({
                        "registry": reg,
                        "leaderboard": lb,
                        "bench": dict(state.bench_status),
                        "worker": _check_warm_worker(),
                        "logs": _collect_lab_logs(state.db),
                        "channels": _collect_channels_summary(state.db),
                    })
                if u.path == "/api/channels":
                    return self._json({"channels": _collect_channels_summary(state.db)})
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
                    client_id = str(body.get("client_id") or "")
                    if client_id:
                        with state.lock:
                            cached = state.seen_clients.get(client_id)
                        if cached is not None:
                            return self._json(cached)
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
                    out = {
                        **res,
                        "today": st["today"],
                        "daily_target": st["daily_target"],
                        "gate": gate,
                        "pool_open": {t["task_type"]: t["pool_open"] for t in st["tasks"]},
                        "keeper_running": bool(state.keeper and state.keeper.snapshot_status().get("running")),
                    }
                    if client_id:
                        with state.lock:
                            state.seen_clients[client_id] = out
                            while len(state.seen_clients) > 500:
                                state.seen_clients.pop(next(iter(state.seen_clients)))
                    return self._json(out)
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
                if u.path == "/api/bench/run":
                    return self._json(state.start_bench())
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
    active_model_id = str(model.get("model_version") or "lume-bateia-1.3")
    if REGISTRY_PATH.exists():
        try:
            reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
            for entry in reg.get("models", []):
                if entry.get("status") == "active_fast_filter" and entry.get("id"):
                    active_model_id = str(entry["id"])
                    break
        except (OSError, json.JSONDecodeError):
            pass
    return {"model": active_model_id, "results": out, "tier_stats": cal.get("tier_oof_stats", {}),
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
    p.add_argument("--key", default=None, help="Access key for LAN devices (default: stable key in data/judge_lan_key).")
    p.add_argument("--db", type=Path, default=DB_PATH)
    p.add_argument("--comments-db", type=Path, default=COMMENTS_DB_PATH)
    p.add_argument("--no-browser", action="store_true", help="Don't open the browser on start.")
    p.add_argument("--no-refill", action="store_true", help="Don't start the background pool keeper / Ollama.")
    p.add_argument("--section", default="julgar", choices=["julgar", "modelos", "numeros", "bancada"], help="Initial section to open in the browser.")
    args = p.parse_args()
    ensure_ui()
    ollama_proc = None if args.no_refill else ensure_ollama()
    key = (args.key or lan_key()) if args.lan else None
    state = AppState(args.db, args.comments_db, args.lan, key, args.port)
    try:
        res = state.maybe_update_weights(force=False)
        if res and res.get("written"):
            print(f"weights: new version {res['version_id']}")
    except Exception as exc:  # weights must never block judging
        print(f"weights: update skipped ({exc})", file=sys.stderr)
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    try:
        httpd = ThreadingHTTPServer((host, args.port), make_handler(state))
    except OSError:
        print(f"Port {args.port} is busy — Prism Judge is probably already running: http://127.0.0.1:{args.port}")
        if not args.no_browser:
            webbrowser.open(f"http://127.0.0.1:{args.port}/")
        return 0
    local_url = f"http://127.0.0.1:{args.port}/#/{args.section}"
    print(f"\nPrism Lab: {local_url}")
    if args.lan:
        print(f"Phone (same Wi-Fi): http://{lan_ip()}:{args.port}/?k={key}#/{args.section}   (or scan the QR in Números)")
        print("LAN mode: anyone on this network with the key can read comments.")
    print("Stop with Ctrl+C. Judgments are saved as you answer.\n")
    if not args.no_refill:
        state.keeper = PoolKeeper(state)
        state.keeper.start()
    if not args.no_browser:
        threading.Timer(0.6, webbrowser.open, (local_url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        if ollama_proc is not None:
            ollama_proc.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
