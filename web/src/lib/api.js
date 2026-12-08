// Thin API client for scripts/judge_app.py. LAN devices carry the access key from ?k=... (kept in localStorage).
const KEY_STORE = "prism-judge-key";

function readKey() {
  try {
    const url = new URL(window.location.href);
    const k = url.searchParams.get("k");
    if (k) {
      localStorage.setItem(KEY_STORE, k);
      url.searchParams.delete("k");
      history.replaceState(null, "", url.pathname + url.search + url.hash);
      return k;
    }
    return localStorage.getItem(KEY_STORE) || "";
  } catch {
    return "";
  }
}

const key = readKey();

async function call(method, path, body) {
  let res;
  try {
    res = await fetch(path, {
      method,
      headers: { "Content-Type": "application/json", ...(key ? { "X-Judge-Key": key } : {}) },
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    const err = new Error("servidor fora do ar");
    err.offline = true; // never reached the server: safe to retry later
    throw err;
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.error || `HTTP ${res.status}`);
    err.status = res.status;
    throw err;
  }
  return data;
}

export const api = {
  config: () => call("GET", "/api/config"),
  next: (task) => call("GET", `/api/next?task=${encodeURIComponent(task)}`),
  judge: (body) => call("POST", "/api/judgments", body),
  undo: (judgment_id) => call("POST", "/api/undo", { judgment_id }),
  checkReply: (item_id, text, edit_base) => call("POST", "/api/check-reply", { item_id, text, edit_base }),
  stats: () => call("GET", "/api/stats"),
  weights: () => call("GET", "/api/weights"),
  updateWeights: () => call("POST", "/api/weights/update", {}),
  registry: () => call("GET", "/api/registry"),
  overview: () => call("GET", "/api/overview"),
  runBench: () => call("POST", "/api/bench/run", {}),
  lan: () => call("GET", "/api/lan"),
  lab: (title, transcript, duration_sec, subtitles, alt_titles = []) =>
    call("POST", "/api/lab/score", { title, transcript, duration_sec, subtitles, alt_titles }),
};

export const sessionId = "s_" + Math.random().toString(36).slice(2, 12);
export const device = () => (window.matchMedia("(pointer: coarse)").matches ? "mobile" : "desktop");

// Outbox: judgments that could not reach the server (server stopped, phone lost Wi-Fi) are kept on this device
// and re-sent automatically. Each carries a client_id so the server ignores a retry it already saved.
const OUTBOX_STORE = "prism-judge-outbox";

function readOutbox() {
  try {
    return JSON.parse(localStorage.getItem(OUTBOX_STORE) || "[]");
  } catch {
    return [];
  }
}

function writeOutbox(list) {
  try {
    localStorage.setItem(OUTBOX_STORE, JSON.stringify(list));
  } catch {
    /* storage blocked: the judgment stays only in memory for this page */
  }
}

let memoryOutbox = readOutbox();

export const outbox = {
  size: () => memoryOutbox.length,
  add(payload) {
    memoryOutbox = [...memoryOutbox, payload];
    writeOutbox(memoryOutbox);
  },
  // Sends queued judgments in order; stops at the first one that still can't reach the server.
  async flush() {
    let sent = 0;
    let last = null;
    while (memoryOutbox.length) {
      const [first, ...rest] = memoryOutbox;
      try {
        last = await api.judge(first);
      } catch (e) {
        if (e.offline) break;
        last = null; // rejected by the server (e.g. item retired): drop it rather than retry forever
      }
      memoryOutbox = rest;
      writeOutbox(memoryOutbox);
      sent += 1;
    }
    return { sent, pending: memoryOutbox.length, last };
  },
};

export const newClientId = () => "c_" + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
