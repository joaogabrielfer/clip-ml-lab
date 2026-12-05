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
  const res = await fetch(path, {
    method,
    headers: { "Content-Type": "application/json", ...(key ? { "X-Judge-Key": key } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  });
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
  lan: () => call("GET", "/api/lan"),
  lab: (title, transcript, duration_sec, subtitles, alt_titles = []) =>
    call("POST", "/api/lab/score", { title, transcript, duration_sec, subtitles, alt_titles }),
};

export const sessionId = "s_" + Math.random().toString(36).slice(2, 12);
export const device = () => (window.matchMedia("(pointer: coarse)").matches ? "mobile" : "desktop");
