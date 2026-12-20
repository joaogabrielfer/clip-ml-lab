#!/usr/bin/env python3
"""Prism Reply — comments telemetry, randomized reply experiment & causal outcome tracker.

Dedicated SQLite DB (`data/comments_telemetry.db`, gitignored), kept separate from video telemetry
(`data/clip_telemetry.db`) but joinable on the exact `clip_id` / `remote_id` keys.

Tables
  comments              own + external comments (one row per comment, threads via parent/root ids)
  reply_drafts          every Prism Reply draft batch (all candidates kept -> future Best-of-N ranker pairs)
  our_replies           every reply we post + T0 video snapshot taken right before replying
  reply_outcomes        per-reply post-treatment checkpoints at T+6h / T+24h / T+72h (long format)
  comment_experiments   randomized clip-level assignment (treated | control_holdout), immutable
  experiment_outcomes   clip-level ITT checkpoints anchored at assignment time (both arms)
  external_channels     per-channel creator-reply behavior from the external Shorts harvest
  harvested_videos      external videos already harvested (dedupe / re-harvest scheduling)
  v_our_replies_wide    convenience view pivoting reply_outcomes into *_6h / *_24h / *_72h columns

Design notes
  * Randomization is clip-level, stratified (Oracle tier x duration bucket), permuted blocks
    (default 1 control per block of 4 = 25%), derived deterministically from a salted hash so the
    sequence is reproducible and auditable. Assignments are immutable once written.
  * Outcomes use an intent-to-treat anchor: `assigned_at_utc` for BOTH arms (controls get the same
    "would have replied now" reference time), so tau_hat is not biased by reply timing.
  * Video metrics at any timestamp are linearly interpolated from `intraday_metrics` +
    `daily_metrics` (clip_telemetry.db), so missed snapshot slots degrade precision, not validity.
  * Post-publication reply features must NEVER be fed into Prism Oracle; use
    `--export-treatment` labels only to filter/de-confound training targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sqlite3
import statistics
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from storage_guard import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "data"
COMMENTS_DB_PATH = DATA_DIR / "comments_telemetry.db"
CLIP_DB_PATH = DATA_DIR / "clip_telemetry.db"
STAGING_DIR = DATA_DIR / "staging"

try:  # America/Recife has no DST (fixed UTC-3); fall back if tzdata is missing on a tiny host.
    from zoneinfo import ZoneInfo

    LOCAL_TZ: Any = ZoneInfo("America/Recife")
except Exception:  # pragma: no cover - environment dependent
    LOCAL_TZ = timezone(timedelta(hours=-3))

HORIZONS_H = (6, 24, 72)
DEFAULT_DAILY_CAP = 5
DEFAULT_PER_VIDEO_CAP = 2
DEFAULT_CONTROL_PER_BLOCK = 1
DEFAULT_BLOCK_SIZE = 4
EXPERIMENT_SALT_VERSION = "prism-reply-exp-v1"
REPLY_MODEL_VERSION = "prism-reply-1.0"
CATEGORIES = ("provocation", "side_taking_debate", "criticism", "question", "humor", "praise", "opinion", "noise")
REPLY_STYLES = ("concrete_question", "clip_detail_hook", "light_banter", "community_handoff")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS comments (
    comment_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL CHECK (source_type IN ('own', 'external')),
    platform TEXT NOT NULL CHECK (platform IN ('tiktok', 'youtube_shorts')),
    channel_handle TEXT,
    channel_id TEXT,
    clip_id TEXT,
    remote_id TEXT,
    parent_comment_id TEXT,
    root_comment_id TEXT,
    author_is_creator INTEGER DEFAULT 0,
    author_key TEXT,
    text TEXT NOT NULL,
    commented_at_utc TEXT,
    commented_at_is_approx INTEGER DEFAULT 0,
    likes INTEGER,
    reply_count INTEGER,
    is_pinned INTEGER DEFAULT 0,
    category TEXT,
    category_source TEXT,
    is_toxic INTEGER DEFAULT 0,
    first_seen_at_utc TEXT,
    collected_at_utc TEXT
);
CREATE INDEX IF NOT EXISTS idx_comments_clip ON comments(clip_id);
CREATE INDEX IF NOT EXISTS idx_comments_remote ON comments(remote_id);
CREATE INDEX IF NOT EXISTS idx_comments_root ON comments(root_comment_id);
CREATE INDEX IF NOT EXISTS idx_comments_source ON comments(source_type, platform);

CREATE TABLE IF NOT EXISTS reply_drafts (
    draft_id TEXT PRIMARY KEY,
    created_at_utc TEXT,
    clip_id TEXT,
    remote_id TEXT,
    target_comment_id TEXT,
    target_comment_text TEXT,
    target_category TEXT,
    model_version TEXT,
    llm_backend TEXT,
    candidates_json TEXT,
    rejected_json TEXT,
    status TEXT DEFAULT 'pending_review',
    chosen_index INTEGER,
    reply_id TEXT
);

CREATE TABLE IF NOT EXISTS our_replies (
    reply_id TEXT PRIMARY KEY,
    clip_id TEXT NOT NULL,
    remote_id TEXT,
    platform TEXT DEFAULT 'tiktok',
    target_comment_id TEXT,
    target_root_comment_id TEXT,
    target_comment_text TEXT,
    target_category TEXT,
    reply_text TEXT NOT NULL,
    style_tag TEXT,
    model_version TEXT,
    draft_id TEXT,
    human_edited INTEGER DEFAULT 0,
    posted_comment_id TEXT,
    experiment_group TEXT,
    replied_at_utc TEXT NOT NULL,
    views_t0 INTEGER,
    comments_t0 INTEGER,
    likes_t0 INTEGER,
    shares_t0 INTEGER,
    video_age_hours_t0 REAL,
    t0_observed_at_utc TEXT,
    t0_source TEXT,
    status TEXT DEFAULT 'posted',
    notes TEXT
);
CREATE INDEX IF NOT EXISTS idx_replies_clip ON our_replies(clip_id);
CREATE INDEX IF NOT EXISTS idx_replies_time ON our_replies(replied_at_utc);

CREATE TABLE IF NOT EXISTS reply_outcomes (
    reply_id TEXT NOT NULL,
    horizon_h INTEGER NOT NULL,
    target_at_utc TEXT,
    computed_at_utc TEXT,
    method TEXT,
    bracket_gap_hours REAL,
    video_views INTEGER,
    video_comments INTEGER,
    video_views_delta INTEGER,
    video_comments_delta INTEGER,
    video_likes_delta INTEGER,
    reply_likes INTEGER,
    thread_replies_added INTEGER,
    reply_metrics_observed_at_utc TEXT,
    PRIMARY KEY (reply_id, horizon_h)
);

CREATE TABLE IF NOT EXISTS comment_experiments (
    clip_id TEXT PRIMARY KEY,
    remote_id TEXT,
    assigned_at_utc TEXT NOT NULL,
    treatment_group TEXT NOT NULL CHECK (treatment_group IN ('treated', 'control_holdout')),
    stratum TEXT,
    block_index INTEGER,
    block_position INTEGER,
    block_size INTEGER,
    control_per_block INTEGER,
    salt_version TEXT,
    oracle_score_at_assignment REAL,
    oracle_tier TEXT,
    duration_sec REAL,
    video_age_hours REAL,
    views_at_assignment INTEGER,
    comments_at_assignment INTEGER,
    likes_at_assignment INTEGER,
    trigger_comment_id TEXT,
    first_reply_at_utc TEXT,
    n_replies INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS experiment_outcomes (
    clip_id TEXT NOT NULL,
    horizon_h INTEGER NOT NULL,
    target_at_utc TEXT,
    computed_at_utc TEXT,
    method TEXT,
    bracket_gap_hours REAL,
    views_t0 INTEGER,
    comments_t0 INTEGER,
    views_h INTEGER,
    comments_h INTEGER,
    views_delta INTEGER,
    comments_delta INTEGER,
    log_views_growth REAL,
    log_comments_growth REAL,
    PRIMARY KEY (clip_id, horizon_h)
);

CREATE TABLE IF NOT EXISTS external_channels (
    channel_id TEXT PRIMARY KEY,
    platform TEXT,
    channel_name TEXT,
    channel_handle TEXT,
    videos_harvested INTEGER DEFAULT 0,
    top_level_comments INTEGER DEFAULT 0,
    creator_replies INTEGER DEFAULT 0,
    creator_reply_rate REAL,
    last_harvested_at_utc TEXT
);

CREATE TABLE IF NOT EXISTS harvested_videos (
    remote_id TEXT PRIMARY KEY,
    platform TEXT,
    channel_id TEXT,
    title TEXT,
    views INTEGER,
    comment_count INTEGER,
    comments_fetched INTEGER,
    creator_replies INTEGER,
    harvested_at_utc TEXT
);

DROP VIEW IF EXISTS v_our_replies_wide;
CREATE VIEW v_our_replies_wide AS
SELECT r.*,
  MAX(CASE WHEN o.horizon_h = 6 THEN o.reply_likes END) AS reply_likes_6h,
  MAX(CASE WHEN o.horizon_h = 6 THEN o.thread_replies_added END) AS thread_replies_added_6h,
  MAX(CASE WHEN o.horizon_h = 6 THEN o.video_views_delta END) AS video_views_delta_6h,
  MAX(CASE WHEN o.horizon_h = 6 THEN o.video_comments_delta END) AS video_comments_delta_6h,
  MAX(CASE WHEN o.horizon_h = 24 THEN o.reply_likes END) AS reply_likes_24h,
  MAX(CASE WHEN o.horizon_h = 24 THEN o.thread_replies_added END) AS thread_replies_added_24h,
  MAX(CASE WHEN o.horizon_h = 24 THEN o.video_views_delta END) AS video_views_delta_24h,
  MAX(CASE WHEN o.horizon_h = 24 THEN o.video_comments_delta END) AS video_comments_delta_24h,
  MAX(CASE WHEN o.horizon_h = 72 THEN o.reply_likes END) AS reply_likes_72h,
  MAX(CASE WHEN o.horizon_h = 72 THEN o.thread_replies_added END) AS thread_replies_added_72h,
  MAX(CASE WHEN o.horizon_h = 72 THEN o.video_views_delta END) AS video_views_delta_72h,
  MAX(CASE WHEN o.horizon_h = 72 THEN o.video_comments_delta END) AS video_comments_delta_72h
FROM our_replies r LEFT JOIN reply_outcomes o ON o.reply_id = r.reply_id
GROUP BY r.reply_id;
"""


# ---------------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------------

def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def parse_ts(raw: Any) -> datetime | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if val > 1e12:  # milliseconds
            val /= 1000.0
        return datetime.fromtimestamp(val, tz=timezone.utc)
    s = str(raw).strip()
    if re.fullmatch(r"\d{9,13}", s):
        return parse_ts(int(s))
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=LOCAL_TZ)
    return dt.astimezone(timezone.utc)


def connect(db_path: Path = COMMENTS_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA_SQL)
    migrated = False
    for tbl in ("our_replies", "comment_experiments"):
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
        if "channel_id" not in cols:
            conn.execute(f"ALTER TABLE {tbl} ADD COLUMN channel_id TEXT NOT NULL DEFAULT 'primary'")
            migrated = True
    if migrated:
        conn.commit()
    return conn


def connect_clip_db(db_path: Path = CLIP_DB_PATH) -> sqlite3.Connection | None:
    if not db_path.exists():
        return None
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection | None, name: str) -> bool:
    if conn is None:
        return False
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
    return row is not None


def fold(text: str) -> str:
    """Lowercase + strip accents (for blocklists and fuzzy matching)."""
    nfkd = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text)).strip()


def stable_comment_hash(remote_id: str, parent_key: str, author_key: str, text: str) -> str:
    raw = "|".join([remote_id or "", parent_key or "", author_key or "", norm_text(text)])
    return "h_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def hash_author(author: Any) -> str | None:
    if author is None or str(author).strip() == "":
        return None
    return "a_" + hashlib.sha1(str(author).strip().lower().encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Rule-based PT-BR comment triage (CPU, <1ms)
# ---------------------------------------------------------------------------

EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF‍️⭐❤]"
)
LAUGH_RE = re.compile(r"\b(k{3,}|(?:ha){2,}h?|(?:rs){2,}|kkk\w*|aushau\w*|ksks\w*|mds+)\b")
QUESTION_START_RE = re.compile(
    r"^(qual|quais|quando|onde|como|por ?que|porque|pq|quem|o que|oq|cad[eê]|será que|sera que|"
    r"alguém sabe|alguem sabe|tem link|link|fonte|que dia|que live|que podcast|de onde|ele (?:é|e) de)\b"
)
CRITICISM_RE = re.compile(
    r"(\bah,? mas\b|^mas\b|\bdiscordo\b|\bnão concordo\b|\bnao concordo\b|não é bem assim|nao e bem assim|"
    r"\berrad[oa]\b|\bmentira\b|\bfal[aá]cia\b|\bfake\b|\bfora de contexto\b|\bdistorc|\bmanipul|"
    r"\bhipocrisia\b|\bhip[oó]crita\b|\bcontradi|\besqueceu\b|\bfaltou\b|\bnão falou\b|\bnao falou\b|"
    r"\bsó que\b|\bso que\b|\bna real\b.*\bnão\b|\bnão é verdade\b|\bnao e verdade\b|\bacha que\b|"
    r"\bpassando pano\b|\bpano pr[ao]\b|\bignora\b|\bconveniente\b|\bseletiv|\bcherry|\bexagero\b|"
    r"\bnão faz sentido\b|\bnao faz sentido\b|\bpiada\b.*\bisso\b|\bdesonest)"
)
PRAISE_RE = re.compile(
    r"(\bverdade\b|\bperfeit|\bexcelente\b|\bfalou tudo\b|\bdisse tudo\b|\bconcordo\b|\bbrab[oa]\b|"
    r"\bmonstro\b|\baula\b|\bsensacional\b|\bl[uú]cid|\bmelhor\b|\bgênio\b|\bgenio\b|\bincr[ií]vel\b|"
    r"\bfoda\b|\btop\b|\bmassa\b|\bbom demais\b|\bisso a[ií]\b|\bexatamente\b|👏|❤|🔥|💯|🙌|"
    r"\bt[aá] cert[oa]\b|\best[aá] cert[oa]\b|\bum dos poucos\b|\b(me|nos) representa\b|\borgulho\b|"
    r"\bprecisamos de mais\b|\bque homem\b|\bque cara\b)"
)
TOXIC_RE = re.compile(
    r"(\bburr[oa]s?\b|\bidiota|\bimbecil|\bot[aá]ri[oa]|\blixo\b|\bvagabund|\bcanalha|\bretardad|"
    r"\bvsf\b|\bvtnc\b|\bfdp\b|\bvai se f|\bvai tomar no|\bcala a boca\b|\bsafad[oa]\b|\bdesgraçad|"
    r"\bpetralha|\bbolsominion|\besquerdopata|\bminion\b|\bmortadela\b|\bgado\b|\bcomunista de iphone\b|"
    r"\bcorno\b|\bmacaco\b|\bviad[oa]\b|\bbicha\b|\bputa\b|\bmerda\b)"
)
SLOGAN_RE = re.compile(  # support / campaign slogans ("fulano presidente 2030", "chega de X", "fora X")
    r"(\b(presidente|governador|prefeito|senador|deputad[oa])\s+20\d\d\b|\bchega de\b|^fora \w+|\bviva (o|a)?\s*\w+|"
    r"\b(vota|votem|voto)\s+n[oa]\b|\b20\d\d\s*(é|e)\s+(dele|dela)\b|\bvot(ar|o|aria|arei)\b.{0,25}\b20\d\d\b|"
    r"\b20\d\d\b.{0,15}\b(presidente|vote|votar)\b|\b(meu|nosso)\s+presidente\b|\bpresidente\b.{0,25}\b20[23]\d\b|"
    r"\b20[23]\d\s*!)"
)
# Ideology / contradiction lexicon: in own data, comments pointing out an ideological contradiction or
# provocation ("comunista que joga X de empresa bilionária") are the strongest thread starters.
IDEOLOGY_RE = re.compile(
    r"\b(comunis\w*|capitalis\w*|socialis\w*|marxis\w*|burgu\w*|proletari\w*|esquerd\w*|direita\w*|liberal\w*|"
    r"populis\w*|bilion\w*|milion[aá]ri\w*|lucro\w*|patr[aã]o|patr[oõ]es|empres[aá]ri\w*|trabalhador\w*|"
    r"classe (trabalhadora|m[eé]dia|rica|oper[aá]ria|dominante)|pobre\w*|rico|ricos|rica|ricas|mercado|"
    r"propriedade privada|imposto\w*|iphone|mais.valia|explora\w*|revolu\w*|elite\w*|ancap\w*|sistema|"
    r"neoliberal\w*|fascis\w*|anarquis\w*|meios de produ\w*)\b"
)
CONTRADICTION_RE = re.compile(
    r"(\bmais (capitalista|burgu\w*|rico|liberal|consumista)\b|"
    r"\b(comunista|socialista|esquerdista|marxista)s? (que|de|com|usando|joga|jogando|tem|compra|no|na)\b|"
    r"\blogo (a|o|um|uma) (única|unica|unico|único|mais)\b|\btentando ser\b|\bhip[oó]crit|\bhipocrisia|\bcontradi|"
    r"\bde empresa\b|\bmas (usa|tem|joga|compra|vive|anda|come|usou)\b|\bcom (iphone|nike|carr[aã]o)\b|"
    r"\b[uú]nica burgu|\bpraticando o\b|\bem plena\b)"
)
SIDE_TAKING_RE = re.compile(
    r"(\b[eé] por (cima|baixo)\b|\bprefiro\b|\b(eu|ainda|s[oó]) (boto|coloco|ponho|como|uso|jogo|bebo)\b|"
    r"\bpra mim (é|e|o|a|tem)\b|\bmelhor que\b|\bpior que\b|\bsou mais\b|\bquem (prefere|gosta|come|bota)\b|"
    r"\bse (n|nao|não) \w+.{0,30}\b(n|nao|não) (é|e)\b|\bnada a ver\b|\btime (do|da|dos|das)\b|"
    r"\bou [a-zà-ÿ]+\?)"
)


def is_provocation(low: str) -> bool:
    """Ideological contradiction / provocation: ideology term + contradiction marker, laughter or question."""
    if not IDEOLOGY_RE.search(low):
        return False
    return bool(CONTRADICTION_RE.search(low) or LAUGH_RE.search(low) or "😂" in low or "🤣" in low or "?" in low)


def is_side_taking(low: str) -> bool:
    return bool(SIDE_TAKING_RE.search(low))


NOISE_EXACT = {"up", "primeiro", "first", "salve", "opa", "eae", "e ai", "oi", "aa", "aaa", ".", "..", "...",
               "?", "!", "top", "boa", "vdd", "sim", "nao", "não", "ok", "kk", "rs"}


def classify_comment(text: str) -> dict[str, Any]:
    """Returns {'category', 'is_toxic'} using transparent PT-BR rules (no LLM, no tokens)."""
    raw = (text or "").strip()
    low = raw.lower()
    letters = re.sub(r"[^a-zà-öø-ÿ]", "", low)
    no_emoji = EMOJI_RE.sub("", low).strip()
    is_toxic = bool(TOXIC_RE.search(low))

    if len(letters) < 2 or no_emoji in NOISE_EXACT or re.fullmatch(r"(@\S+\s*)+", no_emoji or "@"):
        return {"category": "noise", "is_toxic": is_toxic}
    only_laugh = re.fullmatch(r"[\s!?.]*(k+|(ha)+h?|(rs)+|kk\w*)[\s!?.]*", no_emoji)
    if only_laugh:
        return {"category": "humor", "is_toxic": is_toxic}
    if SLOGAN_RE.search(low):
        return {"category": "praise", "is_toxic": is_toxic}  # slogans behave like support/praise
    if is_provocation(low):
        return {"category": "provocation", "is_toxic": is_toxic}
    if CRITICISM_RE.search(low):
        return {"category": "criticism", "is_toxic": is_toxic}
    if is_side_taking(low):
        return {"category": "side_taking_debate", "is_toxic": is_toxic}
    if "?" in raw or QUESTION_START_RE.search(low):
        return {"category": "question", "is_toxic": is_toxic}
    if LAUGH_RE.search(low) or "😂" in raw or "🤣" in raw:
        return {"category": "humor", "is_toxic": is_toxic}
    if PRAISE_RE.search(low):
        return {"category": "praise", "is_toxic": is_toxic}
    return {"category": "opinion", "is_toxic": is_toxic}


# ---------------------------------------------------------------------------
# Imports (own-channel staging export + external yt-dlp info JSON)
# ---------------------------------------------------------------------------

REL_TIME_RE = re.compile(
    r"(?:h[aá]\s*)?(\d+)\s*(s|seg|segundos?|m|min|minutos?|h|horas?|d|dias?|w|sem|semanas?|mo|m[eê]s|meses)\b(?:\s*atr[aá]s)?",
    re.I,
)
DM_DATE_RE = re.compile(r"^(\d{1,2})[-/](\d{1,2})(?:[-/](\d{2,4}))?$")


def resolve_commented_at(row: dict[str, Any], collected_at: datetime) -> tuple[str | None, int]:
    """Accepts an exact timestamp, or TikTok Studio relative strings ('2h', 'há 3 dias', '11-28')."""
    for key in ("commented_at_utc", "commented_at", "create_time", "timestamp"):
        dt = parse_ts(row.get(key))
        if dt is not None:
            return iso(dt), 0
    rel = str(row.get("commented_at_relative") or row.get("relative_time") or "").strip().lower()
    if not rel:
        return None, 1
    if rel in {"agora", "now", "just now", "agora mesmo"}:
        return iso(collected_at), 1
    if rel in {"ontem", "yesterday"}:
        return iso(collected_at - timedelta(days=1)), 1
    m = REL_TIME_RE.search(rel)
    if m:
        n = int(m.group(1))
        unit = m.group(2).lower()
        if unit.startswith("s") and not unit.startswith("sem"):
            delta = timedelta(seconds=n)
        elif unit in ("m", "min") or unit.startswith("minut"):
            delta = timedelta(minutes=n)
        elif unit.startswith("h"):
            delta = timedelta(hours=n)
        elif unit.startswith("d"):
            delta = timedelta(days=n)
        elif unit.startswith("w") or unit.startswith("sem"):
            delta = timedelta(weeks=n)
        else:
            delta = timedelta(days=30 * n)
        return iso(collected_at - delta), 1
    m = DM_DATE_RE.match(rel)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), m.group(3)
        local = collected_at.astimezone(LOCAL_TZ)
        year = int(y) + (2000 if y and len(y) == 2 else 0) if y else local.year
        # TikTok PT-BR shows DD-MM; fall back to MM-DD when DD-MM is impossible.
        day, month = (a, b) if b <= 12 else (b, a)
        try:
            dt = datetime(year, month, day, 12, 0, tzinfo=LOCAL_TZ)
        except ValueError:
            return None, 1
        if dt > local + timedelta(days=1):
            dt = dt.replace(year=dt.year - 1)
        return iso(dt), 1
    return None, 1


def _clip_maps(clip_conn: sqlite3.Connection | None) -> tuple[dict[str, str], dict[str, str]]:
    by_remote: dict[str, str] = {}
    by_clip: dict[str, str] = {}
    if _table_exists(clip_conn, "clips"):
        for r in clip_conn.execute("SELECT clip_id, remote_id FROM clips WHERE remote_id IS NOT NULL"):
            by_remote[str(r["remote_id"])] = r["clip_id"]
            by_clip[r["clip_id"]] = str(r["remote_id"])
    return by_remote, by_clip


def _upsert_comment(conn: sqlite3.Connection, rec: dict[str, Any]) -> str:
    cls = classify_comment(rec["text"])
    existing = conn.execute(
        "SELECT category_source FROM comments WHERE comment_id = ?", (rec["comment_id"],)
    ).fetchone()
    conn.execute(
        """
        INSERT INTO comments (
            comment_id, source_type, platform, channel_handle, channel_id, clip_id, remote_id,
            parent_comment_id, root_comment_id, author_is_creator, author_key, text,
            commented_at_utc, commented_at_is_approx, likes, reply_count, is_pinned,
            category, category_source, is_toxic, first_seen_at_utc, collected_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'rule', ?, ?, ?)
        ON CONFLICT(comment_id) DO UPDATE SET
            clip_id = COALESCE(excluded.clip_id, comments.clip_id),
            remote_id = COALESCE(excluded.remote_id, comments.remote_id),
            parent_comment_id = COALESCE(excluded.parent_comment_id, comments.parent_comment_id),
            root_comment_id = COALESCE(excluded.root_comment_id, comments.root_comment_id),
            author_is_creator = MAX(comments.author_is_creator, excluded.author_is_creator),
            author_key = COALESCE(excluded.author_key, comments.author_key),
            commented_at_utc = CASE
                WHEN comments.commented_at_utc IS NULL THEN excluded.commented_at_utc
                WHEN comments.commented_at_is_approx = 1 AND excluded.commented_at_is_approx = 0
                    THEN excluded.commented_at_utc
                ELSE comments.commented_at_utc END,
            commented_at_is_approx = MIN(comments.commented_at_is_approx, excluded.commented_at_is_approx),
            likes = COALESCE(excluded.likes, comments.likes),
            reply_count = COALESCE(excluded.reply_count, comments.reply_count),
            is_pinned = MAX(comments.is_pinned, excluded.is_pinned),
            category = CASE WHEN comments.category_source = 'manual' THEN comments.category ELSE excluded.category END,
            category_source = CASE WHEN comments.category_source = 'manual' THEN 'manual' ELSE 'rule' END,
            is_toxic = excluded.is_toxic,
            collected_at_utc = excluded.collected_at_utc
        """,
        (
            rec["comment_id"], rec["source_type"], rec["platform"], rec.get("channel_handle"),
            rec.get("channel_id"), rec.get("clip_id"), rec.get("remote_id"), rec.get("parent_comment_id"),
            rec.get("root_comment_id"), int(bool(rec.get("author_is_creator"))), rec.get("author_key"),
            rec["text"], rec.get("commented_at_utc"), int(rec.get("commented_at_is_approx") or 0),
            rec.get("likes"), rec.get("reply_count"), int(bool(rec.get("is_pinned"))),
            cls["category"], int(cls["is_toxic"]), rec["collected_at_utc"], rec["collected_at_utc"],
        ),
    )
    return "updated" if existing else "inserted"


def _iter_json_records(path: Path) -> Iterable[dict[str, Any]]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return
    if text[0] == "[":
        for item in json.loads(text):
            if isinstance(item, dict):
                yield item
        return
    if text[0] == "{" and "\n" not in text.strip():
        yield json.loads(text)
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield obj


def import_own_comments(
    paths: list[Path],
    db_path: Path = COMMENTS_DB_PATH,
    clip_db_path: Path = CLIP_DB_PATH,
    platform: str = "tiktok",
    channel_handle: str | None = None,
) -> dict[str, Any]:
    """Idempotent import of own-channel comment exports (`data/staging/own_comments_*.jsonl`).

    One JSON object per comment (see docs/AGENT-INTEGRATION.md, "Own-comment staging format").
    Dedupe key: `comment_id` when present, else a stable hash of
    (remote_id, parent key, author key, normalized text). Relative times are resolved against
    `collected_at_utc` and flagged `commented_at_is_approx = 1` until an exact timestamp arrives.
    """
    conn = connect(db_path)
    clip_conn = connect_clip_db(clip_db_path)
    by_remote, by_clip = _clip_maps(clip_conn)
    stats = {"files": 0, "rows_seen": 0, "inserted": 0, "updated": 0, "skipped_invalid": 0,
             "unmapped_remote_ids": 0, "threads_linked": 0}
    unmapped: set[str] = set()
    pending_parent_text: list[tuple[str, str, str]] = []

    with conn:
        for path in paths:
            stats["files"] += 1
            for row in _iter_json_records(path):
                stats["rows_seen"] += 1
                text = str(row.get("text") or "").strip()
                remote_id = str(row.get("remote_id") or row.get("video_id") or "").strip()
                clip_id = str(row.get("clip_id") or "").strip() or None
                if not remote_id and clip_id:
                    remote_id = by_clip.get(clip_id, "")
                if not text or not remote_id:
                    stats["skipped_invalid"] += 1
                    continue
                if not clip_id:
                    clip_id = by_remote.get(remote_id)
                    if clip_id is None:
                        unmapped.add(remote_id)
                collected = parse_ts(row.get("collected_at_utc")) or utc_now()
                author_key = row.get("author_key") or hash_author(row.get("author") or row.get("author_id"))
                parent_id = str(row.get("parent_comment_id") or "").strip() or None
                parent_text = str(row.get("parent_text") or "").strip()
                parent_key = parent_id or (f"text:{norm_text(parent_text)}" if parent_text else "")
                comment_id = str(row.get("comment_id") or "").strip() or stable_comment_hash(
                    remote_id, parent_key, author_key or "", text
                )
                commented_at, approx = resolve_commented_at(row, collected)
                rec = {
                    "comment_id": comment_id,
                    "source_type": "own",
                    "platform": row.get("platform") or platform,
                    "channel_handle": channel_handle,
                    "clip_id": clip_id,
                    "remote_id": remote_id,
                    "parent_comment_id": parent_id,
                    "root_comment_id": parent_id,  # TikTok threads are 1 level deep
                    "author_is_creator": row.get("author_is_creator"),
                    "author_key": author_key,
                    "text": text,
                    "commented_at_utc": commented_at,
                    "commented_at_is_approx": approx,
                    "likes": _opt_int(row.get("likes")),
                    "reply_count": _opt_int(row.get("reply_count")),
                    "is_pinned": row.get("is_pinned"),
                    "collected_at_utc": iso(collected),
                }
                stats[_upsert_comment(conn, rec)] += 1
                if not parent_id and parent_text:
                    pending_parent_text.append((comment_id, remote_id, parent_text))

        # Resolve replies exported with `parent_text` instead of a parent id.
        for cid, rid, ptext in pending_parent_text:
            target = norm_text(ptext)
            for cand in conn.execute(
                "SELECT comment_id, text FROM comments WHERE remote_id = ? AND parent_comment_id IS NULL "
                "AND comment_id != ?", (rid, cid)
            ):
                if norm_text(cand["text"]) == target:
                    conn.execute(
                        "UPDATE comments SET parent_comment_id = ?, root_comment_id = ? WHERE comment_id = ?",
                        (cand["comment_id"], cand["comment_id"], cid),
                    )
                    stats["threads_linked"] += 1
                    break
        _backfill_reply_counts(conn, only_missing=True)

    stats["unmapped_remote_ids"] = len(unmapped)
    stats["unmapped_sample"] = sorted(unmapped)[:5]
    stats["comments_total_own"] = conn.execute("SELECT COUNT(*) FROM comments WHERE source_type='own'").fetchone()[0]
    conn.close()
    if clip_conn:
        clip_conn.close()
    return stats


def _opt_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        s = str(val).strip().lower().replace(",", ".")
        mult = 1
        if s.endswith("k"):
            mult, s = 1000, s[:-1]
        elif s.endswith("mi") or s.endswith("m"):
            mult, s = 1_000_000, s.rstrip("mi")
        return int(round(float(s) * mult))
    except (TypeError, ValueError):
        return None


def _backfill_reply_counts(conn: sqlite3.Connection, only_missing: bool) -> None:
    cond = "WHERE c.parent_comment_id IS NULL" + (" AND c.reply_count IS NULL" if only_missing else "")
    conn.execute(
        f"""
        UPDATE comments AS c SET reply_count = (
            SELECT COUNT(*) FROM comments ch WHERE ch.parent_comment_id = c.comment_id
        ) {cond}
        """
    )


def import_ytdlp_info(
    info: dict[str, Any],
    conn: sqlite3.Connection,
    source_type: str = "external",
    platform: str = "youtube_shorts",
    clip_id: str | None = None,
) -> dict[str, Any]:
    """Stores a yt-dlp info dict with `comments` (YouTube: parent='root' | parent id)."""
    remote_id = str(info.get("id") or "")
    collected = iso(utc_now())
    channel_id = info.get("channel_id") or info.get("uploader_id")
    handle = info.get("uploader_id") or info.get("channel")
    comments = info.get("comments") or []
    n_top = n_creator = 0
    child_counts: dict[str, int] = {}
    for c in comments:
        par = c.get("parent")
        if par and par != "root":
            child_counts[str(par)] = child_counts.get(str(par), 0) + 1
    for c in comments:
        text = str(c.get("text") or "").strip()
        cid = str(c.get("id") or "")
        if not text or not cid:
            continue
        par = c.get("parent")
        parent_id = None if (not par or par == "root") else str(par)
        is_creator = bool(c.get("author_is_uploader"))
        if parent_id is None:
            n_top += 1
        elif is_creator:
            n_creator += 1
        rec = {
            "comment_id": cid,
            "source_type": source_type,
            "platform": platform,
            "channel_handle": handle,
            "channel_id": channel_id,
            "clip_id": clip_id,
            "remote_id": remote_id,
            "parent_comment_id": parent_id,
            "root_comment_id": parent_id,
            "author_is_creator": is_creator,
            "author_key": hash_author(c.get("author_id") or c.get("author")),
            "text": text,
            "commented_at_utc": iso(parse_ts(c.get("timestamp"))) if c.get("timestamp") else None,
            "commented_at_is_approx": 1,  # YouTube exposes day-granular "N days ago" times
            "likes": _opt_int(c.get("like_count")),
            "reply_count": child_counts.get(cid, 0) if parent_id is None else None,
            "is_pinned": c.get("is_pinned"),
            "collected_at_utc": collected,
        }
        _upsert_comment(conn, rec)
    return {"remote_id": remote_id, "channel_id": channel_id, "channel_name": info.get("channel"),
            "channel_handle": handle, "comments_fetched": len(comments), "top_level": n_top,
            "creator_replies": n_creator, "views": info.get("view_count"),
            "comment_count": info.get("comment_count"), "title": info.get("title")}


def reclassify(db_path: Path = COMMENTS_DB_PATH) -> dict[str, Any]:
    """Re-runs the rule classifier on every non-manual comment (after rule/lexicon updates)."""
    conn = connect(db_path)
    changed = 0
    with conn:
        for r in conn.execute("SELECT comment_id, text, category FROM comments WHERE category_source != 'manual' "
                              "OR category_source IS NULL").fetchall():
            cls = classify_comment(r["text"])
            if cls["category"] != r["category"]:
                changed += 1
            conn.execute("UPDATE comments SET category = ?, is_toxic = ?, category_source = 'rule' WHERE comment_id = ?",
                         (cls["category"], int(cls["is_toxic"]), r["comment_id"]))
    counts = {row[0]: row[1] for row in conn.execute(
        "SELECT category, COUNT(*) FROM comments WHERE source_type='own' GROUP BY 1")}
    conn.close()
    return {"changed": changed, "own_categories": counts}


def set_category(comment_id: str, category: str, db_path: Path = COMMENTS_DB_PATH) -> dict[str, Any]:
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {CATEGORIES}")
    conn = connect(db_path)
    with conn:
        conn.execute("UPDATE comments SET category = ?, category_source = 'manual' WHERE comment_id = ?",
                     (category, comment_id))
    row = conn.execute("SELECT comment_id, category, category_source FROM comments WHERE comment_id = ?",
                       (comment_id,)).fetchone()
    conn.close()
    return dict(row) if row else {"error": "comment_not_found"}


# ---------------------------------------------------------------------------
# Video-metric interpolation (reads clip_telemetry.db)
# ---------------------------------------------------------------------------

def video_series(clip_conn: sqlite3.Connection | None, clip_id: str) -> list[dict[str, Any]]:
    pts: list[dict[str, Any]] = []
    if clip_conn is None:
        return pts
    queries = []
    if _table_exists(clip_conn, "intraday_metrics"):
        queries.append("SELECT observed_at_utc, views, comments, likes FROM intraday_metrics WHERE clip_id = ?")
    if _table_exists(clip_conn, "daily_metrics"):
        queries.append("SELECT observed_at_utc, views, comments, likes FROM daily_metrics WHERE clip_id = ?")
    for q in queries:
        for r in clip_conn.execute(q, (clip_id,)):
            dt = parse_ts(r["observed_at_utc"])
            if dt is None or r["views"] is None:
                continue
            pts.append({"t": dt, "views": r["views"], "comments": r["comments"], "likes": r["likes"]})
    pts.sort(key=lambda p: p["t"])
    return pts


def metric_at(series: list[dict[str, Any]], ts: datetime, require_after: bool = True) -> dict[str, Any] | None:
    """Linear interpolation of cumulative counters at `ts`.

    Returns None when no observation exists at/after `ts` (checkpoint not yet locked) if
    `require_after`. Uses the nearest point before `ts` only when `require_after` is False.
    """
    before = [p for p in series if p["t"] <= ts]
    after = [p for p in series if p["t"] >= ts]
    if not after:
        if require_after or not before:
            return None
        p = before[-1]
        return {**{k: p[k] for k in ("views", "comments", "likes")}, "method": "last_before",
                "gap_hours": round((ts - p["t"]).total_seconds() / 3600, 2)}
    a = after[0]
    if not before:
        return {**{k: a[k] for k in ("views", "comments", "likes")}, "method": "first_after",
                "gap_hours": round((a["t"] - ts).total_seconds() / 3600, 2)}
    b = before[-1]
    span = (a["t"] - b["t"]).total_seconds()
    if span <= 0:
        return {**{k: a[k] for k in ("views", "comments", "likes")}, "method": "exact", "gap_hours": 0.0}
    w = (ts - b["t"]).total_seconds() / span
    out: dict[str, Any] = {}
    for k in ("views", "comments", "likes"):
        if a[k] is None or b[k] is None:
            out[k] = a[k] if a[k] is not None else b[k]
        else:
            out[k] = int(round(b[k] + w * (a[k] - b[k])))
    out["method"] = "interpolated"
    out["gap_hours"] = round(span / 3600, 2)
    return out


def _clip_row(clip_conn: sqlite3.Connection | None, clip_id: str) -> dict[str, Any]:
    if not _table_exists(clip_conn, "clips"):
        return {}
    r = clip_conn.execute("SELECT * FROM clips WHERE clip_id = ?", (clip_id,)).fetchone()
    return dict(r) if r else {}


def _oracle_score(clip_conn: sqlite3.Connection | None, clip_id: str) -> tuple[float | None, str | None]:
    if not _table_exists(clip_conn, "predictions"):
        return None, None
    r = clip_conn.execute(
        """
        SELECT predicted_score_0_100, predicted_tier FROM predictions
        WHERE clip_id = ? AND model_version IN ('prism-oracle-2.0', 'v2.0_fused_qwen3_4b_probe')
        ORDER BY CASE model_version WHEN 'prism-oracle-2.0' THEN 0 ELSE 1 END LIMIT 1
        """,
        (clip_id,),
    ).fetchone()
    if not r:
        return None, None
    return r["predicted_score_0_100"], r["predicted_tier"]


def video_url_for(clip: dict[str, Any], remote_id: str) -> str | None:
    if clip.get("remote_url"):
        return clip["remote_url"]
    import os

    profile = os.environ.get("CLIP_ML_TIKTOK_PROFILE_URL", "").rstrip("/")
    if profile and remote_id:
        return f"{profile}/video/{remote_id}"
    return None


# ---------------------------------------------------------------------------
# Randomized experiment (clip-level, stratified permuted blocks)
# ---------------------------------------------------------------------------

def _stratum(tier: str | None, duration_sec: float | None) -> str:
    t = (tier or "U").upper()[:1]
    if t not in ("A", "B", "C"):
        t = "U"
    d = "ge60" if (duration_sec or 0) >= 60 else "lt60"
    return f"{t}|{d}"


def block_sequence(stratum: str, block_index: int, block_size: int, control_per_block: int,
                   salt: str = EXPERIMENT_SALT_VERSION) -> list[str]:
    seed = int(hashlib.sha256(f"{salt}|{stratum}|{block_index}".encode()).hexdigest()[:16], 16)
    seq = ["control_holdout"] * control_per_block + ["treated"] * (block_size - control_per_block)
    random.Random(seed).shuffle(seq)
    return seq


def assign_clip(
    clip_id: str,
    db_path: Path = COMMENTS_DB_PATH,
    clip_db_path: Path = CLIP_DB_PATH,
    trigger_comment_id: str | None = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
    control_per_block: int = DEFAULT_CONTROL_PER_BLOCK,
    now: datetime | None = None,
    snapshot_fetcher: Callable[[str], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Immutable randomized assignment. Returns the existing row if the clip was already assigned."""
    conn = connect(db_path)
    existing = conn.execute("SELECT * FROM comment_experiments WHERE clip_id = ?", (clip_id,)).fetchone()
    if existing:
        conn.close()
        return {**dict(existing), "newly_assigned": False}
    clip_conn = connect_clip_db(clip_db_path)
    clip = _clip_row(clip_conn, clip_id)
    score, tier = _oracle_score(clip_conn, clip_id)
    stratum = _stratum(tier, clip.get("duration_sec"))
    now = now or utc_now()

    n_in_stratum = conn.execute(
        "SELECT COUNT(*) FROM comment_experiments WHERE stratum = ? AND salt_version = ?",
        (stratum, EXPERIMENT_SALT_VERSION),
    ).fetchone()[0]
    b_idx, b_pos = divmod(n_in_stratum, block_size)
    group = block_sequence(stratum, b_idx, block_size, control_per_block)[b_pos]

    pub = parse_ts(clip.get("published_at"))
    age_h = round((now - pub).total_seconds() / 3600, 2) if pub else None
    remote_id = str(clip.get("remote_id") or "") or None
    snap = metric_at(video_series(clip_conn, clip_id), now, require_after=False)
    snap_src = "series"
    if snapshot_fetcher and remote_id:
        url = video_url_for(clip, remote_id)
        fetched = snapshot_fetcher(url) if url else None
        if fetched:
            snap = {"views": fetched.get("views"), "comments": fetched.get("comments"),
                    "likes": fetched.get("likes"), "method": "fetched", "gap_hours": 0.0}
            snap_src = "fetched"
            _write_adhoc_snapshot(clip_db_path, clip_id, remote_id, fetched, now, "assignment", age_h)
    with conn:
        conn.execute(
            """
            INSERT INTO comment_experiments (
                clip_id, remote_id, assigned_at_utc, treatment_group, stratum, block_index, block_position,
                block_size, control_per_block, salt_version, oracle_score_at_assignment, oracle_tier,
                duration_sec, video_age_hours, views_at_assignment, comments_at_assignment,
                likes_at_assignment, trigger_comment_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (clip_id, remote_id, iso(now), group, stratum, b_idx, b_pos, block_size, control_per_block,
             EXPERIMENT_SALT_VERSION, score, tier, clip.get("duration_sec"), age_h,
             (snap or {}).get("views"), (snap or {}).get("comments"), (snap or {}).get("likes"),
             trigger_comment_id),
        )
    row = dict(conn.execute("SELECT * FROM comment_experiments WHERE clip_id = ?", (clip_id,)).fetchone())
    conn.close()
    if clip_conn:
        clip_conn.close()
    return {**row, "newly_assigned": True, "assignment_snapshot_source": snap_src if snap else None}


def _write_adhoc_snapshot(clip_db_path: Path, clip_id: str, remote_id: str | None, m: dict[str, Any],
                          when: datetime, label: str, age_h: float | None) -> None:
    """Persists an ad-hoc (T0 / assignment) point into clip_telemetry.db intraday_metrics."""
    try:
        from telemetry_db import connect_db as connect_video_db
    except Exception:  # pragma: no cover
        return
    vconn = connect_video_db(clip_db_path)
    with vconn:
        vconn.execute(
            """
            INSERT OR IGNORE INTO intraday_metrics (
                clip_id, observed_at_utc, slot_key, slot_label, remote_id, age_hours,
                views, likes, comments, shares, source
            ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, 'ytdlp_single_video')
            """,
            (clip_id, iso(when), label, remote_id, age_h, m.get("views"), m.get("likes"),
             m.get("comments"), m.get("shares")),
        )
    vconn.close()


# ---------------------------------------------------------------------------
# Caps, reply logging & T0
# ---------------------------------------------------------------------------

def local_day_bounds(now: datetime) -> tuple[str, str]:
    local = now.astimezone(LOCAL_TZ)
    start = local.replace(hour=0, minute=0, second=0, microsecond=0)
    return iso(start), iso(start + timedelta(days=1))


def cap_status(
    conn: sqlite3.Connection,
    clip_id: str,
    target_comment_id: str | None,
    now: datetime | None = None,
    daily_cap: int = DEFAULT_DAILY_CAP,
    per_video_cap: int = DEFAULT_PER_VIDEO_CAP,
) -> dict[str, Any]:
    now = now or utc_now()
    d0, d1 = local_day_bounds(now)
    reasons: list[str] = []
    today = conn.execute(
        "SELECT COUNT(*) FROM our_replies WHERE status = 'posted' AND replied_at_utc >= ? AND replied_at_utc < ?",
        (d0, d1),
    ).fetchone()[0]
    on_clip = conn.execute(
        "SELECT COUNT(*) FROM our_replies WHERE status = 'posted' AND clip_id = ?", (clip_id,)
    ).fetchone()[0]
    if today >= daily_cap:
        reasons.append(f"daily_cap_reached:{today}/{daily_cap}")
    if on_clip >= per_video_cap:
        reasons.append(f"per_video_cap_reached:{on_clip}/{per_video_cap}")
    exp = conn.execute("SELECT treatment_group FROM comment_experiments WHERE clip_id = ?", (clip_id,)).fetchone()
    if exp and exp["treatment_group"] == "control_holdout":
        reasons.append("clip_in_control_holdout")
    root = None
    if target_comment_id:
        tc = conn.execute("SELECT * FROM comments WHERE comment_id = ?", (target_comment_id,)).fetchone()
        if tc is not None:
            root = tc["root_comment_id"] or tc["comment_id"]
            if tc["is_toxic"]:
                reasons.append("target_is_toxic")
            if tc["category"] == "noise":
                reasons.append("target_is_noise")
            if tc["author_is_creator"]:
                reasons.append("target_is_own_comment")
            creator_in_thread = conn.execute(
                "SELECT COUNT(*) FROM comments WHERE root_comment_id = ? AND author_is_creator = 1", (root,)
            ).fetchone()[0]
            if creator_in_thread:
                reasons.append("thread_already_has_creator_reply")
        thread_replies = conn.execute(
            "SELECT COUNT(*) FROM our_replies WHERE status = 'posted' AND "
            "(target_root_comment_id = ? OR target_comment_id = ?)",
            (root or target_comment_id, target_comment_id),
        ).fetchone()[0]
        if thread_replies:
            reasons.append("thread_already_replied")
    return {
        "allowed": not reasons,
        "reasons": reasons,
        "replies_today": today,
        "daily_cap": daily_cap,
        "replies_on_clip": on_clip,
        "per_video_cap": per_video_cap,
        "experiment_group": exp["treatment_group"] if exp else None,
        "target_root_comment_id": root,
    }


def log_reply(
    *,
    clip_id: str,
    reply_text: str,
    target_comment_id: str | None = None,
    target_comment_text: str | None = None,
    style_tag: str | None = None,
    model_version: str = REPLY_MODEL_VERSION,
    draft_id: str | None = None,
    human_edited: bool = False,
    posted_comment_id: str | None = None,
    t0_override: dict[str, Any] | None = None,
    fetch_t0: bool = True,
    force_caps: bool = False,
    daily_cap: int = DEFAULT_DAILY_CAP,
    per_video_cap: int = DEFAULT_PER_VIDEO_CAP,
    db_path: Path = COMMENTS_DB_PATH,
    clip_db_path: Path = CLIP_DB_PATH,
    now: datetime | None = None,
    snapshot_fetcher: Callable[[str], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Logs a reply with its T0 video snapshot. Control-holdout clips are hard-blocked (never forceable)."""
    now = now or utc_now()
    conn = connect(db_path)
    caps = cap_status(conn, clip_id, target_comment_id, now, daily_cap, per_video_cap)
    if "clip_in_control_holdout" in caps["reasons"]:
        conn.close()
        return {"logged": False, "error": "clip_in_control_holdout: do NOT reply on control clips", "caps": caps}
    if not caps["allowed"] and not force_caps:
        conn.close()
        return {"logged": False, "error": "caps_or_triage_violation", "caps": caps}

    clip_conn = connect_clip_db(clip_db_path)
    clip = _clip_row(clip_conn, clip_id)
    remote_id = str(clip.get("remote_id") or "") or None
    pub = parse_ts(clip.get("published_at"))
    age_h = round((now - pub).total_seconds() / 3600, 2) if pub else None

    t0: dict[str, Any] | None = None
    t0_source = None
    if t0_override and t0_override.get("views") is not None:
        t0, t0_source = t0_override, "manual"
    if t0 is None and clip_conn is not None and _table_exists(clip_conn, "intraday_metrics"):
        recent = clip_conn.execute(
            "SELECT * FROM intraday_metrics WHERE clip_id = ? AND observed_at_utc >= ? AND observed_at_utc <= ? "
            "ORDER BY observed_at_utc DESC LIMIT 1",
            (clip_id, iso(now - timedelta(minutes=45)), iso(now + timedelta(minutes=5))),
        ).fetchone()
        if recent:
            t0 = dict(recent)
            t0_source = f"intraday:{recent['slot_label']}"
    if t0 is None and fetch_t0 and remote_id:
        fetcher = snapshot_fetcher
        if fetcher is None:
            from public_metrics import fetch_video_metrics as fetcher  # type: ignore[assignment]
        url = video_url_for(clip, remote_id)
        fetched = fetcher(url) if url else None
        if fetched:
            t0, t0_source = fetched, "ytdlp_single_video"
            t0["observed_at_utc"] = iso(now)
            _write_adhoc_snapshot(clip_db_path, clip_id, remote_id, fetched, now, "pre_reply", age_h)
    if t0 is None:
        interp = metric_at(video_series(clip_conn, clip_id), now, require_after=False)
        if interp:
            t0, t0_source = interp, f"series:{interp['method']}"

    target_text = target_comment_text
    target_cat = None
    if target_comment_id:
        tc = conn.execute("SELECT text, category FROM comments WHERE comment_id = ?", (target_comment_id,)).fetchone()
        if tc:
            target_text = target_text or tc["text"]
            target_cat = tc["category"]
    if target_cat is None and target_text:
        target_cat = classify_comment(target_text)["category"]

    reply_id = "r_" + hashlib.sha1(f"{clip_id}|{target_comment_id}|{reply_text}|{iso(now)}".encode()).hexdigest()[:16]
    with conn:
        conn.execute(
            """
            INSERT INTO our_replies (
                reply_id, clip_id, remote_id, platform, target_comment_id, target_root_comment_id,
                target_comment_text, target_category, reply_text, style_tag, model_version, draft_id,
                human_edited, posted_comment_id, experiment_group, replied_at_utc, views_t0, comments_t0,
                likes_t0, shares_t0, video_age_hours_t0, t0_observed_at_utc, t0_source, status
            ) VALUES (?, ?, ?, 'tiktok', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'posted')
            """,
            (
                reply_id, clip_id, remote_id, target_comment_id, caps["target_root_comment_id"],
                target_text, target_cat, reply_text, style_tag, model_version, draft_id, int(human_edited),
                posted_comment_id, caps["experiment_group"] or "outside_experiment", iso(now),
                (t0 or {}).get("views"), (t0 or {}).get("comments"), (t0 or {}).get("likes"),
                (t0 or {}).get("shares"), age_h, (t0 or {}).get("observed_at_utc") or iso(now), t0_source,
            ),
        )
        conn.execute(
            "UPDATE comment_experiments SET n_replies = n_replies + 1, "
            "first_reply_at_utc = COALESCE(first_reply_at_utc, ?) WHERE clip_id = ?",
            (iso(now), clip_id),
        )
        if draft_id:
            conn.execute(
                "UPDATE reply_drafts SET status = 'posted', reply_id = ? WHERE draft_id = ?", (reply_id, draft_id)
            )
    row = dict(conn.execute("SELECT * FROM our_replies WHERE reply_id = ?", (reply_id,)).fetchone())
    conn.close()
    if clip_conn:
        clip_conn.close()
    return {"logged": True, "reply": row, "caps_before": caps, "t0_missing": t0 is None}


# ---------------------------------------------------------------------------
# Outcome checkpoints (called by `telemetry_db.py --intraday-snapshot`)
# ---------------------------------------------------------------------------

def _reply_comment_metrics(conn: sqlite3.Connection, reply: sqlite3.Row) -> dict[str, Any]:
    """Finds our posted reply among imported comments (by id or text) and counts later thread replies."""
    root = reply["target_root_comment_id"] or reply["target_comment_id"]
    ours = None
    if reply["posted_comment_id"]:
        ours = conn.execute("SELECT * FROM comments WHERE comment_id = ?", (reply["posted_comment_id"],)).fetchone()
    if ours is None and root:
        want = norm_text(reply["reply_text"])
        for c in conn.execute(
            "SELECT * FROM comments WHERE root_comment_id = ? AND author_is_creator = 1", (root,)
        ):
            got = norm_text(c["text"])
            if got == want or (len(want) >= 20 and (got.startswith(want[:20]) or want.startswith(got[:20]))):
                ours = c
                break
    if ours is not None and not reply["posted_comment_id"]:
        conn.execute("UPDATE our_replies SET posted_comment_id = ? WHERE reply_id = ?",
                     (ours["comment_id"], reply["reply_id"]))
    added = None
    if root:
        added = conn.execute(
            "SELECT COUNT(*) FROM comments WHERE root_comment_id = ? AND author_is_creator = 0 "
            "AND commented_at_utc > ?",
            (root, reply["replied_at_utc"]),
        ).fetchone()[0]
    return {
        "reply_likes": ours["likes"] if ours is not None else None,
        "thread_replies_added": added,
        "observed_at": ours["collected_at_utc"] if ours is not None else None,
    }


def update_outcomes(
    db_path: Path = COMMENTS_DB_PATH,
    clip_db_path: Path = CLIP_DB_PATH,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Locks any due T+6h / T+24h / T+72h checkpoints for replies and experiment clips.

    A checkpoint locks only once a video observation exists at or after its target time, and the
    value is linearly interpolated between the bracketing observations (method + gap recorded).
    Reply-level metrics (reply likes / thread replies) are refreshed from the latest comment import
    until the 72h checkpoint locks.
    """
    now = now or utc_now()
    conn = connect(db_path)
    clip_conn = connect_clip_db(clip_db_path)
    locked_r = locked_e = refreshed = 0
    pending_r = pending_e = 0
    series_cache: dict[str, list[dict[str, Any]]] = {}

    def series(cid: str) -> list[dict[str, Any]]:
        if cid not in series_cache:
            series_cache[cid] = video_series(clip_conn, cid)
        return series_cache[cid]

    with conn:
        for r in conn.execute("SELECT * FROM our_replies WHERE status = 'posted'").fetchall():
            t0 = parse_ts(r["replied_at_utc"])
            if t0 is None:
                continue
            for h in HORIZONS_H:
                target = t0 + timedelta(hours=h)
                done = conn.execute(
                    "SELECT 1 FROM reply_outcomes WHERE reply_id = ? AND horizon_h = ?", (r["reply_id"], h)
                ).fetchone()
                if done:
                    continue
                if target > now:
                    pending_r += 1
                    continue
                m = metric_at(series(r["clip_id"]), target)
                if m is None:
                    pending_r += 1
                    continue
                rm = _reply_comment_metrics(conn, r)
                conn.execute(
                    """
                    INSERT INTO reply_outcomes (
                        reply_id, horizon_h, target_at_utc, computed_at_utc, method, bracket_gap_hours,
                        video_views, video_comments, video_views_delta, video_comments_delta, video_likes_delta,
                        reply_likes, thread_replies_added, reply_metrics_observed_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        r["reply_id"], h, iso(target), iso(now), m["method"], m["gap_hours"],
                        m["views"], m["comments"],
                        _delta(m["views"], r["views_t0"]), _delta(m["comments"], r["comments_t0"]),
                        _delta(m["likes"], r["likes_t0"]),
                        rm["reply_likes"], rm["thread_replies_added"], rm["observed_at"],
                    ),
                )
                locked_r += 1
            # Keep reply-level engagement fresh from newer comment imports until the window closes.
            if t0 + timedelta(hours=max(HORIZONS_H) + 24) > now:
                rm = _reply_comment_metrics(conn, r)
                if rm["observed_at"]:
                    cur = conn.execute(
                        "UPDATE reply_outcomes SET reply_likes = ?, thread_replies_added = ?, "
                        "reply_metrics_observed_at_utc = ? WHERE reply_id = ? AND "
                        "(reply_metrics_observed_at_utc IS NULL OR reply_metrics_observed_at_utc < ?) AND "
                        "? <= datetime(target_at_utc, '+12 hours')",
                        (rm["reply_likes"], rm["thread_replies_added"], rm["observed_at"], r["reply_id"],
                         rm["observed_at"], rm["observed_at"]),
                    )
                    refreshed += cur.rowcount

        for e in conn.execute("SELECT * FROM comment_experiments").fetchall():
            t0 = parse_ts(e["assigned_at_utc"])
            if t0 is None:
                continue
            base_v, base_c = e["views_at_assignment"], e["comments_at_assignment"]
            if base_v is None:
                b = metric_at(series(e["clip_id"]), t0, require_after=False)
                base_v, base_c = (b or {}).get("views"), (b or {}).get("comments")
            for h in HORIZONS_H:
                target = t0 + timedelta(hours=h)
                if conn.execute("SELECT 1 FROM experiment_outcomes WHERE clip_id = ? AND horizon_h = ?",
                                (e["clip_id"], h)).fetchone():
                    continue
                if target > now:
                    pending_e += 1
                    continue
                m = metric_at(series(e["clip_id"]), target)
                if m is None or base_v is None:
                    pending_e += 1
                    continue
                conn.execute(
                    """
                    INSERT INTO experiment_outcomes (
                        clip_id, horizon_h, target_at_utc, computed_at_utc, method, bracket_gap_hours,
                        views_t0, comments_t0, views_h, comments_h, views_delta, comments_delta,
                        log_views_growth, log_comments_growth
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        e["clip_id"], h, iso(target), iso(now), m["method"], m["gap_hours"],
                        base_v, base_c, m["views"], m["comments"],
                        _delta(m["views"], base_v), _delta(m["comments"], base_c),
                        _log_growth(m["views"], base_v), _log_growth(m["comments"], base_c),
                    ),
                )
                locked_e += 1
    conn.close()
    if clip_conn:
        clip_conn.close()
    return {"reply_checkpoints_locked": locked_r, "reply_checkpoints_pending": pending_r,
            "reply_metrics_refreshed": refreshed, "experiment_checkpoints_locked": locked_e,
            "experiment_checkpoints_pending": pending_e}


def _delta(a: Any, b: Any) -> int | None:
    return int(a) - int(b) if a is not None and b is not None else None


def _log_growth(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    return round(math.log1p(max(0, int(a))) - math.log1p(max(0, int(b))), 5)


def clips_needing_tracking(db_path: Path = COMMENTS_DB_PATH, now: datetime | None = None) -> set[str]:
    """clip_ids with unlocked checkpoints (tracked by intraday snapshots even beyond 7 days)."""
    now = now or utc_now()
    if not db_path.exists():
        return set()
    conn = connect(db_path)
    horizon = iso(now - timedelta(hours=max(HORIZONS_H) + 12))
    out = {r[0] for r in conn.execute("SELECT clip_id FROM our_replies WHERE replied_at_utc >= ?", (horizon,))}
    out |= {r[0] for r in conn.execute("SELECT clip_id FROM comment_experiments WHERE assigned_at_utc >= ?", (horizon,))}
    conn.close()
    return out


# ---------------------------------------------------------------------------
# Causal lift report (ITT difference in mean log-growth, bootstrap CI)
# ---------------------------------------------------------------------------

def _bootstrap_diff(t: list[float], c: list[float], n_boot: int = 2000, seed: int = 7) -> tuple[float, float]:
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        ts = [t[rng.randrange(len(t))] for _ in t]
        cs = [c[rng.randrange(len(c))] for _ in c]
        diffs.append(statistics.fmean(ts) - statistics.fmean(cs))
    diffs.sort()
    return round(diffs[int(0.025 * n_boot)], 5), round(diffs[int(0.975 * n_boot) - 1], 5)


def lift_report(db_path: Path = COMMENTS_DB_PATH, clip_db_path: Path = CLIP_DB_PATH,
                min_per_arm: int = 5) -> dict[str, Any]:
    """tau_hat(h) = mean log-growth(treated) - mean log-growth(control) over [assignment, assignment+h].

    Reports intent-to-treat (all treated-assigned clips) and per-protocol (treated clips that got >=1
    reply). A pre-period placebo (growth over the 12h BEFORE assignment) checks arm balance.
    """
    conn = connect(db_path)
    clip_conn = connect_clip_db(clip_db_path)
    exps = {r["clip_id"]: dict(r) for r in conn.execute("SELECT * FROM comment_experiments")}
    out: dict[str, Any] = {
        "n_assigned": len(exps),
        "n_treated": sum(1 for e in exps.values() if e["treatment_group"] == "treated"),
        "n_control": sum(1 for e in exps.values() if e["treatment_group"] == "control_holdout"),
        "estimand": "ITT difference in mean log1p growth (views, comments) after assignment",
        "horizons": {},
    }
    for h in HORIZONS_H:
        rows = conn.execute("SELECT * FROM experiment_outcomes WHERE horizon_h = ?", (h,)).fetchall()
        res: dict[str, Any] = {}
        for metric in ("log_views_growth", "log_comments_growth"):
            for label, pred in (("itt", lambda e: True), ("per_protocol", lambda e: (e["n_replies"] or 0) > 0)):
                t = [r[metric] for r in rows if r[metric] is not None and r["clip_id"] in exps
                     and exps[r["clip_id"]]["treatment_group"] == "treated" and pred(exps[r["clip_id"]])]
                c = [r[metric] for r in rows if r[metric] is not None and r["clip_id"] in exps
                     and exps[r["clip_id"]]["treatment_group"] == "control_holdout"]
                key = f"{metric}_{label}"
                if len(t) < min_per_arm or len(c) < min_per_arm:
                    res[key] = {"n_treated": len(t), "n_control": len(c), "status": "insufficient_n",
                                "min_per_arm": min_per_arm}
                    continue
                tau = statistics.fmean(t) - statistics.fmean(c)
                lo, hi = _bootstrap_diff(t, c)
                res[key] = {"n_treated": len(t), "n_control": len(c), "tau_hat": round(tau, 5),
                            "ci95": [lo, hi], "pct_lift_approx": round(100 * (math.exp(tau) - 1), 2)}
        out["horizons"][f"{h}h"] = res

    # Pre-period placebo: should be ~0 if randomization balanced the arms.
    pre_t, pre_c = [], []
    for cid, e in exps.items():
        t0 = parse_ts(e["assigned_at_utc"])
        s = video_series(clip_conn, cid)
        a = metric_at(s, t0 - timedelta(hours=12), require_after=False) if t0 else None
        b = metric_at(s, t0, require_after=False) if t0 else None
        if a and b and a.get("views") is not None and b.get("views") is not None:
            g = _log_growth(b["views"], a["views"])
            (pre_t if e["treatment_group"] == "treated" else pre_c).append(g)
    out["pre_period_placebo_12h"] = (
        {"n_treated": len(pre_t), "n_control": len(pre_c),
         "diff": round(statistics.fmean(pre_t) - statistics.fmean(pre_c), 5)}
        if pre_t and pre_c else {"status": "insufficient_n"}
    )
    conn.close()
    if clip_conn:
        clip_conn.close()
    return out


# ---------------------------------------------------------------------------
# De-confounding exports for Prism Oracle 2.1 (labels only — never features)
# ---------------------------------------------------------------------------

def treatment_labels(db_path: Path = COMMENTS_DB_PATH, clip_db_path: Path = CLIP_DB_PATH) -> dict[str, dict[str, Any]]:
    """Per-clip post-publication intervention status.

    status: 'treated' | 'control_holdout' | 'replied_outside_experiment' | 'none'
    Use ONLY to filter pairs or adjust targets. Never as model input features (post-treatment leakage).
    """
    conn = connect(db_path)
    clip_conn = connect_clip_db(clip_db_path)
    labels: dict[str, dict[str, Any]] = {}
    if _table_exists(clip_conn, "clips"):
        for r in clip_conn.execute("SELECT clip_id FROM clips"):
            labels[r["clip_id"]] = {"status": "none", "n_replies": 0, "first_intervention_at_utc": None}
    for e in conn.execute("SELECT * FROM comment_experiments"):
        labels[e["clip_id"]] = {"status": e["treatment_group"], "n_replies": e["n_replies"] or 0,
                                "first_intervention_at_utc": e["first_reply_at_utc"],
                                "assigned_at_utc": e["assigned_at_utc"]}
    for r in conn.execute(
        "SELECT clip_id, COUNT(*) n, MIN(replied_at_utc) first FROM our_replies WHERE status='posted' GROUP BY clip_id"
    ):
        lab = labels.setdefault(r["clip_id"], {"status": "none", "n_replies": 0, "first_intervention_at_utc": None})
        if lab["status"] == "none":
            lab["status"] = "replied_outside_experiment"
        lab["n_replies"] = max(lab["n_replies"], r["n"])
        lab["first_intervention_at_utc"] = lab["first_intervention_at_utc"] or r["first"]
    # Historical creator replies found in imported own comments (pre-experiment interventions).
    for r in conn.execute(
        "SELECT clip_id, COUNT(*) n, MIN(commented_at_utc) first FROM comments WHERE source_type='own' "
        "AND author_is_creator=1 AND parent_comment_id IS NOT NULL AND clip_id IS NOT NULL GROUP BY clip_id"
    ):
        lab = labels.setdefault(r["clip_id"], {"status": "none", "n_replies": 0, "first_intervention_at_utc": None})
        if lab["status"] == "none":
            lab["status"] = "replied_outside_experiment"
            lab["n_replies"] = r["n"]
            lab["first_intervention_at_utc"] = r["first"]
    conn.close()
    if clip_conn:
        clip_conn.close()
    return labels


def pair_allowed(status_a: str, status_b: str, mode: str = "same_treatment") -> bool:
    """Oracle 2.1 pair filter. 'same_treatment': only compare clips that share intervention status
    (treated vs treated, control vs control, none vs none / control). 'any': no filtering (use with
    `deconfound_log_target`)."""
    if mode == "any":
        return True
    untreated = {"none", "control_holdout"}
    if status_a in untreated and status_b in untreated:
        return True
    return status_a == status_b


def deconfound_log_target(log_target: float, status: str, tau_hat: float | None) -> float:
    """Subtract the estimated causal reply lift (log scale) from treated clips' targets."""
    if tau_hat is None or status not in ("treated", "replied_outside_experiment"):
        return log_target
    return log_target - tau_hat


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def summary(db_path: Path = COMMENTS_DB_PATH) -> dict[str, Any]:
    conn = connect(db_path)
    q = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    out = {
        "db_path": str(db_path.relative_to(PROJECT_ROOT)) if db_path.is_relative_to(PROJECT_ROOT) else str(db_path),
        "comments_own": q("SELECT COUNT(*) FROM comments WHERE source_type='own'"),
        "comments_external": q("SELECT COUNT(*) FROM comments WHERE source_type='external'"),
        "creator_replies_external": q("SELECT COUNT(*) FROM comments WHERE source_type='external' AND author_is_creator=1"),
        "categories_own": {r[0]: r[1] for r in conn.execute(
            "SELECT category, COUNT(*) FROM comments WHERE source_type='own' GROUP BY 1")},
        "our_replies": q("SELECT COUNT(*) FROM our_replies"),
        "reply_drafts_pending": q("SELECT COUNT(*) FROM reply_drafts WHERE status='pending_review'"),
        "experiments": {r[0]: r[1] for r in conn.execute(
            "SELECT treatment_group, COUNT(*) FROM comment_experiments GROUP BY 1")},
        "reply_checkpoints_locked": q("SELECT COUNT(*) FROM reply_outcomes"),
        "experiment_checkpoints_locked": q("SELECT COUNT(*) FROM experiment_outcomes"),
        "external_channels": q("SELECT COUNT(*) FROM external_channels"),
    }
    conn.close()
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Prism Reply comments telemetry DB (data/comments_telemetry.db).")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--import-own", nargs="+", type=Path, metavar="FILE",
                   help="Import own-channel comment staging export(s) (JSONL/JSON). Idempotent.")
    g.add_argument("--import-ytdlp", nargs="+", type=Path, metavar="FILE",
                   help="Import yt-dlp info JSON file(s) with a `comments` list (external).")
    g.add_argument("--assign", action="store_true", help="Randomize --clip-id into treated/control_holdout.")
    g.add_argument("--caps", action="store_true", help="Show cap/triage status for --clip-id [--target-comment-id].")
    g.add_argument("--log-reply", action="store_true", help="Log a posted reply + T0 video snapshot.")
    g.add_argument("--update-outcomes", action="store_true", help="Lock due T+6h/24h/72h checkpoints.")
    g.add_argument("--lift-report", action="store_true", help="ITT causal reply-lift estimate (tau_hat).")
    g.add_argument("--export-treatment", type=Path, metavar="OUT_JSON",
                   help="Write per-clip treatment labels for Oracle 2.1 de-confounding.")
    g.add_argument("--set-category", nargs=2, metavar=("COMMENT_ID", "CATEGORY"), help="Manual category override.")
    g.add_argument("--reclassify", action="store_true", help="Re-run rule categories on all non-manual comments.")
    g.add_argument("--summary", action="store_true", help="Print DB summary (default).")

    p.add_argument("--clip-id", default="")
    p.add_argument("--target-comment-id", default=None)
    p.add_argument("--target-comment-text", default=None)
    p.add_argument("--reply-text", default="")
    p.add_argument("--style-tag", choices=REPLY_STYLES, default=None)
    p.add_argument("--model-version", default=REPLY_MODEL_VERSION)
    p.add_argument("--draft-id", default=None)
    p.add_argument("--human-edited", action="store_true")
    p.add_argument("--posted-comment-id", default=None)
    p.add_argument("--views-t0", type=int, default=None)
    p.add_argument("--comments-t0", type=int, default=None)
    p.add_argument("--likes-t0", type=int, default=None)
    p.add_argument("--no-fetch-t0", action="store_true", help="Do not call yt-dlp for the T0 snapshot.")
    p.add_argument("--force-caps", action="store_true", help="Override daily/video/thread caps (never control).")
    p.add_argument("--daily-cap", type=int, default=DEFAULT_DAILY_CAP)
    p.add_argument("--per-video-cap", type=int, default=DEFAULT_PER_VIDEO_CAP)
    p.add_argument("--platform", choices=["tiktok", "youtube_shorts"], default="tiktok")
    p.add_argument("--db", type=Path, default=COMMENTS_DB_PATH)
    p.add_argument("--clip-db", type=Path, default=CLIP_DB_PATH)
    args = p.parse_args()

    if args.import_own:
        res: Any = import_own_comments(args.import_own, args.db, args.clip_db, platform=args.platform)
    elif args.import_ytdlp:
        conn = connect(args.db)
        res = []
        with conn:
            for path in args.import_ytdlp:
                for info in _iter_json_records(path):
                    res.append(import_ytdlp_info(info, conn, platform="youtube_shorts"))
        conn.close()
    elif args.assign:
        if not args.clip_id:
            raise SystemExit("--clip-id is required")
        from public_metrics import fetch_video_metrics

        res = assign_clip(args.clip_id, args.db, args.clip_db, trigger_comment_id=args.target_comment_id,
                          snapshot_fetcher=None if args.no_fetch_t0 else fetch_video_metrics)
    elif args.caps:
        if not args.clip_id:
            raise SystemExit("--clip-id is required")
        conn = connect(args.db)
        res = cap_status(conn, args.clip_id, args.target_comment_id, daily_cap=args.daily_cap,
                         per_video_cap=args.per_video_cap)
        conn.close()
    elif args.log_reply:
        if not args.clip_id or not args.reply_text:
            raise SystemExit("--clip-id and --reply-text are required")
        override = None
        if args.views_t0 is not None:
            override = {"views": args.views_t0, "comments": args.comments_t0, "likes": args.likes_t0}
        res = log_reply(
            clip_id=args.clip_id, reply_text=args.reply_text, target_comment_id=args.target_comment_id,
            target_comment_text=args.target_comment_text, style_tag=args.style_tag,
            model_version=args.model_version, draft_id=args.draft_id, human_edited=args.human_edited,
            posted_comment_id=args.posted_comment_id, t0_override=override, fetch_t0=not args.no_fetch_t0,
            force_caps=args.force_caps, daily_cap=args.daily_cap, per_video_cap=args.per_video_cap,
            db_path=args.db, clip_db_path=args.clip_db,
        )
    elif args.update_outcomes:
        res = update_outcomes(args.db, args.clip_db)
    elif args.lift_report:
        res = lift_report(args.db, args.clip_db)
    elif args.export_treatment:
        labels = treatment_labels(args.db, args.clip_db)
        args.export_treatment.parent.mkdir(parents=True, exist_ok=True)
        args.export_treatment.write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
        counts: dict[str, int] = {}
        for v in labels.values():
            counts[v["status"]] = counts.get(v["status"], 0) + 1
        res = {"written": str(args.export_treatment), "n_clips": len(labels), "by_status": counts}
    elif args.reclassify:
        res = reclassify(args.db)
    elif args.set_category:
        res = set_category(args.set_category[0], args.set_category[1], args.db)
    else:
        res = summary(args.db)
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
