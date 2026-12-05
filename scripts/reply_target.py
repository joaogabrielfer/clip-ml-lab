#!/usr/bin/env python3
"""Prism Reply Target Scorer — which viewer comments are worth replying to (stdlib-only inference).

Label (training): number of VIEWER replies a top-level own-channel comment received in its thread within
72h of being posted (binary >=1 and >=3 + count). The fixed horizon removes exposure bias (older comments
simply had more time); only comments observed for >=72h are used for training. A reply from the page is the treatment we want to place where a conversation
is likely, so the scorer predicts conversation potential from information available at decision time:

  * text: length, question / open question, laughter & emoji (irony), ideology lexicon, ideological
    contradiction / provocation markers, side-taking everyday debate markers, slogans & praise markers,
    second-person address, speaker mentions, first-person stance, exclamation, rule category one-hot;
  * visibility at decision time: comment likes (log), comment age (log hours), likes per day,
    clip age when the comment was posted, number of top-level comments on the clip.

Feedback contamination guard: comments on clips where the page (or a creator) has replied are excluded from
training — our replies change thread activity, and the import keeps only the latest counters (no pre-reply
history), so treated clips cannot be used at all.

Queue use: low-value comments (slogans/praise, noise, <25 chars) are filtered first; the scorer then ranks the
eligible pool and a minimum score (chosen from out-of-fold precision) lets the queue be empty on weak days.

Artifact: `models/reply_target_scorer.json` (weights + scaler + CV metrics only; no comment text).
Trainer: `scripts/train_reply_target.py` (NumPy). Inference here is pure stdlib so the queue runs anywhere.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from comments_db import (
    CLIP_DB_PATH,
    COMMENTS_DB_PATH,
    CONTRADICTION_RE,
    EMOJI_RE,
    IDEOLOGY_RE,
    LAUGH_RE,
    PRAISE_RE,
    QUESTION_START_RE,
    SIDE_TAKING_RE,
    SLOGAN_RE,
    TOXIC_RE,
    classify_comment,
    connect,
    connect_clip_db,
    parse_ts,
)
from storage_guard import PROJECT_ROOT

ARTIFACT_PATH = PROJECT_ROOT / "models" / "reply_target_scorer.json"
MODEL_VERSION = "prism-reply-target-1.0"
SCORED_CATEGORIES = ("provocation", "side_taking_debate", "question", "criticism", "humor", "opinion", "praise")
LOW_VALUE_CATEGORIES = {"praise", "noise"}  # slogans/praise and noise: skipped by default in the queue
MIN_TARGET_CHARS = 25
LABEL_WINDOW_H = 72.0  # fixed-horizon label: viewer replies within 72h of the comment (removes exposure bias)

TEXT_FEATURES = [
    "log_chars", "short_lt25", "words_le3", "has_question", "open_question", "laughter", "emoji",
    "ideology_hits", "contradiction", "side_taking", "slogan", "praise_marker", "toxic", "second_person",
    "mentions_speaker", "first_person_stance", "exclamation",
] + [f"cat_{c}" for c in SCORED_CATEGORIES]
TEXT_FEATURES.append("prov_side")  # provocation OR side-taking debate (strongest text signal at small N)
CONTEXT_FEATURES = ["log_likes", "log_comment_age_h", "log_likes_per_day", "log_clip_age_at_comment_h",
                    "log_clip_comment_volume"]
ALL_FEATURES = TEXT_FEATURES + CONTEXT_FEATURES
# Candidate feature sets compared by the trainer (clip-grouped CV on the eligible pool).
FEATURE_SETS = {
    "likes_velocity": ["log_likes_per_day"],
    "decision_time": ["log_likes_per_day", "log_clip_age_at_comment_h", "log_clip_comment_volume", "prov_side"],
    "decision_time_plus_length": ["log_likes_per_day", "log_clip_age_at_comment_h", "log_clip_comment_volume",
                                  "prov_side", "log_chars", "laughter", "has_question"],
    "visibility": CONTEXT_FEATURES,
    "visibility_plus_conversation": CONTEXT_FEATURES + ["prov_side"],
    "full": ALL_FEATURES,
    "text_only": TEXT_FEATURES,
}
# Only sets whose features mean the same thing at decision time (fresh comments) as at training time are
# deployable. Raw lifetime likes and "comment age at scrape time" are collection-time artifacts: a fresh comment
# would be penalized just for being young. They are evaluated for reference only.
DEPLOYABLE_SETS = ("likes_velocity", "decision_time", "decision_time_plus_length", "text_only")

OPEN_Q_RE = re.compile(r"(^|[.!?]\s*)(qual|quais|como|onde|quem|quando|por ?que|pq|o que|oq|cad[eê]|será|sera)\b")
SECOND_PERSON_RE = re.compile(r"\b(voc[eê]s?|vc|vcs|tu|teu|tua)\b")
SPEAKER_RE = re.compile(r"\b(ele|o cara|esse cara|esse homem|o homem|o mano)\b")
STANCE_RE = re.compile(r"\b(eu acho|pra mim|eu prefiro|eu boto|eu sou|eu jogo|eu como|na minha opini)")


def extract_features(text: str, likes: int | None, comment_age_h: float | None,
                     clip_age_at_comment_h: float | None, clip_comment_volume: int | None) -> dict[str, float]:
    raw = (text or "").strip()
    low = raw.lower()
    words = raw.split()
    cat = classify_comment(raw)["category"]
    age = max(0.0, comment_age_h if comment_age_h is not None else 24.0)
    lk = max(0, int(likes or 0))
    f: dict[str, float] = {
        "log_chars": math.log1p(len(raw)),
        "short_lt25": float(len(raw) < MIN_TARGET_CHARS),
        "words_le3": float(len(words) <= 3),
        "has_question": float("?" in raw),
        "open_question": float(bool(OPEN_Q_RE.search(low) or QUESTION_START_RE.search(low))),
        "laughter": float(bool(LAUGH_RE.search(low)) or "😂" in raw or "🤣" in raw),
        "emoji": float(min(3, len(EMOJI_RE.findall(raw)))),
        "ideology_hits": float(min(3, len(IDEOLOGY_RE.findall(low)))),
        "contradiction": float(bool(CONTRADICTION_RE.search(low))),
        "side_taking": float(bool(SIDE_TAKING_RE.search(low))),
        "slogan": float(bool(SLOGAN_RE.search(low))),
        "praise_marker": float(bool(PRAISE_RE.search(low))),
        "toxic": float(bool(TOXIC_RE.search(low))),
        "second_person": float(bool(SECOND_PERSON_RE.search(low))),
        "mentions_speaker": float(bool(SPEAKER_RE.search(low))),
        "first_person_stance": float(bool(STANCE_RE.search(low))),
        "exclamation": float("!" in raw),
        "log_likes": math.log1p(lk),
        "log_comment_age_h": math.log1p(age),
        "log_likes_per_day": math.log1p(lk * 24.0 / max(age, 1.0)),
        "log_clip_age_at_comment_h": math.log1p(max(0.0, clip_age_at_comment_h)) if clip_age_at_comment_h is not None else math.log1p(24.0),
        "log_clip_comment_volume": math.log1p(max(0, int(clip_comment_volume or 0))),
    }
    for c in SCORED_CATEGORIES:
        f[f"cat_{c}"] = float(cat == c)
    f["prov_side"] = float(cat in ("provocation", "side_taking_debate"))
    return f


def _hours(a: datetime | None, b: datetime | None) -> float | None:
    if a is None or b is None:
        return None
    return (a - b).total_seconds() / 3600.0


def load_rows(db_path: Path = COMMENTS_DB_PATH, clip_db_path: Path = CLIP_DB_PATH,
              training: bool = True) -> list[dict[str, Any]]:
    """Own top-level text comments with decision-time features and (training) viewer-reply labels.

    Training rows exclude clips that received page/creator replies (feedback contamination guard).
    Ages are measured at collection time (`collected_at_utc`), i.e. when the counters were observed.
    """
    conn = connect(db_path)
    clip_conn = connect_clip_db(clip_db_path)
    pubs: dict[str, datetime | None] = {}
    if clip_conn is not None:
        pubs = {r["clip_id"]: parse_ts(r["published_at"]) for r in clip_conn.execute("SELECT clip_id, published_at FROM clips")}
        clip_conn.close()
    treated = {r[0] for r in conn.execute("SELECT DISTINCT clip_id FROM our_replies WHERE clip_id IS NOT NULL")}
    treated |= {r[0] for r in conn.execute(
        "SELECT DISTINCT clip_id FROM comments WHERE source_type='own' AND author_is_creator=1 AND clip_id IS NOT NULL")}
    volume = {r[0]: r[1] for r in conn.execute(
        "SELECT clip_id, COUNT(*) FROM comments WHERE source_type='own' AND parent_comment_id IS NULL GROUP BY clip_id")}
    child_times: dict[str, list[datetime | None]] = {}
    for k in conn.execute("SELECT parent_comment_id, commented_at_utc FROM comments WHERE source_type='own' "
                          "AND parent_comment_id IS NOT NULL AND author_is_creator = 0"):
        child_times.setdefault(k[0], []).append(parse_ts(k[1]))
    rows = []
    for c in conn.execute(
        """
        SELECT c.*, (SELECT COUNT(*) FROM comments k WHERE k.parent_comment_id = c.comment_id
                     AND k.author_is_creator = 0) AS viewer_replies
        FROM comments c
        WHERE c.source_type = 'own' AND c.parent_comment_id IS NULL AND c.author_is_creator = 0
          AND TRIM(c.text) != '' AND c.clip_id IS NOT NULL
        """
    ):
        if training and c["clip_id"] in treated:
            continue
        cdt = parse_ts(c["commented_at_utc"])
        col = parse_ts(c["collected_at_utc"])
        observed_h = _hours(col, cdt)
        if training and (observed_h is None or observed_h < LABEL_WINDOW_H):
            continue  # label window not fully observed yet
        kids = child_times.get(c["comment_id"], [])
        vr_window = sum(1 for t in kids if t is None or cdt is None or _hours(t, cdt) <= LABEL_WINDOW_H)
        feats = extract_features(c["text"], c["likes"], _hours(col, cdt), _hours(cdt, pubs.get(c["clip_id"])),
                                 volume.get(c["clip_id"]))
        vr = vr_window
        rows.append({"viewer_replies_total": int(c["viewer_replies"] or 0),"comment_id": c["comment_id"], "clip_id": c["clip_id"], "text": c["text"],
                     "category": classify_comment(c["text"])["category"], "likes": c["likes"] or 0,
                     "features": feats, "viewer_replies": vr, "y1": int(vr >= 1), "y3": int(vr >= 3),
                     "is_toxic": int(c["is_toxic"] or 0), "commented_at_utc": c["commented_at_utc"]})
    conn.close()
    return rows


def load_artifact(path: Path = ARTIFACT_PATH) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def score_features(feats: dict[str, float], model: dict[str, Any], target: str = "y1") -> float:
    m = model["targets"][target]
    z = m["intercept"]
    for name, mu, sd, w in zip(model["features"], m["mean"], m["std"], m["coef"]):
        z += w * ((feats.get(name, 0.0) - mu) / (sd or 1.0))
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def is_low_value(text: str, category: str) -> str | None:
    """Default queue exclusions (data: slogans/praise ~10% reply rate, <25 chars ~8%, noise 0%, bare links)."""
    if category in LOW_VALUE_CATEGORIES:
        return f"low_value_category:{category}"
    if len((text or "").strip()) < MIN_TARGET_CHARS:
        return "too_short"
    if len(re.sub(r"https?://\S+|www\.\S+", "", text or "").strip()) < 8:
        return "link_only"
    return None
