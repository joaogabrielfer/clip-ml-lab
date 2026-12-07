#!/usr/bin/env python3
"""Prism Reply — Step 1 comment analyzer (stdlib only, runs on whatever has been imported).

Answers, separately for own-channel and external comments:
  1. Which top-level comment categories attract the most likes / thread replies?
  2. Do threads that received a human CREATOR reply get more follow-up replies than comparable
     threads without one (matched within parent-likes buckets)? Which parent categories do creators
     answer, and which creator replies earn the most likes?
  3. What does natural PT-BR comment-section speech look like (length distribution, lowercase starts,
     question rate, missing final period, laughter/emoji rate, typical openers)? Compared side by side
     for creator replies vs. top viewer comments.
  4. Spearman correlation of creator-reply style features with reply likes.

Writes Phase-1 few-shot STYLE anchors to
`data/reply_style_anchors.json` (gitignored: contains real third-party comment text — never commit).
Primary source: human creator replies (`source = creator_reply`). Secondary/fallback source: viewer-to-viewer
thread replies that earned >=1 like (follow-ups add to the score; `source = viewer_reply`, max 20 per style; no profanity,
first-person takes, sarcasm/condescension markers, rhetorical (non-open) questions or capitalized names; threads with >40 replies skipped as flame wars;
follow-up bonus capped at 10). Both must pass the Prism Reply voice/format gates; creator replies are always ranked first. Anchors are tone references only:
`reply_studio.py` rejects drafts that copy them (`copied_fewshot_example` gate).
Small-N safe: every section reports its N and a `status` instead of failing.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from comments_db import COMMENTS_DB_PATH, DATA_DIR, EMOJI_RE, LAUGH_RE, connect, fold, iso, utc_now

ANCHORS_OUT = DATA_DIR / "reply_style_anchors.json"
MIN_N_STATS = 8


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 2)


def _rank(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < MIN_N_STATS or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    rx, ry = _rank(x), _rank(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return round(num / den, 4) if den else None


def style_features(text: str) -> dict[str, float]:
    t = (text or "").strip()
    words = t.split()
    return {
        "chars": float(len(t)),
        "words": float(len(words)),
        "lowercase_start": 1.0 if t[:1].islower() else 0.0,
        "has_question": 1.0 if "?" in t else 0.0,
        "no_final_period": 0.0 if t.endswith(".") else 1.0,
        "has_laughter": 1.0 if LAUGH_RE.search(fold(t)) else 0.0,
        "has_emoji": 1.0 if EMOJI_RE.search(t) else 0.0,
        "has_exclamation": 1.0 if "!" in t else 0.0,
        "sentences": float(len([s for s in re.split(r"[.!?]+(?:\s+|$)", t) if s.strip()])),
    }


def register_profile(texts: list[str]) -> dict[str, Any]:
    if not texts:
        return {"n": 0, "status": "no_data"}
    feats = [style_features(t) for t in texts]
    chars = [f["chars"] for f in feats]
    openers = Counter(fold(t.split()[0]).strip(",.!?") for t in texts if t.split())
    prof: dict[str, Any] = {
        "n": len(texts),
        "chars_p10_p50_p90": [_pct(chars, 0.1), _pct(chars, 0.5), _pct(chars, 0.9)],
        "words_median": _pct([f["words"] for f in feats], 0.5),
    }
    for k in ("lowercase_start", "has_question", "no_final_period", "has_laughter", "has_emoji",
              "has_exclamation"):
        prof[f"{k}_rate"] = round(statistics.fmean(f[k] for f in feats), 3)
    prof["share_le_2_sentences"] = round(statistics.fmean(1.0 if f["sentences"] <= 2 else 0.0 for f in feats), 3)
    prof["top_openers"] = openers.most_common(12)
    if len(texts) < MIN_N_STATS:
        prof["status"] = f"small_n(<{MIN_N_STATS}): descriptive only"
    return prof


def _category_table(conn, source_type: str) -> dict[str, Any]:
    rows = conn.execute(
        "SELECT category, likes, reply_count FROM comments WHERE source_type = ? AND parent_comment_id IS NULL "
        "AND author_is_creator = 0", (source_type,)
    ).fetchall()
    by: dict[str, list[tuple[int, int]]] = {}
    for r in rows:
        by.setdefault(r["category"] or "unknown", []).append((r["likes"] or 0, r["reply_count"] or 0))
    out = {}
    for cat, vals in sorted(by.items(), key=lambda kv: -len(kv[1])):
        likes = [v[0] for v in vals]
        reps = [v[1] for v in vals]
        out[cat] = {
            "n": len(vals),
            "share": round(len(vals) / max(1, len(rows)), 3),
            "likes_median": _pct(likes, 0.5),
            "likes_mean": round(statistics.fmean(likes), 2),
            "reply_count_mean": round(statistics.fmean(reps), 3),
            "has_thread_rate": round(statistics.fmean(1.0 if r > 0 else 0.0 for r in reps), 3),
        }
    return {"n_top_level": len(rows), "by_category": out}


def _likes_bucket(likes: int) -> str:
    if likes <= 0:
        return "0"
    if likes <= 3:
        return "1-3"
    if likes <= 20:
        return "4-20"
    if likes <= 100:
        return "21-100"
    return "100+"


def creator_reply_effects(conn, source_type: str) -> dict[str, Any]:
    parents = {r["comment_id"]: dict(r) for r in conn.execute(
        "SELECT * FROM comments WHERE source_type = ? AND parent_comment_id IS NULL AND author_is_creator = 0",
        (source_type,))}
    creator = [dict(r) for r in conn.execute(
        "SELECT * FROM comments WHERE source_type = ? AND parent_comment_id IS NOT NULL AND author_is_creator = 1",
        (source_type,))]
    children: dict[str, list[dict[str, Any]]] = {}
    for r in conn.execute(
        "SELECT * FROM comments WHERE source_type = ? AND parent_comment_id IS NOT NULL", (source_type,)
    ):
        children.setdefault(r["parent_comment_id"], []).append(dict(r))
    with_creator = {c["parent_comment_id"] for c in creator}

    # Matched comparison: viewer replies per thread, with vs without creator reply, within likes buckets.
    buckets: dict[str, dict[str, list[int]]] = {}
    for pid, p in parents.items():
        viewer_replies = sum(1 for ch in children.get(pid, []) if not ch["author_is_creator"])
        arm = "with_creator_reply" if pid in with_creator else "without"
        buckets.setdefault(_likes_bucket(p["likes"] or 0), {"with_creator_reply": [], "without": []})[arm].append(viewer_replies)
    matched = {}
    diffs, weights = [], []
    for b, arms in buckets.items():
        w, wo = arms["with_creator_reply"], arms["without"]
        matched[b] = {"n_with": len(w), "n_without": len(wo),
                      "viewer_replies_mean_with": round(statistics.fmean(w), 3) if w else None,
                      "viewer_replies_mean_without": round(statistics.fmean(wo), 3) if wo else None}
        if w and wo:
            diffs.append(statistics.fmean(w) - statistics.fmean(wo))
            weights.append(len(w))
    weighted = round(sum(d * k for d, k in zip(diffs, weights)) / sum(weights), 3) if weights else None

    # Viewer follow-ups AFTER the creator reply (exact for TikTok timestamps, approx for YouTube).
    after_counts = []
    for c in creator:
        sib = children.get(c["parent_comment_id"], [])
        after_counts.append(sum(1 for s in sib if not s["author_is_creator"] and s["commented_at_utc"]
                                and c["commented_at_utc"] and s["commented_at_utc"] > c["commented_at_utc"]))

    parent_cats = Counter(parents[c["parent_comment_id"]]["category"] for c in creator if c["parent_comment_id"] in parents)
    feats = [style_features(c["text"]) for c in creator]
    likes = [float(c["likes"] or 0) for c in creator]
    corr = {k: spearman([f[k] for f in feats], likes) for k in (feats[0].keys() if feats else [])}
    top = sorted(creator, key=lambda c: -(c["likes"] or 0))[:10]
    return {
        "n_parent_threads": len(parents),
        "n_creator_replies": len(creator),
        "creator_reply_rate_per_thread": round(len(with_creator) / max(1, len(parents)), 4),
        "parent_categories_answered": dict(parent_cats.most_common()),
        "creator_reply_likes_p50_p90": [_pct(likes, 0.5), _pct(likes, 0.9)],
        "viewer_followups_after_creator_reply_mean": round(statistics.fmean(after_counts), 3) if after_counts else None,
        "matched_viewer_replies_by_parent_likes": matched,
        "matched_weighted_diff_viewer_replies": weighted,
        "matched_note": "observational association, NOT causal (creators choose which threads to answer); "
                        "the randomized control_holdout experiment estimates the causal effect",
        "style_feature_spearman_vs_reply_likes": corr if len(creator) >= MIN_N_STATS else f"small_n(<{MIN_N_STATS})",
        "top_creator_replies": [{"reply": c["text"][:160], "likes": c["likes"],
                                 "parent": (parents.get(c["parent_comment_id"]) or {}).get("text", "")[:120]} for c in top],
        "_creator_rows": creator,
        "_parents": parents,
        "_after": after_counts,
    }


CLIP_REF_RE = re.compile(
    r"\b(ele|ela|o cara|v[ií]deo|corte|fala|falou|disse|diz|explica|explicou|parte|trecho|final|come[cç]o|"
    r"minuto|exemplo|live|podcast|entrevista)\b"
)


# Viewer replies are noisier than creator replies: keep only calm, page-compatible voice.
ANCHOR_PROFANITY_RE = re.compile(
    r"\b(porra|caralh\w*|krl|crl|cu|foda\w*|fodas[ei]|merda|puta\w*|pqp|fdp|vsf|vtnc|buceta|desgra[cç]\w*|"
    r"bosta|cacete|cuz[aã]o|arrombad\w*|babaca|bost\w*|fudid\w*|carai|karai|caga\w*|cagou|burrice|burr[oa]s?|"
    r"idiot\w*|imbecil|ot[aá]ri\w*)\b"
)
CONDESCENSION_RE = re.compile(
    r"(\bestud[ae]\b|pensa um pouco|pelo amor|n[aã]o sabe nada|nem (deve )?saber|n[aã]o entend\w+ nada|"
    r"vai ler|aprende|se informa|elabore|pode pesquisar|\bvcs se passam|inventando briga|\btu [eé] da|"
    r"ad hominem|taca.*parede|lacr\w+|vergonha de|que argumento|n[ií]vel de|m[eé]dico|psiquiatra)"
)
GENUINE_QUESTION_RE = re.compile(  # matched on lowercased (NOT accent-folded) text: "é pq..." is not "e pq..."
    r"^((e|mas|então|entao|ué|tá|ta|oxe|oxi)\s+)?(onde|aonde|qual|quais|como|o que|oq|que parte|que trecho|"
    r"por ?que|pq|quem|quando|em que|cad[eê])\b"
)
FIRST_PERSON_RE = re.compile(r"\b(eu|meu|minha|meus|minhas|comigo|mim)\b")
SARCASM_RE = re.compile(r"\b(parab[eé]ns|irm[aã]o|amig[aã]o|querid[oa]|kkk+\s*$|kakak\w*|ksks\w*|mds\b)")
MAX_THREAD_REPLIES_VIEWER = 15  # bigger TikTok threads flatten reply-to-reply flame wars under the root comment
MAX_FOLLOWUPS_SCORED = 10


def viewer_voice_ok(text: str, parent_text: str = "", thread_size: int = 1) -> bool:
    f = fold(text)
    if (ANCHOR_PROFANITY_RE.search(f) or FIRST_PERSON_RE.search(f) or SARCASM_RE.search(f)
            or CONDESCENSION_RE.search(f) or re.search(r"[a-z]k{3,}", f)):
        return False
    # Viewer questions are often rhetorical jabs ("X é Y?"); only genuine open questions model our voice.
    if "?" in text and not GENUINE_QUESTION_RE.search(text.strip(" ?!.").lower()):
        return False
    # Capitalized mid-text tokens are usually names: keeps anchors topic-neutral style references.
    if re.search(r"(?<!^)(?<![.!?]\s)\b[A-ZÀ-Ö][a-zà-öø-ÿ]{2,}", text.strip()):
        return False
    # In larger flattened threads, require lexical overlap with the parent comment so we don't pair a reply-to-reply
    # with an unrelated top-level comment.
    if parent_text and thread_size > 5:
        from reply_studio import content_words

        p_stems = {w[:5] for w in content_words(parent_text)}
        r_stems = {w[:5] for w in content_words(text)}
        if p_stems and not (p_stems & r_stems):
            return False
    return True


def infer_style(text: str) -> str:
    from reply_studio import is_laugh_token

    if "?" in text:
        return "concrete_question"
    if any(is_laugh_token(w) for w in re.findall(r"\w+", text)):
        return "light_banter"
    if CLIP_REF_RE.search(fold(text)):
        return "clip_detail_hook"
    return "light_banter"


def _anchor(text: str, parent: dict[str, Any], likes: int, after: int, source: str,
            source_type: str) -> dict[str, Any] | None:
    """Voice/format gates only (grounding needs the clip transcript, checked at generation time)."""
    from reply_studio import gate_reply, naturalize

    if parent.get("is_toxic"):
        return None
    txt = naturalize(text, "")
    ok, reasons = gate_reply(txt, "light_banter", "", "", parent["text"], parent.get("category"))
    # Transcript-dependent grounding gates can't apply without the clip; voice/stance gates still do.
    reasons = [r for r in reasons if not r.startswith(("name_not_in_clip", "invented_number", "ungrounded_claim"))]
    if reasons:
        return None
    return {
        "style": infer_style(txt),
        "source": source,
        "parent_text": parent["text"][:160],
        "parent_category": parent.get("category"),
        "reply_text": txt,
        "reply_likes": likes,
        "followups_after": after,
        "source_type": source_type,
        "score": round(math.log1p(likes) + 0.5 * math.log1p(min(after, MAX_FOLLOWUPS_SCORED)), 4),
    }


def mine_viewer_reply_anchors(conn, source_types: tuple[str, ...] = ("own", "external"),
                              per_style_cap: int = 20) -> list[dict[str, Any]]:
    """Secondary anchor source: viewer-to-viewer thread replies that earned likes and/or follow-ups."""
    out: list[dict[str, Any]] = []
    for st in source_types:
        parents = {r["comment_id"]: dict(r) for r in conn.execute(
            "SELECT * FROM comments WHERE source_type = ? AND parent_comment_id IS NULL", (st,))}
        threads: dict[str, list[dict[str, Any]]] = {}
        for r in conn.execute(
            "SELECT * FROM comments WHERE source_type = ? AND parent_comment_id IS NOT NULL", (st,)
        ):
            threads.setdefault(r["parent_comment_id"], []).append(dict(r))
        for pid, replies in threads.items():
            parent = parents.get(pid)
            if parent is None or parent["is_toxic"] or len(replies) > MAX_THREAD_REPLIES_VIEWER:
                continue
            for c in replies:
                if c["author_is_creator"] or c["is_toxic"] or not (MIN_CHARS_ANCHOR <= len(c["text"].strip()) <= MAX_CHARS_ANCHOR):
                    continue
                after = sum(1 for s in replies if s["comment_id"] != c["comment_id"] and not s["author_is_creator"]
                            and s["commented_at_utc"] and c["commented_at_utc"]
                            and s["commented_at_utc"] > c["commented_at_utc"])
                likes = c["likes"] or 0
                # Follow-ups alone mostly flag arguments in viewer threads, so a like is required here.
                if likes < 1 or not viewer_voice_ok(c["text"], parent["text"], len(replies)):
                    continue
                a = _anchor(c["text"], parent, likes, after, "viewer_reply", st)
                if a:
                    out.append(a)
    out.sort(key=lambda a: -a["score"])
    capped, per_style = [], Counter()
    for a in out:
        if per_style[a["style"]] < per_style_cap:
            capped.append(a)
            per_style[a["style"]] += 1
    return capped


MIN_CHARS_ANCHOR, MAX_CHARS_ANCHOR = 20, 140


def mine_anchors(effects: list[dict[str, Any]], conn=None, max_anchors: int = 60) -> list[dict[str, Any]]:
    """Creator replies first (primary source); viewer-to-viewer replies fill the rest (secondary)."""
    creator: list[dict[str, Any]] = []
    for eff in effects:
        parents = eff["_parents"]
        for c, after in zip(eff["_creator_rows"], eff["_after"]):
            parent = parents.get(c["parent_comment_id"])
            if parent:
                a = _anchor(c["text"], parent, c["likes"] or 0, after, "creator_reply", c["source_type"])
                if a:
                    creator.append(a)
    creator.sort(key=lambda a: -a["score"])
    viewer = mine_viewer_reply_anchors(conn) if conn is not None else []
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for a in creator + viewer:
        key = fold(a["reply_text"])
        if key in seen:
            continue
        seen.add(key)
        out.append(a)
        if len(out) >= max_anchors:
            break
    return out


def what_gets_replies(db_path: Path = COMMENTS_DB_PATH, clip_db_path: Path | None = None,
                      n_examples: int = 3) -> dict[str, Any]:
    """Reply-rate breakdowns on own top-level comments (untreated clips, fixed 72h viewer-reply window).

    Same rows/label as the Prism Reply Target Scorer, so the review table and the model agree.
    """
    from comments_db import CLIP_DB_PATH
    from reply_target import LABEL_WINDOW_H, load_rows
    from train_reply_target import _build_name_vocab, anonymize

    rows = load_rows(db_path, clip_db_path or CLIP_DB_PATH, training=True)
    if not rows:
        return {"status": "no_untreated_own_comments_observed_72h"}
    _build_name_vocab([r["text"] for r in rows])
    base1 = statistics.fmean(r["y1"] for r in rows)

    def agg(sub: list[dict[str, Any]], examples: bool = False) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        r1 = statistics.fmean(x["y1"] for x in sub)
        out = {"n": len(sub), "reply_rate_ge1": round(r1, 3), "reply_rate_ge3": round(statistics.fmean(x["y3"] for x in sub), 3),
               "mean_viewer_replies": round(statistics.fmean(x["viewer_replies"] for x in sub), 2),
               "lift_vs_base": round(r1 / base1, 2) if base1 else None}
        if len(sub) < 15:
            out["note"] = "small n"
        if examples:
            top = sorted(sub, key=lambda x: -x["viewer_replies"])[:n_examples]
            out["top_examples"] = [f"{anonymize(x['text'], 80)} ({x['viewer_replies']} replies)" for x in top if x["viewer_replies"]]
        return out

    f = lambda name: [r for r in rows if r["features"][name] >= 1]  # noqa: E731
    nf = lambda name: [r for r in rows if r["features"][name] < 1]  # noqa: E731
    def length_bucket(r: dict[str, Any]) -> str:
        n = len(r["text"].strip())
        return "<25" if n < 25 else "25-59" if n < 60 else "60-119" if n < 120 else "120+"
    def likes_bucket(r: dict[str, Any]) -> str:
        lk = r["likes"]
        return "0" if lk == 0 else "1-3" if lk <= 3 else "4-20" if lk <= 20 else "21-100" if lk <= 100 else "100+"

    cats = sorted({r["category"] for r in rows})
    return {
        "rows": "own top-level text comments on clips without page/creator replies, observed >= 72h",
        "label": f"viewer replies within {int(LABEL_WINDOW_H)}h",
        "n": len(rows), "base_rate_ge1": round(base1, 3),
        "base_rate_ge3": round(statistics.fmean(r["y3"] for r in rows), 3),
        "mean_viewer_replies": round(statistics.fmean(r["viewer_replies"] for r in rows), 2),
        "by_category": {c: agg([r for r in rows if r["category"] == c], examples=True) for c in cats},
        "by_length_chars": {b: agg([r for r in rows if length_bucket(r) == b]) for b in ("<25", "25-59", "60-119", "120+")},
        "by_likes_at_collection": {b: agg([r for r in rows if likes_bucket(r) == b]) for b in ("0", "1-3", "4-20", "21-100", "100+")},
        "markers": {
            "has_question_mark": agg(f("has_question")), "open_question": agg(f("open_question")),
            "laughter_or_irony": agg(f("laughter")), "ideology_lexicon": agg(f("ideology_hits")),
            "contradiction_marker": agg(f("contradiction")), "side_taking_marker": agg(f("side_taking")),
            "provocation_or_side_taking": agg(f("prov_side")), "slogan": agg(f("slogan")),
            "praise_marker": agg(f("praise_marker")), "toxic_words": agg(f("toxic")),
            "no_marker_baseline_opinion": agg([r for r in nf("prov_side") if r["category"] == "opinion"]),
        },
        "conversation_x_likes": {
            b: {"provocation_or_side_taking": agg([r for r in rows if likes_bucket(r) == b and r["features"]["prov_side"]]),
                "other": agg([r for r in rows if likes_bucket(r) == b and not r["features"]["prov_side"]])}
            for b in ("0", "1-3", "4-20", "21-100", "100+")
        },
        "caveat": "likes at collection are confounded both ways (visibility drives replies; replies push comments up)",
    }


def analyze(db_path: Path = COMMENTS_DB_PATH, anchors_out: Path | None = ANCHORS_OUT) -> dict[str, Any]:
    conn = connect(db_path)
    report: dict[str, Any] = {"generated_at_utc": iso(utc_now())}
    effects_all = []
    for st in ("own", "external"):
        n = conn.execute("SELECT COUNT(*) FROM comments WHERE source_type = ?", (st,)).fetchone()[0]
        if n == 0:
            report[st] = {"n_comments": 0, "status": "no_data_imported"}
            continue
        eff = creator_reply_effects(conn, st)
        effects_all.append(eff)
        creator_texts = [c["text"] for c in eff["_creator_rows"]]
        top_viewer = [r["text"] for r in conn.execute(
            "SELECT text FROM comments WHERE source_type = ? AND author_is_creator = 0 AND category != 'noise' "
            "AND is_toxic = 0 ORDER BY COALESCE(likes, 0) DESC LIMIT 300", (st,))]
        report[st] = {
            "n_comments": n,
            "n_videos": conn.execute("SELECT COUNT(DISTINCT remote_id) FROM comments WHERE source_type = ?", (st,)).fetchone()[0],
            "toxic_rate": round(conn.execute("SELECT AVG(is_toxic) FROM comments WHERE source_type = ?", (st,)).fetchone()[0] or 0, 4),
            "categories": _category_table(conn, st),
            "creator_replies": {k: v for k, v in eff.items() if not k.startswith("_")},
            "speech_register": {"creator_replies": register_profile(creator_texts),
                                "top_viewer_comments": register_profile(top_viewer)},
        }
        if n < 50:
            report[st]["status"] = "small_n: import more comments before drawing conclusions"
    if report.get("own", {}).get("n_comments"):
        try:
            report["what_gets_replies"] = what_gets_replies(db_path)
        except Exception as exc:  # report section must never break the analyzer
            report["what_gets_replies"] = {"status": f"error: {exc}"}
    if anchors_out is not None:
        anchors = mine_anchors(effects_all, conn)
        anchors_out.parent.mkdir(parents=True, exist_ok=True)
        anchors_out.write_text(json.dumps({"generated_at_utc": report["generated_at_utc"], "n": len(anchors),
                                           "anchors": anchors}, indent=2, ensure_ascii=False), encoding="utf-8")
        report["anchors"] = {"written": len(anchors), "path": "data/reply_style_anchors.json",
                             "by_style": dict(Counter(a["style"] for a in anchors)),
                             "by_source": dict(Counter(a["source"] for a in anchors))}
    conn.close()
    return report


def main() -> int:
    p = argparse.ArgumentParser(description="Prism Reply Step-1 comment analyzer + few-shot anchor miner.")
    p.add_argument("--db", type=Path, default=COMMENTS_DB_PATH)
    p.add_argument("--anchors-out", type=Path, default=ANCHORS_OUT)
    p.add_argument("--no-anchors", action="store_true")
    p.add_argument("--what-gets-replies", action="store_true", help="Print only the reply-rate breakdown section.")
    args = p.parse_args()
    if args.what_gets_replies:
        print(json.dumps(what_gets_replies(args.db), indent=2, ensure_ascii=False))
        return 0
    rep = analyze(args.db, None if args.no_anchors else args.anchors_out)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
