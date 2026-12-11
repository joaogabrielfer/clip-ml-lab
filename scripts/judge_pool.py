#!/usr/bin/env python3
"""Prism Judge — batch builder for the judging pool (zero cost: local data + local Ollama).

Sources (each writes idempotent rows to `judge_items` in data/clip_telemetry.db):
  --replies N        Draft replies for N reply-worthy own comments with the EXISTING Prism Reply pipeline
                     (reply_studio.generate_replies -> reply_drafts with status 'judge_pool'), then pair the
                     gate-passing candidates. Also pairs candidates of drafts that already exist.
                     Never touches clips in `control_holdout`. Nothing is posted anywhere.
  --worth            One "worth replying?" item per eligible own top-level comment, prioritized by the
                     Prism Reply Target Scorer's uncertainty around its queue bar.
  --clips N          Known-outcome clip pairs (own channel mature clips + public PT-BR Shorts within the same
                     channel), same duration stratum, decisive log1p(views) gap. Shown blind (title + content
                     summary only); the winner is stored server-side for accuracy measurement.
  --clip-scout FILE  Not-yet-posted scout candidates (JSONL: candidate_id, title, transcript, duration_sec,
                     [clip_id]). Logged now, graded later by --refresh-outcomes once real views mature.
  --refresh-outcomes Resolve pending scout pairs whose clips matured (>=168h) in clip_telemetry.db.

Comment text is never copied into judge_items (pointers only). AI reply candidates are stored in the item
ref (they are generated text, immutable per draft) so judgments stay self-describing.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from comments_db import CLIP_DB_PATH, COMMENTS_DB_PATH, classify_comment, connect, iso, parse_ts, utc_now
from judge_db import upsert_item
from storage_guard import PROJECT_ROOT
from telemetry_db import DB_PATH, connect_db

OWN_JSONL = PROJECT_ROOT / "data" / "own_channel.jsonl"
PUBLIC_JSONL = PROJECT_ROOT / "data" / "viral_public.jsonl"
HEURISTIC_TEMPERATURE = 0.5
POOL_STATUS = "judge_pool"


def _h(*parts: Any) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


# ---------------------------------------------------------------------------
# Reply pairs
# ---------------------------------------------------------------------------

def pair_candidates(cands: list[dict[str, Any]], max_pairs: int = 3, rng: random.Random | None = None) -> list[tuple[int, int, float, float]]:
    """Pick informative candidate pairs: model-uncertain first (heuristic p ~ 0.5), cross-style preferred,
    each candidate reused at most twice. Returns (i, j, p_i_better, uncertainty)."""
    rng = rng or random.Random(7)
    scored = []
    for i, j in itertools.combinations(range(len(cands)), 2):
        if cands[i]["text"].strip().lower() == cands[j]["text"].strip().lower():
            continue
        p = sigmoid((float(cands[i].get("score") or 0) - float(cands[j].get("score") or 0)) / HEURISTIC_TEMPERATURE)
        unc = 1 - abs(2 * p - 1)
        cross = 0.15 if cands[i].get("style") != cands[j].get("style") else 0.0
        scored.append((unc + cross + rng.random() * 0.05, i, j, p, unc))
    scored.sort(reverse=True)
    used: dict[int, int] = {}
    out = []
    for _s, i, j, p, unc in scored:
        if len(out) >= max_pairs:
            break
        if used.get(i, 0) >= 2 or used.get(j, 0) >= 2:
            continue
        used[i] = used.get(i, 0) + 1
        used[j] = used.get(j, 0) + 1
        out.append((i, j, p, unc))
    return out


def reply_items_from_draft(draft: dict[str, Any], max_pairs: int, rng: random.Random) -> list[dict[str, Any]]:
    cands = json.loads(draft["candidates_json"] or "[]")
    items = []
    for i, j, p_i, unc in pair_candidates(cands, max_pairs, rng):
        a, b = (i, j) if rng.random() < 0.5 else (j, i)  # canonical side is random too
        p_a = p_i if a == i else 1 - p_i
        items.append({
            "item_id": "ra_" + _h(draft["draft_id"], min(i, j), max(i, j)),
            "task_type": "reply_ab", "source": "reply_drafts", "group_key": draft["clip_id"],
            "ref": {"comment_id": draft["target_comment_id"], "clip_id": draft["clip_id"], "draft_id": draft["draft_id"],
                    "idx": {"a": a, "b": b}, "texts": {"a": cands[a]["text"], "b": cands[b]["text"]},
                    "styles": {"a": cands[a].get("style"), "b": cands[b].get("style")}},
            "model": {"p_a": round(p_a, 4), "models": {"prism-reply-heuristic": round(p_a, 4)}},
            "uncertainty": round(unc, 4), "disagreement": 0.0,
            "generator": f"{draft.get('model_version')}|{draft.get('llm_backend')}",
        })
    return items


def control_clips(cconn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in cconn.execute("SELECT clip_id FROM comment_experiments WHERE treatment_group = 'control_holdout'")}


def no_reply_comment_ids(clip_db: Path) -> set[str]:
    """Comments the owner already marked 'wouldn't reply' in Prism Judge."""
    if not clip_db.exists():
        return set()
    conn = connect_db(clip_db)
    out: set[str] = set()
    for r in conn.execute(
        """SELECT i.ref_json FROM human_judgments j JOIN judge_items i ON i.item_id = j.item_id
           WHERE j.task_type = 'reply_ab' AND j.action = 'no_reply' AND j.undone = 0"""
    ):
        cid = json.loads(r[0] or "{}").get("comment_id")
        if cid:
            out.add(cid)
    conn.close()
    return out


def _auto_sync_own_comments(comments_db: Path, clip_db: Path) -> None:
    """Idempotently ingest any fresh data/staging/own_comments_*.jsonl before pool/ranker builds."""
    if comments_db != COMMENTS_DB_PATH:
        return
    from comments_db import DATA_DIR as _CDATA_DIR, import_own_comments

    exports = sorted((_CDATA_DIR / "staging").glob("own_comments_*.jsonl"))
    if exports:
        import_own_comments(exports, db_path=comments_db, clip_db_path=clip_db)


def _recency_bonus(commented_at_utc: str | None, now: Any, half_life_days: float = 7.0) -> float:
    dt = parse_ts(commented_at_utc)
    if dt is None:
        return 0.0
    age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
    return math.exp(-age_days / max(half_life_days, 0.5))


def pick_reply_comments(n: int, comments_db: Path, clip_db: Path, rng: random.Random) -> list[dict[str, Any]]:
    """Eligible own comments for reply drafting: not low-value, clip has a transcript, not control_holdout,
    not already marked no_reply, no active draft. Ranked by Target Scorer P(>=1 reply) + recency boost + jitter."""
    from reply_target import is_low_value, load_artifact, load_rows, score_features

    _auto_sync_own_comments(comments_db, clip_db)
    now = utc_now()
    own = {r.get("clip_id"): r for r in load_jsonl(OWN_JSONL)}
    cconn = connect(comments_db)
    ctrl = control_clips(cconn)
    drafted = {r[0] for r in cconn.execute(
        "SELECT target_comment_id FROM reply_drafts WHERE target_comment_id IS NOT NULL AND status != 'retired'"
    )}
    cconn.close()
    skipped_owner = no_reply_comment_ids(clip_db)
    scorer = load_artifact()
    out = []
    for r in load_rows(comments_db, clip_db, training=False):
        if r["clip_id"] in ctrl or r["comment_id"] in drafted or r["comment_id"] in skipped_owner or r["is_toxic"]:
            continue
        if is_low_value(r["text"], r["category"]) or r["category"] == "noise":
            continue
        rec = own.get(r["clip_id"]) or {}
        if not (rec.get("text") or {}).get("transcript"):
            continue
        p = score_features(r["features"], scorer, "y1") if scorer else 0.3
        rec_boost = 0.12 * _recency_bonus(r.get("commented_at_utc"), now, half_life_days=7.0)
        out.append((p + rec_boost + rng.random() * 0.15, r, p))
    out.sort(key=lambda x: -x[0])
    return [{**r, "p_target": p} for _s, r, p in out[:n]]


def build_reply_pairs(n_new: int, pairs_per_draft: int = 3, llm: str | None = None, ollama_url: str | None = None,
                      comments_db: Path = COMMENTS_DB_PATH, clip_db: Path = DB_PATH, seed: int | None = None,
                      llm_call: Callable[[str], Any] | None = None, judge_call: Callable[[str], Any] | None = None,
                      log: Callable[[str], None] = print, backend: str = "ollama") -> dict[str, Any]:
    import reply_studio as rs
    from reply_target import is_low_value

    llm = llm or rs.DEFAULT_LLM
    rng = random.Random(seed)
    generated, failed = 0, 0
    if n_new > 0:
        if backend == "transformers":
            hf_id = llm if "/" in llm else rs.DEFAULT_HF_MODEL
            llm_call = llm_call or (lambda pr: rs.call_transformers(pr, hf_id, 0.8))
            judge_call = judge_call or (lambda pr: rs.call_transformers(pr, hf_id, 0.05))
            backend_tag = f"transformers:{hf_id}"
        else:
            url = ollama_url or rs.DEFAULT_OLLAMA_URL
            llm_call = llm_call or (lambda pr: rs.call_ollama(pr, llm, url, 0.8))
            judge_call = judge_call or (lambda pr: rs.call_ollama(pr, llm, url, 0.0))
            backend_tag = f"ollama:{llm}"
        recent = rs.recent_reply_texts(comments_db)
        anchors = rs.load_anchors()
        from judge_feedback import feedback_block

        fconn = connect_db(clip_db)
        feedback, fb_hash = feedback_block(fconn, comments_db=comments_db)
        fconn.close()
        if feedback:
            log(f"using owner feedback block fb:{fb_hash}")
        targets = pick_reply_comments(n_new, comments_db, clip_db, rng)
        for k, t in enumerate(targets, 1):
            ctx = rs.load_clip_context(t["clip_id"])
            t0 = time.perf_counter()
            res = rs.generate_replies(t["text"], ctx["transcript"], ctx["title"], t["category"], rs.REPLY_STYLES, 3, 1,
                                      llm_call, recent, anchors, ctx["caption"], True, judge_call, feedback)
            n_ok = len(res["all_passed"])
            if n_ok >= 2:
                did = rs.save_draft(res, t["clip_id"], None, t["comment_id"], t["text"],
                                    backend_tag + (f"|fb:{fb_hash}" if feedback else ""), comments_db)
                c = connect(comments_db)
                with c:
                    c.execute("UPDATE reply_drafts SET status = ? WHERE draft_id = ?", (POOL_STATUS, did))
                    drow = dict(c.execute("SELECT * FROM reply_drafts WHERE draft_id = ?", (did,)).fetchone())
                c.close()
                # Make pairs immediately available to the live UI instead of waiting for the full batch.
                ic = connect_db(clip_db)
                with ic:
                    for item in reply_items_from_draft(drow, pairs_per_draft, rng):
                        upsert_item(ic, item)
                ic.close()
                generated += 1
            else:
                failed += 1
            log(f"[{k}/{len(targets)}] {n_ok} candidates passed gates ({time.perf_counter() - t0:.1f}s){' ' + ';'.join(res['errors'])[:120] if res['errors'] else ''}")
    # Pair every active draft (new and pre-existing) that has >= 2 passing candidates and isn't low-value/no_reply.
    c = connect(comments_db)
    ctrl = control_clips(c)
    drafts = [dict(r) for r in c.execute("SELECT * FROM reply_drafts WHERE status != 'retired'")]
    c.close()
    skipped_owner = no_reply_comment_ids(clip_db)
    conn = connect_db(clip_db)
    inserted = 0
    with conn:
        for d in drafts:
            if d["clip_id"] in ctrl or not d["target_comment_id"] or d["target_comment_id"] in skipped_owner:
                continue
            cat = classify_comment(d.get("target_comment_text") or "")["category"]
            if is_low_value(d.get("target_comment_text") or "", cat):
                continue
            for item in reply_items_from_draft(d, pairs_per_draft, rng):
                inserted += int(upsert_item(conn, item))
    conn.close()
    return {"drafts_generated": generated, "drafts_failed": failed, "drafts_total": len(drafts), "items_inserted": inserted}


# ---------------------------------------------------------------------------
# Worth-replying singles
# ---------------------------------------------------------------------------

def build_worth_items(comments_db: Path = COMMENTS_DB_PATH, clip_db: Path = DB_PATH) -> dict[str, Any]:
    from reply_target import is_low_value, load_artifact, load_rows, score_features

    _auto_sync_own_comments(comments_db, clip_db)
    now = utc_now()
    scorer = load_artifact()
    thr = float((scorer or {}).get("queue_min_score") or 0.3)
    c = connect(comments_db)
    ctrl = control_clips(c)
    c.close()
    conn = connect_db(clip_db)
    inserted, considered = 0, 0
    with conn:
        for r in load_rows(comments_db, clip_db, training=False):
            if r["category"] == "noise" or r["is_toxic"] or len(r["text"].strip()) < 4:
                continue
            considered += 1
            p = score_features(r["features"], scorer, "y1") if scorer else 0.3
            unc = max(0.0, 1 - abs(p - thr) / max(thr, 1 - thr))
            rec_boost = 0.15 * _recency_bonus(r.get("commented_at_utc"), now, half_life_days=7.0)
            low = is_low_value(r["text"], r["category"])
            inserted += int(upsert_item(conn, {
                "item_id": "wr_" + _h(r["comment_id"]), "task_type": "worth_reply", "source": "own_comments",
                "group_key": r["clip_id"], "ref": {"comment_id": r["comment_id"], "clip_id": r["clip_id"],
                                                   "in_control_holdout": r["clip_id"] in ctrl},
                "model": {"p": round(p, 4), "threshold": thr, "low_value_rule": low,
                          "models": {(scorer or {}).get("model_version", "none"): round(p, 4)}},
                # low-value rule and scorer disagree -> informative; prioritize newer comments naturally
                "uncertainty": round(min(1.0, unc * (0.5 if low else 1.0) + (0.0 if low else rec_boost)), 4),
                "disagreement": round(1.0 if (low and p >= thr) else 0.0, 4),
                "generator": (scorer or {}).get("model_version", "none"),
            }))
    conn.close()
    return {"considered": considered, "items_inserted": inserted, "threshold": thr}


# ---------------------------------------------------------------------------
# Clip pairs
# ---------------------------------------------------------------------------

HASHTAG_RE = re.compile(r"#\w+")


def clean_title(title: str) -> str:
    return re.sub(r"\s+", " ", HASHTAG_RE.sub("", title or "")).strip(" -|·")


def extractive_summary(transcript: str, max_chars: int = 300) -> str:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", transcript or "") if len(s.strip()) > 15]
    if not sents:
        return (transcript or "")[:max_chars]
    out = ""
    for s in sents:
        if len(out) + len(s) + 1 > max_chars:
            break
        out = f"{out} {s}".strip()
    return out or sents[0][:max_chars]


LLM_SUMMARY_PROMPT = (
    "Resuma em no máximo 2 frases curtas e neutras do que trata este corte de vídeo. Diga o assunto e o argumento "
    "principal. Não avalie, não use adjetivos de qualidade, não cite nomes de canal, não repita o título.\n\n"
    "TRANSCRIÇÃO: {t}\n\nRetorne só JSON: {{\"resumo\": \"...\"}}"
)


def summarize(transcript: str, method: str, llm_call: Callable[[str], Any] | None) -> tuple[str, str]:
    if method == "llm" and llm_call is not None:
        out, err = llm_call(LLM_SUMMARY_PROMPT.format(t=(transcript or "")[:2500]))
        if not err and isinstance(out, dict) and str(out.get("resumo") or "").strip():
            return str(out["resumo"]).strip()[:420], "llm"
    return extractive_summary(transcript), "extractive"


def _views(rec: dict[str, Any]) -> float | None:
    m = rec.get("latest_metrics") or rec.get("metrics") or {}
    v = m.get("views")
    return float(v) if v is not None else None


def _bucket(rec: dict[str, Any]) -> str | None:
    return rec.get("duration_bucket") or (rec.get("production") or {}).get("duration_bucket")


def _dur(rec: dict[str, Any]) -> float | None:
    return rec.get("duration_sec") or (rec.get("production") or {}).get("duration_sec")


def sieve_scores(recs: list[dict[str, Any]]) -> dict[str, float]:
    try:
        from score_candidates import load_model, score_record

        model = load_model(PROJECT_ROOT / "models" / "ranker_v2.json")
    except Exception:
        return {}
    out = {}
    for r in recs:
        try:
            out[r["clip_id"]] = float(score_record(r, model)["viral_score_0_100"])
        except Exception:
            continue
    return out


def farol_scores(recs: list[dict[str, Any]], clip_db: Path) -> dict[str, float]:
    """Computes Lume Farol 2.1 scores from cached embeddings (instant CPU) + logged predictions fallback."""
    out: dict[str, float] = {}
    conn = connect_db(clip_db)
    try:
        rows = conn.execute(
            "SELECT clip_id, predicted_score_0_100 FROM predictions "
            "WHERE model_version LIKE 'lume-farol%' OR model_version LIKE '%2.0%' OR model_version LIKE '%2.1%'"
        ).fetchall()
        for r in rows:
            if r[1] is not None:
                out[r[0]] = float(r[1])
    finally:
        conn.close()

    try:
        import numpy as np
        from lume_disagreement import EMB_CACHE, FAROL_PATH, HOOK_EMB_CACHE, score_farol_cached

        if FAROL_PATH.exists() and EMB_CACHE.exists():
            art = json.loads(FAROL_PATH.read_text(encoding="utf-8"))
            npz = np.load(EMB_CACHE, allow_pickle=False)
            emb_map = {str(c): v for c, v in zip(npz["clip_ids"], npz["embeddings"])}
            hook_map = {}
            if HOOK_EMB_CACHE.exists():
                hnpz = np.load(HOOK_EMB_CACHE, allow_pickle=False)
                hook_map = {str(c): v for c, v in zip(hnpz["clip_ids"], hnpz["embeddings"])}
            for r in recs:
                cid = str(r.get("clip_id") or "")
                if cid in emb_map:
                    out[cid] = float(score_farol_cached(art, r, emb_map[cid], hook_map.get(cid)))
    except Exception:
        pass
    return out


def candidate_clip_pairs(recs: list[dict[str, Any]], group_fn: Callable[[dict[str, Any]], str | None], min_gap: float,
                         rng: random.Random, max_pairs: int) -> list[tuple[dict[str, Any], dict[str, Any], float]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        g = group_fn(r)
        if g and _views(r) is not None and (r.get("text") or {}).get("transcript") and _bucket(r):
            groups.setdefault(f"{g}|{_bucket(r)}", []).append(r)
    pairs = []
    for members in groups.values():
        for x, y in itertools.combinations(members, 2):
            gap = abs(math.log1p(_views(x)) - math.log1p(_views(y)))
            sx = ((x.get("source") or {}).get("source_group")) or x["clip_id"]
            sy = ((y.get("source") or {}).get("source_group")) or y["clip_id"]
            if gap >= min_gap and sx != sy:
                pairs.append((x, y, gap))
    rng.shuffle(pairs)
    return pairs[: max_pairs * 4]


def build_clip_pairs(n: int, summary_method: str = "extractive", llm: str = "qwen2.5:3b", clip_db: Path = DB_PATH,
                     seed: int | None = None, own_share: float = 0.35, log: Callable[[str], None] = print) -> dict[str, Any]:
    rng = random.Random(seed)
    own = [r for r in load_jsonl(OWN_JSONL) if (r.get("latest_metrics") or {}).get("is_mature")]
    pub = [r for r in load_jsonl(PUBLIC_JSONL) if (r.get("text") or {}).get("language", "pt") == "pt"]
    sieve = sieve_scores(own + pub)
    farol = farol_scores(own + pub, clip_db)
    llm_call = None
    if summary_method == "llm":
        import reply_studio as rs

        llm_call = lambda pr: rs.call_ollama(pr, llm, rs.DEFAULT_OLLAMA_URL, 0.2)  # noqa: E731
    n_own = int(round(n * own_share))
    plan = [("own_known", candidate_clip_pairs(own, lambda r: "own", math.log(2.0), rng, n_own), n_own),
            ("public_known", candidate_clip_pairs(pub, lambda r: r.get("channel_id"), math.log(3.0), rng, n - n_own), n - n_own)]
    conn = connect_db(clip_db)
    inserted = 0
    summaries: dict[str, tuple[str, str]] = {}
    for source, pairs, quota in plan:
        made = 0
        # Active PMDC sampling: prioritize inter-model disagreement (Farol 2.1 vs Bateia 1.2) + uncertainty
        def priority_of(p: tuple[dict[str, Any], dict[str, Any], float]) -> float:
            ca, cb = p[0]["clip_id"], p[1]["clip_id"]
            sa, sb = sieve.get(ca), sieve.get(cb)
            p_b = sigmoid(((sa or 50) - (sb or 50)) / 15) if (sa is not None and sb is not None) else 0.5
            unc = 1.0 - abs(2.0 * p_b - 1.0)
            fa, fb = farol.get(ca), farol.get(cb)
            dis = 0.0
            if fa is not None and fb is not None:
                p_f = sigmoid((fa - fb) / 15)
                dis = abs(p_b - p_f) * 2.0
            return 0.65 * dis + 0.35 * unc + rng.random() * 0.20

        pairs.sort(key=lambda p: -priority_of(p))
        for x, y, _gap in pairs:
            if made >= quota:
                break
            a, b = (x, y) if rng.random() < 0.5 else (y, x)
            item_id = "ca_" + _h(min(a["clip_id"], b["clip_id"]), max(a["clip_id"], b["clip_id"]))
            if conn.execute("SELECT 1 FROM judge_items WHERE item_id = ?", (item_id,)).fetchone():
                continue
            content = {}
            for side, rec in (("a", a), ("b", b)):
                if rec["clip_id"] not in summaries:
                    summaries[rec["clip_id"]] = summarize((rec.get("text") or {}).get("transcript", ""), summary_method, llm_call)
                summ, meth = summaries[rec["clip_id"]]
                content[side] = {"title": clean_title((rec.get("text") or {}).get("title", "")), "summary": summ,
                                 "summary_method": meth, "duration_sec": _dur(rec), "duration_bucket": _bucket(rec)}
            sa, sb = sieve.get(a["clip_id"]), sieve.get(b["clip_id"])
            p_sieve = sigmoid(((sa or 50) - (sb or 50)) / 15) if sa is not None and sb is not None else 0.5
            models = {"lume-bateia-1.2": round(p_sieve, 4)}
            dis = 0.0
            oa, ob = farol.get(a["clip_id"]), farol.get(b["clip_id"])
            if oa is not None and ob is not None:
                p_or = sigmoid((oa - ob) / 15)
                models["lume-farol-2.1"] = round(p_or, 4)
                dis = abs(p_sieve - p_or) * 2
            va, vb = _views(a), _views(b)
            with conn:
                inserted += int(upsert_item(conn, {
                    "item_id": item_id, "task_type": "clip_ab", "source": source,
                    "group_key": "|".join(sorted([a["clip_id"], b["clip_id"]])),
                    "ref": {"clip_a": a["clip_id"], "clip_b": b["clip_id"]}, "content": content,
                    "model": {"p_a": round(p_sieve, 4), "models": models},
                    "uncertainty": round(1 - abs(2 * p_sieve - 1), 4), "disagreement": round(min(1.0, dis), 4),
                    "outcome_status": "known",
                    "outcome": {"winner": "a" if va > vb else "b", "metric": "log1p_views",
                                "log_gap": round(abs(math.log1p(va) - math.log1p(vb)), 3), "bucket": _bucket(a)},
                    "generator": f"judge_pool.clips|summary:{summary_method}",
                }))
            made += 1
        log(f"{source}: {made} pairs")
    conn.close()
    return {"items_inserted": inserted}


def import_clip_scout(path: Path, clip_db: Path = DB_PATH, seed: int | None = None) -> dict[str, Any]:
    rng = random.Random(seed)
    recs = load_jsonl(path)
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    from stylometry import duration_bucket

    for r in recs:
        if r.get("title") and r.get("duration_sec"):
            by_bucket.setdefault(duration_bucket(float(r["duration_sec"])), []).append(r)
    conn = connect_db(clip_db)
    inserted = 0
    with conn:
        for bucket, members in by_bucket.items():
            for x, y in itertools.combinations(members, 2):
                a, b = (x, y) if rng.random() < 0.5 else (y, x)
                content = {s: {"title": clean_title(r["title"]), "summary": extractive_summary(r.get("transcript", "")),
                               "summary_method": "extractive", "duration_sec": r["duration_sec"], "duration_bucket": bucket}
                           for s, r in (("a", a), ("b", b))}
                inserted += int(upsert_item(conn, {
                    "item_id": "cs_" + _h(a.get("candidate_id"), b.get("candidate_id")), "task_type": "clip_ab",
                    "source": "scout_pending", "group_key": "|".join(sorted([str(a.get("candidate_id")), str(b.get("candidate_id"))])),
                    "ref": {"candidate_a": a.get("candidate_id"), "candidate_b": b.get("candidate_id"),
                            "clip_a": a.get("clip_id"), "clip_b": b.get("clip_id")},
                    "content": content, "model": {}, "uncertainty": 0.5, "disagreement": 0.0,
                    "outcome_status": "pending", "generator": "judge_pool.clip_scout",
                }))
    conn.close()
    return {"items_inserted": inserted}


def refresh_outcomes(clip_db: Path = DB_PATH, min_age_h: float = 168.0) -> dict[str, Any]:
    """Grade pending scout pairs once both clips are posted, linked (clip_id) and >= min_age_h old."""
    conn = connect_db(clip_db)
    resolved = 0
    for it in conn.execute("SELECT * FROM judge_items WHERE task_type='clip_ab' AND outcome_status='pending'").fetchall():
        ref = json.loads(it["ref_json"])
        vals = {}
        for side in ("a", "b"):
            cid = ref.get(f"clip_{side}")
            if not cid:
                break
            row = conn.execute("SELECT views, age_hours FROM daily_metrics WHERE clip_id = ? AND age_hours >= ? "
                               "ORDER BY age_hours ASC LIMIT 1", (cid, min_age_h)).fetchone()
            if row is None or row["views"] is None:
                break
            vals[side] = float(row["views"])
        if len(vals) == 2:
            with conn:
                conn.execute("UPDATE judge_items SET outcome_status='known', outcome_json=? WHERE item_id=?",
                             (json.dumps({"winner": "a" if vals["a"] > vals["b"] else "b", "metric": f"log1p_views@{int(min_age_h)}h",
                                          "log_gap": round(abs(math.log1p(vals["a"]) - math.log1p(vals["b"])), 3)}), it["item_id"]))
            resolved += 1
    conn.close()
    return {"resolved": resolved}


def pool_status(clip_db: Path = DB_PATH) -> dict[str, Any]:
    conn = connect_db(clip_db)
    rows = conn.execute("SELECT task_type, source, COUNT(*), SUM(n_judgments=0 AND status='open') FROM judge_items "
                        "GROUP BY task_type, source").fetchall()
    conn.close()
    return {"pool": [{"task_type": r[0], "source": r[1], "total": r[2], "open": r[3]} for r in rows]}


def main() -> int:
    p = argparse.ArgumentParser(description="Prism Judge pool builder (local, zero-cost).")
    p.add_argument("--replies", type=int, default=None, metavar="N", help="Draft replies for N new comments + pair all drafts.")
    p.add_argument("--pairs-per-draft", type=int, default=3)
    p.add_argument("--worth", action="store_true")
    p.add_argument("--clips", type=int, default=None, metavar="N")
    p.add_argument("--summary", choices=["extractive", "llm"], default="extractive")
    p.add_argument("--clip-scout", type=Path, default=None)
    p.add_argument("--refresh-outcomes", action="store_true")
    p.add_argument("--backend", choices=["ollama", "transformers"], default="ollama")
    p.add_argument("--llm", default=None, help="Ollama model or HF model id (default: reply_studio.DEFAULT_LLM).")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--db", type=Path, default=DB_PATH)
    p.add_argument("--comments-db", type=Path, default=COMMENTS_DB_PATH)
    args = p.parse_args()
    out: dict[str, Any] = {}
    if args.replies is not None:
        out["replies"] = build_reply_pairs(args.replies, args.pairs_per_draft, args.llm, None, args.comments_db, args.db,
                                           args.seed, backend=args.backend)
    if args.worth:
        out["worth"] = build_worth_items(args.comments_db, args.db)
    if args.clips is not None:
        out["clips"] = build_clip_pairs(args.clips, args.summary, args.llm, args.db, args.seed)
    if args.clip_scout:
        out["clip_scout"] = import_clip_scout(args.clip_scout, args.db, args.seed)
    if args.refresh_outcomes:
        out["refresh"] = refresh_outcomes(args.db)
    out.update(pool_status(args.db))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
