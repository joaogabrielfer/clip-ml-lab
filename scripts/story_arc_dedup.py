#!/usr/bin/env python3
"""7-Day Story-Arc & Creator Cluster Deduplication for Zero-Leakage Multi-Creator Training.

Prevents story-arc leakage across external/BR-Left corpora when multiple creators react to the same
breaking news event within a 7-day window. Uses Union-Find over:
  - Semantic cosine similarity (`>= cos_threshold`) on frozen embeddings when available, AND/OR
  - Lexical token-shingle Jaccard (`>= jaccard_threshold`) on normalized PT/EN transcript+title text
bounded by a temporal publish window (`<= window_days`).
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import numpy as np

_TOK_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9]{4,}")
_STOP = {
    "para", "como", "mais", "sobre", "isso", "esse", "essa", "este", "esta", "aqui", "onde",
    "quando", "porque", "pelo", "pela", "pelos", "pelas", "muito", "muita", "tudo", "todo",
    "toda", "pode", "fazer", "hoje", "ontem", "agora", "ainda", "depois", "antes", "contra",
    "entre", "sempre", "nunca", "mesmo", "outro", "outra", "gente", "coisa", "você", "voce",
    "eles", "elas", "nosso", "nossa", "that", "this", "with", "from", "have", "they", "what",
    "about", "just", "like", "your", "when", "then", "them", "been", "were", "will", "there",
}


def parse_publish_epoch_days(rec: dict[str, Any]) -> float | None:
    """Extracts approximate publish timestamp in epoch days (UTC) from any clip record schema."""
    candidates = [
        rec.get("published_at"),
        rec.get("upload_date"),
        (rec.get("source") or {}).get("published_at"),
        (rec.get("latest_metrics") or {}).get("observed_at_utc"),
    ]
    for raw in candidates:
        if not raw:
            continue
        s = str(raw).strip()
        if len(s) == 8 and s.isdigit():
            try:
                dt = datetime.strptime(s, "%Y%m%d").replace(tzinfo=timezone.utc)
                return dt.timestamp() / 86400.0
            except ValueError:
                continue
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp() / 86400.0
        except ValueError:
            continue
    return None


def _content_shingles(rec: dict[str, Any]) -> set[str]:
    txt = rec.get("text") or {}
    raw = f"{txt.get('title') or ''} {str(txt.get('transcript') or '')[:600]}".lower()
    toks = [t for t in _TOK_RE.findall(raw) if t not in _STOP]
    shingles = set(toks)
    for i in range(len(toks) - 1):
        shingles.add(f"{toks[i]}_{toks[i + 1]}")
    return shingles


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def assign_story_arc_clusters(
    records: list[dict[str, Any]],
    *,
    embeddings: np.ndarray | None = None,
    window_days: float = 7.0,
    cos_threshold: float = 0.82,
    jaccard_threshold: float = 0.42,
    undated_cos_threshold: float = 0.89,
    undated_jaccard_threshold: float = 0.55,
) -> tuple[list[str], dict[str, Any]]:
    """Assigns 7-day story-arc cluster IDs across creators using semantic cosine + lexical Jaccard."""
    n = len(records)
    if n == 0:
        return [], {"n_clips": 0, "n_clusters": 0, "n_multi_clip_arcs": 0, "n_multi_creator_arcs": 0, "max_cluster_size": 0}

    days = [parse_publish_epoch_days(r) for r in records]
    shingles = [_content_shingles(r) for r in records]
    uf = _UnionFind(n)

    # Mean-center embeddings to remove LLM representation anisotropy before computing cosine similarity
    cos_mat: np.ndarray | None = None
    if embeddings is not None and len(embeddings) == n:
        emb = np.asarray(embeddings, dtype=np.float32)
        emb = emb - emb.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb_n = emb / np.where(norms < 1e-8, 1.0, norms)
        cos_mat = emb_n @ emb_n.T

    # Build inverted token index for fast candidate lexical neighbors
    inv: dict[str, list[int]] = defaultdict(list)
    for i, sh in enumerate(shingles):
        for tok in sh:
            if "_" not in tok:  # unigrams only in inverted index
                inv[tok].append(i)

    # 1. Semantic centered-cosine links (guarded by minimum lexical overlap so unrelated clips never chain!)
    if cos_mat is not None:
        sem_thr = min(cos_threshold, 0.72)
        hi_i, hi_j = np.where(np.triu(cos_mat, k=1) >= sem_thr)
        for i_val, j_val in zip(hi_i.tolist(), hi_j.tolist()):
            c = float(cos_mat[i_val, j_val])
            di, dj = days[i_val], days[j_val]
            jac = _jaccard(shingles[i_val], shingles[j_val])
            if di is not None and dj is not None:
                if abs(di - dj) <= window_days and ((c >= cos_threshold and jac >= 0.12) or (c >= 0.90)):
                    uf.union(i_val, j_val)
            elif (c >= undated_cos_threshold and jac >= 0.18) or c >= 0.94:
                uf.union(i_val, j_val)

    # 2. Lexical Jaccard links via inverted index (catches exact quotes/stories even without embeddings)
    checked_pairs: set[tuple[int, int]] = set()
    for idxs in inv.values():
        if len(idxs) < 2 or len(idxs) > 120:
            continue
        for pos_a in range(len(idxs)):
            ia = idxs[pos_a]
            for pos_b in range(pos_a + 1, len(idxs)):
                ib = idxs[pos_b]
                pair = (ia, ib) if ia < ib else (ib, ia)
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                di, dj = days[ia], days[ib]
                if di is not None and dj is not None:
                    if abs(di - dj) > window_days:
                        continue
                    if _jaccard(shingles[ia], shingles[ib]) >= jaccard_threshold:
                        uf.union(ia, ib)
                else:
                    if _jaccard(shingles[ia], shingles[ib]) >= undated_jaccard_threshold:
                        uf.union(ia, ib)

    # Canonical cluster IDs + diagnostics
    root_to_members: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        root_to_members[uf.find(i)].append(i)

    root_to_id = {root: f"arc_{k:04d}" for k, root in enumerate(sorted(root_to_members.keys()))}
    cluster_ids = [root_to_id[uf.find(i)] for i in range(n)]

    n_multi = 0
    n_multi_creator = 0
    max_sz = 1
    for members in root_to_members.values():
        if len(members) > 1:
            n_multi += 1
            max_sz = max(max_sz, len(members))
            creators = {
                str(records[i].get("_channel") or records[i].get("channel") or records[i].get("channel_id") or records[i].get("account") or "").strip().lower()
                for i in members
            }
            creators.discard("")
            if len(creators) > 1:
                n_multi_creator += 1

    stats = {
        "n_clips": n,
        "n_clusters": len(root_to_members),
        "n_multi_clip_arcs": n_multi,
        "n_multi_creator_arcs": n_multi_creator,
        "max_cluster_size": max_sz,
        "window_days": float(window_days),
        "dedup_compression_ratio": round(len(root_to_members) / max(1, n), 4),
    }
    return cluster_ids, stats


def make_story_arc_and_creator_disjoint_kfolds(
    records: list[dict[str, Any]],
    cluster_ids: list[str],
    *,
    k: int = 5,
    seed: int = 42,
) -> list[tuple[list[int], list[int]]]:
    """Builds K-Fold splits that are SIMULTANEOUSLY creator-disjoint AND 7-day story-arc-disjoint."""
    n = len(records)
    uf = _UnionFind(n)
    by_ch: dict[str, int] = {}
    by_arc: dict[str, int] = {}
    for i, (r, arc) in enumerate(zip(records, cluster_ids)):
        ch = str(r.get("_channel") or r.get("channel") or r.get("channel_id") or r.get("account") or f"ch_{i}").strip().lower()
        if ch in by_ch:
            uf.union(i, by_ch[ch])
        else:
            by_ch[ch] = i
        if arc in by_arc:
            uf.union(i, by_arc[arc])
        else:
            by_arc[arc] = i

    comp_map: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comp_map[uf.find(i)].append(i)

    # Greedy balanced bin-packing of connected components by size (largest-first)
    comps = sorted(comp_map.values(), key=len, reverse=True)
    buckets: list[list[int]] = [[] for _ in range(k)]
    for comp in comps:
        best_b = min(range(k), key=lambda b: len(buckets[b]))
        buckets[best_b].extend(comp)

    folds: list[tuple[list[int], list[int]]] = []
    for f in range(k):
        va = sorted(buckets[f])
        va_set = set(va)
        tr = [i for i in range(n) if i not in va_set]
        folds.append((tr, va))
    return folds
