#!/usr/bin/env python3
"""Daily reach plan: channel heat, posts to publish today and source limits (`./lume reach`).

Channel heat is how the clips posted in the last 24h are doing for their age. It uses only views
observed before the moment it describes. It is a forecast for the day's clips. It does not rank clips,
and nothing shows yet that holding clips for a better day helps.

The volume test compares 4 and 9 posts a day in randomized blocks of days. The first day of each
block is left out of the analysis, because heat carries over for about a day.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from channels_config import DEFAULT_CHANNEL_ID, channel_rules, load_policy, normalize_channel_id
from telemetry_db import DB_PATH

LOCAL_TZ = timezone(timedelta(hours=-3))
MIN_CURVE_OBS = 30  # observations needed before the age curve is trusted
CURVE_DAYS = 60
MAX_OBS_AGE_H = 30.0
HEAT_WINDOW_H = 24.0
FAROL_ID = "lume-farol-3.1"
HEAT_TEST_DAYS = 20  # on past data, 29% of 4-day windows read below chance and no 20-day window did
HEAT_NOTE = {
    "hot": "Recent clips are ahead of normal. Expect more views than usual today.",
    "normal": "Recent clips are at a normal level.",
    "cold": "Recent clips are behind normal. Expect fewer views than usual today, whatever the clip.",
    "unknown": "Not enough recent snapshots. Run ./lume intraday, then check again.",
}


def _parse(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=LOCAL_TZ)


def _connect(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def load_clips(channel_id: str, db_path: Path = DB_PATH) -> dict[str, dict[str, Any]]:
    """Published clips with every view count and the hour it was observed.

    A clip has one row from packaging and, after the daily import, a second one with its publish time.
    They share the platform ID, so they are read as one clip. Until the import, the publish time comes
    from the age stored with each snapshot.
    """
    conn = _connect(db_path)
    try:
        clips: dict[str, dict[str, Any]] = {}
        owner: dict[str, str] = {}
        for cid, remote, raw in conn.execute("SELECT clip_id, remote_id, published_at FROM clips WHERE channel_id = ?", (channel_id,)):
            owner[cid] = str(remote or cid)
            clip = clips.setdefault(owner[cid], {"ids": [], "published": None, "obs": set()})
            clip["ids"].append(cid)
            if pub := _parse(raw):
                clip["published"] = pub.timestamp() / 3600.0
        implied: dict[str, float] = {}
        for table in ("daily_metrics", "intraday_metrics"):
            for cid, raw, age, views in conn.execute(f"SELECT clip_id, observed_at_utc, age_hours, views FROM {table} WHERE views IS NOT NULL"):
                seen = _parse(raw)
                if cid in owner and seen:
                    hour = seen.timestamp() / 3600.0
                    clips[owner[cid]]["obs"].add((hour, float(np.log1p(views))))
                    if table == "intraday_metrics" and age is not None:
                        implied[owner[cid]] = hour - float(age)
    finally:
        conn.close()
    out = {}
    for key, clip in clips.items():
        published = clip["published"] if clip["published"] is not None else implied.get(key)
        if published is not None:
            day = datetime.fromtimestamp(published * 3600.0, LOCAL_TZ).date()
            out[key] = {"ids": clip["ids"], "published": published, "day": day, "obs": sorted(clip["obs"])}
    return out


class HeatModel:
    def __init__(self, clips: dict[str, dict[str, Any]]) -> None:
        rows = [(t, t - c["published"], v, i) for i, c in enumerate(clips.values()) for t, v in c["obs"] if 1.0 <= t - c["published"] <= MAX_OBS_AGE_H]
        rows.sort()
        arr = np.array(rows, dtype=float).reshape(-1, 4)
        self.seen, self.log_age, self.views, self.owner = arr[:, 0], np.log(np.maximum(arr[:, 1], 1.0)), arr[:, 2], arr[:, 3].astype(int)
        self.published = np.array([c["published"] for c in clips.values()], dtype=float)

    def at(self, now_h: float, exclude: int | None = None) -> dict[str, Any] | None:
        """Mean age-adjusted log views of clips posted in the 24h before `now_h`."""
        past = (self.seen <= now_h) & (self.seen > now_h - 24.0 * CURVE_DAYS)
        if past.sum() < MIN_CURVE_OBS:
            return None
        slope, base = np.polyfit(self.log_age[past], self.views[past], 1)
        residuals, last_seen = [], 0.0
        for i in np.where((self.published < now_h) & (self.published >= now_h - HEAT_WINDOW_H))[0]:
            mine = np.where(past & (self.owner == i))[0]
            if i != exclude and len(mine):
                residuals.append(self.views[mine[-1]] - (base + slope * self.log_age[mine[-1]]))
                last_seen = max(last_seen, self.seen[mine[-1]])
        if not residuals:
            return None
        return {"heat": float(np.mean(residuals)), "n_clips": len(residuals), "snapshot_age_hours": round(now_h - last_seen, 1)}

    def history(self, now_h: float) -> np.ndarray:
        """Heat at each posting time of the last 60 days: the scale for hot and cold."""
        times = self.published[(self.published <= now_h) & (self.published > now_h - 24.0 * CURVE_DAYS)]
        return np.array([h["heat"] for t in times if (h := self.at(float(t)))])


def channel_heat(channel_id: str, now: datetime | None = None, db_path: Path = DB_PATH) -> dict[str, Any]:
    now_h = (now or datetime.now(timezone.utc)).timestamp() / 3600.0
    model = HeatModel(load_clips(channel_id, db_path))
    current, past = model.at(now_h), model.history(now_h)
    if current is None or len(past) < MIN_CURVE_OBS:
        return {"level": "unknown", "advice": HEAT_NOTE["unknown"]}
    low, high = np.quantile(past, [1 / 3, 2 / 3])
    level = "hot" if current["heat"] > high else "cold" if current["heat"] <= low else "normal"
    return {
        "level": level,
        "views_vs_normal": f"{np.exp(current['heat']):.1f}x",
        "percentile": round(float((past < current["heat"]).mean() * 100)),
        "n_clips": current["n_clips"],
        "snapshot_age_hours": current["snapshot_age_hours"],
        "advice": HEAT_NOTE[level],
    }


def volume_arm(test: dict[str, Any] | None, day: date) -> dict[str, Any] | None:
    """Arm for a calendar day. Blocks come in pairs, one per arm, in a random but fixed order."""
    if not test:
        return None
    offset = (day - date.fromisoformat(test["start"])).days
    block, day_in_block = divmod(offset, int(test["block_days"]))
    if offset < 0 or block >= int(test["n_blocks"]):
        return None
    flip = hashlib.sha256(f"{test['id']}:{block // 2}".encode()).digest()[0] % 2
    return {"posts": int(test["arms"][(block + flip) % 2]), "block": block, "washout_day": day_in_block == 0}


def daily_plan(channel_id: str, now: datetime | None = None, db_path: Path = DB_PATH) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    rules, policy = channel_rules(channel_id), load_policy()
    today, ceiling, test = now.astimezone(LOCAL_TZ).date(), int(policy.get("daily_clip_ceiling", 9)), rules.get("volume_test")
    arms = {today + timedelta(days=k): volume_arm(test, today + timedelta(days=k)) for k in range(4)}
    out: dict[str, Any] = {
        "channel_id": channel_id,
        "posts_by_day": {d.isoformat(): arm["posts"] for d, arm in arms.items() if arm},
        "max_posts_per_day": ceiling,
        "volume_test_running": arms[today] is not None,
        "min_ge60_share": float(policy.get("min_ge60_share", 0.0)),
        "heat": channel_heat(channel_id, now, db_path),
        "rules": [f"On dates without an exact number, post at most {ceiling} clips. Fewer is fine when there are not enough strong clips.", "On every day, take the clips with the highest Farol scores.", "Channel heat is information only. Do not move or hold clips because of it."],
    }
    if out["posts_by_day"]:
        out["rules"].insert(0, "On the dates in posts_by_day, post exactly that number, counting clips scheduled the day before.")
    if out["min_ge60_share"] <= 0:
        out["rules"].append("There is no 60-second target. Use the length the story needs.")
    if share := rules.get("own_channel_max_share"):
        out["max_own_channel_clips_per_day"] = max(1, int(ceiling * share))
        out["rules"].append("Prefer guest episodes over the speaker's own channel.")
    if cap := rules.get("proven_episode_clip_cap"):
        out["rules"].append(f"Keep cutting an episode that already has a clip above {rules['proven_episode_min_views']} views, up to {cap} clips.")
    return out


def _pair_accuracy(score: np.ndarray, y: np.ndarray) -> float:
    wins = (y[:, None] - y[None]) > 0.35
    diff = score[:, None] - score[None]
    return float((np.where(diff > 0, 1.0, np.where(diff == 0, 0.5, 0.0)))[wins].mean()) if wins.any() else float("nan")


def _mature(clips: dict[str, dict[str, Any]], since: date, db_path: Path) -> list[dict[str, Any]]:
    """Clips with a 24h result and a Farol score logged before posting."""
    conn = _connect(db_path)
    try:
        preds: dict[str, list[tuple[float, float]]] = {}
        for cid, at, score in conn.execute("SELECT clip_id, predicted_at_utc, predicted_score_0_100 FROM predictions WHERE model_version = ?", (FAROL_ID,)):
            if (when := _parse(at)) and score is not None:
                preds.setdefault(cid, []).append((when.timestamp() / 3600.0, float(score)))
    finally:
        conn.close()
    rows = []
    for i, c in enumerate(clips.values()):
        done = [v for t, v in c["obs"] if t - c["published"] >= 24.0]
        before = [p for p in sorted(p for cid in c["ids"] for p in preds.get(cid, [])) if p[0] <= c["published"]]
        if c["day"] >= since and done:
            rows.append({"i": i, "day": c["day"], "published": c["published"], "y": done[0], "farol": before[-1][1] if before else None})
    return rows


def evaluate_heat(channel_id: str, since: date, db_path: Path = DB_PATH, n_boot: int = 2000) -> dict[str, Any]:
    """Registered test: does heat plus Farol order new clips better than Farol alone?"""
    clips = load_clips(channel_id, db_path)
    model = HeatModel(clips)
    rows = [{**r, "heat": h["heat"]} for r in _mature(clips, since, db_path) if r["farol"] is not None and (h := model.at(r["published"], exclude=r["i"]))]
    days = sorted({r["day"] for r in rows})
    out: dict[str, Any] = {"since": since.isoformat(), "n_clips": len(rows), "n_days": len(days), "days_needed": HEAT_TEST_DAYS}
    if len(days) < HEAT_TEST_DAYS:
        return {**out, "status": "collecting"}
    y, farol, heat = (np.array([r[k] for r in rows], dtype=float) for k in ("y", "farol", "heat"))
    both = (farol - farol.mean()) / farol.std() + (heat - heat.mean()) / heat.std()
    by_day = [np.array([k for k, r in enumerate(rows) if r["day"] == d]) for d in days]
    rng, gains = np.random.default_rng(0), []
    for _ in range(n_boot):
        ix = np.concatenate([by_day[k] for k in rng.integers(0, len(days), len(days))])
        gains.append(_pair_accuracy(both[ix], y[ix]) - _pair_accuracy(farol[ix], y[ix]))
    low, high = np.nanpercentile(gains, [2.5, 97.5])
    return {
        **out,
        "farol_pair_accuracy": round(_pair_accuracy(farol, y) * 100, 1),
        "farol_plus_heat_pair_accuracy": round(_pair_accuracy(both, y) * 100, 1),
        "gain_ci95_pp": [round(low * 100, 1), round(high * 100, 1)],
        "status": "confirmed" if low > 0 else "not_confirmed",
    }


def evaluate_volume(channel_id: str, db_path: Path = DB_PATH) -> dict[str, Any]:
    """Registered test: do the 4 best clips of a day get more views when only 4 are posted?"""
    test = channel_rules(channel_id).get("volume_test")
    if not test:
        return {"status": "no_test"}
    by_day: dict[date, list[dict[str, Any]]] = {}
    for r in _mature(load_clips(channel_id, db_path), date.fromisoformat(test["start"]), db_path):
        by_day.setdefault(r["day"], []).append(r)
    top_n = min(test["arms"])
    blocks: dict[int, dict[str, Any]] = {}
    off_plan = []
    for d, rows in sorted(by_day.items()):
        arm = volume_arm(test, d)
        if not arm or arm["washout_day"]:
            continue
        if abs(len(rows) - arm["posts"]) > 1:
            off_plan.append({"day": d.isoformat(), "planned": arm["posts"], "posted": len(rows)})
        best = sorted(rows, key=lambda r: -(r["farol"] if r["farol"] is not None else -1.0))[:top_n]
        b = blocks.setdefault(arm["block"], {"posts": arm["posts"], "top": [], "total": []})
        b["top"].append(np.mean([r["y"] for r in best]))
        b["total"].append(np.log1p(sum(np.expm1(r["y"]) for r in rows)))
    pairs = [(blocks[k], blocks[k + 1]) for k in range(0, int(test["n_blocks"]), 2) if k in blocks and k + 1 in blocks]
    out: dict[str, Any] = {"test": test["id"], "pairs_done": len(pairs), "pairs_planned": int(test["n_blocks"]) // 2, "off_plan_days": off_plan}
    if not pairs:
        return {**out, "status": "collecting"}

    def effect(key: str) -> np.ndarray:
        return np.array([(np.mean(a[key]) - np.mean(b[key])) * (1 if a["posts"] == top_n else -1) for a, b in pairs])

    top, total = effect("top"), effect("total")
    signs = np.array(np.meshgrid(*[[1, -1]] * len(pairs))).reshape(len(pairs), -1)
    return {
        **out,
        "top_clips_views_ratio_low_vs_high": round(float(np.exp(top.mean())), 2),
        "day_total_views_ratio_low_vs_high": round(float(np.exp(total.mean())), 2),
        "randomization_p_top_clips": round(float((np.abs((signs * top[:, None]).mean(0)) >= abs(top.mean()) - 1e-12).mean()), 3),
        "status": "done" if len(pairs) == out["pairs_planned"] else "collecting",
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--channel", default=DEFAULT_CHANNEL_ID)
    p.add_argument("--evaluate", choices=["heat", "volume"], help="Read out a registered test instead of today's plan")
    p.add_argument("--since", type=date.fromisoformat, default=date(2026, 12, 22), help="First publication date for --evaluate heat")
    args = p.parse_args()
    cid = normalize_channel_id(args.channel)
    out = {"heat": lambda: evaluate_heat(cid, args.since), "volume": lambda: evaluate_volume(cid)}.get(args.evaluate, lambda: daily_plan(cid))()
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
