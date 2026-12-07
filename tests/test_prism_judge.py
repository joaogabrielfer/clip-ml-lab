"""Unit tests for Prism Judge (weighting module, canonicalization, serving, versioning, feedback).

Run: python3 -m unittest discover -s tests -v
All data is synthetic; DBs live in a temp dir.
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import judge_db as jdb  # noqa: E402
import judge_feedback as jfb  # noqa: E402
import judge_weights as jw  # noqa: E402
import telemetry_db as tdb  # noqa: E402

CFG = jw.load_config()
WCFG = CFG["weighting"]


def simulate(acc: float, n: int, seed: int, levels: dict[str, float] | None = None) -> list[dict]:
    rng = random.Random(seed)
    units = []
    for _ in range(n):
        if levels:
            lv = rng.choice(list(levels))
            p = levels[lv]
        else:
            lv, p = "weak", acc
        units.append({"agree": int(rng.random() < p), "level": lv})
    return units


class WeightMath(unittest.TestCase):
    def test_prior_roundtrip(self) -> None:
        for w0 in (0.3, 0.7, 1.0):
            p0 = jw.prior_accuracy(w0, 0.8)
            self.assertAlmostEqual(jw.weight_from_accuracy(p0, 0.8, 1.5), w0, places=6)

    def test_no_evidence_keeps_prior(self) -> None:
        rows = jw.estimate_task([], 0.7, 20, WCFG)
        self.assertEqual(rows[0]["level"], "all")
        self.assertAlmostEqual(rows[0]["weight"], 0.7, places=3)
        self.assertEqual(rows[0]["n"], 0)

    def test_strong_judge_weight_goes_up_weak_goes_down(self) -> None:
        strong = jw.estimate_task(simulate(0.92, 300, 1), 0.3, 20, WCFG)[0]
        weak = jw.estimate_task(simulate(0.51, 300, 2), 1.0, 20, WCFG)[0]
        self.assertGreater(strong["weight"], 1.0)
        self.assertLess(weak["weight"], 0.25)
        self.assertLess(weak["ci_low"], 0.51 + 0.02)

    def test_weight_never_negative_below_chance(self) -> None:
        rows = jw.estimate_task(simulate(0.3, 200, 3), 1.0, 20, WCFG)
        self.assertEqual(rows[0]["weight"], 0.0)

    def test_levels_shrink_and_separate(self) -> None:
        units = simulate(0, 600, 4, levels={"strong": 0.9, "weak": 0.6})
        rows = {r["level"]: r for r in jw.estimate_task(units, 1.0, 20, WCFG)}
        self.assertGreater(rows["strong"]["weight"], rows["weak"]["weight"])
        few = [{"agree": 1, "level": "strong"}] * 2 + simulate(0.6, 200, 5)
        rows2 = {r["level"]: r for r in jw.estimate_task(few, 1.0, 20, WCFG)}
        # two perfect "strong" answers barely move the level away from the task posterior
        self.assertLess(abs(rows2["strong"]["post_mean"] - rows2["all"]["post_mean"]), 0.1)
        self.assertLess(rows2["strong"]["post_mean"], 0.75)  # raw level accuracy is 1.0

    def test_ci_coverage(self) -> None:
        hits = 0
        for s in range(60):
            r = jw.estimate_task(simulate(0.7, 120, 100 + s), 0.7, 20, WCFG)[0]
            hits += int(r["ci_low"] <= 0.7 <= r["ci_high"])
        self.assertGreaterEqual(hits, 51)  # ~95% nominal

    def test_beta_ppf(self) -> None:
        self.assertAlmostEqual(jw.beta_ppf(0.3, 1, 1), 0.3, places=4)
        self.assertAlmostEqual(jw.beta_ppf(0.5, 5, 5), 0.5, places=4)

    def test_balanced_accuracy_defeats_always_no(self) -> None:
        # 80% negatives, judge always says "no": raw accuracy 0.8, balanced 0.5
        units = [{"agree": 1, "level": "no", "outcome_class": 0}] * 80 + [{"agree": 0, "level": "no", "outcome_class": 1}] * 20
        bal = jw.balance_classes(units)
        k = sum(u["w"] * u["agree"] for u in bal)
        n = sum(u["w"] for u in bal)
        self.assertAlmostEqual(k / n, 0.5, places=6)

    def test_latency_and_judgment_weight(self) -> None:
        self.assertEqual(jw.latency_factor(5000, CFG), 1.0)
        self.assertAlmostEqual(jw.latency_factor(0, CFG), CFG["fast_weight_floor"])
        weights = {"reply_ab": {"all": 0.8, "strong": 1.2}}
        j = {"task_type": "reply_ab", "strength": "strong", "latency_ms": 4000, "action": "judged"}
        self.assertAlmostEqual(jw.judgment_weight(j, weights, CFG), 1.2)
        j2 = {**j, "strength": "tie"}
        self.assertAlmostEqual(jw.judgment_weight(j2, weights, CFG), 0.8 * WCFG["unlabelled_level_factor"]["tie"])
        self.assertEqual(jw.judgment_weight({**j, "action": "skip"}, weights, CFG), 0.0)

    def test_mann_whitney(self) -> None:
        self.assertEqual(jw.mann_whitney_auc([1, 2], [0, 0]), 1.0)
        self.assertIsNone(jw.mann_whitney_auc([], [1]))


class Canonical(unittest.TestCase):
    def test_pairwise_mapping_respects_sides(self) -> None:
        c = jdb.canonicalize(CFG, "pairwise5", "1", "a")  # "Muito A" with canonical a on the left
        self.assertEqual((c["choice"], c["strength"], c["pref_a"]), ("a", "strong", 1.0))
        c = jdb.canonicalize(CFG, "pairwise5", "1", "b")  # same key, sides swapped -> prefers canonical b
        self.assertEqual((c["choice"], c["pref_a"]), ("b", -1.0))
        c = jdb.canonicalize(CFG, "pairwise5", "4", "a")
        self.assertEqual((c["choice"], c["strength"], c["pref_a"]), ("b", "weak", -0.5))
        self.assertEqual(jdb.canonicalize(CFG, "pairwise5", "3", "a")["choice"], "tie")
        self.assertEqual(jdb.canonicalize(CFG, "pairwise3", "5", "b")["strength"], "unspecified")

    def test_labels_and_ratings(self) -> None:
        self.assertEqual(jdb.canonicalize(CFG, "ternary", "2", None)["choice"], "maybe")
        r = jdb.canonicalize(CFG, "single5", "4", None, "b")
        self.assertEqual((r["choice"], r["label"]), ("rating:4", 0.75))
        with self.assertRaises(ValueError):
            jdb.canonicalize(CFG, "pairwise5", "9", "a")


class DBFlow(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "clip.db"
        self.conn = tdb.connect_db(self.db)
        rng = random.Random(0)
        with self.conn:
            for i in range(40):
                jdb.upsert_item(self.conn, {
                    "item_id": f"ca_{i}", "task_type": "clip_ab", "source": "public_known", "group_key": f"g{i}",
                    "ref": {}, "content": {"a": {"title": f"A{i}"}, "b": {"title": f"B{i}"}},
                    "model": {"p_a": 0.5}, "uncertainty": rng.random(), "outcome_status": "known",
                    "outcome": {"winner": "a" if i % 2 else "b"},
                })

    def tearDown(self) -> None:
        self.conn.close()
        self.tmp.cleanup()

    def judge_all(self, accuracy: float, seed: int = 1) -> None:
        rng = random.Random(seed)
        clips = jdb.ClipContext(Path(self.tmp.name) / "missing.jsonl")
        cfg = {**CFG, "repeat_rate": 0.0}
        while True:
            env = jdb.next_item(self.conn, cfg, "clip_ab", clips, rng=rng)
            if env is None:
                break
            winner = json.loads(self.conn.execute("SELECT outcome_json FROM judge_items WHERE item_id=?",
                                                  (env["item_id"],)).fetchone()[0])["winner"]
            pick = winner if rng.random() < accuracy else ("b" if winner == "a" else "a")
            key = "2" if pick == env["left_is"] else "4"
            if env["format"] == "pairwise3":
                key = "1" if pick == env["left_is"] else "5"
            jdb.record_judgment(self.conn, cfg, {"item_id": env["item_id"], "format": env["format"], "response": key,
                                                 "left_is": env["left_is"], "latency_ms": 3000})

    def test_versioning_and_learning(self) -> None:
        self.judge_all(1.0)
        res = jw.update_weights(self.conn, CFG, {"worth_labels": {}, "posted_replies": []})
        self.assertTrue(res["written"])
        clip_all = next(r for r in res["tasks"]["clip_ab"] if r["level"] == "all")
        self.assertEqual(clip_all["n"], 40)
        self.assertGreater(clip_all["weight"], 0.3)  # perfect judge -> above the 0.3 prior
        again = jw.update_weights(self.conn, CFG, {"worth_labels": {}, "posted_replies": []})
        self.assertFalse(again["written"])  # same evidence -> no new version
        vid, weights = jw.current_weights(self.conn, CFG)
        self.assertEqual(vid, res["version_id"])
        self.assertIn("weak", weights["clip_ab"])
        rows = jdb.export_rows(self.conn, CFG, "clip_ab")
        self.assertEqual(len(rows), 40)
        self.assertTrue(all(0 <= r["fold"] < 5 and r["weight"] > 0 for r in rows))

    def test_stats_repeat_consistency_and_undo(self) -> None:
        self.judge_all(0.5, seed=3)
        clips = jdb.ClipContext(Path(self.tmp.name) / "missing.jsonl")
        cfg = {**CFG, "repeat_rate": 1.0, "repeat_min_gap": 2}
        env = jdb.next_item(self.conn, cfg, "clip_ab", clips, rng=random.Random(9))
        self.assertTrue(env["is_repeat"])
        orig = self.conn.execute("SELECT * FROM human_judgments WHERE judgment_id=?", (env["repeat_of"],)).fetchone()
        self.assertNotEqual(env["left_is"], orig["left_is"])  # sides swapped
        # answer the same canonical choice again
        same_left = orig["choice"] == env["left_is"]
        res = jdb.record_judgment(self.conn, cfg, {"item_id": env["item_id"], "format": orig["format"],
                                                   "response": "2" if same_left else "4" if orig["format"] == "pairwise5" else ("1" if same_left else "5"),
                                                   "left_is": env["left_is"], "is_repeat": True,
                                                   "repeat_of": env["repeat_of"], "latency_ms": 2500})
        st = jdb.stats(self.conn, CFG)
        t = next(x for x in st["tasks"] if x["task_type"] == "clip_ab")
        self.assertEqual(t["consistency"]["n"], 1)
        self.assertEqual(t["consistency"]["agreement"], 1.0)
        self.assertEqual(t["n_first"], 40)
        jdb.undo_judgment(self.conn, res["judgment_id"])
        t2 = next(x for x in jdb.stats(self.conn, CFG)["tasks"] if x["task_type"] == "clip_ab")
        self.assertEqual(t2["consistency"]["n"], 0)

    def test_actions_validation_and_feedback_block(self) -> None:
        with self.assertRaises(ValueError):
            jdb.record_judgment(self.conn, CFG, {"item_id": "ca_0", "action": "neither_good"})  # not a clip action
        with self.conn:
            jdb.upsert_item(self.conn, {"item_id": "ra_1", "task_type": "reply_ab", "group_key": "c1",
                                        "ref": {"comment_id": "x", "texts": {"a": "x", "b": "y"}}})
        jdb.record_judgment(self.conn, CFG, {"item_id": "ra_1", "action": "neither_good", "format": "pairwise5",
                                             "extra": {"reason_tags": ["robotic", "generic"], "reason_text": "pergunta demais"}})
        jdb.record_judgment(self.conn, CFG, {"item_id": "ra_1", "action": "edit", "format": "pairwise5",
                                             "edited_text": "onde ele fala do aluguel no vídeo?"})
        block, h = jfb.feedback_block(self.conn, CFG, now=datetime.now(timezone.utc), comments_db=None)
        self.assertIn("parece robô", block)
        self.assertIn("pergunta demais", block)
        self.assertIn("aluguel", block)
        self.assertEqual(len(h), 8)

    def test_no_reply_closes_sibling_pairs_and_undo_reopens(self) -> None:
        with self.conn:
            for iid in ("ra_sib1", "ra_sib2", "ra_other"):
                cid = "c_same" if "sib" in iid else "c_diff"
                jdb.upsert_item(self.conn, {"item_id": iid, "task_type": "reply_ab", "group_key": "g1",
                                            "ref": {"comment_id": cid, "texts": {"a": "a", "b": "b"}}})
        res = jdb.record_judgment(self.conn, CFG, {"item_id": "ra_sib1", "action": "no_reply", "format": "pairwise5"})
        statuses = dict(self.conn.execute("SELECT item_id, status FROM judge_items WHERE item_id LIKE 'ra_%'").fetchall())
        self.assertEqual(statuses["ra_sib2"], "closed_no_reply")
        self.assertEqual(statuses["ra_other"], "open")
        jdb.undo_judgment(self.conn, res["judgment_id"])
        statuses2 = dict(self.conn.execute("SELECT item_id, status FROM judge_items WHERE item_id LIKE 'ra_%'").fetchall())
        self.assertEqual(statuses2["ra_sib2"], "open")


if __name__ == "__main__":
    unittest.main()
