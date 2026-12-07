"""Unit tests for Prism Reply (comments DB, experiment, intraday snapshots, gates, harvester).

Run: python3 -m unittest discover -s tests -v
All data is synthetic; DBs live in a temp dir; network / LLM calls are mocked.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_comments  # noqa: E402
import comments_db as cdb  # noqa: E402
import harvest_external_comments as hec  # noqa: E402
import reply_studio as rs  # noqa: E402
import reply_target as rt  # noqa: E402
import train_reply_target as trt  # noqa: E402
import telemetry_db as tdb  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "synthetic_own_comments.jsonl"
TRANSCRIPT = (  # synthetic clip transcript written for tests
    "Quando a saúde pública fica sem verba, abre espaço para a saúde privada crescer. "
    "E aí aparecem no Brasil os planos de saúde populares, mais baratos e com menos cobertura. "
    "A fila do SUS vira argumento pra vender plano."
)
TITLE = "quem ganha com a fila do SUS?"  # synthetic
T_NOW = datetime(2026, 12, 5, 13, 0, tzinfo=timezone.utc)


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.cdb_path = d / "comments.db"
        self.vdb_path = d / "clip.db"
        for i, (pub_h, dur) in enumerate([(30, 75.0), (50, 40.0)], 1):
            tdb.link_post(clip_id=f"syn_clip_{i}", remote_id=f"900000000000000000{i}", title=f"clip sintético {i}",
                          duration_sec=dur, db_path=self.vdb_path)
            conn = tdb.connect_db(self.vdb_path)
            with conn:
                conn.execute("UPDATE clips SET published_at = ? WHERE clip_id = ?",
                             (cdb.iso(T_NOW - timedelta(hours=pub_h)), f"syn_clip_{i}"))
            conn.close()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def import_fixture(self) -> dict:
        return cdb.import_own_comments([FIXTURE], self.cdb_path, self.vdb_path)


class TestImportAndTriage(Base):
    def test_import_idempotent_and_mapped(self):
        s1 = self.import_fixture()
        self.assertEqual(s1["rows_seen"], 9)
        self.assertEqual(s1["inserted"], 9)
        self.assertEqual(s1["unmapped_remote_ids"], 1)  # ...003 is not linked in clips
        s2 = self.import_fixture()
        self.assertEqual(s2["inserted"], 0)
        self.assertEqual(s2["updated"], 9)
        self.assertEqual(s2["comments_total_own"], 9)
        conn = cdb.connect(self.cdb_path)
        r = conn.execute("SELECT * FROM comments WHERE comment_id='syn-c1'").fetchone()
        self.assertEqual(r["clip_id"], "syn_clip_1")
        self.assertEqual(r["category"], "criticism")
        self.assertEqual(r["commented_at_is_approx"], 1)
        self.assertEqual(r["commented_at_utc"], cdb.iso(T_NOW - timedelta(hours=2)))
        self.assertEqual(r["reply_count"], 2)
        # parent_text resolution links the creator reply to its parent thread
        linked = conn.execute("SELECT parent_comment_id FROM comments WHERE text='esse trecho rendeu'").fetchone()
        self.assertEqual(linked[0], "syn-c7")
        self.assertEqual(conn.execute("SELECT likes FROM comments WHERE comment_id='syn-c7'").fetchone()[0], 1200)
        conn.close()

    def test_classifier(self):
        cases = {
            "onde ele fala isso?": "question",
            "qual o nome do livro": "question",
            "ah mas ele esqueceu da inflação": "criticism",
            "kkkkkkk": "humor",
            "falou tudo 👏": "praise",
            ".": "noise",
            "up": "noise",
            "😂😂": "noise",
            "isso vale pra todo mundo": "opinion",
        }
        for text, cat in cases.items():
            self.assertEqual(cdb.classify_comment(text)["category"], cat, text)
        self.assertTrue(cdb.classify_comment("seu idiota")["is_toxic"])
        self.assertFalse(cdb.classify_comment("qual o nome do livro")["is_toxic"])

    def test_relative_time_parsing(self):
        base = T_NOW
        self.assertEqual(cdb.resolve_commented_at({"commented_at_relative": "há 3 dias"}, base)[0],
                         cdb.iso(base - timedelta(days=3)))
        self.assertEqual(cdb.resolve_commented_at({"commented_at_relative": "45m"}, base)[0],
                         cdb.iso(base - timedelta(minutes=45)))
        exact, approx = cdb.resolve_commented_at({"commented_at_utc": "2026-12-01T10:00:00Z"}, base)
        self.assertEqual((exact, approx), ("2026-12-01T10:00:00+00:00", 0))
        self.assertIsNotNone(cdb.resolve_commented_at({"commented_at_relative": "28-11"}, base)[0])


class TestExperimentAndCaps(Base):
    def test_block_randomization_balanced_and_deterministic(self):
        for k in range(20):
            seq = cdb.block_sequence("A|ge60", k, 4, 1)
            self.assertEqual(Counter(seq)["control_holdout"], 1)
            self.assertEqual(seq, cdb.block_sequence("A|ge60", k, 4, 1))

    def test_assignment_immutable_and_control_blocks_reply(self):
        a1 = cdb.assign_clip("syn_clip_1", self.cdb_path, self.vdb_path, now=T_NOW)
        a2 = cdb.assign_clip("syn_clip_1", self.cdb_path, self.vdb_path, now=T_NOW + timedelta(hours=1))
        self.assertTrue(a1["newly_assigned"])
        self.assertFalse(a2["newly_assigned"])
        self.assertEqual(a1["treatment_group"], a2["treatment_group"])
        self.assertEqual(a1["stratum"], "U|ge60")
        conn = cdb.connect(self.cdb_path)
        with conn:
            conn.execute("UPDATE comment_experiments SET treatment_group='control_holdout' WHERE clip_id='syn_clip_1'")
        conn.close()
        res = cdb.log_reply(clip_id="syn_clip_1", reply_text="onde ele fala isso no vídeo?", fetch_t0=False,
                            force_caps=True, db_path=self.cdb_path, clip_db_path=self.vdb_path, now=T_NOW)
        self.assertFalse(res["logged"])
        self.assertIn("control_holdout", res["error"])

    def test_caps_daily_video_thread(self):
        self.import_fixture()
        conn = cdb.connect(self.cdb_path)
        with conn:
            conn.execute("INSERT INTO comment_experiments (clip_id, assigned_at_utc, treatment_group) VALUES ('syn_clip_1', ?, 'treated')",
                         (cdb.iso(T_NOW),))
        conn.close()
        # syn-c1 thread already has a creator reply in the fixture
        conn = cdb.connect(self.cdb_path)
        st = cdb.cap_status(conn, "syn_clip_1", "syn-c1", T_NOW)
        self.assertIn("thread_already_has_creator_reply", st["reasons"])
        st = cdb.cap_status(conn, "syn_clip_1", "syn-c4", T_NOW)
        self.assertTrue(st["allowed"], st)
        conn.close()
        ok = cdb.log_reply(clip_id="syn_clip_1", target_comment_id="syn-c4", reply_text="tá na descrição, achou lá?",
                           t0_override={"views": 1000, "comments": 10, "likes": 50}, fetch_t0=False,
                           db_path=self.cdb_path, clip_db_path=self.vdb_path, now=T_NOW)
        self.assertTrue(ok["logged"], ok)
        self.assertEqual(ok["reply"]["experiment_group"], "treated")
        again = cdb.log_reply(clip_id="syn_clip_1", target_comment_id="syn-c4", reply_text="outra resposta qualquer",
                              fetch_t0=False, db_path=self.cdb_path, clip_db_path=self.vdb_path, now=T_NOW)
        self.assertFalse(again["logged"])
        self.assertIn("thread_already_replied", again["caps"]["reasons"])
        conn = cdb.connect(self.cdb_path)
        st = cdb.cap_status(conn, "syn_clip_1", None, T_NOW, daily_cap=1)
        self.assertIn("daily_cap_reached:1/1", st["reasons"])
        conn.close()


class TestIntradayAndOutcomes(Base):
    def _fetcher(self, views: int, comments: int):
        return lambda: {
            "9000000000000000001": {"remote_id": "9000000000000000001", "views": views, "likes": views // 10,
                                    "comments": comments, "shares": 1, "published_at_utc": None},
            "9000000000000000099": {"remote_id": "9000000000000000099", "views": 5, "likes": 0, "comments": 0,
                                    "shares": 0, "published_at_utc": cdb.iso(T_NOW - timedelta(days=30))},
        }

    def test_slots(self):
        # 13:00 UTC = 10:00 Recife -> slot 10; 12:59 UTC = 09:59 -> previous day's 21:00 slot
        self.assertEqual(tdb.current_slot(T_NOW), ("2026-12-05@10", "10:00"))
        self.assertEqual(tdb.current_slot(T_NOW - timedelta(minutes=1))[0], "2026-12-04@21")
        self.assertEqual(tdb.current_slot(T_NOW + timedelta(hours=11))[0], "2026-12-05@21")

    def test_idempotent_slot_and_old_clip_skip(self):
        r1 = tdb.intraday_snapshot(self.vdb_path, self.cdb_path, now=T_NOW, fetcher=self._fetcher(1000, 10))
        self.assertEqual(r1["status"], "captured")
        self.assertEqual(r1["captured"], 1)
        self.assertEqual(r1["skipped_older_than_max_age"], 1)
        r2 = tdb.intraday_snapshot(self.vdb_path, self.cdb_path, now=T_NOW + timedelta(hours=2),
                                   fetcher=self._fetcher(1500, 12))
        self.assertEqual(r2["status"], "already_captured")
        conn = sqlite3.connect(self.vdb_path)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM intraday_metrics").fetchone()[0], 1)
        conn.close()

    def test_reply_and_experiment_checkpoints_interpolated(self):
        conn = cdb.connect(self.cdb_path)
        with conn:
            conn.execute(
                "INSERT INTO comment_experiments (clip_id, assigned_at_utc, treatment_group, views_at_assignment, "
                "comments_at_assignment) VALUES ('syn_clip_1', ?, 'treated', 1000, 10)", (cdb.iso(T_NOW),))
        conn.close()
        cdb.log_reply(clip_id="syn_clip_1", reply_text="onde ele fala isso no vídeo?",
                      t0_override={"views": 1000, "comments": 10, "likes": 100}, fetch_t0=False, force_caps=True,
                      db_path=self.cdb_path, clip_db_path=self.vdb_path, now=T_NOW)
        tdb.intraday_snapshot(self.vdb_path, self.cdb_path, now=T_NOW, fetcher=self._fetcher(1000, 10))
        # slot 16:00 missed; next snapshot at 21:00 Recife (= T0 + 11h)
        r = tdb.intraday_snapshot(self.vdb_path, self.cdb_path, now=T_NOW + timedelta(hours=11),
                                  fetcher=self._fetcher(2100, 21))
        self.assertEqual(r["reply_outcomes"]["reply_checkpoints_locked"], 1)
        conn = cdb.connect(self.cdb_path)
        o = conn.execute("SELECT * FROM reply_outcomes WHERE horizon_h = 6").fetchone()
        self.assertEqual(o["method"], "interpolated")
        self.assertEqual(o["video_views_delta"], 600)  # 1000 + 6/11 * 1100
        self.assertEqual(o["video_comments_delta"], 6)
        e = conn.execute("SELECT * FROM experiment_outcomes WHERE horizon_h = 6").fetchone()
        self.assertEqual(e["views_delta"], 600)
        w = conn.execute("SELECT video_views_delta_6h, video_views_delta_24h FROM v_our_replies_wide").fetchone()
        self.assertEqual((w[0], w[1]), (600, None))
        conn.close()
        # 24h checkpoint must wait for an observation at/after T0+24h
        later = cdb.update_outcomes(self.cdb_path, self.vdb_path, now=T_NOW + timedelta(hours=30))
        self.assertEqual(later["reply_checkpoints_locked"], 0)

    def test_link_post_rekeys_placeholder(self):
        f = lambda: {"9000000000000000077": {"remote_id": "9000000000000000077", "views": 50, "likes": 1,  # noqa: E731
                                             "comments": 0, "shares": 0,
                                             "published_at_utc": cdb.iso(T_NOW - timedelta(hours=3))}}
        tdb.intraday_snapshot(self.vdb_path, self.cdb_path, now=T_NOW, fetcher=f)
        tdb.link_post(clip_id="syn_clip_77", remote_id="9000000000000000077", db_path=self.vdb_path)
        conn = sqlite3.connect(self.vdb_path)
        self.assertEqual(conn.execute("SELECT clip_id FROM intraday_metrics").fetchone()[0], "syn_clip_77")
        conn.close()

    def test_merge_intraday(self):
        other = Path(self.tmp.name) / "other.db"
        tdb.link_post(clip_id="syn_clip_1", remote_id="9000000000000000001", db_path=other)
        oc = tdb.connect_db(other)
        with oc:
            oc.execute("UPDATE clips SET published_at = ?", (cdb.iso(T_NOW - timedelta(hours=30)),))
        oc.close()
        tdb.intraday_snapshot(other, self.cdb_path, now=T_NOW, fetcher=self._fetcher(1000, 10))
        tdb.intraday_snapshot(self.vdb_path, self.cdb_path, now=T_NOW + timedelta(hours=4),
                              fetcher=self._fetcher(1200, 11))
        res = tdb.merge_intraday_from(other, self.vdb_path)
        self.assertEqual(res["rows_added"], 0)  # same (clip, slot) -> ignored, no duplicates
        tdb.intraday_snapshot(other, self.cdb_path, now=T_NOW + timedelta(hours=8), fetcher=self._fetcher(1500, 12))
        self.assertEqual(tdb.merge_intraday_from(other, self.vdb_path)["rows_added"], 1)


class TestLiftAndLabels(Base):
    def test_lift_report_and_treatment_labels(self):
        conn = cdb.connect(self.cdb_path)
        with conn:
            for i in range(12):
                grp = "treated" if i % 2 == 0 else "control_holdout"
                conn.execute("INSERT INTO comment_experiments (clip_id, assigned_at_utc, treatment_group, n_replies) "
                             "VALUES (?, ?, ?, ?)", (f"x{i}", cdb.iso(T_NOW), grp, 1 if grp == "treated" else 0))
                g = 0.30 if grp == "treated" else 0.10
                conn.execute("INSERT INTO experiment_outcomes (clip_id, horizon_h, log_views_growth, log_comments_growth) "
                             "VALUES (?, 24, ?, ?)", (f"x{i}", g + 0.001 * i, g))
        conn.close()
        rep = cdb.lift_report(self.cdb_path, self.vdb_path)
        itt = rep["horizons"]["24h"]["log_views_growth_itt"]
        self.assertAlmostEqual(itt["tau_hat"], 0.199, places=3)
        self.assertLess(itt["ci95"][0], itt["tau_hat"])
        self.assertEqual(rep["horizons"]["6h"]["log_views_growth_itt"]["status"], "insufficient_n")
        labels = cdb.treatment_labels(self.cdb_path, self.vdb_path)
        self.assertEqual(labels["x0"]["status"], "treated")
        self.assertEqual(labels["x1"]["status"], "control_holdout")
        self.assertEqual(labels["syn_clip_1"]["status"], "none")
        self.assertTrue(cdb.pair_allowed("none", "control_holdout"))
        self.assertFalse(cdb.pair_allowed("treated", "none"))
        self.assertTrue(cdb.pair_allowed("treated", "treated"))
        self.assertAlmostEqual(cdb.deconfound_log_target(5.0, "treated", 0.2), 4.8)
        self.assertEqual(cdb.deconfound_log_target(5.0, "control_holdout", 0.2), 5.0)

    def test_historical_creator_replies_marked(self):
        self.import_fixture()
        labels = cdb.treatment_labels(self.cdb_path, self.vdb_path)
        self.assertEqual(labels["syn_clip_1"]["status"], "replied_outside_experiment")


class TestGatesAndGeneration(unittest.TestCase):
    COMMENT = "ah mas o cara acha que todo plano de saúde é ruim"

    def gate(self, text, style="concrete_question", cat="criticism", recent=None):
        return rs.gate_reply(rs.naturalize(text, TRANSCRIPT), style, TRANSCRIPT, TITLE,
                             self.COMMENT, cat, recent)

    def test_good_replies_pass(self):
        self.assertEqual(self.gate("onde ele fala que todo plano é ruim?"), (True, []))
        self.assertEqual(self.gate("ele fala dos planos populares com menos cobertura, não de todo plano",
                                   style="clip_detail_hook"), (True, []))
        # Natural conversational light_banter is allowed without being strangled by the clip word whitelist
        self.assertEqual(self.gate("essa pergunta aí é armadilha kkk", style="light_banter", cat="humor"), (True, []))

    def test_rejections(self):
        bad = {
            "Ótimo ponto! Vale lembrar que ele critica o sistema.": "ai_cliche",
            "ele critica — e muito — os planos?": None,  # dashes are naturalized, so this one may pass
            "eu disse no vídeo que não é bem assim?": "persona_speaks_as_speaker",
            "vai estudar antes de comentar, onde ele fala isso?": "aggressive_or_lecturing",
            "kkkkk onde ele fala que todo plano é ruim?": "mocking_laughter_on_criticism",
            "ele citou 47% dos planos, viu onde?": "invented_number",
            "o Haddad falou disso também, viu?": "name_not_in_clip",
            "olha aos 0:35, viu essa parte?": "timecode_unverifiable",
            "ok?": "too_short",
            "kkkkkkkkkkkkkkkkkkkkkkkk": "char_spam",
            "ahaha ahahah que isso, onde ele fala?": "laughter_spam",
            "você tem razão, onde ele fala que todo plano é ruim?": "concedes_criticism_premise",
            "ele fala dos planos de saúde 'golpes": "unbalanced_quote",
            "ele chama os planos de golpe, viu essa parte?": "attributed_claim_not_in_transcript",
            "ele cita 'planos milagrosos' no final, viu?": "quote_not_in_transcript",
            "a" * 150 + "?": "too_long",
            "ele acha que todo plano de saúde é ruim?": "parrots_comment",
            "onde ele fala isso no vídeo?": "generic_template",
            "qual parte do vídeo você acha que faltou?": "generic_template",
            "ele ficava meio tolo tentando explicar isso?": "insults_speaker",
        }
        for text, reason in bad.items():
            ok, reasons = self.gate(text)
            if reason is None:
                continue
            self.assertFalse(ok, text)
            self.assertTrue(any(r.startswith(reason) for r in reasons), (text, reasons))
        ok, reasons = self.gate("isso aí é verdade, rendeu", style="concrete_question", cat="praise")
        self.assertIn("style_question_without_question_mark", reasons)
        ok, reasons = self.gate("curti demais essa parte aqui", style="clip_detail_hook", cat="praise")
        self.assertIn("hook_not_grounded_in_transcript", reasons)
        ok, reasons = self.gate("onde ele fala sobre corrupção no SUS no vídeo?")
        self.assertNotIn("attributed_claim_not_in_transcript", reasons)  # asking, not asserting
        ok, reasons = self.gate("onde ele fala isso no vídeo?", recent=["onde ele fala isso no vídeo"])
        self.assertIn("near_duplicate_of_recent_reply", reasons)

    def test_naturalizer(self):
        self.assertEqual(rs.naturalize('"Onde ele fala isso no vídeo?"', TRANSCRIPT), "onde ele fala isso no vídeo?")
        self.assertEqual(rs.naturalize("Repara na parte da fila.", TRANSCRIPT), "repara na parte da fila")
        self.assertEqual(rs.naturalize("SUS é o tema — né", TRANSCRIPT), "SUS é o tema, né")
        self.assertTrue(rs.naturalize("Brasil tem isso", TRANSCRIPT).startswith("Brasil"))

    def test_generation_with_mock_llm(self):
        outputs = {
            "concrete_question": ["Onde ele fala que todo plano é ruim?", "Ótima pergunta! Vale lembrar...", "qual parte?"],
            "clip_detail_hook": ["ele fala dos planos populares, com menos cobertura", "eu disse isso no vídeo",
                                 "repara que ele usa o exemplo da consulta, não fala da saúde inteira"],
            "light_banter": ["kkkk relaxa", "esse corte sempre puxa debate bom aqui"],
        }

        def fake_llm(prompt: str):
            for style, guide in rs.STYLE_GUIDE.items():
                if guide in prompt:
                    return {"respostas": outputs[style]}, None
            return None, "no_style"

        res = rs.generate_replies(self.COMMENT, TRANSCRIPT, TITLE, llm_call=fake_llm,
                                  styles=("concrete_question", "clip_detail_hook", "light_banter"),
                                  anchors={})
        styles = {c["style"]: c["text"] for c in res["candidates"]}
        self.assertEqual(styles["concrete_question"], "onde ele fala que todo plano é ruim?")
        self.assertIn("planos populares", styles["clip_detail_hook"])
        self.assertEqual(styles["light_banter"], "esse corte sempre puxa debate bom aqui")  # laughter rejected
        self.assertGreater(len(res["rejected"]), 0)
        copied = [r for r in res["rejected"] if "copied_fewshot_example" in r["reasons"]]
        self.assertEqual(len(copied), 1)
        self.assertTrue(all(20 <= c["chars"] <= 140 for c in res["candidates"]))

    def test_excerpt_targets_comment(self):
        long_t = ("abertura do corte. " * 30) + "aqui ele fala da inflação dos alimentos. " + ("fecho. " * 60)
        ex = rs.relevant_excerpt(long_t, "e a inflação dos alimentos?", max_chars=600)
        self.assertIn("inflação dos alimentos", ex)


class TestDraftModeRegressions(unittest.TestCase):
    """Regression cases from the first real draft-mode run (names replaced with placeholders for repo hygiene)."""

    VENDOR_T = ("o tio zé passa toda manhã de moto vendendo macaxeira na rua, "
                "e o pessoal já espera ele na porta")  # synthetic
    POLITICS_T = ("o trabalhador tá pagando a crise com migalhas, enquanto o lucro dos bancos só cresce. "
                  "chega de aceitar migalha como se fosse conquista")  # synthetic

    def g(self, text, style, transcript, comment, title="corte sintético", caption=""):
        cat = cdb.classify_comment(comment)["category"]
        return rs.gate_reply(rs.naturalize(text, transcript), style, transcript, title, comment, cat, [], caption)

    def test_1_invented_absence_fact_rejected_and_handoff_allowed(self):
        comment = "Cadê o Instagram de Tio Zé? Bora encomendar esse aipim!"
        self.assertEqual(cdb.classify_comment(comment)["category"], "question")
        ok, reasons = self.g("tio zé não tem instagram, só tem moto e macaxeira", "clip_detail_hook",
                             self.VENDOR_T, comment)
        self.assertFalse(ok)
        self.assertIn("ungrounded_claim:instagram", reasons)
        ok, reasons = self.g("ele vende na feira todo sábado", "clip_detail_hook", self.VENDOR_T, comment)
        self.assertFalse(ok)
        self.assertTrue(any(r.startswith("ungrounded_claim") for r in reasons))
        ok, reasons = self.g("alguém aí de perto sabe onde ele vende?", "community_handoff", self.VENDOR_T, comment)
        self.assertEqual((ok, reasons), (True, []))
        ok, reasons = self.g("onde será que ele vende?", "community_handoff", self.VENDOR_T, comment)
        self.assertIn("handoff_without_community_question", reasons)
        # grounded detail still passes
        ok, reasons = self.g("ele passa de moto toda manhã vendendo macaxeira", "clip_detail_hook",
                             self.VENDOR_T, comment)
        self.assertEqual((ok, reasons), (True, []))

    def test_2_page_voice_political_stance_and_first_plural(self):
        comment = "isso aí é verdade"
        ok, reasons = self.g("o lula é o único que não pisa em migalhas", "light_banter", self.POLITICS_T, comment)
        self.assertFalse(ok)
        self.assertIn("page_political_stance", reasons)
        ok, reasons = self.g("interessante a gente se preocupar com o trabalhador mesmo com a crise", "light_banter",
                             self.POLITICS_T, comment)
        self.assertFalse(ok)
        self.assertIn("first_person_plural_page_voice", reasons)
        # attributed, transcript-supported claim is allowed
        ok, reasons = self.g("ele fala que o trabalhador tá pagando a crise", "clip_detail_hook",
                             self.POLITICS_T, "e a crise?")
        self.assertEqual((ok, reasons), (True, []))

    def test_3_support_slogan_prefers_open_question(self):
        comment = "Fulano presidente 2030 / Chega de migalhas"
        self.assertEqual(cdb.classify_comment(comment)["category"], "praise")
        ok, reasons = self.g("ele diz que vai defender o lula contra bolsonaro e não mente", "clip_detail_hook",
                             self.POLITICS_T, comment)
        self.assertFalse(ok)
        good = "o que seria sair das migalhas pra você?"
        ok, reasons = self.g(good, "concrete_question", self.POLITICS_T, comment)
        self.assertEqual((ok, reasons), (True, []))
        offtopic_hook = "ele fala que o lucro dos bancos só cresce"
        self.assertTrue(self.g(offtopic_hook, "clip_detail_hook", self.POLITICS_T, comment)[0])
        q = rs.heuristic_score(good, "concrete_question", self.POLITICS_T, comment, "praise")
        h = rs.heuristic_score(offtopic_hook, "clip_detail_hook", self.POLITICS_T, comment, "praise")
        self.assertGreater(q, h)
        self.assertLess(rs.CATEGORY_WEIGHT["praise"], rs.CATEGORY_WEIGHT["question"])
        self.assertLess(rs.CATEGORY_WEIGHT["opinion"], rs.CATEGORY_WEIGHT["criticism"])

    def test_4_fluency_judge_rejects_odd_grammar(self):
        bad = "qual parte do vídeo mostra a crítica ao trabalho classe?"
        good = "qual parte do vídeo você achou mais forte?"

        def fake(prompt: str):
            if "FRASE: " in prompt:  # per-sentence fluency judge call
                frase = prompt.split("FRASE: ")[1]
                return {"natural": "trabalho classe" not in frase, "motivo": "palavras juntadas sem preposição"}, None
            if rs.STYLE_GUIDE["concrete_question"] in prompt:
                return {"respostas": [bad, good]}, None
            return None, "skip"

        # transcript without "a classe"/"o trabalho" nouns so only the LLM judge (not noun_collage) can catch it
        res = rs.generate_replies("ah mas ele odeia trabalho", self.POLITICS_T, "t", llm_call=fake, anchors={},
                                  styles=("concrete_question",))
        self.assertEqual([c["text"] for c in res["candidates"]], [good])
        rej = [r for r in res["rejected"] if r["text"] == bad]
        self.assertTrue(rej and rej[0]["reasons"][0].startswith("fluency_judge"))
        # judge unavailable -> fail open, error reported
        verdicts, err = rs.judge_fluency([bad], lambda p: (None, "down"))
        self.assertTrue(verdicts[0]["natural"])
        self.assertEqual(err, "down")

    def test_4b_noun_collage_backstop_on_exact_case(self):
        transcript = ("ele faz uma crítica ao trabalho precarizado e diz que a classe trabalhadora "
                      "paga a conta. o trabalho virou bico e a classe média nem percebe")  # synthetic
        ok, reasons = self.g("qual parte do vídeo mostra a crítica ao trabalho classe?", "concrete_question",
                             transcript, "ele odeia trabalho")
        self.assertFalse(ok)
        self.assertIn("noun_collage:trabalho classe", reasons)
        for fine in ("qual parte do vídeo mostra a crítica ao trabalho precarizado?",
                     "onde ele fala da classe trabalhadora no vídeo?"):
            ok, reasons = self.g(fine, "concrete_question", transcript, "ele odeia trabalho")
            self.assertEqual((ok, reasons), (True, []), fine)

    def test_quotes_from_comment_and_possessives(self):
        comment = "Fulano presidente 2030 / Chega de migalhas"
        ok, reasons = self.g("o que você entende por 'migalhas' no contexto do corte?", "concrete_question",
                             self.VENDOR_T, comment)  # 'migalhas' only in the comment
        self.assertEqual((ok, reasons), (True, []))
        ok, reasons = self.g("quem aí tem alguma informação sobre o instagram do meu tio?", "community_handoff",
                             self.VENDOR_T, "cadê o instagram do tio?")
        self.assertIn("first_person_possessive_page_voice", reasons)

    def test_relevance_ignores_entity_names(self):
        comment = "Cadê o Instagram de Tio Zé? Bora encomendar esse aipim!"
        hook = "o tio zé passa de moto vendendo macaxeira"  # shares only the name, doesn't answer
        handoff = "alguém aí de perto sabe onde ele vende?"
        self.assertTrue(self.g(hook, "clip_detail_hook", self.VENDOR_T, comment)[0])
        h = rs.heuristic_score(hook, "clip_detail_hook", self.VENDOR_T, comment, "question")
        c = rs.heuristic_score(handoff, "community_handoff", self.VENDOR_T, comment, "question")
        self.assertGreater(c, h)
        ok, reasons = self.g("o futuro é a política do trabalhador", "light_banter", self.POLITICS_T, "verdade")
        self.assertIn("page_political_stance", reasons)

    def test_handoff_only_for_questions(self):
        seen_styles = []

        def fake(prompt: str):
            for st, guide in rs.STYLE_GUIDE.items():
                if guide in prompt:
                    seen_styles.append(st)
            return None, "skip"

        rs.generate_replies("falou tudo", self.POLITICS_T, llm_call=fake, anchors={}, fluency_check=False, rounds=1)
        self.assertNotIn("community_handoff", seen_styles)
        seen_styles.clear()
        rs.generate_replies("onde ele vende?", self.VENDOR_T, llm_call=fake, anchors={}, fluency_check=False, rounds=1)
        self.assertIn("community_handoff", seen_styles)


class TestReplyTargetScorer(Base):
    """Prism Reply Target Scorer: categories, decision-time features, labels, training gate, data-driven queue."""

    def test_new_categories_from_own_data_patterns(self):
        cases = {
            "comunista que joga FIFA de empresa bilionária": "provocation",
            "esse comunista é mais capitalista que eu😂": "provocation",
            "escolheu logo a única burguesa do anime kkkk": "provocation",
            "ele tentando ser populista kkkk": "provocation",
            "arroz é por cima": "side_taking_debate",
            "ainda boto farinha": "side_taking_debate",
            "se n joga online nao é bom": "side_taking_debate",
            "Fulano presidente 2030": "praise",
            "ansiosa pra votar nele em 2030": "praise",
            "tá certo ele, tem que honrar a luta": "praise",
            "brabo": "praise",
        }
        for text, cat in cases.items():
            self.assertEqual(cdb.classify_comment(text)["category"], cat, text)

    def test_features_and_low_value_filter(self):
        f = rt.extract_features("comunista que joga FIFA de empresa bilionária", 10, 5.0, 2.0, 30)
        self.assertEqual(f["prov_side"], 1.0)
        self.assertEqual(f["contradiction"], 1.0)
        self.assertGreater(f["log_likes_per_day"], f["log_likes"])  # 10 likes in 5h -> 48/day
        self.assertEqual(rt.is_low_value("Fulano presidente 2030 pra sempre", "praise"), "low_value_category:praise")
        self.assertEqual(rt.is_low_value("muito bom", "opinion"), "too_short")
        self.assertEqual(rt.is_low_value("https://vt.tiktok.com/abcdefghijk/", "opinion"), "link_only")
        self.assertIsNone(rt.is_low_value("comunista que joga FIFA de empresa bilionária", "provocation"))

    def _synthetic_training_db(self, n_clips: int = 30, per_clip: int = 8) -> None:
        """Synthetic comments whose 72h viewer replies depend on likes velocity and provocation."""
        import random

        rng = random.Random(3)
        templates = [("comunista que joga videogame de empresa bilionária kkkk", True),
                     ("esse cara é mais capitalista que eu kkkk", True),
                     ("arroz é por cima e ninguém me convence", True),
                     ("gostei muito desse trecho do corte aqui", False),
                     ("isso aí faz sentido pra muita gente", False),
                     ("assisti o vídeo inteiro hoje cedo", False)]
        conn = cdb.connect(self.cdb_path)
        collected = T_NOW
        with conn:
            for c in range(n_clips):
                cid = f"tr_clip_{c}"
                tdb.link_post(clip_id=cid, remote_id=f"77{c:05d}", db_path=self.vdb_path)
                vc = tdb.connect_db(self.vdb_path)
                with vc:
                    vc.execute("UPDATE clips SET published_at = ? WHERE clip_id = ?",
                               (cdb.iso(collected - timedelta(days=10)), cid))
                vc.close()
                for j in range(per_clip):
                    text, prov = templates[rng.randrange(len(templates))]
                    likes = rng.choice([0, 0, 0, 1, 2, 5, 12, 40])
                    p = min(0.95, 0.06 + 0.012 * likes + (0.25 if prov else 0.0))
                    n_rep = (rng.randrange(1, 6) if rng.random() < p else 0)
                    t0 = collected - timedelta(days=9, hours=j)
                    pid = f"tr_{c}_{j}"
                    conn.execute(
                        "INSERT INTO comments (comment_id, source_type, platform, clip_id, remote_id, text, likes, "
                        "commented_at_utc, collected_at_utc, category, is_toxic) VALUES (?, 'own', 'tiktok', ?, ?, ?, ?, ?, ?, ?, 0)",
                        (pid, cid, f"77{c:05d}", f"{text} {j}", likes, cdb.iso(t0), cdb.iso(collected),
                         cdb.classify_comment(text)["category"]))
                    for k in range(n_rep):
                        conn.execute(
                            "INSERT INTO comments (comment_id, source_type, platform, clip_id, remote_id, parent_comment_id, "
                            "root_comment_id, text, likes, commented_at_utc, collected_at_utc, category) "
                            "VALUES (?, 'own', 'tiktok', ?, ?, ?, ?, 'resposta de alguém', 0, ?, ?, 'opinion')",
                            (f"{pid}_r{k}", cid, f"77{c:05d}", pid, pid, cdb.iso(t0 + timedelta(hours=1 + k)), cdb.iso(collected)))
                    # a late reply (after the 72h window) must not count
                    conn.execute(
                        "INSERT INTO comments (comment_id, source_type, platform, clip_id, remote_id, parent_comment_id, "
                        "root_comment_id, text, commented_at_utc, collected_at_utc, category) "
                        "VALUES (?, 'own', 'tiktok', ?, ?, ?, ?, 'resposta tardia', ?, ?, 'opinion')",
                        (f"{pid}_late", cid, f"77{c:05d}", pid, pid, cdb.iso(t0 + timedelta(hours=100)), cdb.iso(collected)))
        conn.close()

    def test_label_window_and_treated_exclusion(self):
        self.import_fixture()  # fixture clips 1 & 2 contain creator replies -> treated -> excluded from training
        self._synthetic_training_db(n_clips=3, per_clip=3)
        rows = rt.load_rows(self.cdb_path, self.vdb_path, training=True)
        self.assertTrue(rows)
        self.assertFalse({"syn_clip_1", "syn_clip_2"} & {r["clip_id"] for r in rows})
        for r in rows:
            self.assertEqual(r["viewer_replies_total"], r["viewer_replies"] + 1)  # the 100h reply is outside 72h

    def test_training_report_gate_and_text_free_artifact(self):
        self._synthetic_training_db()
        out = Path(self.tmp.name) / "scorer.json"
        rep = trt.train(self.cdb_path, self.vdb_path, write=True, artifact_path=out)
        self.assertIn(rep["selected"]["feature_set"], rt.DEPLOYABLE_SETS)
        self.assertIn("heuristic_priority_current_queue", rep["selected"]["baseline_selection_scores"])
        self.assertTrue(rep["candidates"]["decision_time"]["deployable"])
        self.assertFalse(rep["candidates"]["full"]["deployable"])
        art = json.loads(out.read_text())
        raw = out.read_text()
        self.assertNotIn("comunista", raw)  # no comment text in the tracked artifact
        self.assertNotIn("examples", raw)
        self.assertAlmostEqual(art["queue_min_score"], 2 * rep["base_rate_ge1_all"], places=3)
        p = rt.score_features(rt.extract_features("comunista que joga videogame de empresa bilionária kkkk",
                                                  40, 24.0, 2.0, 8), art)
        q = rt.score_features(rt.extract_features("assisti o vídeo inteiro hoje cedo", 0, 24.0, 2.0, 8), art)
        self.assertGreater(p, q)

    def _write_artifact(self, threshold: float) -> Path:
        art = {"model_version": "prism-reply-target-test", "promoted": True, "queue_min_score": threshold,
               "features": ["log_likes_per_day", "prov_side"],
               "targets": {t: {"intercept": -1.5, "coef": [0.8, 0.9], "mean": [0.0, 0.0], "std": [1.0, 1.0]}
                           for t in ("y1", "y3")}}
        path = Path(self.tmp.name) / f"art_{threshold}.json"
        path.write_text(json.dumps(art))
        return path

    def test_queue_can_be_empty_and_skips_low_value(self):
        self.import_fixture()
        conn = cdb.connect(self.cdb_path)
        with conn:  # remove creator replies so threads are open targets; add a slogan
            conn.execute("DELETE FROM comments WHERE author_is_creator = 1")
            conn.execute("INSERT INTO comments (comment_id, source_type, platform, clip_id, remote_id, text, likes, "
                         "commented_at_utc, collected_at_utc, category, is_toxic) VALUES ('syn-slogan', 'own', 'tiktok', "
                         "'syn_clip_1', '9000000000000000001', 'Fulano presidente 2030 / chega de migalhas', 50, ?, ?, 'praise', 0)",
                         (cdb.iso(T_NOW - timedelta(hours=1)), cdb.iso(T_NOW)))
        conn.close()
        empty = rs.build_queue(self.cdb_path, self.vdb_path, now=T_NOW, do_assign=False,
                               scorer_path=self._write_artifact(0.99))
        self.assertEqual(empty["queue"], [])
        self.assertEqual(empty["empty_reason"], "no comment passed the minimum score")
        self.assertEqual(empty["scorer"], "prism-reply-target-test")
        self.assertIn("low_value_category:praise", empty["skipped_low_value"])
        full = rs.build_queue(self.cdb_path, self.vdb_path, now=T_NOW, do_assign=False,
                              scorer_path=self._write_artifact(0.01))
        texts = [i["comment_text"] for i in full["queue"]]
        self.assertTrue(texts)
        self.assertNotIn("Fulano presidente 2030 / chega de migalhas", texts)
        self.assertTrue(all(i["priority"] >= 0.01 for i in full["queue"]))
        self.assertEqual(texts[0], "ah mas o cara acha que todo plano de saúde é ruim")  # most liked (14) ranks first
        incl = rs.build_queue(self.cdb_path, self.vdb_path, now=T_NOW, do_assign=False, include_low_value=True,
                              scorer_path=self._write_artifact(0.01))
        self.assertIn("Fulano presidente 2030 / chega de migalhas", [i["comment_text"] for i in incl["queue"]])


class TestQueue(Base):
    def test_queue_respects_triage_caps_and_assigns(self):
        self.import_fixture()
        q = rs.build_queue(self.cdb_path, self.vdb_path, now=T_NOW, include_low_value=True,
                           scorer_path=Path(self.tmp.name) / "no_scorer.json")  # legacy fallback path
        texts = [i["comment_text"] for i in q["queue"]]
        self.assertNotIn("seu idiota", texts)        # toxic
        self.assertNotIn(".", texts)                 # noise
        self.assertNotIn("ah mas o cara acha que todo plano de saúde é ruim", texts)  # thread already answered
        self.assertGreaterEqual(len(q["new_assignments"]), 1)
        for item in q["queue"]:
            self.assertEqual(item["experiment_group"], "treated")
        conn = cdb.connect(self.cdb_path)
        groups = dict(conn.execute("SELECT clip_id, treatment_group FROM comment_experiments").fetchall())
        conn.close()
        for cid in q["control_clips_skipped"]:
            self.assertEqual(groups[cid], "control_holdout")


class TestAnalyzerAndHarvest(Base):
    def test_analyzer_small_n(self):
        self.import_fixture()
        out = Path(self.tmp.name) / "anchors.json"
        rep = analyze_comments.analyze(self.cdb_path, out)
        self.assertEqual(rep["external"]["status"], "no_data_imported")
        self.assertIn("small_n", rep["own"]["status"])
        self.assertEqual(rep["own"]["creator_replies"]["n_creator_replies"], 2)
        anchors = json.loads(out.read_text())["anchors"]
        self.assertTrue(any(a["reply_text"] == "onde ele fala que todo plano é ruim?" for a in anchors))

    def test_viewer_reply_anchor_fallback(self):
        self.import_fixture()
        conn = cdb.connect(self.cdb_path)
        with conn:  # synthetic extra thread replies: a liked viewer reply, a toxic one, a pure-laughter one
            for cid, text, likes in [("syn-v1", "mas onde ele fala isso no corte?", 6),
                                     ("syn-v2", "você é um idiota completo, sério", 9),
                                     ("syn-v3", "kkkkkkkkkkkkkkkkkkkkkkkk", 12),
                                     ("syn-v4", "ninguém comentou essa parte ainda", 0)]:
                conn.execute(
                    "INSERT INTO comments (comment_id, source_type, platform, clip_id, remote_id, parent_comment_id, "
                    "root_comment_id, author_is_creator, text, likes, category, is_toxic, collected_at_utc) "
                    "VALUES (?, 'own', 'tiktok', 'syn_clip_1', '9000000000000000001', 'syn-c4', 'syn-c4', 0, ?, ?, ?, ?, ?)",
                    (cid, text, likes, cdb.classify_comment(text)["category"],
                     int(cdb.classify_comment(text)["is_toxic"]), cdb.iso(T_NOW)))
        conn.close()
        out = Path(self.tmp.name) / "anchors.json"
        rep = analyze_comments.analyze(self.cdb_path, out)
        anchors = json.loads(out.read_text())["anchors"]
        texts = {a["reply_text"]: a for a in anchors}
        self.assertEqual(texts["mas onde ele fala isso no corte?"]["source"], "viewer_reply")
        self.assertEqual(texts["mas onde ele fala isso no corte?"]["style"], "concrete_question")
        self.assertEqual(texts["ele não falou isso não"]["style"], "clip_detail_hook")
        self.assertNotIn("você é um idiota completo, sério", texts)  # toxic
        self.assertNotIn("kkkkkkkkkkkkkkkkkkkkkkkk", texts)          # pure laughter
        self.assertNotIn("ninguém comentou essa parte ainda", texts)  # no likes, no follow-ups
        sources = [a["source"] for a in anchors]
        self.assertEqual(sources[: sources.count("creator_reply")], ["creator_reply"] * sources.count("creator_reply"))
        self.assertIn("viewer_reply", rep["anchors"]["by_source"])
        # Prompt uses creator anchors before viewer anchors for the same style
        prompt = rs.build_prompt("concrete_question", "x", "t", "e", 3, {"concrete_question": [
            {"source": "viewer_reply", "score": 9, "parent_text": "P_VIEW", "reply_text": "resposta viewer?"},
            {"source": "creator_reply", "score": 1, "parent_text": "P_CREATOR", "reply_text": "resposta creator?"}]})
        self.assertLess(prompt.index("P_CREATOR"), prompt.index("P_VIEW"))

    def test_external_harvest_with_mock(self):
        corpus = Path(self.tmp.name) / "corpus.jsonl"
        pub = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
        corpus.write_text("\n".join(json.dumps({"platform": "youtube_shorts", "video_id": f"v{i}", "channel_id": "UCsyn",
                                                "channel": "Canal Sintético", "published_at": pub,
                                                "metrics": {"comments": 30}}) for i in range(3)))
        info = {"id": "v0", "channel_id": "UCsyn", "channel": "Canal Sintético", "uploader_id": "@sintetico",
                "view_count": 1000, "comment_count": 3, "title": "t", "comments": [
                    {"id": "p1", "parent": "root", "text": "qual o nome do livro?", "like_count": 10, "author_id": "u1"},
                    {"id": "r1", "parent": "p1", "text": "tá na descrição", "like_count": 4, "author_is_uploader": True},
                    {"id": "r2", "parent": "p1", "text": "valeu", "like_count": 0, "author_id": "u1"}]}
        res = hec.harvest(self.cdb_path, corpus, max_videos=2, per_channel=2, sleep_sec=0,
                          fetcher=lambda url: {**info, "id": url.split("/")[-1]})
        self.assertEqual(res["harvested_ok"], 2)
        self.assertEqual(res["creator_replies_found"], 2)
        conn = cdb.connect(self.cdb_path)
        ch = conn.execute("SELECT * FROM external_channels").fetchone()
        self.assertEqual(ch["creator_reply_rate"], 1.0)
        self.assertEqual(conn.execute("SELECT reply_count FROM comments WHERE comment_id='p1'").fetchone()[0], 2)
        conn.close()
        res2 = hec.harvest(self.cdb_path, corpus, max_videos=5, sleep_sec=0, fetcher=lambda url: {**info, "id": url.split("/")[-1]})
        self.assertEqual(res2["planned_videos"], 1)  # v0/v1 harvested recently -> skipped


class TestReplyRanker(Base):
    def test_ranker_trains_and_stores_no_text(self):
        import train_reply_ranker as trr

        conn = cdb.connect(self.cdb_path)
        with conn:
            for v in range(10):
                cid = f"rk_clip_{v}"
                pid = f"rk_p_{v}"
                conn.execute(
                    "INSERT INTO comments (comment_id, source_type, platform, clip_id, remote_id, text, likes, "
                    "commented_at_utc, collected_at_utc, category, is_toxic) VALUES (?, 'own', 'tiktok', ?, ?, "
                    "'comunista jogando videogame de empresa bilionária kkk', 20, ?, ?, 'provocation', 0)",
                    (pid, cid, f"88{v}", cdb.iso(T_NOW), cdb.iso(T_NOW)),
                )
                for k, (txt, lk) in enumerate([
                    ("mas qual videogame que pode jogar então?", 25),
                    ("jogar videogame virou ser capitalista agora?", 18),
                    ("onde ele fala isso no vídeo? qual ponto específico?", 0),
                    ("como você chegou a essa conclusão sobre o argumento específico do vídeo?", 0),
                ]):
                    conn.execute(
                        "INSERT INTO comments (comment_id, source_type, platform, clip_id, remote_id, parent_comment_id, "
                        "root_comment_id, text, likes, commented_at_utc, collected_at_utc, category, is_toxic) "
                        "VALUES (?, 'own', 'tiktok', ?, ?, ?, ?, ?, ?, ?, ?, 'opinion', 0)",
                        (f"{pid}_r{k}", cid, f"88{v}", pid, pid, txt, lk, cdb.iso(T_NOW), cdb.iso(T_NOW)),
                    )
        conn.close()
        out = Path(self.tmp.name) / "reply_ranker.json"
        art = trr.train(self.cdb_path, self.vdb_path, write=True, artifact_path=out)
        self.assertTrue(out.exists())
        raw = out.read_text(encoding="utf-8")
        self.assertNotIn("videogame", raw)  # text-free artifact
        self.assertGreater(art["metrics"]["oof_acc_all"], 0.7)
        s_good = trr.score_reply_features(trr.extract_reply_features("jogar videogame virou ser capitalista?", "comunista jogando videogame", "provocation"), art)
        s_bad = trr.score_reply_features(trr.extract_reply_features("como você chegou a essa conclusão sobre o argumento específico?", "comunista jogando videogame", "provocation"), art)
        self.assertGreater(s_good, s_bad)


if __name__ == "__main__":
    unittest.main()
