from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from cardinal_chat_delivery import ChatDelivery


class InitiativeDeliveryTests(unittest.TestCase):
    def test_rejoining_a_realm_recalls_its_public_openers_with_private_messages_excluded(
        self,
    ):
        self.delivery.enter_world("old", "realm-a")
        for n, (room, words) in enumerate(
            [("public", "I found the crossing."), ("whisper", "We can meet there.")], 1
        ):
            self.delivery.offer_initiative(
                "old", str(n), "Finch", "finch", dict(text=words, seq=n, channel=room)
            )
        self.delivery.acknowledge("old", 2)
        self.delivery.enter_world("new", "realm-a")
        self.assertEqual(
            self.delivery.recent_public_openings("new"), ["I found the crossing."]
        )
        self.delivery.enter_world("elsewhere", "realm-b")
        self.assertEqual(self.delivery.recent_public_openings("elsewhere"), [])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "game.sqlite"
        self.delivery = ChatDelivery(self.path)

    def offer(
        self, event, words, *, who="Alex", recipient="uuid-a", session="world", seq=1
    ):
        command = dict(seq=seq, turn=event, id=event, text=words, recipient=recipient)
        return self.delivery.offer_initiative(session, event, who, recipient, command)

    def test_ack_restart_retry_and_recovery(self):
        self.delivery.accept("world", "question", "Rae", None, "When?", {})
        self.delivery.finish("world", "question", dict(seq=12, text="Tomorrow"))
        self.assertEqual(self.offer("hello", "How was the walk?"), 13)
        self.delivery = ChatDelivery(self.path)
        pending, commands = self.delivery.recover("world", 12)
        self.assertEqual(pending, [])
        self.assertEqual(
            commands,
            [
                dict(
                    seq=13,
                    turn="hello",
                    id="hello",
                    text="How was the walk?",
                    recipient="uuid-a",
                )
            ],
        )
        self.assertEqual(self.offer("hello", "How was the walk?", seq=50), 13)
        self.delivery.acknowledge("world", 13)
        self.delivery = ChatDelivery(self.path)
        self.assertEqual(self.delivery.recover("world", 13), ([], []))
        self.assertEqual(
            self.delivery.opening_for_reply("world", "Alex"), "How was the walk?"
        )
        self.assertEqual(self.offer("hello", "How was the walk?", seq=51), 13)
        self.assertEqual(self.delivery.recover("world", 13), ([], []))
        self.delivery.acknowledge("world", 38)
        self.assertEqual(self.offer("later", "Another walk?"), 39)
        self.assertEqual(self.offer("other", "Hello", session="other"), 1)

    def test_public_openings_survive_reconnect_and_exclude_whispers_and_unsent_rows(
        self,
    ):
        for seq, (person, scope, text) in enumerate(
            (
                ("A", "public", "First"),
                ("B", "whisper", "Private"),
                ("B", "public", "Second"),
                ("A", "public", "Pending"),
            ),
            1,
        ):
            self.delivery.offer_initiative(
                "world",
                str(seq),
                person,
                person,
                dict(seq=seq, text=text, channel=scope),
            )
        self.delivery.acknowledge("world", 3)
        db = ChatDelivery(self.path)
        self.assertEqual(db.recent_public_openings("world"), ["First", "Second"])
        self.assertEqual(db.recent_public_openings("world", 1), ["Second"])
        self.assertEqual(db.recent_public_openings("different"), [])

    def test_player_identity_order_and_single_answer(self):
        for event, line, recipient in [
            ("first", "The old offer", "uuid-a"),
            ("second", "The new offer", "uuid-a"),
            ("namesake", "Different person", "uuid-b"),
        ]:
            self.offer(event, line, recipient=recipient)
        self.assertEqual(
            self.delivery.opening_for_reply("world", "A new name", "uuid-a"),
            "The new offer",
        )
        self.assertEqual(self.delivery.opening_for_reply("world", "Alex", "uuid-c"), "")
        self.assertEqual(self.delivery.opening_for_reply("world", "Other person"), "")
        self.delivery.accept(
            "world",
            "reply",
            "A new name",
            "uuid-a",
            "Yes, let's",
            {"prior_initiative": "The new offer"},
        )
        self.assertEqual(self.delivery.opening_for_reply("world", "Alex", "uuid-a"), "")
        history = self.delivery.recent_initiatives("world", "uuid-a", "Alex")
        self.assertEqual(
            [(r["text"], r["answered"]) for r in history],
            [("The old offer", False), ("The new offer", True)],
        )
        self.assertEqual(
            self.delivery.recent_initiatives("world", "uuid-a", "Alex", 1), history[-1:]
        )
        self.assertEqual(
            self.delivery.recent_initiatives("world", "uuid-a", "Alex", 0), []
        )
        self.assertIsInstance(history[0]["received"], float)
        self.assertEqual(
            self.delivery.opening_for_reply("world", "Alex", "uuid-b"),
            "Different person",
        )
        self.assertEqual(self.delivery.opening_for_reply("other", "Alex"), "")

    def test_name_only_talk_and_expiry(self):
        with patch("cardinal_chat_delivery.time.time", return_value=10_000):
            self.offer("hello", "Still here?", who="Straße")
        with patch("cardinal_chat_delivery.time.time", return_value=11_799):
            self.assertEqual(
                self.delivery.opening_for_reply("world", "STRASSE"), "Still here?"
            )
            self.delivery.accept("world", "walk-up", "strasse", None, "I am", {})
        self.assertTrue(
            self.delivery.recent_initiatives("world", "uuid-a", "Straße")[0]["answered"]
        )
        with patch("cardinal_chat_delivery.time.time", return_value=12_000):
            self.offer("later", "What is that?", who="STRASSE", recipient=None)
            self.assertEqual(
                self.delivery.opening_for_reply("world", "straße", "uuid-a"),
                "What is that?",
            )
        with patch("cardinal_chat_delivery.time.time", return_value=13_801):
            self.assertEqual(self.delivery.opening_for_reply("world", "Straße"), "")
            self.delivery.accept("world", "late", "STRASSE", "uuid-a", "Hello", {})
        self.assertFalse(
            self.delivery.recent_initiatives("world", None, "strasse")[-1]["answered"]
        )

    def test_direct_answer_is_isolated_and_survives_reopen_without_queueing_a_turn(
        self,
    ):
        self.offer("old", "Earlier")
        self.offer("now", "Shall we go?")
        self.offer("rae", "Rae's question", who="Rae", recipient="uuid-b")
        self.offer("other", "Elsewhere", session="other")
        self.delivery.acknowledge("world", 3)
        self.assertEqual(
            self.delivery.take_opening_for_direct_reply("world", " ALEX ", "hmi-1"),
            "Shall we go?",
        )
        self.delivery = ChatDelivery(self.path)
        self.assertFalse(self.delivery.contains("world", "hmi-1"))
        self.assertEqual(self.delivery.recover("world", 3), ([], []))
        self.assertEqual(self.delivery.opening_for_reply("world", "Alex"), "")
        self.assertEqual(
            self.delivery.opening_for_reply("world", "Rae"), "Rae's question"
        )
        self.assertEqual(self.delivery.opening_for_reply("other", "Alex"), "Elsewhere")
        with self.delivery.connection() as db:
            answer = db.execute(
                "SELECT answered_by FROM turn WHERE session='world' AND event='now'"
            ).fetchone()
        self.assertEqual(answer, ("hmi-1",))
        self.offer("next", "One more?")
        self.assertEqual(
            self.delivery.take_opening_for_direct_reply("world", "Alex", "hmi-1"), ""
        )
        self.assertEqual(self.delivery.opening_for_reply("world", "Alex"), "One more?")

    def test_concurrent_direct_claim_and_expiration(self):
        self.offer("one", "Who is there?")
        with ThreadPoolExecutor(max_workers=8) as workers:
            results = list(
                workers.map(
                    lambda i: self.delivery.take_opening_for_direct_reply(
                        "world", "alex", f"reply-{i}"
                    ),
                    range(8),
                )
            )
        self.assertCountEqual(results, ["Who is there?"] + [""] * 7)
        with patch("cardinal_chat_delivery.time.time", return_value=10_000):
            self.offer("old", "Old question", who="Rae", recipient="uuid-b")
        with patch("cardinal_chat_delivery.time.time", return_value=11_801):
            self.assertEqual(
                self.delivery.take_opening_for_direct_reply("world", "Rae", "late"), ""
            )
        self.assertFalse(
            self.delivery.recent_initiatives("world", "uuid-b", "Rae")[0]["answered"]
        )

    def test_concurrent_sequence_and_retry(self):
        with ThreadPoolExecutor(max_workers=8) as workers:
            repeated = list(
                workers.map(lambda _: self.offer("same", "Hello"), range(8))
            )
            different = list(
                workers.map(lambda i: self.offer(str(i), str(i)), range(8))
            )
        self.assertEqual(repeated, [1] * 8)
        self.assertEqual(sorted(different), list(range(2, 10)))
        self.assertEqual(len(self.delivery.recover("world", 0)[1]), 9)
        with self.assertRaises(ValueError):
            self.offer("same", "Different words")
        self.delivery.accept("world", "inbound", "Alex", None, "Testing", {})
        with self.assertRaises(ValueError):
            self.offer("inbound", "Hello")
        with self.assertRaises(ValueError):
            self.offer("empty", "")
        self.assertFalse(self.delivery.contains("world", "empty"))

    def test_original_schema_migrates_in_place(self):
        old_path = self.path.with_name("original.sqlite")
        with sqlite3.connect(old_path) as db:
            db.execute("""CREATE TABLE turn(session TEXT,event TEXT,speaker TEXT,recipient TEXT,question TEXT,
                          received REAL,context TEXT,status TEXT,seq INTEGER,command TEXT,PRIMARY KEY(session,event))""")
            db.execute(
                """INSERT INTO turn VALUES('world','queued','Kim',NULL,'Why?',100,'{}','physical',NULL,NULL)"""
            )
            db.execute(
                """INSERT INTO turn VALUES('world','answered','Kim',NULL,'How?',90,NULL,'ready',3,?)""",
                ('{"seq":3,"text":"A reply"}',),
            )
        db.close()
        migrated = ChatDelivery(old_path)
        pending, outgoing = migrated.recover("world", 0)
        self.assertEqual(
            pending, [("queued", "Kim", None, "Why?", 100, "{}", "physical")]
        )
        self.assertEqual(outgoing, [{"seq": 3, "text": "A reply"}])
        self.assertEqual(migrated.opening_for_reply("world", "Kim"), "")
        self.assertEqual(
            migrated.offer_initiative("world", "new", "Kim", None, {"text": "Hello"}), 4
        )


if __name__ == "__main__":
    unittest.main()
