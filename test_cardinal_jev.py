import http.client
import json
import threading
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from cardinal_jev import JevRouter
from embodied_actions import language_decision
from minecraft.remote_body import BodyConflict, GameBodies


def answer(body, label, probability=1.0):
    task, question = next(iter(body["questions"].items()))
    choices = question["criteria"]
    dist = {
        k: probability if k == label else (1 - probability) / (len(choices) - 1)
        for k in choices
    }
    return {
        "answers": {
            task: dict(
                type="choice", choice=label, probabilities=dist, confidence=probability
            )
        }
    }


class Routing(unittest.TestCase):
    def test_documented_http_contract_and_no_local_role_decode_on_a_confident_answer(
        self,
    ):
        connection = Mock(spec=http.client.HTTPSConnection)
        response = connection.getresponse.return_value
        response.status = 200

        def encoded(_limit):
            method, path = connection.request.call_args.args
            self.assertEqual((method, path), ("POST", "/v1/systemone"))
            args = connection.request.call_args.kwargs
            self.assertEqual(args["headers"]["Authorization"], "Bearer fixture")
            body = json.loads(args["body"])
            self.assertEqual(body["model"], "jev-latest")
            self.assertEqual(
                body["state"],
                {"utterance": "May I join you?", "prior_object_in_focus": True},
            )
            question = body["questions"]["speech_act"]
            self.assertEqual(set(question), {"instructions", "criteria", "type"})
            self.assertEqual(question["type"], "choice")
            return json.dumps(answer(body, "CHAT")).encode()

        response.read.side_effect = encoded
        with patch(
            "cardinal_jev.http.client.HTTPSConnection", return_value=connection
        ) as dial:
            router = JevRouter("fixture")
            local = Mock(side_effect=AssertionError("unneeded local decoding pass"))
            for _ in range(2):
                result = language_decision(
                    "May I join you?",
                    {},
                    {"summary": "private history"},
                    local,
                    quick_role=router.speech_act,
                )
                self.assertEqual(result, ("chat", ""))
            dial.assert_called_once_with("api.typesafe.ai", timeout=3.0)
            self.assertEqual(router.snapshot()["decisions"], 2)
            self.assertNotIn("fixture", str(router.snapshot()))

    def test_uncertain_malformed_and_missing_key_preserve_local_classification(self):
        for send in (
            lambda b: answer(b, "CHAT", 0.5),
            lambda b: {"answers": {}},
            lambda b: answer(b, "CHAT", float("nan")),
        ):
            router = JevRouter("fixture", transport=send)
            local = Mock(return_value="CHAT")
            self.assertEqual(
                language_decision(
                    "It looks lovely.", {}, {}, local, quick_role=router.speech_act
                ),
                ("chat", ""),
            )
            local.assert_called_once()
            self.assertEqual(router.snapshot()["decisions"], 0)
        send = Mock()
        self.assertIsNone(
            JevRouter("", transport=send).audience("Who's coming?", 3, "public")
        )
        send.assert_not_called()

    def test_timeout_busy_and_late_answers_never_block_another_turn(self):
        waiting, release = threading.Event(), threading.Event()

        def slow(body):
            waiting.set()
            release.wait(2)
            return answer(body, "reply")

        router = JevRouter("fixture", timeout=0.08, transport=slow)
        result = []
        caller = threading.Thread(
            target=lambda: result.append(router.audience("Anyone free?", 2, "public"))
        )
        caller.start()
        try:
            self.assertTrue(waiting.wait(1))
            self.assertIsNone(router.speech_act("hello", False))
            caller.join(1)
            self.assertEqual(result, [None])
            self.assertEqual(router.snapshot()["state"], "timeout")
        finally:
            release.set()
            caller.join(1)
        self.assertIsNone(router.audience("Anyone free?", 2, "public"))
        self.assertEqual(router.snapshot()["calls"], 1)

    def test_unauthorized_rate_limit_and_quota_errors_fall_back_without_retries(self):
        for status in (401, 402, 403, 429, 503):
            with patch("cardinal_jev.http.client.HTTPSConnection") as dial:
                client = dial.return_value
                client.getresponse.return_value.status = status
                router = JevRouter("fixture")
                self.assertIsNone(router.speech_act("How is it going?", False))
                self.assertIsNone(router.speech_act("Another turn", False))
                if status == 402:
                    self.assertEqual(
                        router.snapshot()["state"], "prepaid credits required"
                    )
                client.request.assert_called_once()
                client.close.assert_called_once()

    def test_only_current_social_body_can_submit_a_group_turn(self):
        entered, release = threading.Event(), threading.Event()

        def choose(body):
            entered.set()
            release.wait(2)
            return answer(body, "reply")

        brain = Mock(
            endpoint=None, jev=JevRouter("fixture", timeout=1.0, transport=choose)
        )
        game = GameBodies(brain)
        session = str(uuid4())
        claim = dict(
            session=session, account="Rook", profile_id=str(uuid4()), chat_mode="social"
        )
        self.assertTrue(game.dispatch("claim", claim, remote=True)["jev_attention"])
        data = dict(
            session=session,
            text="Does anyone know the way?",
            channel="public",
            nearby=3,
        )
        for changes in (dict(channel="whisper"), dict(nearby=1), dict(text="")):
            with self.assertRaises(ValueError):
                game.dispatch("attention", {**data, **changes}, remote=True)

        def classify():
            with self.assertRaises(BodyConflict):
                game.dispatch("attention", data, remote=True)

        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(1) as pool:
            result = pool.submit(classify)
            try:
                self.assertTrue(entered.wait(1))
                self.assertTrue(
                    game.dispatch("release", {"session": session}, remote=True)[
                        "released"
                    ]
                )
            finally:
                release.set()
            result.result()
        game.dispatch("claim", {**claim, "chat_mode": "replies"}, remote=True)
        self.assertIsNone(game.dispatch("attention", data, remote=True)["choice"])
        self.assertEqual(brain.jev.snapshot()["calls"], 1)

    def test_reply_wait_observes_the_durable_queue_and_does_not_acknowledge(self):
        from cardinal_minecraft import MinecraftBridge
        from collections import deque

        bridge = MinecraftBridge.__new__(MinecraftBridge)
        bridge.condition, bridge.session, bridge.stopping, bridge.out = (
            threading.Condition(),
            "current",
            False,
            deque(),
        )
        command = {"seq": 3, "text": "Let's go."}
        with bridge.condition:
            bridge.out.extend(({"seq": 2, "text": "Earlier."}, command))
        self.assertEqual(bridge.wait_for_speech("current", 2), command)
        self.assertIsNone(bridge.wait_for_speech("current", 3, timeout=0.001))
        self.assertIsNone(bridge.wait_for_speech("old", 0))
        self.assertEqual(len(bridge.out), 2)

    def test_manager_changes_keys_only_after_a_successful_sample_and_can_disable_it(
        self,
    ):
        from cardinal_minecraft import MinecraftBridge

        bridge = MinecraftBridge.__new__(MinecraftBridge)
        bridge.condition, bridge.jev = threading.Condition(), JevRouter("")
        self.assertEqual(bridge.configure_jev({"action": "test"})["state"], "no key")
        original = bridge.jev

        def verify_key(key):
            router = JevRouter(
                key,
                transport=lambda b: answer(b, "question") if key == "accepted" else {},
            )
            return router

        with patch("cardinal_minecraft.JevRouter", side_effect=verify_key):
            self.assertFalse(
                bridge.configure_jev({"action": "connect", "key": "invalid"})[
                    "verified"
                ]
            )
            self.assertIs(original, bridge.jev)
            self.assertTrue(
                bridge.configure_jev({"action": "connect", "key": "accepted"})[
                    "verified"
                ]
            )
            self.assertNotIn("accepted", str(bridge.jev.snapshot()))
            self.assertTrue(bridge.configure_jev({"action": "test"})["verified"])
            self.assertFalse(bridge.configure_jev({"action": "disconnect"})["enabled"])
