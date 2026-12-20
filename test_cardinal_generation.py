import codecs
import unittest

import torch

from balanced_tokenizer import Tokenizer
from cardinal_generation import cycle, safe_next


class GenerationTest(unittest.TestCase):
    def test_gpu_weight_warmup_yields_to_players_and_memory_pressure(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from cardinal_host_weights import DecodeTransfers

        transfers = SimpleNamespace(
            mode="registered_trim",
            lexicon=SimpleNamespace(cache={"readout": 1}),
            registered_bytes=0,
            next_memory_check=1.0,
        )

        def register():
            self.assertEqual(transfers.next_memory_check, 0.0)
            transfers.next_memory_check = 1.0
            transfers.registered_bytes += 128

        transfers.register_next = Mock(side_effect=register)
        DecodeTransfers.warm_host_weights(
            transfers, lambda: transfers.registered_bytes >= 256
        )
        self.assertEqual(transfers.register_next.call_count, 2)
        transfers.register_next = Mock()
        DecodeTransfers.warm_host_weights(transfers, lambda: False)
        transfers.register_next.assert_called_once()
        transfers.mode = "stock"
        DecodeTransfers.warm_host_weights(transfers, lambda: False)
        transfers.register_next.assert_called_once()

    def test_arriving_player_reserves_prefill_and_abandoned_notices_expire(self):
        from concurrent.futures import ThreadPoolExecutor
        from balanced_serve import InferenceQueue

        queue = InferenceQueue()

        def run(kind):
            with queue.request(kind):
                return kind

        with ThreadPoolExecutor(2) as pool:
            queue.expect_player(1.0)
            pending = pool.submit(run, "initiative")
            self.assertTrue(queue.higher_priority_waiting("initiative"))
            self.assertEqual(pool.submit(run, "interactive").result(1), "interactive")
            self.assertEqual(pending.result(1), "initiative")
            queue.expect_player(0.02)
            self.assertEqual(pool.submit(run, "background").result(1), "background")

    def test_player_interrupts_only_speculative_observation_prefill(self):
        import json
        import threading
        import time
        from concurrent.futures import ThreadPoolExecutor
        from types import MethodType, SimpleNamespace
        from balanced_serve import InferenceQueue
        from cardinal_model import Cardinal
        from cardinal_serve import select_observation
        from cardinal_world import INFERENCE_WORKLOAD, checkpoint_request

        messages = [{"role": "user", "content": "Choose an action."}]
        options = ["rest", "explore"]
        workload = INFERENCE_WORKLOAD.set("background")
        try:
            settings = json.loads(checkpoint_request(messages, 8, True, options).data)[
                "metadata"
            ]
            self.assertTrue(settings["yield_to_player"])
            self.assertNotIn(
                "yield_to_player",
                json.loads(checkpoint_request(messages, 8, True).data)["metadata"],
            )
        finally:
            INFERENCE_WORKLOAD.reset(workload)

        entered, proceed = threading.Event(), threading.Event()
        queue = InferenceQueue()
        chunks = []

        def forward(ids, cache):
            chunks.append(len(ids))
            entered.set()
            self.assertTrue(proceed.wait(3))
            return torch.tensor([0.0, 1.0])

        tokenizer = SimpleNamespace(encode=lambda text: [int(text.strip() == "B")])
        model = SimpleNamespace(
            config={"context": 1024},
            prompt=lambda _: list(range(769)),
            new_cache=dict,
            forward=forward,
            advance_prompt=forward,
            tokenizer=tokenizer,
        )
        model.prefill = MethodType(Cardinal.prefill, model)

        def plan():
            with queue.request("background"):
                return select_observation(
                    model, messages, options, player_waiting=queue.interactive_waiting
                )

        def player():
            with queue.request("interactive"):
                return len(chunks)

        with ThreadPoolExecutor(2) as pool:
            task = pool.submit(plan)
            self.assertTrue(entered.wait(3))
            visitor = pool.submit(player)
            try:
                deadline = time.monotonic() + 3
                while not queue.interactive_waiting() and time.monotonic() < deadline:
                    time.sleep(0.002)
                self.assertTrue(queue.interactive_waiting())
            finally:
                proceed.set()
            self.assertIsNone(task.result())
            self.assertEqual(visitor.result(), 1)
        chunks.clear()
        self.assertEqual(
            select_observation(
                model, messages, options, player_waiting=queue.interactive_waiting
            ),
            "explore",
        )
        self.assertEqual(chunks, [128] * 6 + [1])

    def test_prefill_retains_recurrent_state_and_only_scores_the_last_chunk(self):
        from cardinal_model import Cardinal

        class CountingModel(Cardinal):
            def __init__(self):
                self.readouts = 0

            def features(self, ids, cache, **kwargs):
                for token in ids:
                    cache["state"] = (cache["state"] * 31 + token) % 257
                return torch.tensor([cache["state"]], dtype=torch.float32)

            def readout(self, hidden, cache):
                self.readouts += 1
                return torch.stack((hidden, -hidden)).flatten()

        for size in (1, 128, 129, 256, 769):
            model = CountingModel()
            ids = list(range(size))
            old, new = {"state": 15}, {"state": 15}
            for start in range(0, size, 128):
                expected = model.forward(ids[start : start + 128], old)
            model.readouts = 0
            observed = model.prefill(ids, new)
            self.assertEqual(model.readouts, 1)
            self.assertTrue(torch.equal(observed, expected))
            self.assertEqual(old, new)
            self.assertTrue(
                torch.equal(model.forward([7], old), model.forward([7], new))
            )

    def test_batched_motor_labels_preserve_single_duplicate_and_divergent_spellings(
        self,
    ):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from cardinal_serve import observation_choice

        encode = Mock(
            side_effect={
                "A": [2],
                " A": [2],
                "B": [3],
                " B": [1, 3],
                "C": [5],
                " C": [6],
            }.__getitem__
        )
        model = SimpleNamespace(tokenizer=SimpleNamespace(encode=encode))
        options = ["rest", "walk", "explore"]
        for dtype in (torch.float32, torch.float16):
            for seed in range(12):
                logits = torch.randn(
                    8, dtype=dtype, generator=torch.Generator().manual_seed(seed)
                )
                reference = torch.stack(
                    [logits[ids].logsumexp(0) for ids in ([2, 2], [3], [5, 6])]
                )
                self.assertEqual(
                    observation_choice(model, logits, options),
                    options[int(reference.argmax())],
                )
        self.assertEqual(encode.call_count, 6)

    def test_learned_initial_state_is_scoped_to_an_unframed_request(self):
        from cardinal_model import Cardinal

        model = object.__new__(Cardinal)
        model.blocks = {"qwen": [None], "gemma": [None]}
        model.experience = {
            "qwen.0.memory": torch.ones(3),
            "gemma.0.keys": torch.ones(1, 2),
        }
        model.expression = None
        model.config = {"experience_length": 7}
        user = [{"role": "user", "content": "What a day."}]
        first = model.new_cache(user)
        second = model.new_cache(user)
        first["qwen"][0]["memory"] = first["qwen"][0]["memory"] * 4
        self.assertTrue(torch.equal(second["qwen"][0]["memory"], torch.ones(3)))
        self.assertEqual(second["gemma"][0]["position"], 7)
        framed = [{"role": "system", "content": "The window is open."}, *user]
        self.assertEqual(model.new_cache(framed)["qwen"], [{}])
        self.assertEqual(model.experience_length(framed), 0)

    def test_standalone_profile_preserves_the_single_user_message(self):
        from cardinal_profile import chat_messages

        turn = [{"role": "user", "content": "Tell me your name."}]
        self.assertEqual(chat_messages(turn, profile="bare"), turn)
        self.assertEqual(chat_messages(turn)[0]["role"], "system")
        self.assertEqual(
            chat_messages(
                [{"role": "system", "content": "Write a haiku."}, *turn], profile="bare"
            )[0]["content"],
            "Write a haiku.",
        )

    def setUp(self):
        self.tokenizer = Tokenizer([bytes([i]) for i in range(256)], [1] * 256)
        self.stream = codecs.getincrementaldecoder("utf-8")()

    def pick(self, ids, history=(), remaining=4):
        logits = torch.full((self.tokenizer.size,), -100.0)
        for score, token in enumerate(reversed(ids), 1):
            logits[token] = float(score)
        return safe_next(
            logits,
            self.tokenizer,
            list(history),
            self.stream,
            remaining,
            0,
            0.95,
            None,
            {},
        )

    def test_preserves_normal_greedy_token(self):
        self.assertEqual(self.pick([71, 72]), 71)

    def test_invalid_byte_cannot_start_output(self):
        self.assertEqual(self.pick([6 + 0x80, 6 + ord("a")]), 6 + ord("a"))

    def test_pending_character_requires_a_continuation(self):
        self.stream.decode(bytes([0xC5]))
        self.assertEqual(self.pick([1, 6 + ord("x"), 6 + 0x9F]), 6 + 0x9F)
        self.assertEqual(self.stream.decode(bytes([0x9F])), "ş")

    def test_incomplete_last_byte_is_avoided(self):
        self.assertEqual(self.pick([6 + 0xC5, 1], remaining=1), 1)

    def test_cycle_detection_is_independent_of_words(self):
        self.assertTrue(cycle([30, 41, 30, 41, 30], 41))
        self.assertFalse(cycle([30, 41, 30, 41, 30], 49))
        self.assertEqual(self.pick([30, 41], history=[30, 30]), 41)


if __name__ == "__main__":
    unittest.main()
