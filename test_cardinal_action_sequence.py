import unittest
from unittest.mock import patch
from cardinal_action_sequence import confirmed, execute, parse_sequence, resolve


class SequenceTests(unittest.TestCase):
    def setUp(self):
        import torch

        torch.set_num_threads(1)

    def test_parenthetical_and_negative_requests_do_not_start(self):
        body = {"items": []}
        for line in (
            "If you pick it up, then drink it, what would happen?",
            "Don't pick it up, then drink it.",
            'He said "pick it up, then drink it".',
        ):
            self.assertFalse(parse_sequence(line, body))

    def test_waits_for_the_actual_item_and_rejects_a_stale_or_wrong_receipt(self):
        command = dict(verb="pickup", drop_id="27")
        result = dict(
            verb="pickup",
            request=1,
            state="done",
            item=dict(id="28", name="gift", material="stick"),
            items=[dict(name="gift", material="stick", amount=1)],
        )
        self.assertFalse(confirmed(command, result))
        result["item"]["id"] = "27"
        self.assertTrue(confirmed(command, result))
        self.assertFalse(
            resolve(
                ("consume", "drink it"),
                {"player_action": {"items": [dict(name="Tea", material="stick")]}},
                dict(name="Tea", material="honey_bottle"),
                {},
            )
        )

    def test_failed_seat_stops_before_consumption(self):
        steps = [("chair", "sit on the chair"), ("consume", "drink it")]
        sent = []

        def send(command):
            sent.append(command)
            return dict(verb="sit", state="done", request=1)

        with patch(
            "cardinal_action_sequence.resolve",
            return_value={"verb": "sit", "arg": "chair"},
        ):
            result = execute(steps, lambda: {}, send, lambda f: {}, lambda f: True)
        self.assertEqual(len(sent), 1)
        self.assertFalse(result["confirmed"])

    def test_item_label_can_include_a_conjunction(self):
        body = {
            "items": [],
            "ground_items": [dict(name="Ink and Quill", material="book")],
        }
        parsed = parse_sequence("Pick up the Ink and Quill, then read it.", body)
        self.assertEqual([op for op, _ in parsed], ["pickup", "read"])

    def test_seating_between_pickup_and_consumption(self):
        body = {
            "items": [],
            "ground_items": [dict(name="Clover", material="honey_bottle")],
        }
        parsed = parse_sequence(
            "Pick up Clover, sit on the chair, then drink it.", body
        )
        self.assertEqual([op for op, _ in parsed], ["pickup", "chair", "consume"])
