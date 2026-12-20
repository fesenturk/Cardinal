import unittest

from cardinal_activity import activity_observations
from embodied_actions import food_targets
from embodied_objects import label_fact, physical_request, possessions, receive_items


class ObjectGroundingTests(unittest.TestCase):
    def setUp(self):
        self.body = {"hotbar": 2, "held": "honey_bottle"}
        self.uuid = "64638f04-9e24-4abe-8a41-05086536f762"
        receive_items(
            self.body,
            {
                "items": [
                    {
                        "name": "Ember Dew",
                        "material": "honey_bottle",
                        "amount": 1,
                        "slot": 1,
                        "consumable": True,
                        "use_animation": "drink",
                    },
                    {
                        "name": "honey bottle",
                        "material": "honey_bottle",
                        "amount": 2,
                        "slot": 3,
                        "consumable": True,
                    },
                    {
                        "name": "Winter Log",
                        "material": "written_book",
                        "amount": 1,
                        "slot": 6,
                        "pages": 4,
                    },
                ],
                "ground_items": [
                    {
                        "name": "Moon Dial",
                        "material": "clock",
                        "amount": 1,
                        "id": self.uuid,
                        "distance": 4.8,
                    }
                ],
            },
        )
        self.targets = food_targets({"player_action": self.body}, None, {})

    def request(self, line):
        return physical_request(line, self.body, self.targets)

    def test_renaming_does_not_change_which_stack_is_used(self):
        op, handle, _ = self.request("Please drink the Ember Dew.")
        self.assertEqual(
            (op, self.targets[handle].slot, self.targets[handle].name),
            ("consume", 1, "Ember Dew"),
        )
        self.assertEqual(
            activity_observations({"player_action": self.body})["holding"], "Ember Dew"
        )
        public = possessions("What is Ember Dew?", self.body)
        self.assertEqual(public["carrying"][0]["name"], "Ember Dew")
        self.assertNotIn("honey_bottle", str(public))

    def test_paraphrases_bind_to_actual_drop_and_arbitrary_book(self):
        op, name, args = self.request("Please collect the Moon Dial I dropped.")
        self.assertEqual(
            (op, name, args), ("pickup", "Moon Dial", {"drop_id": self.uuid})
        )
        op, name, args = self.request("Please read page three of Winter Log to me.")
        self.assertEqual(
            (op, name, args),
            (
                "read",
                "Winter Log",
                {"item_slot": 6, "material": "written_book", "page": 3},
            ),
        )
        self.assertEqual(
            self.request("Come sit on that chair please.")[:2], ("sit", "chair")
        )
        self.assertEqual(self.request("You can sit down, my friend.")[:2], ("sit", ""))

    def test_social_references_do_not_authorize_a_physical_action(self):
        self.assertEqual(self.request("Can we have a talk over Ember Dew?")[0], "chat")
        self.assertEqual(
            self.request("What is the name of the item I just dropped?")[0], "chat"
        )
        self.assertEqual(self.request("Don't pick that up.")[0], "chat")
        self.assertIsNone(physical_request("Please take the item.", {}, {}))

    def test_possessions_include_a_label_beyond_the_held_slot_and_skip_invalid_stacks(
        self,
    ):
        self.body["hotbar"] = 7
        facts = possessions("What is the name of the drink I gave you?", self.body)
        self.assertEqual(facts["in_hand"], "Winter Log")
        self.assertIn(
            ("Ember Dew", True),
            [(i["name"], i.get("labelled")) for i in facts["carrying"]],
        )
        self.assertEqual(self.request("Who wrote Winter Log?")[0], "chat")
        receive_items(
            self.body,
            {
                "items": [{"name": "unused", "material": "stick", "amount": 1}],
                "ground_items": [
                    {"name": "unused", "material": "stick", "id": "-" * 36, "amount": 1}
                ],
            },
        )
        self.assertEqual((self.body["items"], self.body["ground_items"]), ([], []))

    def test_metadata_queries_follow_measured_fields_and_leave_opinions_open(self):
        observations = {
            "carrying": [{"name": "Winter Log", "author": "Ada", "pages": 4}]
        }
        self.assertEqual(
            label_fact("Who wrote Winter Log?", observations),
            {"item": "Winter Log", "field": "author", "value": "Ada"},
        )
        self.assertEqual(
            label_fact("How many pages does Winter Log contain?", observations)[
                "value"
            ],
            "4",
        )
        self.assertIsNone(label_fact("Did you enjoy Winter Log?", observations))
        observations["carrying"].append({"name": "Winter Log", "author": "Mina"})
        self.assertIsNone(label_fact("Who wrote Winter Log?", observations))

    def test_advice_can_refer_to_a_possession_without_injecting_an_unrelated_inventory(
        self,
    ):
        self.assertFalse(
            possessions(
                "Which supplies should I pack for an overnight hike?",
                self.body,
                require_reference=True,
            )
        )
        self.assertEqual(
            possessions(
                "Should I bring the Winter Log?", self.body, require_reference=True
            )["carrying"][0]["name"],
            "Winter Log",
        )
        self.assertTrue(
            possessions(
                "What do you have in your bag that I could borrow?",
                self.body,
                require_reference=True,
            )
        )


if __name__ == "__main__":
    unittest.main()
