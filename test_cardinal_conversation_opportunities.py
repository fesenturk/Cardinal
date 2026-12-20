"""Check real-time eligibility, continuity of sight and unsolicited speech cadence."""

import unittest

from cardinal_initiative import ConversationOpportunities


class ConversationTimingTest(unittest.TestCase):
    def setUp(self):
        self.watch = ConversationOpportunities()
        self.visitor = dict(detail="clear", id="visitor-id", name="Robin", distance=3)

    def candidate(self, now, *people):
        return self.watch.choose(self.watch.observe(people, now), now)

    def test_unrecognized_distant_and_absent_people_cannot_trigger_speech(self):
        for now in range(15):
            self.assertIsNone(
                self.candidate(
                    now,
                    {"detail": "silhouette", "distance": 2},
                    {**self.visitor, "distance": 11},
                )
            )
        self.assertIsNone(self.candidate(15))

    def test_needs_a_settled_listener_and_rechecks_after_a_pause(self):
        self.assertIsNone(self.candidate(0, self.visitor))
        self.assertIsNone(self.candidate(2))
        self.assertIsNone(self.candidate(3, self.visitor))
        self.assertIsNone(self.candidate(6, self.visitor))
        self.assertEqual(self.candidate(7, self.visitor), self.visitor)
        self.watch.next_attempt = 7 + self.watch.reconsider_seconds
        for now in range(8, 52):
            self.assertIsNone(self.candidate(now, self.visitor))
        self.assertEqual(self.candidate(52, self.visitor), self.visitor)

    def test_one_unanswered_opening_per_encounter_and_space_after_reply(self):
        self.candidate(0, self.visitor)
        self.candidate(4, self.visitor)
        self.watch.offered(self.visitor["id"], 4)
        for now in range(5, 151):
            self.assertIsNone(self.candidate(now, self.visitor))
        self.watch.heard("robin", 150)
        for now in range(151, 190):
            self.assertIsNone(self.candidate(now, self.visitor))
        self.assertEqual(self.candidate(190, self.visitor), self.visitor)

    def test_different_people_keep_separate_unanswered_openers(self):
        second = {**self.visitor, "name": "Ellis", "id": "other-id", "distance": 5}
        self.candidate(0, self.visitor, second)
        self.watch.offered(self.candidate(4, self.visitor, second)["id"], 4)
        for now in range(5, 124):
            self.assertIsNone(self.candidate(now, self.visitor, second))
        self.assertEqual(self.candidate(124, self.visitor, second), second)
        self.assertIsNone(self.candidate(142, self.visitor))
        self.assertEqual(self.candidate(146, self.visitor), self.visitor)

    def test_a_new_player_can_be_noticed_before_a_voluntary_greeting(self):
        self.assertEqual(self.watch.noticing([self.visitor], 1), "Robin")
        self.candidate(1, self.visitor)
        self.assertEqual(self.watch.noticing([self.visitor], 5), "Robin")
        self.assertIsNone(self.watch.noticing([self.visitor], 10))
        self.watch.heard("Robin", 10)
        different = {**self.visitor, "name": "Ellis", "id": "different"}
        self.assertIsNone(self.watch.noticing([different], 11))

    def test_silence_for_nearest_player_leaves_room_to_address_someone_else(self):
        second = {**self.visitor, "name": "Ellis", "id": "other-id", "distance": 5}
        self.candidate(0, self.visitor, second)
        self.assertTrue(self.watch.people[self.visitor["id"]].present_at_attach)
        first = self.candidate(4, self.visitor, second)
        self.watch.people[first["id"]].last_considered = 4
        self.watch.next_attempt = 49
        for now in range(5, 49):
            self.assertIsNone(self.candidate(now, self.visitor, second))
        self.assertEqual(self.candidate(49, self.visitor, second), second)


if __name__ == "__main__":
    unittest.main()
