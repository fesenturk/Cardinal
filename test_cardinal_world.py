import tempfile
from pathlib import Path
import unittest

import torch
from cardinal_brain import ResidentBrain
from cardinal_world import Courtyard, Resident


class CourtyardTest(unittest.TestCase):
    def test_hidden_event_is_not_a_witnessed_memory(self):
        w = Courtyard(pos=(2, 2), tick=1)
        _, events = w.advance("wait")
        self.assertEqual(w.scarf, "wicker basket")
        self.assertFalse(any("scarf" in e for e in events))
        with self.assertRaises(ValueError):
            w.advance("drink")

    def test_neural_signs_and_body_sensitivity(self):
        a, b = ResidentBrain(11), ResidentBrain(11)
        w = Courtyard(thirst=0.0)
        a.sense(w.sensors())
        w.thirst = 1.0
        b.sense(w.sensors())
        self.assertGreater(float(b.rates[:25].mean() - a.rates[:25].mean()), 0.50)
        groups = a.recurrent.reshape(250, 10, 25)
        self.assertTrue(
            (groups[:, :, :20] >= 0).all() and (groups[:, :, 20:] <= 0).all()
        )

    def test_resume_after_motor_learning(self):
        r = Resident(3)
        r.act(lambda m, b: "drink")
        with tempfile.TemporaryDirectory() as folder:
            where = Path(folder) / "r.pt"
            r.save(where)
            other = Resident.load(where)
            for k, v in r.brain.state_dict().items():
                self.assertTrue(torch.equal(v, other.brain.state_dict()[k]))
            self.assertEqual(r.act(lambda m, b: "wait"), other.act(lambda m, b: "wait"))

    def test_arbitrary_generated_text_is_never_an_executable_action(self):
        r = Resident()
        row = r.act(lambda m, b: "invent a different action entirely", motor=False)
        self.assertFalse(row["accepted"])
        self.assertEqual(row["executed"], "wait")


if __name__ == "__main__":
    unittest.main()
