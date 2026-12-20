import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from simulation_training.pipeline import release_gate
from simulation_training.run import DOMAINS, HERE, prepare


class CurriculumIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.profile = json.loads(
            (HERE / "cardinal.profile.json").read_text(encoding="utf8")
        )
        self.records = [
            json.loads(line)
            for line in (HERE / "curriculum.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        ]

    def prepare_rows(self, rows):
        with TemporaryDirectory() as path:
            root = Path(path)
            (root / "curriculum.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows), encoding="utf8"
            )
            profile = root / "profile.json"
            profile.write_text(json.dumps(self.profile), encoding="utf8")
            return prepare(profile)

    def test_equal_aggregate_training_weight_even_with_more_identity_examples(self):
        extra = {
            **self.records[0],
            "id": "unique",
            "messages": [
                {"role": "user", "content": "Have we met in the village square?"}
            ],
        }
        _, rows, report = self.prepare_rows([*self.records, extra])
        sums = {
            d: sum(
                r["weight"] for r in rows if r["group"] == d and r["split"] == "train"
            )
            for d in DOMAINS
        }
        self.assertAlmostEqual(max(sums.values()), min(sums.values()))
        self.assertEqual(report["paired_interventions"], 6)

    def test_cannot_train_on_validation_dialogue_or_on_identical_state_contrasts(self):
        duplicate = copy.deepcopy(self.records[0])
        duplicate.update(id="overlap", split="validation")
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.prepare_rows([*self.records, duplicate])
        data = copy.deepcopy(self.records)
        data[-1]["state"] = data[-2]["state"]
        with self.assertRaisesRegex(ValueError, "Duplicate|crossover"):
            self.prepare_rows(data)

    def test_one_evasive_or_missing_domain_fails_full_release_gate(self):
        rows = [dict(id=d, domain=d, candidate={"grade": "pass"}) for d in DOMAINS]
        self.assertTrue(release_gate({"cases": rows})["qualified"])
        self.assertFalse(release_gate({"cases": rows[:-1]})["qualified"])
        rows[0]["candidate"]["grade"] = "partial"
        self.assertFalse(release_gate({"cases": rows})["qualified"])


if __name__ == "__main__":
    unittest.main()
