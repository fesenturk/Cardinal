import gc
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from simulation_training import native_profile as native
from simulation_training.run import DOMAINS, prepare, run


class TokenizerFixture:
    def encode(self, text):
        return {"one choice": [9, 4], "one alternative": [9, 5]}[text]


class NativeCPUFixture:
    """Small deterministic hidden-state source; the sparse readout uses the shipped native implementation."""

    def __init__(self, directory):
        from cardinal_model import Cardinal

        self.config = json.loads((directory / "config.json").read_text(encoding="utf8"))
        self.tokenizer = TokenizerFixture()
        self.bias = torch.zeros(13)
        self.lex = type(
            "Table",
            (),
            {"linear": lambda this, key, hidden: torch.zeros((len(hidden), 13))},
        )()
        self.expression = self.somatic = self.pragmatic = self.distilled = None
        for component in ("expression", "somatic"):
            if filename := self.config.get(component + "_weights"):
                setattr(self, component, load_file(str(directory / filename)))
        self.physiology = None
        self.set_physiology = Cardinal.set_physiology.__get__(self)
        self.readout = Cardinal.readout.__get__(self)

    def new_cache(self, messages):
        if self.expression is None:
            return {}
        features = torch.zeros(24)
        return {
            "expression": (
                self.expression["weight"] @ features + self.expression["bias"]
            ).sigmoid()
        }

    def prompt(self, messages):
        return [2, 3]

    def features(self, ids, cache):
        # The preference candidates share the first completion token, 9.
        if ids != [2, 3, 9]:
            raise AssertionError("Matched answer prefix was not teacher forced")
        return torch.tensor([[0.8, 0.5, 0.3, -0.5, 0.14, 0.73, 0.16, 0.90]])

    def decode(self, messages, limit, temperature, top_p, seed, stats):
        cache = self.new_cache(messages)
        logits = self.readout(self.features([2, 3, 9], cache), cache)
        stats.update(stop="stop", completion_tokens=2)
        yield "one choice" if logits[4] > logits[5] else "one alternative"


class NativeProfileTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "different-fusion"
        self.source.mkdir()
        native.atomic_json(
            self.source / "config.json",
            dict(
                architecture="cardinal-coupled-text-v1",
                model_id="Original",
                context=128,
                widths=[4, 4],
                parameters=1234,
            ),
        )
        (self.source / "blocks.bin").write_bytes(b"fixture source backbone")
        records = []
        for split in ("train", "validation"):
            for group in sorted(DOMAINS):
                state_names = ("warm", "guarded") if group == "emotion" else (None,)
                for state in state_names:
                    question = f"The {split} {group} fixture for {{{{resident}}}}."
                    answers = (
                        ["one choice", "one alternative"]
                        if state != "guarded"
                        else ["one alternative", "one choice"]
                    )
                    row = dict(
                        id=split + group + str(state),
                        group=group,
                        split=split,
                        messages=[dict(role="user", content=question)],
                        chosen=answers[0],
                        rejected=answers[1],
                    )
                    if state:
                        row.update(state=state, pair_id=split + "-same-input")
                    records.append(row)
        (self.root / "fixture.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records), encoding="utf8"
        )
        self.profile = self.root / "profile.json"
        native.atomic_json(
            self.profile,
            dict(
                resident="Juniper",
                place="Orchard",
                curriculum="fixture.jsonl",
                individuality=False,
                states={"warm": {"affiliation": 1}, "guarded": {"affiliation": -1}},
                training=dict(
                    native_rank=4,
                    native_steps=100,
                    native_lr=0.05,
                    model_alias="Orchard-Candidate",
                ),
            ),
        )
        self.out = self.root / "result"

    def test_autodetect_fits_all_domains_and_reloads_native_numeric_intervention(self):
        original = native.train_native

        def local_fit(profile, source, dest, alias):
            return original(
                profile,
                source,
                dest,
                alias,
                loader=lambda folder, budget: (NativeCPUFixture(folder), 1),
            )

        with patch.object(native, "train_native", side_effect=local_fit):
            report = run(self.profile, self.out, fit=True, model_override=self.source)
        self.assertEqual(native.verified(self.out), report)
        self.assertEqual(report["checkpoint_alias"], "Orchard-Candidate")
        self.assertEqual(set(report["fit"]["groups"]), DOMAINS)
        for split in ("train", "validation"):
            weights = [
                round(group[split]["total_weight"], 5)
                for group in report["fit"]["groups"].values()
            ]
            self.assertEqual(len(set(weights)), 1)
        self.assertLess(
            report["fit"]["validation_after"], report["fit"]["validation_before"]
        )
        self.assertEqual(
            json.loads((self.source / "config.json").read_text(encoding="utf8"))[
                "model_id"
            ],
            "Original",
        )
        candidate = NativeCPUFixture(self.out)
        _, rows, _ = prepare(self.profile)
        eb = native.random_basis(8, 4, 971)
        evaluated = native.capture(
            candidate,
            1,
            rows,
            candidate.config["somatic_channels"],
            eb,
            candidate.somatic["basis"],
        )
        self.assertTrue(
            all(r["margin"] > 0 for r in evaluated),
            [(r["id"], r["margin"]) for r in evaluated],
        )
        self.assertEqual(
            (self.out / "blocks.bin").read_bytes(),
            (self.source / "blocks.bin").read_bytes(),
        )
        from simulation_training.package import package

        packaged = package(self.out, self.root / "exported")
        artifact = native.verified(packaged)
        self.assertEqual(artifact["source"], "reference")
        names, fingerprints, generate = native.paired_generator(
            packaged, loader=lambda folder, budget: (NativeCPUFixture(folder), 1)
        )
        self.assertNotEqual(fingerprints[names[0]], fingerprints[names[1]])
        turns = [dict(role="user", content="An independent visitor asks.")]
        self.assertNotEqual(
            generate(names[1], turns, {"affiliation": 1}, 20)["text"],
            generate(names[1], turns, {"affiliation": -1}, 20)["text"],
        )
        self.assertEqual(
            generate(names[0], turns, {"affiliation": 1}, 20)["text"], "one alternative"
        )
        del candidate
        gc.collect()
        (self.out / "profile-somatic.safetensors").write_bytes(b"tamper")
        with self.assertRaisesRegex(ValueError, "checksum"):
            native.verified(self.out)

    def test_generic_pipeline_runs_paired_native_chat_endpoint(self):
        from simulation_training import pipeline

        native.train_native(
            self.profile,
            self.source,
            self.out,
            "Saffron",
            loader=lambda folder, budget: (NativeCPUFixture(folder), 1),
        )
        cases = self.root / "heldout.jsonl"
        cases.write_text(
            "".join(
                json.dumps(
                    dict(
                        id=g,
                        domain=g,
                        messages=[
                            dict(role="user", content="Another " + g + " question?")
                        ],
                        criterion="A fixture response.",
                    )
                )
                + "\n"
                for g in sorted(DOMAINS)
            ),
            encoding="utf8",
        )
        with patch.object(
            native,
            "open_model",
            side_effect=lambda folder, budget: (NativeCPUFixture(folder), 1),
        ):
            status = pipeline.execute(
                self.profile, self.source, self.out, cases, None, "auto", 0, True
            )
        self.assertIsNone(status["qualified"])
        audit = Path(status["grades"]).parent
        old, new = [
            json.loads((audit / (k + ".json")).read_text(encoding="utf8"))
            for k in ("baseline", "candidate")
        ]
        self.assertEqual(
            {r["reported_model"] for r in old["answers"]}, {"Saffron-reference"}
        )
        self.assertEqual({r["reported_model"] for r in new["answers"]}, {"Saffron"})
        self.assertTrue(all(r["reply"] == "one choice" for r in new["answers"]))


if __name__ == "__main__":
    unittest.main()
