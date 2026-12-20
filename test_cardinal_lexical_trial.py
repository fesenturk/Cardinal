import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from cardinal_lexical_trial import open_rows


class MaterializedTrialTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / "old"
        self.other = Path(tmp.name) / "new"
        self.old = np.arange(3 * 34, dtype="u1").reshape(3, 34)
        self.new = self.old.copy()
        self.new[1, 3] += 1
        hashes = []
        for p, arr, b in (
            (self.base, self.old, [0.0, 0.0, 0.0]),
            (self.other, self.new, [0.0, 0.5, 0.0]),
        ):
            p.mkdir()
            data = arr.tobytes()
            hashes.append(hashlib.sha256(data).hexdigest())
            (p / "readout.q8").write_bytes(data)
            np.save(p / "lexical-bias.npy", np.asarray(b, dtype="f4"))
            (p / "lexical.json").write_text(
                json.dumps(
                    dict(
                        rows=3,
                        vocabulary=3,
                        validation={"readout": {"sha256": hashes[-1]}},
                    )
                ),
                encoding="utf8",
            )
        self.receipt = dict(ids=[1], parent_readout=hashes[0], readout_sha256=hashes[1])
        (self.other / "lexical-row-fit.json").write_text(
            json.dumps(self.receipt), encoding="utf8"
        )

    def model(self, cached):
        table = np.memmap(
            self.base / "readout.q8", dtype="u1", mode="r", shape=self.old.shape
        )
        return SimpleNamespace(
            directory=self.base,
            device="cpu",
            config={"widths": [32]},
            bias=torch.zeros(3),
            lex=SimpleNamespace(
                tensors={"readout": SimpleNamespace(data=table)},
                cache={"readout": torch.from_numpy(self.old.copy())} if cached else {},
            ),
        )

    def test_existing_and_new_cache_restored_after_interruption(self):
        for cached in (True, False):
            model = self.model(cached)
            if cached:
                with torch.inference_mode():
                    model.lex.cache["readout"] = model.lex.cache["readout"].clone()
            with self.assertRaisesRegex(RuntimeError, "cancel"):
                with open_rows(model, self.other):
                    np.testing.assert_array_equal(
                        model.lex.tensors["readout"].data, self.new
                    )
                    self.assertEqual(float(model.bias[1]), 0.5)
                    if not cached:
                        with torch.inference_mode():
                            model.lex.cache["readout"] = torch.from_numpy(
                                model.lex.tensors["readout"].data.copy()
                            ).clone()
                    np.testing.assert_array_equal(
                        model.lex.cache["readout"].numpy(), self.new
                    )
                    raise RuntimeError("cancel")
            np.testing.assert_array_equal(model.lex.cache["readout"].numpy(), self.old)
            np.testing.assert_array_equal(model.lex.tensors["readout"].data, self.old)
            self.assertEqual(float(model.bias.sum()), 0.0)

    def test_refuses_row_outside_training_receipt(self):
        self.new[2, 3] += 1
        (self.other / "readout.q8").write_bytes(self.new.tobytes())
        with self.assertRaisesRegex(ValueError, "undeclared"):
            with open_rows(self.model(True), self.other):
                pass
