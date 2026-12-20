import base64
from contextlib import closing
import http.client
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from cardinal_connectome import Connectome
from cardinal_self_model import ResidentSelfModel, RevisionConflict, read_portrait
from cardinal_world_serve import CourtyardServer


def picture(color="red", fmt="PNG"):
    data = io.BytesIO()
    image = Image.new("RGB", (1280, 640), color)
    image.save(data, format=fmt)
    return data.getvalue()


class ResidentSelfTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, original_threads)
        torch.set_num_threads(1)
        cls.circuit = Connectome()

    def test_revision_is_atomic_and_reference_is_resident_specific(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cardinal.pt"
            model = ResidentSelfModel(path, "Cardinal", self.circuit)
            other = ResidentSelfModel(Path(folder) / "kim.pt", "Kim", self.circuit)
            concurrent_editor = ResidentSelfModel(path, "Cardinal", self.circuit)
            start = model.snapshot()
            self.assertIsNone(start["portrait"])
            self.assertIn("Builtmore", start["bio"])
            self.assertNotIn("Builtmore", other.profile()["bio"])
            upload = base64.b64encode(picture(fmt="JPEG")).decode()
            saved = model.update(
                dict(revision=0, bio="I play the cello.", portrait=upload)
            )
            self.assertEqual(
                (saved["portrait"]["width"], saved["portrait"]["height"]), (1024, 512)
            )
            png = model.reference(1)
            self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
            self.assertIsNone(model.reference(0))
            with self.assertRaises(RevisionConflict):
                concurrent_editor.update(dict(revision=0, bio="superseded"))
            self.assertEqual(concurrent_editor.reference(1), png)
            self.assertIsNone(other.reference(None))
            for bad in (
                "xxx",
                base64.b64encode(b"invalid file").decode(),
                base64.b64encode(picture(fmt="GIF")).decode(),
            ):
                with self.assertRaises(ValueError):
                    model.update(
                        dict(revision=1, bio="must not be saved", portrait=bad)
                    )
            self.assertEqual(model.snapshot(), saved)
            model.update(dict(revision=1, bio="I now play the violin."))
            restored = ResidentSelfModel(path, "Cardinal", self.circuit)
            self.assertEqual(restored.reference(2), png)
            self.assertEqual(restored.profile()["bio"], "I now play the violin.")
            with patch("cardinal_self_model.MAX_PIXELS", 10):
                with self.assertRaises(ValueError):
                    read_portrait(png)
            cleared = restored.update(dict(revision=2, bio="", portrait=None))
            self.assertIsNone(cleared["portrait"])
            restored.inject(torch.zeros_like(self.circuit.rates), 4)
            self.assertEqual(restored.snapshot()["activity"]["applications"], 0)
            self.assertFalse(
                ResidentSelfModel(path, "Cardinal", self.circuit).profile()[
                    "has_portrait"
                ]
            )

    def test_recurrent_input_is_specific_and_continues_across_ticks(self):
        with tempfile.TemporaryDirectory() as folder:
            circuit = self.circuit
            model = ResidentSelfModel(Path(folder) / "resident.pt", "Cardinal", circuit)
            self.assertEqual(len(model.fly_cells), 384)
            prior_bio = model.bio_drive.clone()
            self.assertIsNone(circuit.visual.scan)
            with patch.object(circuit, "self_model", model):
                for revision, color in enumerate(("red", "blue")):
                    model.update(
                        dict(
                            revision=revision,
                            bio="I compose symphonies.",
                            portrait=base64.b64encode(picture(color)).decode(),
                        )
                    )
                    self.assertFalse(model.profile()["portrait_impression"])
                    self.assertFalse(torch.equal(model.bio_drive, prior_bio))
                    drive = torch.full_like(circuit.rates, 0.075)
                    start = drive.clone()
                    model.inject(drive, circuit.steps)
                    delta = drive - start
                    self.assertGreater(float(delta[model.bio_cells].sum()), 0.0)
                    self.assertGreater(float(delta[model.fly_cells].sum()), 0.0)
                    self.assertGreater(float(delta[model.visual_cells].sum()), 0.0)
                    signal = delta[model.image_cells]
                    if revision:
                        self.assertFalse(torch.allclose(signal, previous))
                    previous = signal
                    self.assertIn(color, model.profile()["portrait_impression"].lower())
                    circuit.advance(
                        torch.zeros_like(circuit.rates), circuit.spiking.microstep
                    )
                    circuit.advance(
                        torch.zeros_like(circuit.rates), circuit.spiking.microstep
                    )
                    evidence = model.snapshot()["activity"]
                    self.assertEqual(evidence["step"], circuit.steps)
                    self.assertEqual(evidence["applications"], 3)
                    self.assertGreater(evidence["bio_input"], 0.0)
                    self.assertGreater(evidence["portrait_input"], 0.0)
                    self.assertIsNone(circuit.visual.scan)

    def test_rearranging_same_colours_changes_downstream_firing_rates(self):
        # Match the starting tissue, bio, brightness and colour histogram. Only
        # the spatial layout of the uploaded reference differs between runs.
        left = Image.new("RGB", (40, 40), "red")
        left.paste("blue", (20, 0, 40, 40))
        rates = []
        with tempfile.TemporaryDirectory() as folder:
            for index, portrait in enumerate(
                (left, left.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
            ):
                circuit = Connectome()
                model = ResidentSelfModel(
                    Path(folder) / f"resident-{index}.pt", "Cardinal", circuit
                )
                buffer = io.BytesIO()
                portrait.save(buffer, format="PNG")
                model.update(
                    dict(
                        revision=0,
                        bio="I collect postcards.",
                        portrait=base64.b64encode(buffer.getvalue()).decode(),
                    )
                )
                circuit.self_model = model
                drive = torch.zeros_like(circuit.rates)
                for _ in range(4):
                    circuit.advance(drive, circuit.spiking.microstep)
                rates.append(circuit.rates.clone())
        delta = (rates[0] - rates[1]).abs()
        self.assertGreater(delta[model.fly_cells].max().item(), 1e-6)
        self.assertGreater(delta[model.visual_cells].max().item(), 1e-6)
        delta[torch.cat((model.bio_cells, model.image_cells))] = 0
        self.assertGreater(delta.max().item(), 1e-7)

    def test_controller_rejects_unauthorized_edits_and_refreshes_discord_view(self):
        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder) / "resident.pt"
            with CourtyardServer(
                state, 0, key_path=Path(folder) / "bridge.key"
            ) as server:
                loop = threading.Thread(target=server.serve_forever, daemon=True)
                loop.start()
                try:

                    def request(path, payload=None, *, auth=True):
                        headers = {"Content-Type": "application/json"}
                        if auth:
                            headers["X-Cardinal-Bridge"] = server.minecraft.secret
                        with closing(
                            http.client.HTTPConnection(
                                "127.0.0.1", server.server_port, timeout=15
                            )
                        ) as conn:
                            conn.request(
                                "POST" if payload is not None else "GET",
                                path,
                                json.dumps(payload) if payload is not None else None,
                                headers,
                            )
                            response = conn.getresponse()
                            return response.status, response.read()

                    self.assertEqual(request("/brain/self", auth=False)[0], 403)
                    self.assertEqual(
                        request("/brain/self", {"revision": 0, "bio": "X"}, auth=False)[
                            0
                        ],
                        403,
                    )
                    self.assertEqual(
                        request("/brain/self/portrait.png?revision=0")[0], 204
                    )
                    _, content = request("/brain/self")
                    self.assertEqual(json.loads(content)["revision"], 0)
                    payload = dict(
                        revision=0,
                        bio="I grow apples.",
                        portrait=base64.b64encode(picture()).decode(),
                    )
                    self.assertEqual(request("/brain/self", payload)[0], 200)
                    self.assertEqual(request("/brain/self", payload)[0], 409)
                    self.assertEqual(
                        request("/brain/self/portrait.png?revision=1")[0], 200
                    )
                    self.assertEqual(
                        request("/brain/self/portrait.png?revision=0")[0], 204
                    )
                    _, turn = request(
                        "/brain/discord/turn", {"text": "", "addressed": False}
                    )
                    self.assertEqual(
                        json.loads(turn)["self_identity"]["bio"], "I grow apples."
                    )
                    self.assertIn(
                        "red",
                        json.loads(turn)["self_identity"][
                            "portrait_impression"
                        ].lower(),
                    )
                    _, anonymous = request("/brain/control?view=discord", auth=False)
                    self.assertNotIn("self_identity", json.loads(anonymous))
                finally:
                    server.shutdown()
                    loop.join()
