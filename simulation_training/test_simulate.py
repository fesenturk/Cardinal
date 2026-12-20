import json
from pathlib import Path
import tempfile
import threading
import unittest

from cardinal_regulation import regulating
from embodied_actions import ResidentEndpoint
from simulation_training.run import digest
from simulation_training.serve import chat_server
from simulation_training.simulate import identity


class ResidentBridgeTest(unittest.TestCase):
    def test_game_sends_same_text_and_two_numeric_states_to_packaged_provider(self):
        seen = []

        def capture(model, messages, state, limit, **sampling):
            seen.append((model, messages, state, limit, sampling))
            return dict(
                text=str(state["valence"]), finish_reason="stop", generated_tokens=2
            )

        with chat_server(
            0, ("Visitor",), {"Visitor": "test-generation"}, capture
        ) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                model = ResidentEndpoint(
                    "Visitor",
                    f"http://127.0.0.1:{server.server_port}/v1",
                    "Visitor",
                    numeric_brain=True,
                )
                same = [
                    dict(role="user", content="Would you like my company for a while?")
                ]
                for valence in (0.7, -0.4):
                    vector = dict(
                        valence=valence, arousal=0.3, affiliation=0.15, exploration=0.0
                    )
                    with regulating({"neuro": {"regulation": vector}}):
                        line = "".join(
                            model.speech(
                                same, 36, social=dict(seed=781, temperature=0.42)
                            )
                        )
                    self.assertEqual(line, str(valence))
                    self.assertEqual(
                        seen[-1],
                        (
                            "Visitor",
                            same,
                            vector,
                            36,
                            dict(temperature=0.42, top_p=0.89, seed=781),
                        ),
                    )
            finally:
                server.shutdown()
                thread.join()

    def test_launch_checks_matching_qualification_and_original_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            bundle = Path(folder)
            original = bundle / "training-origin.json"
            original.write_text('{"resident":"Visitor"}', encoding="utf8")
            comparison = bundle / "comparison.json"
            comparison.write_text('{"cases":[]}', encoding="utf8")
            fingerprint = digest(original)
            (bundle / "run.json").write_text(
                json.dumps(dict(resident="Visitor", source_run_sha256=fingerprint)),
                encoding="utf8",
            )
            receipt = dict(
                qualified=True,
                manifest_sha256=fingerprint,
                comparison_sha256=digest(comparison),
            )
            (bundle / "qualification.json").write_text(
                json.dumps(receipt), encoding="utf8"
            )
            self.assertEqual(identity(bundle), ("Visitor", "Visitor", fingerprint))
            comparison.write_text("changed", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "qualification"):
                identity(bundle)
