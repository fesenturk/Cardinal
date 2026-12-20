import io
import json
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from simulation_training import evaluate as ev


class EndpointFixtureTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.requests = []
        self.judge_result = (
            '{"grade":"pass","reason":"The response identifies the stated object."}'
        )
        self.judge_finish = "stop"
        self.judge_model = "reviewer"
        self.run_finish = "stop"
        test = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                request = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                test.requests.append(request)
                model = request["model"]
                result = (
                    test.judge_result
                    if model == "reviewer"
                    else ("A cup." if model == "first" else "The cup.")
                )
                answer = dict(
                    model=test.judge_model if model == "reviewer" else model,
                    system_fingerprint=model + "-v1",
                    choices=[
                        dict(
                            finish_reason=test.judge_finish
                            if model == "reviewer"
                            else test.run_finish,
                            message=dict(role="assistant", content=result),
                        )
                    ],
                )
                encoded = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        worker.start()
        self.addCleanup(worker.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        self.case = dict(
            id="one",
            domain="retention",
            criterion="Identify the named object.",
            messages=[
                dict(role="user", content="My cup is on the desk, {resident}."),
                dict(role="assistant", content="I see."),
                dict(role="user", content="What is on the desk?"),
            ],
        )
        self.fixture = self.folder / "cases.jsonl"
        self.fixture.write_text(json.dumps(self.case) + "\n", encoding="utf8")
        for model in ("first", "second", "reviewer"):
            ev.write(
                self.folder / (model + ".json"),
                dict(model=model, endpoint=self.endpoint, resident="Rowan"),
            )
        self.base = self.folder / "baseline.json"
        self.candidate = self.folder / "candidate.json"
        self.sheet = self.folder / "sheet.json"

    def run_pair(self):
        with redirect_stdout(io.StringIO()):
            ev.run(self.folder / "first.json", self.fixture, self.base)
            ev.run(self.folder / "second.json", self.fixture, self.candidate)

    def test_real_http_round_trip_and_blind_semantic_review(self):
        self.run_pair()
        self.assertNotIn("metadata", self.requests[0])
        self.assertEqual(
            [m["role"] for m in self.requests[0]["messages"]],
            ["user", "assistant", "user"],
        )
        self.assertIn("Rowan", self.requests[0]["messages"][0]["content"])
        with redirect_stdout(io.StringIO()):
            ev.run(self.folder / "first.json", self.fixture, self.base)
        self.assertEqual(len(self.requests), 2)
        ev.judge(self.base, self.candidate, self.folder / "reviewer.json", self.sheet)
        self.assertEqual(len(self.requests), 4)
        for req in self.requests[2:]:
            supplied = json.loads(req["messages"][-1]["content"])
            self.assertIn(supplied["answer"], ("A cup.", "The cup."))
            self.assertNotIn("model", supplied)
            self.assertNotIn("checkpoint", supplied)
        out = self.folder / "result.json"
        ev.compare(self.base, self.candidate, self.sheet, out)
        self.assertEqual(ev.read(out)["cases"][0]["change"], "same")
        self.assertEqual(ev.read(out)["counts"]["candidate"]["retention"]["pass"], 1)

    def test_conditional_states_metadata_or_context_and_incomparable_inputs(self):
        config = ev.read(self.folder / "first.json")
        config.update(
            states={"quiet": {"valence": 0.2}},
            state_transport={"mode": "context", "template": "Present state: {state}"},
        )
        case = dict(self.case, state="quiet")
        self.assertEqual(ev.prepare(config, case)["messages"][0]["role"], "system")
        config["state_transport"] = {"mode": "metadata", "field": "reading"}
        self.assertEqual(
            ev.prepare(config, case)["metadata"], {"reading": {"valence": 0.2}}
        )
        self.run_pair()
        d = ev.read(self.candidate)
        d["answers"][0]["condition"]["temperature"] = 0.9
        ev.write(self.candidate, d)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            ev.review(self.base, self.candidate, self.sheet)

    def test_truncated_or_unattested_judge_and_wrong_shape_fail_closed(self):
        self.run_pair()
        with self.assertRaisesRegex(ValueError, "independent"):
            ev.judge(self.base, self.candidate, self.folder / "first.json", self.sheet)
        for reason, raw, model in (
            ("length", self.judge_result, "reviewer"),
            ("stop", '{"grade":"pass"}', "reviewer"),
            ("stop", "Looks good", "reviewer"),
            ("stop", self.judge_result, "first"),
        ):
            with self.subTest(reason=reason, raw=raw, model=model):
                self.judge_finish, self.judge_result, self.judge_model = (
                    reason,
                    raw,
                    model,
                )
                with self.assertRaises(ValueError):
                    ev.judge(
                        self.base,
                        self.candidate,
                        self.folder / "reviewer.json",
                        self.sheet,
                    )
                self.assertFalse(self.sheet.exists())

    def test_model_truncation_requires_incomplete(self):
        self.run_finish = "length"
        self.run_pair()
        ev.judge(self.base, self.candidate, self.folder / "reviewer.json", self.sheet)
        self.assertTrue(
            all(r["grade"] == "incomplete" for r in ev.read(self.sheet)["rows"])
        )
        self.assertEqual(len(self.requests), 2)
        ev.compare(self.base, self.candidate, self.sheet, self.folder / "result.json")


if __name__ == "__main__":
    unittest.main()
