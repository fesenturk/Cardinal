"""Audit the running converter from archived whole-graph rates, individual currents and real UI controls."""

from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = "http://127.0.0.1:8084"


def get(path):
    with urlopen(BASE + path, timeout=10) as res:
        return res.read()


def submit(subject="", recall=False):
    token = (ROOT / "artifacts/cardinal-minecraft/bridge.key").read_text().strip()
    data = json.dumps(dict(subject=subject, recall_view=recall)).encode()
    req = Request(
        BASE + "/brain/imagine",
        data,
        {"Content-Type": "application/json", "X-Cardinal-Bridge": token},
    )
    with urlopen(req, timeout=10) as res:
        return json.load(res)


def state():
    return json.loads(get("/state"))["minecraft"]["frame"]["neuro"]["open_imagination"]


def await_episode(mode, job=None):
    end = time.monotonic() + 50
    while time.monotonic() < end:
        info = state()
        if info.get("mode") == mode and (job is None or info.get("id") == job):
            if info.get("status") == "Unavailable":
                raise RuntimeError(info["error"])
            if info.get("status") == "Ready":
                return info
        time.sleep(0.25)
    raise TimeoutError(f"Missing {mode} episode {job}")


def capture(folder, stem, info):
    job = info["id"]

    def frame(source, **extra):
        suffix = "".join(f"&{k}={v}" for k, v in extra.items())
        return get(f"/brain/daydream.png?id={job}&source={source}" + suffix)

    raw = get(f"/brain/daydream-signal.npz?id={job}")
    (folder / (stem + "-signals.npz")).write_bytes(raw)
    recorded = frame("rates")
    (folder / (stem + ".png")).write_bytes(recorded)
    assert hashlib.sha256(recorded).hexdigest() == info["image_sha256"]

    def rgb(blob):
        return np.array(Image.open(io.BytesIO(blob)))

    def u8(x):
        return np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)

    image = rgb(recorded)
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        idx = data["rgb_indices"]
        measured = data["rates"][idx]
        assert len(np.unique(idx)) == image.size and data["rates"].shape == (140829,)
        np.testing.assert_array_equal(image, u8(measured))
        from cardinal_visual_readout import from_connections, connection_currents

        withheld = {
            "frames",
            "rates",
            "spike_trace",
            "postsynaptic_current",
            "anatomical_current",
            "learned_visual_current",
        }
        presynaptic_only = {k: data[k] for k in data.files if k not in withheld}
        independent = from_connections(presynaptic_only)
        _, synapse_sum, visual_sum = connection_currents(data)
        independent_error = float(np.abs(independent - data["frames"]).max())
        signed_sum_error = float(np.abs(synapse_sum - data["anatomical_current"]).max())
        learned_sum_error = float(
            np.abs(visual_sum - data["learned_visual_current"]).max()
        )
        assert max(independent_error, signed_sum_error, learned_sum_error) < 3.0e-6
        np.testing.assert_array_equal(u8(independent[-1]), image)
        rewound = data["initial_rgb_rates"].astype(np.float64)
        incoming = data["postsynaptic_current"]
        gain = data["integration_gain"]
        native = (data["anatomical_current"] + data["sensory_drive"]).clip(0, 1) * data[
            "anatomical_mix"
        ]
        synapse_error = float(
            np.max(np.abs(incoming - (data["learned_visual_current"] + native)))
        )
        assert synapse_error < 2.0e-6
        errors = []
        for i, (drive, k, jump) in enumerate(
            zip(incoming, gain, data["phasic_input"], strict=True)
        ):
            rewound += jump
            rewound += k * (drive - rewound)
            errors.append(float(np.abs(rewound - data["frames"][i]).max()))
        np.testing.assert_array_equal(u8(rewound), image)
        np.testing.assert_array_equal(rgb(frame("currents")), image)
        np.testing.assert_array_equal(
            rgb(frame("spikes")), u8(data["spike_trace"][idx])
        )
        for step in (1, 8, 20, 36):
            expected = data["frames"][step - 1]
            np.testing.assert_array_equal(rgb(frame("rates", step=step)), u8(expected))
        assert (data["input_sources"][-28:] == "none").all()
        assert np.count_nonzero(u8(np.zeros_like(measured))) == 0
        rates_error = max(errors)
        assert rates_error < 1.0e-6
        difference = float(np.abs(data["frames"][7] - data["frames"][-1]).mean() * 255)
        assert difference > 0.01
        rng = np.random.default_rng(73421)
        wrong = u8(data["rates"][idx[rng.permutation(idx.shape[0])]])
        scrambled_difference = float(np.abs(image.astype(float) - wrong).mean())
        assert scrambled_difference > 1
        sequence = [
            Image.fromarray(u8(data["frames"][i])).resize(
                (144, 96), Image.Resampling.NEAREST
            )
            for i in (0, 7, 15, 23, 35)
        ]
        strip = Image.new("RGB", (144 * len(sequence), 96))
        for i, part in enumerate(sequence):
            strip.paste(part, (i * 144, 0))
        strip.save(folder / (stem + "-evolution.png"))
    return dict(
        episode=info,
        channels_identical=int(image.size),
        whole_graph_nodes=140829,
        individual_connection_replay_error=independent_error,
        native_edge_sum_error=signed_sum_error,
        learned_synapse_sum_error=learned_sum_error,
        max_rate_replay_error=rates_error,
        max_current_decomposition_error=synapse_error,
        mean_change_after_withdrawal_8bit=difference,
        shuffle_error_8bit=scrambled_difference,
    )


def main():
    folder = (
        ROOT
        / "output/cardinal-live-brain"
        / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-direct")
    )
    folder.mkdir(parents=True)
    print(folder, flush=True)
    report = {}
    try:
        # Exercise the same desktop textarea that a visitor uses.
        subprocess.run(
            [
                "node",
                str(ROOT / "tmp/check_brain_view.mjs"),
                "--desktop",
                "--submit-text",
                "monkey",
                "--imagery-only",
                "--verify-readouts",
                "--capture-dir",
                str(folder / "desktop"),
            ],
            timeout=95,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        report["monkey"] = capture(folder, "monkey", await_episode("cue"))
        prev = report["monkey"]["episode"]["id"]
        for stem, cue, mode in (("sea", "sea", "cue"), ("brain-recall", "", "recall")):
            queued = submit(cue, recall=mode == "recall")
            assert get(f"/brain/daydream.png?id={prev}") == b""
            assert get(f"/brain/daydream-signal.npz?id={prev}") == b""
            info = await_episode(mode, queued["request"])
            report[stem] = capture(folder, stem, info)
            prev = info["id"]
        submit()
        autonomous = await_episode("autonomous")
        report["uncued"] = capture(folder, "uncued", autonomous)
        assert report["uncued"]["episode"]["free_updates"] == 36
        assert report["brain-recall"]["episode"]["eye_updates"] == 8
        assert report["monkey"]["episode"]["cue_updates"] == 8
    finally:
        (folder / "converter-validation.json").write_text(
            json.dumps(report, indent=2), encoding="utf8"
        )
        if state().get("mode") != "autonomous":
            submit()
    print(
        {
            k: (v["channels_identical"], v["mean_change_after_withdrawal_8bit"])
            for k, v in report.items()
        }
    )


if __name__ == "__main__":
    main()
