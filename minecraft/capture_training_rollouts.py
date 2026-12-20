"""Collect complete native policy replies to teaching conversations before fitting a preference update."""

import hashlib
import json
from urllib.request import Request

from check_live_whole_brain import open_probe
from evaluate_semantic_release import save
from train_resident_transfer import PARENT, lessons, native

DEST = native.ART / "cardinal-minecraft/transfer-teaching-rollouts.json"


def collect():
    data = json.loads(DEST.read_text()) if DEST.is_file() else {}
    for i, row in enumerate(lessons()):
        if row["split"] != "train" or not (i < 6 or 12 <= i < 24 or i == 30):
            continue
        key = str(i)
        if key in data:
            continue
        payload = dict(
            model="Cardinal-M",
            messages=native.native.messages(row["lines"]),
            temperature=0.0,
            top_p=0.95,
            seed=6041,
            max_tokens=32,
            stream=False,
            metadata=dict(
                cardinal_mode="checkpoint",
                cardinal_trial_checkpoint=PARENT.name,
                resident_brain=native.STATES[row["state"]],
                cardinal_priority="background",
                yield_to_player=True,
            ),
        )
        request = Request(
            "http://127.0.0.1:8083/v1/chat/completions",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        with open_probe(request, 300) as stream:
            response = json.load(stream)
        if response.get("cardinal_trial_checkpoint") != PARENT.name:
            raise RuntimeError("Unattested training rollout")
        choice = response["choices"][0]
        data[key] = dict(
            **row,
            source=PARENT.name,
            reply=choice["message"]["content"],
            finish=choice["finish_reason"],
            request_sha256=hashlib.sha256(request.data).hexdigest(),
        )
        save(DEST, data)
        print(key, data[key]["reply"], flush=True)


if __name__ == "__main__":
    collect()
