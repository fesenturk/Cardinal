"""Package the conversational checkpoint and its tested standalone serving decoder."""

import argparse
import json
from pathlib import Path
import shutil
from cardinal_balance import snapshot
from cardinal_calibrate import write


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, default=Path("artifacts/cardinal-conversational")
    )
    p.add_argument("--output", type=Path, default=Path("artifacts/cardinal-release"))
    a = p.parse_args()
    snapshot(a.source, a.output)
    for name in (
        "cardinal_model.py",
        "cardinal_generation.py",
        "cardinal_correspondence.py",
    ):
        temp = a.output / (name + ".tmp")
        shutil.copyfile(Path(__file__).with_name(name), temp)
        temp.replace(a.output / name)
    config = json.loads((a.source / "config.json").read_text())
    config.update(
        decoding_policy="utf8-cycle-v1",
        input_modalities=["text"],
        temperature=0,
        top_p=0.95,
    )
    write(a.output / "config.json", config)
