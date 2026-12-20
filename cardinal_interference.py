"""Make a child with token-independent cancellation of disagreeing canonical amplitudes."""

import argparse
import json
from pathlib import Path
import shutil

from cardinal_balance import snapshot
from cardinal_calibrate import write


def build(src, dest, internal):
    snapshot(src, dest)
    conf = json.loads((src / "config.json").read_text())
    if "shared_lexical_width" not in conf:
        raise ValueError("A common lexical head is required")
    for name in ("cardinal_model.py", "cardinal_correspondence.py"):
        temp = dest / (name + ".tmp")
        shutil.copyfile(Path(__file__).with_name(name), temp)
        temp.replace(dest / name)
    conf.update(cancel_disagreement=True, cancel_internal=internal)
    write(dest / "config.json", conf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("artifacts/cardinal-common"))
    p.add_argument(
        "--output", type=Path, default=Path("artifacts/cardinal-interference")
    )
    p.add_argument("--internal", action="store_true")
    a = p.parse_args()
    build(a.source, a.output, a.internal)
