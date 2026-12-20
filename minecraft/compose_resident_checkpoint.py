"""Stage separately fitted speech components that share Cardinal's fused backbone."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from local_server import ROOT


def compose(base, target, sources):
    if target.exists():
        raise FileExistsError(target)
    config = json.loads((base / "config.json").read_text())
    inputs = {}
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "checkpoint"
        staged.mkdir()
        for path in base.iterdir():
            if path.is_file():
                os.link(path, staged / path.name)
        for component, source in sources.items():
            if not source:
                continue
            other = json.loads((source / "config.json").read_text())
            # Also check on-disk runtime/lexicon identity before mixing readouts.
            for path in base.iterdir():
                if path.suffix in (
                    ".cu",
                    ".py",
                    ".q8",
                    ".bin",
                    ".npy",
                ) or path.name in ("tokenizer.json", "lexical.json", "blocks.json"):
                    other_path = source / path.name
                    if not path.samefile(other_path) and (
                        path.suffix not in (".py", ".cu")
                        or path.read_bytes() != other_path.read_bytes()
                    ):
                        raise ValueError(f"Different decoder component at {other_path}")
            for key in ("widths", "model_id", "architecture", "somatic_channels"):
                if config.get(key) != other.get(key):
                    raise ValueError(f"Incompatible {key} in {source}")
            weights = component + "_weights"
            count = component + "_parameters"
            filename = other[weights]
            if Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError(f"Invalid {weights}")
            origin = source / filename
            out = staged / filename
            if out.exists():
                out.unlink()
            os.link(origin, out)
            config["parameters"] += other[count] - config.get(count, 0)
            config[weights], config[count] = filename, other[count]
            with origin.open("rb") as binary:
                digest = hashlib.file_digest(binary, "sha256").hexdigest()
            inputs[component] = dict(
                checkpoint=source.name, file=filename, sha256=digest
            )
        (staged / "config.json").unlink()
        (staged / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        manifest = staged / "component-sources.json"
        manifest.unlink(missing_ok=True)
        manifest.write_text(json.dumps(dict(base=base.name, edits=inputs), indent=2))
        staged.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("target")
    components = ("expression", "somatic", "pragmatic")
    for component in components:
        parser.add_argument("--" + component)
    args = parser.parse_args()
    artifacts = ROOT / "artifacts"
    sources = {c: artifacts / getattr(args, c) for c in components if getattr(args, c)}
    if not sources:
        parser.error("Select at least one component")
    print(compose(artifacts / args.base, artifacts / args.target, sources))
