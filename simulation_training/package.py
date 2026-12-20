"""Export a relocatable local bundle containing the fused checkpoint and its trained readouts."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

if __package__:
    from .run import digest, dump
else:
    from run import digest, dump


def package(source_run, destination, *, qualification=None):
    root, dest = source_run.resolve(), destination.resolve()
    if (root / "native-profile-fit.json").is_file():
        if __package__:
            from .native_profile import package_native
        else:
            from native_profile import package_native
        return package_native(root, dest, qualification)
    if dest.exists() or dest.is_relative_to(root):
        raise ValueError("Choose a new bundle directory outside the source run")
    manifest = root / "run.json"
    report = json.loads(manifest.read_text(encoding="utf8"))
    source = (root / report["source"]["directory"]).resolve()
    if dest.is_relative_to(source):
        raise ValueError("Choose a destination outside the frozen model")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "bundle"
        model = stage / "model"
        model.mkdir(parents=True)
        for name, (_, _, expected) in report["source"]["files"].items():
            shutil.copy2(source / name, model / name)
            if digest(model / name) != expected:
                raise ValueError(f"Source weight or tokenizer changed at {name}")
        report["source"]["directory"] = "model"
        shutil.copytree(root / "adapter", stage / "adapter")
        if (stage / "adapter/turn_boundary.safetensors").is_file() != (
            "turn_boundary.safetensors" in report["adapter_files"]
        ):
            raise ValueError(
                "A turn boundary is missing or was added after the saved fit"
            )
        for name, expected in report["adapter_files"].items():
            if digest(stage / "adapter" / name) != expected:
                raise ValueError(f"Adapter checksum mismatch at {name}")
        if parent := report.get("parent_adapter"):
            previous = (root / parent["directory"]).resolve()
            target = stage / "reference-adapter"
            target.mkdir()
            items = [
                ("adapter.safetensors", "weights_sha256"),
                ("adapter_config.json", "config_sha256"),
            ]
            if "boundary_sha256" in parent:
                items.append(("turn_boundary.safetensors", "boundary_sha256"))
            for name, key in items:
                shutil.copy2(previous / name, target / name)
                if digest(target / name) != parent[key]:
                    raise ValueError("Reference adapter changed")
            parent["directory"] = "reference-adapter"
        shutil.copy2(manifest, stage / "training-origin.json")
        report["source_run_sha256"] = digest(manifest)
        if qualification:
            receipt = json.loads(qualification.read_text(encoding="utf8"))
            if (
                receipt.get("qualified") is not True
                or receipt.get("manifest_sha256") != report["source_run_sha256"]
            ):
                raise ValueError(
                    "The qualification receipt belongs to a different checkpoint or failed evaluation"
                )
            comparison = qualification.with_name("comparison.json")
            if digest(comparison) != receipt["comparison_sha256"]:
                raise ValueError("The paired evaluation changed after qualification")
            shutil.copy2(qualification, stage / "qualification.json")
            shutil.copy2(comparison, stage / "comparison.json")
        dump(stage / "run.json", report)
        stage.rename(dest)
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    print(package(args.run, args.output))
