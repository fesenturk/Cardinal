"""Build a local child checkpoint from a completed, jointly authorized Quinella scene."""

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

from cardinal_chat_delivery import ChatDelivery
from simulation_training.run import digest, dump


def mix_weights(left, right, destination):
    """Project corresponding coordinates onto the equal-parent component in float32."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    child, parameters, changed = {}, 0, 0
    with (
        safe_open(str(left), framework="pt", device="cpu") as a,
        safe_open(str(right), framework="pt", device="cpu") as b,
    ):
        if set(a.keys()) != set(b.keys()):
            raise ValueError("Parent tensor keys differ")
        projection = torch.tensor([[0.5, 0.5]], dtype=torch.float32)
        for key in sorted(a.keys()):
            x, y = a.get_tensor(key), b.get_tensor(key)
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"Incompatible coordinates in {key}")
            if torch.equal(x, y):
                out = x.clone()
            else:
                if not x.is_floating_point():
                    raise ValueError(f"Discrete structure differs in {key}")
                out = torch.empty_like(x)
                for first in range(0, x.numel(), 1 << 20):
                    stop = first + (1 << 20)
                    pair = torch.stack(
                        (x.reshape(-1)[first:stop], y.reshape(-1)[first:stop])
                    ).float()
                    out.reshape(-1)[first:stop].copy_((projection @ pair).flatten())
                changed += 1
            if out.is_floating_point() and not torch.isfinite(out).all():
                raise ValueError(f"Non-finite tensor {key}")
            child[key] = out.contiguous()
            parameters += out.numel()
    if not child:
        raise ValueError("A child requires weights")
    save_file(child, str(destination), metadata={"format": "pt"})
    return dict(
        tensors=len(child), parameters=parameters, differing_parent_tensors=changed
    )


def architecture(config):
    metadata = {
        "_name_or_path",
        "transformers_version",
        "transformers.js_config",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "is_llama_config",
        "initializer_range",
        "use_cache",
    }
    result = {k: v for k, v in config.items() if k not in metadata}
    if result.get("model_type") == "llama":
        result.setdefault("mlp_bias", False)
    return result


def local_child(delivery, world, scene_id, registry, output_root):
    parents = delivery.scenes.lineage(world, scene_id)
    keys = sorted(parents.values())
    if len(keys) != 2 or len(set(keys)) != 2:
        raise ValueError("Two distinct model parents are required")
    entries = [registry[key] for key in keys]
    if not entries[0].get("basis") or entries[0]["basis"] != entries[1].get("basis"):
        raise ValueError("Register a common aligned training basis for this pair")
    paths = [Path(entry["model"]).resolve(strict=True) for entry in entries]
    if paths[0] == paths[1]:
        raise ValueError("The two registrations refer to the same model")
    configs = [
        json.loads((p / "config.json").read_text(encoding="utf8")) for p in paths
    ]
    if not configs[0].get("model_type") or architecture(configs[0]) != architecture(
        configs[1]
    ):
        raise ValueError("This exporter requires compatible Transformers architectures")
    if any(
        not (p / "model.safetensors").is_file()
        or (p / "model.safetensors.index.json").exists()
        for p in paths
    ):
        raise ValueError(
            "Register a single-file safetensors checkpoint for each parent"
        )
    if json.loads(
        (paths[0] / "tokenizer.json").read_text(encoding="utf8")
    ) != json.loads((paths[1] / "tokenizer.json").read_text(encoding="utf8")):
        raise ValueError("Parent token identity or segmentation differs")
    templates = [
        json.loads((p / "tokenizer_config.json").read_text(encoding="utf8")).get(
            "chat_template"
        )
        for p in paths
    ]
    if all(templates) and templates[0] != templates[1]:
        raise ValueError("Parent chat formats differ")
    preferred = int(bool(templates[1]) and not templates[0])
    if templates[0] == templates[1] and any(
        configs[0].get(k) != configs[1].get(k)
        for k in ("bos_token_id", "eos_token_id", "pad_token_id")
    ):
        raise ValueError("Ambiguous serving token defaults for the shared chat format")
    components = {
        "model": (paths[0] / "model.safetensors", paths[1] / "model.safetensors")
    }
    for name in ("brain", "interface"):
        left, right = (e.get(name) for e in entries)
        if not left and not right:
            continue
        if (
            not left
            or not right
            or not left.get("basis")
            or left["basis"] != right.get("basis")
        ):
            raise ValueError(
                f"Parent {name} maps lack a common coordinate registration"
            )
        components[name] = (
            Path(left["weights"]).resolve(strict=True),
            Path(right["weights"]).resolve(strict=True),
        )
    output_root = Path(output_root).resolve()
    if any(output_root == p or output_root.is_relative_to(p) for p in paths):
        raise ValueError("Choose output outside the parent checkpoints")
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / scene_id
    from simulation_training.transfer_example import FILES

    auxiliary = {n for n in FILES if n != "model.safetensors"}
    sources = {
        key: {name: digest(pair[i]) for name, pair in components.items()}
        | {
            "serving_files": {
                n: digest(paths[i] / n)
                for n in sorted(auxiliary)
                if (paths[i] / n).is_file()
            }
        }
        for i, key in enumerate(keys)
    }

    def verified():
        receipt = json.loads((destination / "lineage.json").read_text(encoding="utf8"))
        if (
            receipt["session"] != world
            or receipt["scene"] != scene_id
            or receipt["parents"] != parents
            or receipt["sources"] != sources
            or any(
                digest(destination / name) != value
                for name, value in receipt["files"].items()
            )
        ):
            raise ValueError("The sealed lineage or checkpoint has changed")
        return destination

    if destination.exists():
        return verified()
    with tempfile.TemporaryDirectory(dir=output_root) as tmp:
        stage = Path(tmp) / "child"
        stage.mkdir()
        stats = {
            name: mix_weights(*pair, stage / (name + ".safetensors"))
            for name, pair in components.items()
        }
        if not any(s["differing_parent_tensors"] for s in stats.values()):
            raise ValueError("Parent registrations contain identical weights")
        for name in sorted(auxiliary):
            file = paths[preferred] / name
            if file.is_file():
                shutil.copy2(file, stage / name)
        for i, p in enumerate(paths):
            for file in p.glob("LICENSE*"):
                if file.is_file():
                    shutil.copy2(file, stage / (f"parent-{i + 1}-" + file.name))
        if any(
            digest(path) != sources[keys[i]][name]
            for name, pair in components.items()
            for i, path in enumerate(pair)
        ):
            raise ValueError("A parent changed during the build")
        for i, path in enumerate(paths):
            if any(
                digest(path / name) != value
                for name, value in sources[keys[i]]["serving_files"].items()
            ):
                raise ValueError("Parent configuration changed during the build")
        files = {f.name: digest(f) for f in stage.iterdir()}
        dump(
            stage / "lineage.json",
            dict(
                session=world,
                scene=scene_id,
                parents=parents,
                sources=sources,
                method="Equal-parent projection of registered tensors",
                basis=entries[0]["basis"],
                components=stats,
                serving_defaults=keys[preferred],
                files=files,
                status="materialized",
            ),
        )
        try:
            os.rename(stage, destination)
        except OSError:
            if not destination.is_dir():
                raise
            return verified()
    return destination


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--database", type=Path, required=True)
    p.add_argument(
        "--registry",
        type=Path,
        required=True,
        help="Local operator-owned checkpoint registrations",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--watch",
        action="store_true",
        help="Process future eligible births on this host",
    )
    args = p.parse_args()
    if not args.database.is_file():
        p.error("Select the existing simulation database")
    delivery = ChatDelivery(args.database)
    seen = set()
    import torch

    torch.set_num_threads(2)
    while True:
        registry = json.loads(args.registry.read_text(encoding="utf8"))
        with delivery.connection() as db:
            ready = db.execute(
                "SELECT world,id FROM scene WHERE state='completed' AND lineage IS NOT NULL ORDER BY rowid"
            ).fetchall()
        failures = []
        for world, scene in ready:
            if (world, scene) in seen:
                continue
            try:
                path = local_child(delivery, world, scene, registry, args.output)
            except (ValueError, OSError, KeyError, RuntimeError) as error:
                failures.append(scene)
                print(f"{scene}: {error}", flush=True)
            else:
                seen.add((world, scene))
                print(path, flush=True)
        if not args.watch:
            raise SystemExit(int(bool(failures)))
        time.sleep(15)


if __name__ == "__main__":
    main()
