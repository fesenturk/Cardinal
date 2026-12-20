"""Build the Quinella first-birth LoRA checkpoints for JET's installed Qwen."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

# These matrices are narrow. A large BLAS thread pool slows down their products.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import gguf
import numpy as np
from safetensors import safe_open


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
BASE = "qwen3.8:27b"
BASE_REPO = "Qwen/Qwen3.8-27B"
BASE_DIGEST = "f5f1dd8920d417aac2718b0bda3403da274301efdd6760b4f0f4b864ff2ad57d"
PROJECTOR_DIGEST = "ac3714bfdddeca31351f2752bf1a63f266f4df87c0b68c895e44945ca704448e"
MIN_RELATIVE_INTERACTION = 1e-3
SOURCES = {
    "parent-a": (
        "SASVAAI/Qwen3.8-27b-SWE-Smith-Agent-LORA",
        "c7527a07a2557ae12b3e6643f9fb843b3d63962b",
        "eval-split-as-scored.jsonl",
    ),
    "parent-b": (
        "SASVAAI/Qwen3.8-27b-Clinc-OOS-Lora",
        "873a9012d93cdeebd8d5bfdaec576acd223ce6f9",
        "predictions.jsonl",
    ),
}
SOURCE_WEIGHT_DIGESTS = {
    "parent-a": "cb2a51979070c6c902accb93700494d5611214128f062991c00b2b605bf18910",
    "parent-b": "77f1efdbca74eb97393ac6fb9ac0b249a50a52af143b35df7dfa1e9bc688600f",
}
CANDIDATES = {
    "midpoint": (0.5, 0.5, 0.0),
    "additive": (1.0, 1.0, 0.0),
    "interaction": (1.0, 1.0, 0.05),
}
ROLES = ("base", *SOURCES, *CANDIDATES)
MODULES = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "linear_attn.in_proj_qkv": "attn_qkv",
    "linear_attn.in_proj_z": "attn_gate",
    "linear_attn.out_proj": "ssm_out",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}
PEFT_NAME = re.compile(
    r"base_model\.model\.model\.language_model\.layers\.(\d+)\."
    r"(\w+\.\w+)\.lora_([AB])\.weight"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def fetch_parents():
    for role, (repo, revision, evaluation) in SOURCES.items():
        folder = ARTIFACTS / role
        folder.mkdir(parents=True, exist_ok=True)
        for filename in (
            "adapter_config.json",
            "chat_template.jinja",
            evaluation,
            "adapter_model.safetensors",
        ):
            target = folder / filename
            if target.is_file():
                continue
            partial = target.with_suffix(target.suffix + ".partial")
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
            subprocess.run(
                [
                    "curl.exe",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--retry",
                    "2",
                    "--connect-timeout",
                    "15",
                    "--max-time",
                    "420",
                    "--output",
                    str(partial),
                    url,
                ],
                check=True,
            )
            partial.replace(target)


def open_verified_base(model_dir):
    manifest_path = model_dir / "manifests/registry.ollama.ai/library/qwen3.8/27b"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digests = {layer["mediaType"]: layer["digest"] for layer in manifest["layers"]}
    require(
        digests.get("application/vnd.ollama.image.model") == f"sha256:{BASE_DIGEST}",
        f"{BASE} resolves to a different GGUF than this experiment used",
    )
    require(
        digests.get("application/vnd.ollama.image.projector")
        == f"sha256:{PROJECTOR_DIGEST}",
        f"{BASE} resolves to a different projector than this experiment used",
    )
    blob = model_dir / "blobs" / f"sha256-{BASE_DIGEST}"
    print(f"Checking installed Qwen GGUF at {blob}", flush=True)
    require(sha256(blob) == BASE_DIGEST, f"Corrupted Qwen weight blob: {blob}")
    base = gguf.GGUFReader(blob)
    require(
        base.fields["general.architecture"].contents() == "qwen35",
        "Expected Qwen35 GGUF layout",
    )
    require(
        base.fields["tokenizer.ggml.pre"].contents() == "qwen35",
        "Expected Qwen35 tokenizer",
    )
    return base


def value_head_permutation(base):
    total = int(base.fields["qwen35.ssm.inner_size"].contents())
    key_heads = int(base.fields["qwen35.ssm.group_count"].contents())
    value_heads = int(base.fields["qwen35.ssm.time_step_rank"].contents())
    require(
        value_heads % key_heads == 0 and total % value_heads == 0,
        "Incompatible Qwen Gated DeltaNet head dimensions",
    )
    return (
        np.arange(total)
        .reshape(key_heads, value_heads // key_heads, -1)
        .transpose(1, 0, 2)
        .flatten()
    )


def load_parent(folder, model_shapes, permutation):
    config_file = folder / "adapter_config.json"
    weights_file = folder / "adapter_model.safetensors"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    require(
        config["base_model_name_or_path"] == BASE_REPO
        and config["peft_type"] == "LORA",
        f"Wrong ancestor or adapter type in {config_file}",
    )
    require(
        config.get("bias") == "none"
        and not any(
            config.get(key)
            for key in (
                "fan_in_fan_out",
                "use_dora",
                "use_rslora",
                "use_qalora",
                "rank_pattern",
                "alpha_pattern",
                "modules_to_save",
                "lora_bias",
                "target_parameters",
                "alora_invocation_tokens",
                "layer_replication",
            )
        ),
        f"Unsupported LoRA settings in {config_file}",
    )
    rank = int(config["r"])
    lora_scale = float(config["lora_alpha"]) / rank
    require(
        rank == 16 and np.isfinite(lora_scale) and lora_scale > 0,
        f"Invalid rank or scaling in {config_file}",
    )
    factors = {}
    with safe_open(weights_file, framework="np") as source:
        for key in source.keys():
            match = PEFT_NAME.fullmatch(key)
            require(
                match is not None and match[2] in MODULES,
                f"Unsupported adapter tensor: {key}",
            )
            layer, module, part = match.groups()
            name = f"blk.{layer}.{MODULES[module]}.weight"
            require(
                name in model_shapes and 0 <= int(layer) < 64,
                f"Unexpected base tensor: {name}",
            )
            in_features, out_features = model_shapes[name]
            expected = (rank, in_features) if part == "A" else (out_features, rank)
            weight = source.get_tensor(key).astype(np.float32, copy=False)
            require(
                weight.shape == expected and np.isfinite(weight).all(),
                f"Invalid factor: {key}",
            )

            # The HF value heads are grouped by K head. This GGUF tiles them for GGML.
            if module == "linear_attn.in_proj_qkv" and part == "B":
                qk_rows = out_features - len(permutation)
                weight = np.concatenate(
                    (weight[:qk_rows], weight[qk_rows:][permutation])
                )
            elif module == "linear_attn.in_proj_z" and part == "B":
                weight = weight[permutation]
            elif module == "linear_attn.out_proj" and part == "A":
                weight = weight[:, permutation].copy(order="C")
            if part == "B":
                weight = weight * lora_scale
            factors.setdefault(name, {})[part] = weight

    require(
        len(factors) == 400
        and all(set(pair) == {"A", "B"} for pair in factors.values()),
        f"Expected 400 full LoRA tensor pairs in {weights_file}",
    )
    return {name: (pair["B"], pair["A"]) for name, pair in factors.items()}


def frobenius_norm(left, right):
    """Compute ||left @ right||_F from two small Gram matrices."""
    left_gram = left.T @ left
    right_gram = right @ right.T
    return float(np.sqrt(max(0.0, np.sum(left_gram * right_gram, dtype=np.float64))))


def fuse(a, b, weight_a, weight_b, cross_fraction):
    """Return factors for weighted deltas and a norm-bounded rectangular interaction."""
    left_a, right_a = a
    left_b, right_b = b
    linear_left = np.concatenate((weight_a * left_a, weight_b * left_b), axis=1)
    right = np.concatenate((right_a, right_b), axis=0)
    if cross_fraction == 0:
        return linear_left, right, 0.0

    # Each cubic term has the shape of a parent delta. Only r-by-r products
    # are formed between the large factors, and the output uses the same rank budget.
    right_overlap = right_a @ right_b.T
    left_overlap = left_b.T @ left_a
    interaction_left = (
        np.concatenate(
            (
                left_a @ (right_overlap @ left_overlap),
                left_b @ (right_overlap.T @ left_overlap.T),
            ),
            axis=1,
        )
        * 0.5
    )
    linear_norm = frobenius_norm(linear_left, right)
    interaction_norm = frobenius_norm(interaction_left, right)
    parent_norm_product = frobenius_norm(*a) * frobenius_norm(*b)
    if linear_norm == 0 or interaction_norm == 0:
        return linear_left, right, 0.0
    normalization = max(
        interaction_norm, MIN_RELATIVE_INTERACTION * linear_norm * parent_norm_product
    )
    scale = cross_fraction * linear_norm / normalization
    return (
        linear_left + scale * interaction_left,
        right,
        scale * interaction_norm / linear_norm,
    )


def write_adapter(path, role, factors, rank):
    temporary = path.with_suffix(".gguf.partial")
    writer = gguf.GGUFWriter(temporary, "qwen35")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_name(f"Quinella {role}")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", float(rank))
    for name, (left, right) in factors:
        require(
            left.shape[1] == right.shape[0] == rank,
            f"Incorrect exported rank for {name}",
        )
        for part, array in (("a", right), ("b", left)):
            storage = np.ascontiguousarray(array, dtype=np.float16)
            require(
                np.isfinite(storage).all(),
                f"Non-finite values after FP16 export: {name}",
            )
            writer.add_tensor(f"{name}.lora_{part}", storage)
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    temporary.replace(path)


def build(model_dir):
    base = open_verified_base(model_dir)
    shapes = {
        tensor.name: tuple(tensor.shape)
        for tensor in base.tensors
        if len(tensor.shape) == 2
    }
    permutation = value_head_permutation(base)
    for role, digest in SOURCE_WEIGHT_DIGESTS.items():
        require(
            sha256(ARTIFACTS / role / "adapter_model.safetensors") == digest,
            f"The {role} weights differ from the pinned source",
        )
    parents = {
        role: load_parent(ARTIFACTS / role, shapes, permutation) for role in SOURCES
    }
    a, b = parents.values()
    require(a.keys() == b.keys(), "Parent adapter target sets disagree")
    names = sorted(a)

    builds = ARTIFACTS / "models"
    builds.mkdir(parents=True, exist_ok=True)
    records = {}
    for role in (*SOURCES, *CANDIDATES):
        output = builds / f"{role}.gguf"
        interaction_ratios = []

        def matrices():
            for name in names:
                if role in parents:
                    yield name, parents[role][name]
                else:
                    left, right, ratio = fuse(a[name], b[name], *CANDIDATES[role])
                    interaction_ratios.append(ratio)
                    yield name, (left, right)

        rank = 16 if role in parents else 32
        print(f"Writing {role}, rank {rank}", flush=True)
        write_adapter(output, role, matrices(), rank)
        records[role] = {
            "file": output.name,
            "sha256": sha256(output),
            "rank": rank,
            "target_matrices": len(names),
        }
        if role in CANDIDATES:
            weight_a, weight_b, cross_fraction = CANDIDATES[role]
            records[role].update(
                weight_a=weight_a,
                weight_b=weight_b,
                cross_fraction_cap=cross_fraction,
                cross_fraction_min=min(interaction_ratios),
                cross_fraction_median=float(np.median(interaction_ratios)),
                cross_fraction_max=max(interaction_ratios),
            )
    write_json(
        ARTIFACTS / "birth-manifest.json",
        {
            "base": {
                "tag": BASE,
                "repo": BASE_REPO,
                "gguf_sha256": BASE_DIGEST,
                "projector_sha256": PROJECTOR_DIGEST,
                "text_gguf_parameter_count": sum(
                    int(tensor.n_elements) for tensor in base.tensors
                ),
            },
            "parents": {
                role: {
                    "repo": repo,
                    "revision": revision,
                    "weights_sha256": SOURCE_WEIGHT_DIGESTS[role],
                    "template_sha256": sha256(ARTIFACTS / role / "chat_template.jinja"),
                }
                for role, (repo, revision, _) in SOURCES.items()
            },
            "interaction_normalization_floor": MIN_RELATIVE_INTERACTION,
            "exports": records,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "fetch", help="Get the pinned parents and their evaluation data"
    )
    build_command = subparsers.add_parser(
        "build", help="Verify the installed base and export all candidates"
    )
    build_command.add_argument(
        "--model-dir",
        type=Path,
        default=Path(
            os.environ.get("OLLAMA_MODELS", str(Path.home() / ".ollama/models"))
        ),
    )
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_parents()
    else:
        build(args.model_dir)


if __name__ == "__main__":
    main()
