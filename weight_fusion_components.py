"""Resolve the full parent packages and assemble the child's supporting model files."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from urllib.request import Request, urlopen

import gguf

from breed import require, sha256, write_json
from runtime import ollama_models


DEFAULT_QWEN = "qwen3.8:27b"
DEFAULT_GEMMA = "gemma4:26b"
OPENWEBUI_ROOT = Path("F:/AI/Qwen-Web")
MODEL_STORE = Path("F:/AI/Ollama/models")
LAYER_PREFIX = "application/vnd.ollama.image."


def local_package(root, family, tag):
    manifest = root / "manifests/registry.ollama.ai/library" / family / tag
    layers = json.loads(manifest.read_text(encoding="utf-8"))["layers"]
    result = {}
    for item in layers:
        kind = item["mediaType"].removeprefix(LAYER_PREFIX)
        if kind not in {"model", "projector", "draft", "license", "params"}:
            continue
        blob = root / "blobs" / item["digest"].replace(":", "-")
        if not blob.is_file() or blob.stat().st_size != item["size"]:
            raise ValueError(f"Incomplete parent component {blob}")
        result[kind] = blob
    return result


@dataclass(frozen=True)
class ParentPackage:
    reference: str
    model: Path
    digest: str
    projector: Path | None
    draft: Path | None
    parameters: Path | None
    license: Path | None
    template: Path | None
    architecture: str
    layers: int
    width: int
    weights_template: str
    registry_options: dict | None = None
    registry_license: str | None = None


def show_component_paths(reference):
    data = json.dumps({"model": reference}).encode("utf-8")
    request = Request(
        "http://127.0.0.1:11434/api/show", data, {"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=30) as response:
        info = json.load(response)
    components = {}
    for line in info["modelfile"].splitlines():
        header, _, value = line.partition(" ")
        if header == "LICENSE":
            break
        if header not in {"FROM", "DRAFT", "ADAPTER"}:
            continue
        path = Path(value.strip().strip('"'))
        require(path.is_file(), f"Ollama's {header} source is missing: {path}")
        if header == "FROM":
            metadata = gguf.GGUFReader(path).fields
            kind = (
                "projector"
                if metadata["general.architecture"].contents() == "clip"
                else "model"
            )
        else:
            kind = header.casefold()
        require(
            kind not in components, f"Multiple registered {kind} files in {reference}"
        )
        components[kind] = path
    require(
        "model" in components, f"Ollama did not expose a model file for {reference}"
    )
    return components, info


@lru_cache(maxsize=8)
def parent_package(reference):
    local = Path(reference)
    components = {}
    registry_options = None
    registry_license = None
    if local.is_file():
        model = local.resolve()
        digest = sha256(model)
    else:
        require(
            re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?(?::[\w.-]+)?", reference) is not None,
            f"Invalid Ollama tag or GGUF path: {reference}",
        )
        name, separator, tag = reference.rpartition(":")
        if not separator:
            name, tag = reference, "latest"
        if "/" not in name:
            name = "library/" + name
        root = ollama_models()
        path = root / "manifests/registry.ollama.ai" / name / tag
        if path.is_file():
            manifest = json.loads(path.read_text(encoding="utf-8"))
            for item in manifest["layers"]:
                kind = item["mediaType"]
                if not kind.startswith(LAYER_PREFIX):
                    continue
                blob = root / "blobs" / item["digest"].replace(":", "-")
                require(
                    blob.is_file() and blob.stat().st_size == item["size"],
                    f"Missing or incomplete {kind} for {reference}",
                )
                components[kind.removeprefix(LAYER_PREFIX)] = blob
        else:
            components, info = show_component_paths(reference)
            numeric = re.findall(
                r"^([_\w]+)\s+(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$",
                info.get("parameters", ""),
                re.M,
            )
            registry_options = {key: json.loads(value) for key, value in numeric}
            registry_license = info.get("license")
        model = components["model"]
        digest = model.name.removeprefix("sha256-")
    reader = gguf.GGUFReader(model)
    metadata = reader.fields
    architecture = metadata["general.architecture"].contents()
    layers = int(metadata[f"{architecture}.block_count"].contents())
    mtp = metadata.get(f"{architecture}.nextn_predict_layers")
    layers -= int(mtp.contents()) if mtp and architecture == "qwen35" else 0
    require(
        "tokenizer.chat_template" in metadata,
        f"Missing native chat template in {reference}",
    )
    return ParentPackage(
        reference,
        model,
        digest,
        components.get("projector"),
        components.get("draft"),
        components.get("params"),
        components.get("license"),
        components.get("template"),
        architecture,
        layers,
        int(metadata[f"{architecture}.embedding_length"].contents()),
        metadata["tokenizer.chat_template"].contents(),
        registry_options,
        registry_license,
    )


def projectors_for(qwen_ref=DEFAULT_QWEN, gemma_ref=DEFAULT_GEMMA):
    result = {}
    for role, ref in (("qwen", qwen_ref), ("gemma", gemma_ref)):
        package = parent_package(ref)
        require(
            package.projector is not None, f"The package {ref} has no vision projector"
        )
        vision = gguf.GGUFReader(package.projector).fields
        result[role] = (
            package.model,
            package.projector,
            vision["clip.vision.block_count"].contents(),
            vision["clip.vision.embedding_length"].contents(),
            package.width,
        )
    return result


def sampling_parameters(qwen, gemma, *, draft=True):
    defaults = {"temperature": 1.0, "top_k": 40, "top_p": 0.95, "draft_num_predict": 0}
    parent_options = []
    for parent in (qwen, gemma):
        options = (
            json.loads(parent.parameters.read_text(encoding="utf-8"))
            if parent.parameters
            else (parent.registry_options or {})
        )
        parent_options.append(defaults | options)
    a, b = parent_options
    chosen = {
        key: a[key]
        for key in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repeat_penalty",
            "presence_penalty",
        )
        if key in a
    }
    chosen["top_k"] = round(math.sqrt(a["top_k"] * b["top_k"]))
    for key in ("temperature", "top_p"):
        chosen[key] = round(math.sqrt(a[key] * b[key]), 8)
    chosen["draft_num_predict"] = (
        min(int(a["draft_num_predict"]), int(b["draft_num_predict"])) if draft else 0
    )
    chosen["num_ctx"] = 4096
    return chosen


def package_files(
    directory,
    model,
    projector=None,
    *,
    qwen_ref=DEFAULT_QWEN,
    gemma_ref=DEFAULT_GEMMA,
    draft=True,
):
    qwen, gemma = parent_package(qwen_ref), parent_package(gemma_ref)
    options = sampling_parameters(qwen, gemma, draft=draft)
    # The compiler retains Qwen's token IDs and native protocol for its tensor layout.
    renderer = "qwen3.8" if qwen_ref.split(":")[0].endswith("qwen3.8") else None

    def source_path(path):
        relative = Path(os.path.relpath(path, directory)).as_posix()
        return relative if relative.startswith(".") else "./" + relative

    prefix = [f'FROM "{source_path(model)}"']
    if projector:
        prefix.append(f'FROM "{source_path(projector)}"')
    if renderer:
        prefix.extend(
            ("TEMPLATE {{ .Prompt }}", f"RENDERER {renderer}", "PARSER qwen3.5")
        )
    prefix.extend(f"PARAMETER {key} {value}" for key, value in options.items())
    licenses = []
    packages = {}
    for role, parent in (("qwen", qwen), ("gemma", gemma)):
        license_text = (
            parent.license.read_text(encoding="utf-8")
            if parent.license
            else parent.registry_license
        )
        if license_text:
            licenses.append(f"{parent.reference}\n\n{license_text}")
            prefix.append(f'LICENSE """{license_text.strip()}"""')
        packages[role] = {
            "reference": parent.reference,
            "model_sha256": parent.digest,
            "vision_sha256": parent.projector.name.removeprefix("sha256-")
            if parent.projector
            else None,
            "draft_sha256": parent.draft.name.removeprefix("sha256-")
            if parent.draft
            else None,
            "chat_template_sha256": hashlib.sha256(
                parent.weights_template.encode("utf-8")
            ).hexdigest(),
            "format": parent.architecture,
            "layers": parent.layers,
            "hidden_width": parent.width,
        }
    (directory / "LICENSES.txt").write_text("\n\n".join(licenses), encoding="utf-8")
    (directory / "child-chat-template.jinja").write_text(
        qwen.weights_template, encoding="utf-8"
    )
    name = "Modelfile" if projector else "Modelfile.text"
    modelfile = directory / name
    modelfile.write_text("\n".join(prefix) + "\n", encoding="utf-8")
    write_json(
        directory / ("package.json" if projector else "package-text.json"),
        {
            "parents": packages,
            "text_checkpoint": model.name,
            "vision_projector": projector.name if projector else None,
            "modelfile": modelfile.name,
            "tokenizer_policy": "preserve Qwen's IDs and use exact matched byte pieces to fuse both embeddings and output matrices",
            "chat_protocol": "target-native",
            "inference_parameters": options,
            "shared_template_controls": [
                feature
                for feature in ("enable_thinking", "tools", "add_generation_prompt")
                if all(feature in item.weights_template for item in (qwen, gemma))
            ],
            "default_speculative_tokens": options["draft_num_predict"],
        },
    )
    return modelfile


def install_child(tag, modelfile):
    subprocess.run(["ollama", "create", tag, "-f", str(modelfile)], check=True)
