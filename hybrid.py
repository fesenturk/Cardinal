"""Train and run the full-depth Qwen–Gemma hybrid on JET."""

import argparse
from dataclasses import asdict, fields
import json
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import gguf
import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment

from breed import ARTIFACTS, BASE_DIGEST, require, sha256, write_json
from hybrid_fusion import Bridge, Setting, depth_pairs
from llama_native import Decoder, Engine
from runtime import ollama_models


WORK = ARTIFACTS / "hybrid"
GEMMA_DIGEST = "a8bdd07a49b895083bb1420bb895ad9ab3e3b8f7d5cc42c7582ca0fa765eede2"
CHECKPOINTS = {
    "qwen": ("qwen3.8", "27b", BASE_DIGEST, "qwen35", 64, 5120),
    "gemma": ("gemma4", "26b", GEMMA_DIGEST, "gemma4", 30, 2816),
}
CONTEXT = 1024
CALIBRATION = (
    "Translate 'I would like to visit your library' into Spanish.",
    "Explain how a bridge distributes weight between its supports.",
    "Write a polite, two-sentence reminder about a missed invoice.",
    "What distinguishes the area of a circle from its circumference?",
    "A botanist found a smooth pale seed. Suggest three ways to identify it.",
    "Given a sorted inventory, explain how to look up a part number efficiently.",
    "How does a barometer respond to changes in atmospheric pressure?",
    "Describe what an archivist checks when transferring a collection of maps.",
    "Draft a short opening line for a story about a giant door in a forest.",
    "What makes a proposition logically inconsistent?",
    "List the first three steps in safely replacing a bicycle tire.",
    "How many minutes do eight six-minute intervals take altogether?",
    "Modify this sentence to be more formal: We need the numbers by noon.",
    "Compare a river delta with an estuary in simple words.",
    "What evidence would help explain why attendance dipped in April?",
    "Write a function signature for counting distinct items in a collection.",
    "Explain which parts of a message should be included in meeting minutes.",
    "Recommend an order for arranging five books by author and publication year.",
    "Estimate the fraction of a tank remaining after a third of the fuel is used.",
    "Find the subject and the verb: The old clock ticked through the winter.",
    "Summarize the reason a thermometer needs time to settle after being moved.",
    "Write a brief description of a museum room illuminated by skylights.",
    "Give an example in which two events are correlated for an indirect reason.",
    "Explain why a binary checksum is helpful when copying a file.",
    "Provide a short German translation of 'The gate is unlocked.'",
    "How would you tell which of two mixed solutions is more concentrated?",
    "What is the difference between a programming error and a design flaw?",
    "Make a short menu for a cafe that has peaches, bread, and cheese.",
    "Suggest a descriptive variable name for the time until the next shipment.",
    "Explain why shadows change length over the course of a day.",
    "A paper record went missing. Give two sensible places to look first.",
    "What information is necessary to reproduce a recipe in a different kitchen?",
    "Explain why a repeated experiment can give slightly different measurements.",
    "Write two short sentences that could introduce a character named Veyra.",
    "Describe how to test whether two text files have identical contents.",
    "Give a concise definition of a prime number.",
    "Correct the agreement error: The group of students were arriving early.",
    "How can a city measure whether a new bus route improved access to schools?",
    "Name a use for a graph whose edges represent travel time.",
    "Explain the difference between a general rule and an exception.",
    "Give two possible meanings of the phrase 'a sharp image'.",
    "Write a short, practical announcement that a workshop has moved upstairs.",
    "Why do maps often include a scale bar?",
    "Explain how a timetable can be used to find a connection between two trains.",
    "Explain why packing fragile ceramics requires more than putting them in a box.",
    "Suggest a clear heading for a table of estimated electricity use.",
    "Give a one-line example of a loop that has a known number of iterations.",
    "Explain why the height of a mountain changes slowly on a human timescale.",
)
ALIGNMENT_CHECK = (
    "What would make a library catalog easier to search?",
    "Explain how adding salt changes the freezing point of water.",
    "Translate into French: the blue bag is under the bench.",
    "Write a short explanation of why a canoe can float.",
    "Compare stacking plates with stacking cups for storage.",
    "Calculate the cost of three identical tickets at fourteen dollars each.",
    "Give a short name for the circuit that limits current through an LED.",
    "Describe one way to verify a quotation against its source.",
)


def located(role):
    repository, tag, digest, architecture, layers, width = CHECKPOINTS[role]
    root = ollama_models()
    manifest_path = root / "manifests/registry.ollama.ai/library" / repository / tag
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Run ollama pull {repository}:{tag} to install the full checkpoint"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    base_layer = next(
        layer
        for layer in manifest["layers"]
        if layer["mediaType"] == "application/vnd.ollama.image.model"
    )
    require(
        base_layer["digest"] == f"sha256:{digest}",
        f"Unexpected checkpoint for {repository}:{tag}",
    )
    path = root / "blobs" / f"sha256-{digest}"
    require(path.stat().st_size == base_layer["size"], f"Incomplete checkpoint {path}")
    gg = gguf.GGUFReader(path)
    require(
        gg.fields["general.architecture"].contents() == architecture,
        f"Wrong architecture in {path}",
    )
    template = gg.fields.get("tokenizer.chat_template")
    if template is None:
        raise RuntimeError(f"The checkpoint has no chat template: {path}")
    return (
        path,
        architecture,
        layers,
        width,
        template.contents(),
        sum(int(t.n_elements) for t in gg.tensors),
    )


def make_template(source):
    return ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True
    ).from_string(source)


def render(template, prompt):
    return template.render(
        messages=[{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        enable_thinking=False,
    ).encode("utf-8")


def decoder_for(engine, role, gpu_layers, layers):
    path, _, expected_layers, width, template, _ = located(role)
    decoder = Decoder(engine, path, gpu_layers, layers, context=CONTEXT)
    try:
        require(
            decoder.layers == expected_layers and decoder.width == width,
            f"Unexpected {role} dimensions",
        )
        return decoder, make_template(template)
    except BaseException:
        decoder.close()
        raise


def taps():
    return depth_pairs(CHECKPOINTS["qwen"][4], CHECKPOINTS["gemma"][4])


def capture(role, gpu_layers):
    WORK.mkdir(parents=True, exist_ok=True)
    checkpoint = located(role)[0]
    print(f"Verifying {role} checkpoint weights", flush=True)
    require(
        sha256(checkpoint) == CHECKPOINTS[role][2],
        f"Checkpoint hash mismatch for {role}",
    )
    engine = Engine(WORK / f"capture-{role}.log")
    indices = range(CHECKPOINTS[role][4])
    decoder, template = decoder_for(engine, role, gpu_layers, indices)
    records = []
    samples = CALIBRATION + ALIGNMENT_CHECK
    with decoder:
        for i, message in enumerate(samples, 1):
            decoder.reset()
            _, residuals = decoder.prefill(
                decoder.tokens(render(template, message)), capture=True
            )
            records.append(np.stack([residuals[index] for index in indices]))
            if i % 8 == 0 or i == len(samples):
                print(f"{role} calibration activations {i}/{len(samples)}", flush=True)
    output = WORK / f"{role}-activations.npz"
    temporary = output.with_suffix(".partial.npz")
    np.savez(
        temporary,
        prompts=np.array(samples),
        residuals=np.stack(records),
        checkpoint=CHECKPOINTS[role][2],
    )
    temporary.replace(output)


def train(rank):
    qpath = WORK / "qwen-activations.npz"
    gpath = WORK / "gemma-activations.npz"
    with np.load(qpath) as q, np.load(gpath) as g:
        require(
            str(q["checkpoint"]) == BASE_DIGEST
            and str(g["checkpoint"]) == GEMMA_DIGEST,
            "Calibration checkpoints differ from the required parents",
        )
        require(
            list(q["prompts"])
            == list(g["prompts"])
            == list(CALIBRATION + ALIGNMENT_CHECK),
            "Calibration prompts differ between the two parents",
        )
        q_residuals, g_residuals = q["residuals"], g["residuals"]
    pairs = taps()
    n = len(CALIBRATION)
    require(2 <= rank < n, "Rank must be between 2 and the number of training examples")
    for role, data in (("qwen", q_residuals), ("gemma", g_residuals)):
        require(
            data.shape == (n + len(ALIGNMENT_CHECK), *CHECKPOINTS[role][4:6]),
            f"Calibration is missing decoder blocks for {role}",
        )
    bridges = [
        Bridge.fit(q_residuals[:n, qi], g_residuals[:n, gi], rank) for qi, gi in pairs
    ]
    diagnostics = []
    matrices = {}
    for i, bridge in enumerate(bridges):
        for field in fields(Bridge):
            matrices[f"{i}.{field.name}"] = getattr(bridge, field.name)
        qi, gi = pairs[i]
        q, g = bridge.project(q_residuals[n:, qi], g_residuals[n:, gi])
        q, g = q - q.mean(axis=0), g - g.mean(axis=0)
        denominator = float(np.linalg.norm(q) * np.linalg.norm(g))
        diagnostics.append(
            {
                "blocks": list(pairs[i]),
                "rank": len(bridge.correlation),
                "held_out_alignment": float(np.sum(q * g) / denominator)
                if denominator
                else None,
                "shuffled_alignment": float(
                    np.sum(q * np.roll(g, 1, axis=0)) / denominator
                )
                if denominator
                else None,
            }
        )
    archive = WORK / "bridges.npz"
    temporary = archive.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **matrices)
    temporary.replace(archive)
    write_json(
        WORK / "child.json",
        {
            "architecture": "Bidirectionally connected Qwen 3.8 and Gemma 4 text decoders",
            "parents": {
                role: {
                    "tag": f"{meta[0]}:{meta[1]}",
                    "gguf_sha256": meta[2],
                    "architecture": meta[3],
                    "layers": meta[4],
                    "width": meta[5],
                    "gguf_parameters": located(role)[-1],
                }
                for role, meta in CHECKPOINTS.items()
            },
            "bridge_archive": archive.name,
            "bridge_sha256": sha256(archive),
            "bridge_trainable_coefficients": sum(
                array.size for array in matrices.values()
            ),
            "calibration_prompts": len(CALIBRATION),
            "alignment_check_prompts": len(ALIGNMENT_CHECK),
            "layer_connections": diagnostics,
        },
    )
    print(
        f"Saved {len(bridges)} bidirectional layer connections to {archive}", flush=True
    )


def load_bridges():
    manifest = json.loads((WORK / "child.json").read_text(encoding="utf-8"))
    archive = WORK / manifest["bridge_archive"]
    require(
        sha256(archive) == manifest["bridge_sha256"], "Bridge archive hash mismatch"
    )
    with np.load(archive) as matrices:
        return [
            Bridge(*(matrices[f"{i}.{field.name}"] for field in fields(Bridge)))
            for i in range(len(taps()))
        ]


class Hybrid:
    def __init__(self, qwen, gemma, q_template, g_template, bridges):
        self.qwen = qwen
        self.gemma = gemma
        self.q_template = q_template
        self.g_template = g_template
        self.by_qwen = {
            a: (b, bridge) for (a, b), bridge in zip(taps(), bridges, strict=True)
        }
        self.by_gemma = {}
        for (q, g), bridge in zip(taps(), bridges, strict=True):
            self.by_gemma.setdefault(g, []).append((q, bridge))

    def input_tokens(self, message):
        q_prompt = self.qwen.tokens(render(self.q_template, message))
        g_prompt = render(self.g_template, message)
        return q_prompt, g_prompt

    def g_edit(self, q_states, setting):
        def edit(layer, row):
            if setting.strength == 0:
                return row
            updates = [
                bridge.for_gemma(q_states[peer], row, setting) - row
                for peer, bridge in self.by_gemma[layer]
            ]
            return row + np.mean(updates, axis=0)

        return edit

    def q_edit(self, g_states, setting):
        def edit(layer, row):
            peer, bridge = self.by_qwen[layer]
            return bridge.for_qwen(row, g_states[peer], setting)

        return edit

    def start(self, q_tokens, gemma_prompt, q_reference, setting):
        self.gemma.reset()
        g_tokens = self.gemma.tokens(gemma_prompt)
        _, g_states = self.gemma.prefill(
            g_tokens, capture=True, edit=self.g_edit(q_reference, setting)
        )
        self.qwen.reset()
        logits, q_states = self.qwen.prefill(
            q_tokens, capture=True, edit=self.q_edit(g_states, setting)
        )
        return logits, q_states, g_tokens

    def advance(self, gemma_text, old_g_tokens, q_token, q_states, setting):
        g_tokens = self.gemma.tokens(gemma_text)
        shared = 0
        for prior, current in zip(old_g_tokens, g_tokens):
            if prior != current:
                break
            shared += 1
        # Recompute the final prefix position even when both tokenizations end alike.
        start = min(shared, len(g_tokens) - 1)
        if start < len(old_g_tokens) and not self.gemma.rewind(start):
            self.gemma.reset()
            start = 0
        _, g_states = self.gemma.prefill(
            g_tokens[start:], capture=True, edit=self.g_edit(q_states, setting)
        )
        logits, new_q_states = self.qwen.forward(
            [q_token], capture=True, edit=self.q_edit(g_states, setting)
        )
        return logits, new_q_states, g_tokens

    def generate(self, message, setting, max_tokens):
        q_tokens, g_prompt = self.input_tokens(message)
        require(
            1 <= max_tokens <= 256
            and max(len(q_tokens), len(self.gemma.tokens(g_prompt))) + max_tokens * 2
            <= CONTEXT,
            "Prompt and output budget exceed the local decoder context",
        )
        self.qwen.reset()
        _, q_reference = self.qwen.prefill(q_tokens, capture=True)
        logits, q_states, g_tokens = self.start(
            q_tokens, g_prompt, q_reference, setting
        )
        output = bytearray()
        for i in range(max_tokens):
            token = int(np.argmax(logits))
            if self.qwen.engine.is_eog(self.qwen.vocab, token):
                break
            output.extend(self.qwen.bytes(token))
            if i + 1 < max_tokens:
                logits, q_states, g_tokens = self.advance(
                    g_prompt + output, g_tokens, token, q_states, setting
                )
        return output.decode("utf-8", errors="replace").strip()


def get_setting(method, strength, phase):
    if strength is not None:
        return Setting(method, strength, phase)
    choices = json.loads((WORK / "selection.json").read_text(encoding="utf-8"))
    return Setting(**choices[method])


def run_two_decoders(gpu_qwen, gpu_gemma, action):
    engine = Engine(WORK / "hybrid-runtime.log")
    bridges = load_bridges()
    qwen, q_template = decoder_for(
        engine, "qwen", gpu_qwen, range(CHECKPOINTS["qwen"][4])
    )
    with qwen:
        gemma, g_template = decoder_for(
            engine, "gemma", gpu_gemma, range(CHECKPOINTS["gemma"][4])
        )
        with gemma:
            return action(Hybrid(qwen, gemma, q_template, g_template, bridges))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture_parser = commands.add_parser(
        "capture", help="Record one parent's calibration activations"
    )
    capture_parser.add_argument("role", choices=tuple(CHECKPOINTS))
    capture_parser.add_argument("--gpu-layers", type=int)
    train_parser = commands.add_parser("train", help="Fit the paired layer connections")
    train_parser.add_argument("--rank", type=int, default=12)
    generate_parser = commands.add_parser(
        "generate", help="Generate text using the child"
    )
    generate_parser.add_argument("prompt")
    generate_parser.add_argument(
        "--method", choices=("classical", "quantum", "both"), default="quantum"
    )
    generate_parser.add_argument("--strength", type=float)
    generate_parser.add_argument("--phase", type=float, default=0.0)
    generate_parser.add_argument("--tokens", type=int, default=80)
    compare_parser = commands.add_parser(
        "evaluate", help="Compare the child and both parents"
    )
    for command in (generate_parser, compare_parser):
        command.add_argument("--qwen-gpu-layers", type=int, default=36)
        command.add_argument("--gemma-gpu-layers", type=int, default=8)
    args = parser.parse_args()
    if args.command == "capture":
        offload = (
            args.gpu_layers
            if args.gpu_layers is not None
            else {"qwen": 43, "gemma": 20}[args.role]
        )
        capture(args.role, offload)
    elif args.command == "train":
        train(args.rank)
    elif args.command == "generate":
        methods = ("classical", "quantum") if args.method == "both" else (args.method,)
        settings = [
            get_setting(method, args.strength, args.phase) for method in methods
        ]

        def generate(child):
            outputs = []
            for setting in settings:
                started = time.monotonic()
                output = child.generate(args.prompt, setting, args.tokens)
                if len(settings) > 1:
                    print(f"{setting.method.capitalize()}\n", flush=True)
                print(output, flush=True)
                outputs.append(
                    {
                        "setting": asdict(setting),
                        "output": output,
                        "seconds": time.monotonic() - started,
                    }
                )
            return outputs

        outputs = run_two_decoders(
            args.qwen_gpu_layers, args.gemma_gpu_layers, generate
        )
        write_json(
            WORK / "latest-output.json", {"prompt": args.prompt, "outputs": outputs}
        )
    else:
        from hybrid_evaluate import evaluate

        run_two_decoders(args.qwen_gpu_layers, args.gemma_gpu_layers, evaluate)


if __name__ == "__main__":
    main()
