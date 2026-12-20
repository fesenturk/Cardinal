"""Collect equally represented local teacher responses for child recovery training."""

import argparse
import json
from pathlib import Path

import numpy as np

from weight_fusion_components import MODEL_STORE, OPENWEBUI_ROOT, local_package
from hybrid import CALIBRATION, make_template
from llama_native import Decoder, Engine


EXTRA = (
    "Hello. Can we have a short conversation?",
    "I had a tiring day. Suggest a quiet way to relax.",
    "Explain what a computer does in simple language.",
    "Tell me a short story about a lost umbrella.",
    "Write a friendly invitation to dinner on Saturday.",
    "How can I organize my desk?",
    "What does it mean to listen carefully to another person?",
    "Explain why plants need sunlight.",
    "How does rain form in clouds?",
    "What happens when water freezes?",
    "What is the difference between a square and a rectangle?",
    "Calculate six times eight and explain the calculation briefly.",
    "What is half of thirty-eight?",
    "Write Python code that returns the largest of three numbers.",
    "Explain a variable to someone learning programming.",
    "Why is checking your work helpful when solving a problem?",
    "Suggest a title for a story about a traveling musician.",
    "Please write a short thank-you note to a helpful neighbor.",
    "Describe the seasons of the year.",
    "What information should I include when reporting a software problem?",
    "How can a team divide a task fairly?",
    "Explain what the word patient means when describing a person.",
    "Give two ways to remember a new word.",
    "Write a simple example of cause and effect.",
)


HELD_OUT = (
    "Good morning. I have twenty minutes before work. Suggest a relaxed way to spend them.",
    "Explain why ice melts in a warm room in two sentences.",
    "Mira has seven apples and receives five more. How many does she have?",
    "Write a polite message saying I will arrive ten minutes late.",
    "Give a short explanation of how a zipper works.",
    "A rectangle is nine centimeters long and four centimeters wide. What is its area?",
    "Write a Python function that doubles every number in a list.",
    "Describe a quiet morning by the sea in two sentences.",
)


def collect(directory, roles, limit, budget):
    import gguf

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "teacher-responses.jsonl"
    records = (
        [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]
        if path.exists()
        else []
    )
    done = {(row["parent"], row["case"]) for row in records}
    prompts = (tuple(CALIBRATION) + EXTRA)[:limit]
    for role in roles:
        package = local_package(
            MODEL_STORE,
            "qwen3.8" if role == "qwen" else "gemma4",
            "27b" if role == "qwen" else "26b",
        )
        metadata = gguf.GGUFReader(package["model"]).fields
        template = make_template(metadata["tokenizer.chat_template"].contents())
        engine = Engine(
            directory / f"{role}-recovery.log", OPENWEBUI_ROOT / "llama.cpp"
        )
        layers = 40 if role == "qwen" else 18
        with Decoder(engine, package["model"], layers, (), context=512) as model:
            for index, question in enumerate(prompts):
                if (role, index) in done:
                    continue
                messages = [
                    {
                        "role": "user",
                        "content": question
                        + "\nGive a concise answer in ordinary language.",
                    }
                ]
                prompt = template.render(
                    messages=messages, add_generation_prompt=True, enable_thinking=False
                ).encode("utf-8")
                model.reset()
                scores, _ = model.prefill(model.tokens(prompt))
                answer = bytearray()
                stop = "length"
                for _ in range(budget):
                    token = int(np.argmax(scores))
                    if engine.is_eog(model.vocab, token):
                        stop = "stop"
                        break
                    answer.extend(model.bytes(token))
                    scores, _ = model.forward([token])
                text = answer.decode("utf-8", errors="replace").strip()
                if not text:
                    raise ValueError(
                        f"{role} produced an empty response at case {index}"
                    )
                row = {
                    "case": index,
                    "parent": role,
                    "split": "validation" if index % 7 == 0 else "train",
                    "prompt": question,
                    "answer": text,
                    "finish_reason": stop,
                }
                with path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"{role} {index + 1}/{len(prompts)} {text[:110]!r}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("artifacts/recovery"))
    parser.add_argument(
        "--roles", nargs="+", choices=("qwen", "gemma"), default=["qwen", "gemma"]
    )
    parser.add_argument("--cases", type=int, default=72)
    parser.add_argument("--tokens", type=int, default=56)
    args = parser.parse_args()
    collect(args.directory, args.roles, args.cases, args.tokens)


if __name__ == "__main__":
    main()
