"""Install the two independent CLIP encoders used to interpret reconstructed pictures."""

from pathlib import Path
from minecraft.fetch_evidence_model import fetch

FOLDER = (
    Path(__file__).resolve().parents[1]
    / "artifacts/cardinal-world/visual-circuit/clip-observer"
)
REV = "6b7c523703ae26e39be4b03774966f8571c7f523"
FILES = {
    "onnx/text_model_quantized.onnx": (
        64504507,
        "sha256",
        "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    ),
    "onnx/vision_model_quantized.onnx": (
        89117001,
        "sha256",
        "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    ),
    "tokenizer.json": (2224119, "git", "bc1f77d20440541dd073ebae6f6c401087c7d34e"),
}

if __name__ == "__main__":
    fetch("Xenova/clip-vit-base-patch32", REV, FOLDER, FILES)
