"""Fetch the pinned DistilBERT SST-2 ONNX weights and tokenizer used by the listener."""

from fetch_evidence_model import DEST, fetch

MODEL = "Xenova/distilbert-base-uncased-finetuned-sst-2-english"
REVISION = "0b6928efcb76139cae2c6881d49cda67fe119f42"
FILES = {
    "onnx/model_quantized.onnx": (
        67581197,
        "sha256",
        "79b45c7fd8c2673aa53615aba07caeb2de798f63a95a2393a365982429c94f7f",
    ),
    "tokenizer.json": (711396, "git", "688882a79f44442ddc1f60d70334a7ff5df0fb47"),
    "config.json": (735, "git", "3c36342ef1f74de2797d667c68c6b7b988d0b87c"),
}

if __name__ == "__main__":
    fetch(MODEL, REVISION, DEST.parent / "social-valence", FILES)
