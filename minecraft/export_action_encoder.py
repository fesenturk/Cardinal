"""Export the pinned public encoder once in an environment with PyTorch and Transformers."""

from pathlib import Path
import torch
from transformers import AutoModel

path = Path(__file__).resolve().parents[1] / "artifacts/embodied-action-policy"


class SentenceEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained(
            path / "minilm", local_files_only=True, attn_implementation="eager"
        )

    def forward(self, ids, mask):
        attention = (1.0 - mask[:, None, None, :].float()) * -10000.0
        token = self.bert(input_ids=ids, attention_mask=attention, return_dict=False)[0]
        weight = mask.unsqueeze(-1)
        return torch.nn.functional.normalize(
            (token * weight).sum(1) / weight.sum(1).clamp_min(1), dim=1
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    ids = torch.ones(2, 48, dtype=torch.long)
    mask = ids.clone()
    with torch.inference_mode():
        traced = torch.jit.trace(SentenceEncoder().eval(), (ids, mask))
        traced = torch.jit.freeze(traced.eval())
        traced.save(str(path / "encoder.pt"))
