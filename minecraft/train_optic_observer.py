"""Train a separate observer on images only. It can read a finished field and cannot write to the circuit."""

import json
import torch
from torch.nn import functional as F
from train_neural_denoising import data, dataset_split
from cardinal_denoising import FOLDER
from cardinal_optic_recognition import OpticObserver


def run():
    torch.manual_seed(24517)
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    labels, x, y, xt, yt = data()
    train, valid = dataset_split(len(x), 38524)
    model = OpticObserver().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1650, eta_min=0.00012)
    seeds = torch.Generator().manual_seed(91219)

    def images(batch):
        return batch.to(device).float() / 255

    for n in range(1650):
        ix = train[torch.randint(len(train), (96,), generator=seeds)]
        z = images(x[ix])
        if torch.rand((), generator=seeds) < 0.5:
            z = z.flip(3)
        with torch.autocast(device, enabled=device == "cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(z), y[ix].to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    model.eval()

    @torch.inference_mode()
    def predict(xx):
        return torch.cat([model(images(chunk)).cpu() for chunk in xx.split(128)])

    logits = predict(x[valid])
    truth = y[valid]
    temperature = min(
        (float(F.cross_entropy(logits / t, truth)), t)
        for t in (0.85, 1.0, 1.15, 1.35, 1.6, 2.0)
    )[1]
    test = predict(xt)
    scores = test.argsort(1, descending=True)
    report = dict(
        training_photos=len(train),
        calibration_photos=len(valid),
        test_photos=len(yt),
        updates=1650,
        test_top1=int((scores[:, 0] == yt).sum()),
        test_top5=int((scores[:, :5] == yt[:, None]).any(1).sum()),
        temperature=temperature,
        input="completed optical field only",
    )
    out = FOLDER / "optic-observer.pt"
    tmp = out.with_suffix(".pending")
    torch.save(
        dict(model=model.cpu().state_dict(), names=labels, temperature=temperature), tmp
    )
    tmp.replace(out)
    (FOLDER / "optic-observer.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    run()
