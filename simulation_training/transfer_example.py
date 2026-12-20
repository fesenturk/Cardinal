"""Make the independently reproducible small post-fusion transfer fixture used on JET."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

if __package__:
    from .run import digest, dump
else:
    from run import digest, dump


PARENTS = {
    "SmolLM2-135M": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
}
FILES = {
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "merges.txt",
    "vocab.json",
}


def download(url, path, total):
    failures = 0
    while not path.is_file() or path.stat().st_size < total:
        start = path.stat().st_size if path.exists() else 0
        end = min(total, start + 12 * 1024 * 1024) - 1
        request = Request(
            f"{url}?part={start}-{end}", headers={"Range": f"bytes={start}-{end}"}
        )
        try:
            with urlopen(request, timeout=45) as response:
                if (
                    response.status == 206
                    and response.headers.get("Content-Range")
                    != f"bytes {start}-{end}/{total}"
                ):
                    raise ValueError("Incorrect byte range returned")
                if response.status != 206 and (response.status != 200 or start != 0):
                    raise IOError("The server did not resume this download")
                with path.open("ab" if start else "wb") as output:
                    shutil.copyfileobj(response, output, length=256 * 1024)
            if path.stat().st_size <= start:
                raise IOError("No data returned")
            failures = 0
        except (OSError, URLError) as error:
            failures = (
                0 if path.exists() and path.stat().st_size > start else failures + 1
            )
            if failures >= 4:
                raise
            print(f"Retrying {path.name} after {type(error).__name__}", flush=True)
            time.sleep(1)


def fetch(root, name):
    revision = PARENTS[name]
    model = "https://huggingface.co/HuggingFaceTB/" + name
    with urlopen(
        f"https://huggingface.co/api/models/HuggingFaceTB/{name}/revision/{revision}?blobs=true",
        timeout=45,
    ) as response:
        info = json.load(response)
    if info["sha"] != revision:
        raise RuntimeError("Repository revision changed")
    parent = root / name
    parent.mkdir(exist_ok=True)
    for entry in info["siblings"]:
        filename = entry["rfilename"]
        if filename not in FILES:
            continue
        path = parent / filename
        expected = entry.get("lfs", {}).get("sha256")
        if (
            path.is_file()
            and path.stat().st_size == entry["size"]
            and (not expected or digest(path) == expected)
        ):
            continue
        partial = path.with_suffix(path.suffix + ".partial")
        download(f"{model}/resolve/{revision}/{filename}", partial, entry["size"])
        if partial.stat().st_size != entry["size"] or (
            expected and digest(partial) != expected
        ):
            raise RuntimeError(f"Incomplete or corrupt download of {filename}")
        partial.replace(path)
    print(f"Verified {name}", flush=True)
    return parent


def main(root):
    import torch
    from safetensors.torch import load_file, save_file

    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        base, instruct = list(pool.map(lambda k: fetch(root, k), PARENTS))
    dest = root / "smollm2-midpoint"
    if dest.exists():
        prior = json.loads((dest / "fusion.json").read_text(encoding="utf8"))
        if (
            prior["parents"] != PARENTS
            or digest(dest / "model.safetensors") != prior["weight_sha256"]
        ):
            raise ValueError(
                "Existing transfer fixture differs from the recorded fusion"
            )
        print(dest, flush=True)
        return
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        stage = Path(temporary) / "child"
        stage.mkdir()
        tokenizers = [
            json.loads((p / "tokenizer.json").read_text(encoding="utf8"))
            for p in (base, instruct)
        ]
        for key in ("model", "added_tokens", "pre_tokenizer", "decoder"):
            if tokenizers[0].get(key) != tokenizers[1].get(key):
                raise ValueError(f"Parent token correspondence differs at {key}")
        a, b = [load_file(str(p / "model.safetensors")) for p in (base, instruct)]
        if a.keys() != b.keys() or any(
            a[k].shape != b[k].shape or not a[k].is_floating_point() for k in a
        ):
            raise ValueError("Parent tensors lack exact one-to-one correspondence")
        torch.set_num_threads(3)
        child = {k: a[k].float().lerp(b[k].float(), 0.5).to(b[k].dtype) for k in b}
        for p in instruct.iterdir():
            if p.is_file() and p.name in FILES and p.name != "model.safetensors":
                shutil.copy2(p, stage / p.name)
        save_file(child, str(stage / "model.safetensors"), metadata={"format": "pt"})
        dump(
            stage / "fusion.json",
            dict(
                parents=PARENTS,
                method="Equal arithmetic midpoint of corresponding tensors",
                tensors=len(child),
                parameters=sum(t.numel() for t in child.values()),
                weight_sha256=digest(stage / "model.safetensors"),
            ),
        )
        os.rename(stage, dest)
    print(dest, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
