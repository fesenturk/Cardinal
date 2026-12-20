"""Install the pinned ONNX generative visual decoder and tokenizer on JET."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shutil
import time
from urllib.request import Request, urlopen
from fetch_evidence_model import matches

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "artifacts/cardinal-visual-generator"
REPO = "tlwu/sd-turbo-onnxruntime"
REV = "a740aad94839ac6a36129e027ea7e48601c3f1b5"
FILES = (
    "text_encoder/model.onnx",
    "unet/model.onnx",
    "vae_decoder/model.onnx",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/tokenizer_config.json",
    "scheduler/scheduler_config.json",
)


def main():
    with urlopen(
        f"https://huggingface.co/api/models/{REPO}/tree/{REV}?recursive=true",
        timeout=30,
    ) as r:
        entries = {x["path"]: x for x in json.load(r)}

    def download(name):
        item = entries[name]
        target = DEST / name
        signature = (
            (item["size"], "sha256", item["lfs"]["oid"])
            if "lfs" in item
            else (item["size"], "git", item["oid"])
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        if matches(target, *signature):
            return
        part = target.with_suffix(target.suffix + ".partial")
        if item["size"] > 150_000_000:
            chunks = target.with_suffix(".parts")
            chunks.mkdir(exist_ok=True)
            width = 8 * 1024 * 1024

            def fetch_range(start):
                end = min(start + width, item["size"]) - 1
                file = chunks / str(start)
                if file.is_file() and file.stat().st_size == end - start + 1:
                    return file
                for attempt in range(4):
                    req = Request(
                        f"https://huggingface.co/{REPO}/resolve/{REV}/{name}?slice={start}&attempt={attempt}",
                        headers={"Range": f"bytes={start}-{end}"},
                    )
                    try:
                        with urlopen(req, timeout=70) as src:
                            if (
                                src.status != 206
                                or src.headers.get("Content-Range", "").split("/")[0]
                                != f"bytes {start}-{end}"
                            ):
                                raise OSError("Wrong download range")
                            with file.open("wb") as out:
                                shutil.copyfileobj(src, out, 1024 * 1024)
                        if file.stat().st_size == end - start + 1:
                            return file
                    except OSError:
                        if attempt == 3:
                            raise
                raise ValueError("Incomplete visual model chunk")

            with ThreadPoolExecutor(max_workers=6) as pool:
                parts = list(pool.map(fetch_range, range(0, item["size"], width)))
            with part.open("wb") as out:
                for f in parts:
                    with f.open("rb") as src:
                        shutil.copyfileobj(src, out, 1024 * 1024)
            if not matches(part, *signature):
                raise ValueError("Visual model checksum mismatch for " + name)
            part.replace(target)
            for f in parts:
                f.unlink()
            chunks.rmdir()
            print(name, item["size"], flush=True)
            return
        for attempt in range(4):
            start = part.stat().st_size if part.is_file() else 0
            if start == item["size"] and matches(part, *signature):
                break
            if start >= item["size"]:
                start = 0
            req = Request(
                f"https://huggingface.co/{REPO}/resolve/{REV}/{name}?download=true&attempt={attempt}",
                headers={"Range": f"bytes={start}-"} if start else {},
            )
            try:
                with urlopen(req, timeout=90) as src:
                    append = start > 0 and src.status == 206
                    with part.open("ab" if append else "wb") as out:
                        for chunk in iter(lambda: src.read(2**20), b""):
                            out.write(chunk)
                if matches(part, *signature):
                    break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)
        else:
            raise ValueError("Incomplete or incorrect visual model file " + name)
        part.replace(target)
        print(name, item["size"], flush=True)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(download, FILES))
    from local_server import binary

    references = {
        "swow.zip": (
            "https://netset.telecom-paris.fr/datasets/swow.zip",
            "1f03addfd0bf05a81fb54db9f3967026db9af57379305b5a9d6280cffde69166",
        ),
        "wordnet.zip": (
            "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip",
            "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59",
        ),
    }
    for name, (url, digest) in references.items():
        binary(DEST / name, url, digest)
    (DEST / "source.json").write_text(
        json.dumps(
            dict(
                repo=REPO, revision=REV, files=list(FILES), lexical_sources=references
            ),
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
