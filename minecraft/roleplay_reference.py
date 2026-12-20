"""Refresh the player-facing Fables command reference from the official wiki."""

from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import ssl
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
GUIDES = {
    "The Chat System": "The_Chat_System",
    "Useful Commands": "Useful_Commands",
    "The Character System Guide": "The_Character_System_Guide",
}


class WikiCommands(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_code = False
        self.code = []
        self.text = []
        self.syntax = []

    def handle_starttag(self, tag, attrs):
        if tag == "code":
            self.in_code = True
            self.code = []

    def handle_endtag(self, tag):
        if tag == "code":
            self.in_code = False
            value = " ".join("".join(self.code).split()).rstrip(".")
            if value.startswith(("/", "$", "#")):
                self.syntax.append(value)

    def handle_data(self, text):
        self.text.append(text)
        if self.in_code:
            self.code.append(text)


def refresh():
    ca = ROOT / ".python-deps/certifi/cacert.pem"
    context = ssl.create_default_context(cafile=str(ca) if ca.is_file() else None)
    guides = []
    for name, slug in GUIDES.items():
        url = "https://fablesfantasyrp.com/wiki/" + slug
        request = Request(
            url, headers={"User-Agent": "Cardinal roleplay reference/1.0"}
        )
        with urlopen(request, timeout=20, context=context) as response:
            parser = WikiCommands()
            parser.feed(response.read().decode("utf-8"))
        if not parser.syntax:
            raise ValueError(f"The wiki format changed for {name}")
        # The guides also give a few command names and aliases in ordinary text.
        prose = " ".join(parser.text)
        for match in re.finditer(
            r"(?<![\w:/])/[a-zA-Z][a-zA-Z0-9_]*(?: \[[A-Z][A-Z0-9_]*\])?", prose
        ):
            root = match.group()
            if not any(
                line == root or line.startswith(root + " ") for line in parser.syntax
            ):
                parser.syntax.append(root)
        if slug == "The_Chat_System":
            parser.syntax.extend(["*action", '*action "speech"', '"speech" action'])
        guides.append(
            {"name": name, "url": url, "syntax": list(dict.fromkeys(parser.syntax))}
        )
    target = ROOT / "artifacts/cardinal-minecraft/fables-published-syntax.json"
    target.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(
        mode="w", dir=target.parent, delete=False, encoding="utf8"
    ) as stream:
        pending = Path(stream.name)
        json.dump(
            dict(retrieved=datetime.now(timezone.utc).isoformat(), guides=guides),
            stream,
            indent=2,
        )
    try:
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
    return guides


if __name__ == "__main__":
    for guide in refresh():
        print(guide["name"], len(guide["syntax"]))
