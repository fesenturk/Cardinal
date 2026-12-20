"""Local definitions and measured word associations for grounding a short visual cue."""

from functools import lru_cache
from zipfile import ZipFile
import re

from cardinal_open_vision import MODEL


class SceneLexicon:
    def __init__(self):
        self.links = {}
        self.glosses = {}
        self.concrete = set()
        with ZipFile(MODEL / "swow.zip") as archive:
            names = archive.read("names.tsv").decode().splitlines()
            for edge in archive.read("adjacency.tsv").splitlines():
                source, target, weight = map(int, edge.split())
                self.links.setdefault(names[source].casefold(), []).append(
                    (weight, names[target].casefold())
                )
        with ZipFile(MODEL / "wordnet.zip") as archive:
            for pos in ("noun", "adj", "verb"):
                data = archive.read("wordnet/data." + pos)
                for line in archive.read("wordnet/index." + pos).splitlines():
                    if not line or line.startswith(b" "):
                        continue
                    row = line.split()
                    offset = int(row[6 + int(row[3])])
                    key = row[0].decode().replace("_", " ")
                    record = data[offset : data.find(b"\n", offset)]
                    if pos == "noun" and int(record.split(None, 2)[1]) in (
                        5,
                        6,
                        8,
                        13,
                        15,
                        17,
                        18,
                        19,
                        20,
                        27,
                    ):
                        self.concrete.add(key)
                    gloss = record.partition(b"|")[2].decode().split(";")[0].strip()
                    if gloss:
                        self.glosses.setdefault(key, []).append(gloss)

    def lookup(self, text):
        cue = " ".join(text.casefold().strip(" .!?").split())
        # Multi-object requests already specify the intended scene. An exact phrase can still have a gloss.
        keys = [cue]
        if len(cue.split()) == 1 and len(cue) > 3:
            if cue.endswith("ies"):
                keys.append(cue[:-3] + "y")
            if cue.endswith("s"):
                keys.append(cue[:-1])
        key = next(
            (word for word in keys if word in self.glosses or word in self.links), cue
        )
        ranked = sorted(self.links.get(key, ()), reverse=True)
        associates = [
            name for _, name in ranked if name != key and re.search(r"\w", name)
        ][:4]
        return self.glosses.get(key, [])[:2], associates

    def visible_words(self, caption):
        return scene_words(caption) & self.concrete


@lru_cache(maxsize=1)
def scene_lexicon():
    if (MODEL / "wordnet.zip").is_file() and (MODEL / "swow.zip").is_file():
        return SceneLexicon()
    return None


def scene_words(text):
    return {
        s.removesuffix("s")
        for s in re.findall(r"[^\W\d_]{3,}", text.lower())
        if s
        not in {
            "this",
            "that",
            "with",
            "from",
            "what",
            "some",
            "wearing",
            "their",
            "above",
            "into",
            "which",
            "when",
            "does",
            "they",
            "thing",
            "there",
            "have",
            "the",
            "and",
            "for",
            "one",
        }
    }


def grounding_score(caption, subject, associates, lexicon):
    words = scene_words(caption)
    core = scene_words(subject)
    linked = set(associates)
    if lexicon:
        for term in list(core)[:10] + associates:
            glosses, near = lexicon.lookup(term)
            linked.update(near)
            for gloss in glosses[:1]:
                linked.update(scene_words(gloss))
    return 3 * len(words & core) + len(words & linked)


def complete_caption(text):
    paragraphs = [p.strip().replace("**", "") for p in text.split("\n\n") if p.strip()]
    description = next((p for p in paragraphs if not p.endswith(":")), text.strip())
    finished = re.findall(r"[^.!?]+[.!?](?:[”\"]|$|\s)", description)
    return "".join(finished).strip() if finished else description.strip()


def caption_is_complete(text):
    words = re.findall(r"\w+", text.lower())
    if len(words) < 4 or not re.search(r"[.!?][”\"]?$", text):
        return False
    phrases = list(zip(words, words[1:], words[2:], words[3:]))
    return len(phrases) - len(set(phrases)) <= max(1, len(phrases) // 10)
