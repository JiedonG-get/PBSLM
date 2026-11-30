"""Training annotations and held-out stories from the public bAbI reasoning data."""

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re
import tarfile


OPERATIONS = ("move", "take", "drop", "query", "before_query")
PATTERNS = (
    ("move", re.compile(r"(?P<subject>\w+) (?:moved|went|travelled|journeyed) (?:back )?to (?:the )?(?P<value>\w+)\.")),
    ("take", re.compile(r"(?P<subject>\w+) (?:got|took|grabbed|picked up) (?:the )?(?P<value>\w+)(?: there)?\.")),
    ("drop", re.compile(r"(?P<subject>\w+) (?:left|discarded|dropped|put down) (?:the )?(?P<value>\w+)(?: there)?\.")),
    ("query", re.compile(r"Where is (?:the )?(?P<subject>\w+)\?")),
    ("before_query", re.compile(r"Where was (?:the )?(?P<subject>\w+) before (?:the )?(?P<value>\w+)\?")),
)


def tokenize(text):
    return re.findall(r"[A-Za-z]+|[?.]", text)


@dataclass(frozen=True)
class Annotation:
    text: str
    operation: str
    subject: str | None
    value: str | None
    roles: tuple[int, ...]


def annotate(text):
    """Fixed training-label generator. Inference uses the learned token reader."""
    for operation, pattern in PATTERNS:
        matched = pattern.fullmatch(text)
        if matched is None:
            continue
        tokens = list(re.finditer(r"[A-Za-z]+|[?.]", text))
        subjects = matched.span("subject")
        values = matched.span("value") if "value" in matched.groupdict() else None
        roles = tuple(1 if token.span() == subjects else 2 if token.span() == values else 0 for token in tokens)
        return Annotation(text, operation, matched["subject"], matched.groupdict().get("value"), roles)
    raise ValueError(f"training statement has no annotation rule: {text}")


def stories(path, split, *, task, ten_thousand=True):
    directory = "en-10k" if ten_thousand else "en"
    prefix = f"tasks_1-20_v1-2/{directory}/qa{task}_"
    path = Path(path)
    if path.is_dir():
        members = list(path.glob(f"qa{task}_*_{split}.txt.gz"))
        if len(members) != 1:
            raise ValueError("expected one published narrative partition")
        with gzip.open(members[0], "rt", encoding="utf-8") as stream:
            raw = stream.read()
    else:
        with tarfile.open(path, "r:gz") as archive:
            members = [entry for entry in archive.getmembers() if entry.name.startswith(prefix) and entry.name.endswith(f"_{split}.txt")]
            if len(members) != 1:
                raise ValueError("expected exactly one pinned narrative partition")
            raw = archive.extractfile(members[0]).read().decode("utf-8")
    result = []
    current = []
    for line in raw.splitlines():
        index, text = line.split(" ", 1)
        if index == "1" and current:
            result.append(current)
            current = []
        fields = text.split("\t")
        current.append({"index": int(index), "text": fields[0].strip(),
                        "answer": fields[1] if len(fields) > 1 else None,
                        "support": [int(value) for value in fields[2].split()] if len(fields) > 2 else []})
    if current:
        result.append(current)
    return result


def dataset_sha256(path):
    from models.duplex_lm import file_sha256

    path = Path(path)
    return json.loads((path / "sources.json").read_bytes())["sha256"] if path.is_dir() else file_sha256(path)
