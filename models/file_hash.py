"""File identity shared by knowledge banks and neural checkpoints."""

from hashlib import file_digest
from pathlib import Path


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()
