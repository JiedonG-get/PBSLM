"""Open exact program pages or approximate-membership algebraic fact codes."""

from pathlib import Path

from models.program_memory import LEGACY_MAGIC as PAGE_LEGACY, MAGIC as PAGE_MAGIC, ProgramMemory
from models.xor_memory import LEGACY_MAGIC as XOR_LEGACY, MAGIC as XOR_MAGIC, XorMemory


class XorKnowledge:
    def __init__(self, path):
        self.path = Path(path)
        self.code = XorMemory(path)

    def answer(self, site, region, attribute):
        if not 0 <= site < 1 << 32 or not 0 <= region < 16 or attribute not in (0, 1):
            return None
        key = (site << 5) | (region << 1) | attribute
        return self.code.answer(key)

    def close(self):
        self.code.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def open_knowledge(path):
    with Path(path).open("rb") as stream:
        magic = stream.read(8)
    if magic in (PAGE_MAGIC, PAGE_LEGACY):
        return ProgramMemory(path)
    if magic in (XOR_MAGIC, XOR_LEGACY):
        return XorKnowledge(path)
    raise ValueError("unsupported discrete knowledge bank")
