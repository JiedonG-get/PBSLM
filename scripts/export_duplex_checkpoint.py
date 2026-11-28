"""Export a native PBSLM checkpoint for interactive use."""

import argparse
from pathlib import Path
import os
from tempfile import TemporaryDirectory

import torch

from models.duplex_lm import file_sha256, load_checkpoint


def export(source, tokenizer, output):
    model, metadata = load_checkpoint(source, tokenizer)
    if metadata["stage"] != "interaction":
        raise ValueError("an interaction checkpoint is required")
    exported = {name: metadata[name] for name in (
        "format", "config", "tokenizer_sha256", "stage", "progress", "settings",
    )}
    exported.update({"state_dict": model.state_dict(), "source_checkpoint_sha256": file_sha256(source)})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        pending = Path(temporary) / output.name
        torch.save(exported, pending)
        os.link(pending, output)
    return {"file": output.name, "bytes": output.stat().st_size, "sha256": file_sha256(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(export(args.checkpoint, args.tokenizer, args.output))


if __name__ == "__main__":
    main()
