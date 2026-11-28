"""Run learned narrative relations, reversible observations and streamed speech."""

import argparse
import asyncio
from pathlib import Path
import shutil

import torch

from models.duplex_lm import file_sha256
from models.narrative_reader import load_narrative_reader
from models.streaming_stop import load_stop
from runtime.duplex_cli import serve
from runtime.narrative_duplex import NarrativeDuplexEngine
from runtime.narrative_memory import NarrativeSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--acoustic", type=Path)
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument("--initial")
    parser.add_argument("--voice-file", type=Path)
    parser.add_argument("--voice-delay", type=float, default=0.)
    parser.add_argument("--voice-wav", type=Path)
    parser.add_argument("--microphone", nargs="?", const="")
    parser.add_argument("--speak", action="store_true")
    parser.add_argument("--espeak", default="espeak-ng")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--output-interval", type=float, default=.16)
    args = parser.parse_args()
    if any(path is not None and path.exists() for path in (args.trace, args.voice_wav)):
        parser.error("provide new output paths")
    if (args.speak or args.voice_wav) and shutil.which(args.espeak) is None:
        parser.error("audio output requires eSpeak NG")
    if (args.voice_file is not None or args.microphone is not None) and args.acoustic is None:
        parser.error("voice input requires a streaming acoustic checkpoint")
    args.media, args.media_only, args.idle_seconds, args.speed = None, False, 0., 1.
    torch.set_num_threads(2)
    reader, _ = load_narrative_reader(args.checkpoint)
    args.memory.parent.mkdir(parents=True, exist_ok=True)
    memory = NarrativeSession(reader, file_sha256(args.checkpoint), args.memory)
    acoustic, threshold = None, 2.
    if args.acoustic is not None:
        acoustic, checkpoint = load_stop(args.acoustic)
        threshold = checkpoint["validation"]["threshold"]
    try:
        engine = NarrativeDuplexEngine(memory.ledger, acoustic=acoustic, stop_threshold=threshold)
        asyncio.run(serve(engine, args, memory.ledger))
    finally:
        memory.close()


if __name__ == "__main__":
    main()
