"""Interactive learned addressing, discrete online learning and interruptible audio."""

import argparse
import asyncio
import json
import math
from pathlib import Path
import shutil
import sqlite3

import torch

from models.address_reader import load_reader
from models.duplex_acoustic import DuplexAcousticEncoder
from models.duplex_lm import file_sha256
from models.knowledge_bank import open_knowledge
from models.streaming_stop import FORMAT as STOP_FORMAT, load_stop
from runtime.coded_duplex import CodedDuplexEngine
from runtime.coded_memory import CodedMemory, open_session
from runtime.duplex_cli import serve
from training.train_duplex_acoustic import CLASSES, FORMAT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--journal", choices=("auto", "indexed", "snapshot"), default="auto")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--acoustic", type=Path)
    parser.add_argument("--stop-calibration", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument("--initial")
    parser.add_argument("--voice-file", type=Path)
    parser.add_argument("--voice-delay", type=float, default=0.)
    parser.add_argument("--microphone", nargs="?", const="")
    parser.add_argument("--speak", action="store_true")
    parser.add_argument("--voice-wav", type=Path)
    parser.add_argument("--espeak", default="espeak-ng")
    parser.add_argument("--output-interval", type=float, default=.16)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if not all(math.isfinite(value) and value >= 0 for value in (args.output_interval, args.voice_delay)):
        parser.error("input delays and output pacing must be nonnegative")
    if any(path is not None and path.exists() for path in (args.trace, args.voice_wav)):
        parser.error("provide new trace and WAV paths")
    if (args.speak or args.voice_wav) and shutil.which(args.espeak) is None:
        parser.error("audio rendering requires eSpeak NG")
    if (args.microphone is not None or args.voice_file is not None) and args.acoustic is None:
        parser.error("voice input requires the native acoustic checkpoint")
    if args.microphone and args.microphone.isdecimal():
        args.microphone = int(args.microphone)
    args.media, args.media_only, args.idle_seconds, args.speed = None, False, 0., 1.
    torch.set_num_threads(2)
    reader, _ = load_reader(args.checkpoint, args.device)
    threshold = .99
    if args.calibration is not None:
        calibration = json.loads(args.calibration.read_bytes())
        if calibration["checkpoint_sha256"] != file_sha256(args.checkpoint):
            parser.error("address calibration belongs to a different reader")
        threshold = calibration["threshold"]
    acoustic = None
    stop_threshold = .995
    if args.acoustic is not None:
        payload = torch.load(args.acoustic, weights_only=True, map_location="cpu")
        if payload["format"] == STOP_FORMAT:
            acoustic, _ = load_stop(args.acoustic, args.device)
            stop_threshold = payload["validation"]["threshold"]
        elif payload["format"] == FORMAT and tuple(payload["classes"]) == CLASSES:
            acoustic = DuplexAcousticEncoder(classes=len(CLASSES)).to(args.device).eval()
            acoustic.load_state_dict(payload["weights"])
        else:
            parser.error("incompatible acoustic checkpoint")
    if args.stop_calibration is not None:
        selected = json.loads(args.stop_calibration.read_bytes())
        if args.acoustic is None or selected["checkpoint_sha256"] != file_sha256(args.acoustic):
            parser.error("stop calibration belongs to a different acoustic model")
        stop_threshold = selected["validation"]["threshold"]
    args.memory.parent.mkdir(parents=True, exist_ok=True)
    with open_knowledge(args.knowledge) as memory:
        adapter = CodedMemory(reader, memory, file_sha256(args.checkpoint), threshold=threshold)
        indexed = args.journal != "snapshot"
        if args.journal == "auto" and args.memory.exists():
            with sqlite3.connect(args.memory) as existing:
                indexed = existing.execute("SELECT 1 FROM sqlite_master WHERE name = 'adapter_state'").fetchone() is None
        ledger = open_session(adapter, args.memory, indexed=indexed)
        try:
            engine = CodedDuplexEngine(ledger, acoustic=acoustic, stop_threshold=stop_threshold)
            asyncio.run(serve(engine, args, ledger))
        finally:
            ledger.close()


if __name__ == "__main__":
    main()
