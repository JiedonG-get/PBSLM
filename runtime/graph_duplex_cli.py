"""Interact with an exact graph and teach reversible relation programs."""

import argparse
import asyncio
from contextlib import closing
from math import isfinite
from pathlib import Path
from shutil import which

import torch

from models.file_hash import file_sha256
from models.graph_codes import GraphCodes
from models.streaming_stop import load_stop
from runtime.duplex_cli import serve
from runtime.narrative_duplex import GroundedDuplexEngine
from runtime.online_learning import OnlineLearningSession
from runtime.relation_path_memory import RelationPathMemory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--relations", nargs="+", type=int, required=True)
    parser.add_argument("--maximum-length", type=int, default=2)
    parser.add_argument("--capacity", type=int, default=32)
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument("--initial")
    parser.add_argument("--output-interval", type=float, default=.16)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--acoustic", type=Path)
    parser.add_argument("--voice-file", type=Path)
    parser.add_argument("--voice-delay", type=float, default=0.)
    parser.add_argument("--microphone", nargs="?", const="")
    parser.add_argument("--speak", action="store_true")
    parser.add_argument("--voice-wav", type=Path)
    parser.add_argument("--espeak", default="espeak-ng")
    args = parser.parse_args()
    if any(not 0 < predicate < 1 << 20 for predicate in args.relations):
        parser.error("provide positive numeric Wikidata predicates")
    if len(set(args.relations)) != len(args.relations):
        parser.error("relation predicates must be unique")
    if not 1 <= args.maximum_length <= 4 or args.capacity < 1:
        parser.error("provide a path length from one to four and a positive capacity")
    if any(not isfinite(value) or value < 0 for value in (args.output_interval, args.voice_delay)):
        parser.error("audio delays must be finite and nonnegative")
    if any(path is not None and path.exists() for path in (args.trace, args.voice_wav)):
        parser.error("provide new paths for trace and audio output")
    if (args.speak or args.voice_wav is not None) and not which(args.espeak):
        parser.error("audio rendering requires eSpeak NG")
    if (args.microphone is not None or args.voice_file is not None) and args.acoustic is None:
        parser.error("voice input requires a streaming stop checkpoint")
    if args.microphone and args.microphone.isdecimal():
        args.microphone = int(args.microphone)
    args.media, args.media_only, args.idle_seconds, args.speed = None, False, 0., 1.
    args.memory.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    acoustic, threshold = None, 2.
    identities = {"knowledge_manifest_sha256": file_sha256(args.knowledge / "manifest.json")}
    if args.acoustic is not None:
        acoustic, checkpoint = load_stop(args.acoustic)
        threshold = checkpoint["validation"]["threshold"]
        identities["acoustic_checkpoint_sha256"] = file_sha256(args.acoustic)
    with GraphCodes(args.knowledge, packed_exact=True) as graph:
        memory = RelationPathMemory(graph, None, args.relations, maximum_length=args.maximum_length)
        with closing(OnlineLearningSession(memory, args.memory, capacity=args.capacity)) as ledger:
            engine = GroundedDuplexEngine(ledger, acoustic=acoustic, stop_threshold=threshold)
            asyncio.run(serve(engine, args, ledger, trace_identity=identities))


if __name__ == "__main__":
    main()
