"""Run native PBSLM with streamed text and optional local video or audio input."""

import argparse
import asyncio
from contextlib import closing
import json
import math
from pathlib import Path
import sys
from time import perf_counter

from models.duplex_lm import file_sha256, load_checkpoint
from runtime.duplex import DuplexEngine, DuplexSession, Pulse, Revocation
from runtime.duplex_media import media_pulses
from runtime.duplex_memory import NativeMemory
from runtime.duplex_tokens import DuplexTokenizer
from runtime.online_learning import Feedback, OnlineLearningSession


async def play(session, path, speed):
    began = perf_counter()
    origin = None
    with closing(media_pulses(path)) as decoded:
        while True:
            read = asyncio.create_task(asyncio.to_thread(next, decoded, None))
            try:
                payload = await asyncio.shield(read)
            except asyncio.CancelledError:
                await read
                raise
            if payload is None:
                return
            at, pulse = payload
            if origin is None:
                origin = at
            remaining = began + (at - origin) / speed - perf_counter()
            if remaining > 0:
                await asyncio.sleep(remaining)
            await session.submit(pulse)


async def serve(engine, args, ledger):
    def display(item):
        print(item["text"], end="", flush=True)

    session = DuplexSession(engine, language=args.language, on_output=display, ledger=ledger)
    tick = None
    media = None

    async def idle():
        while True:
            await asyncio.sleep(args.idle_seconds)
            if not session.busy:
                await session.submit(Pulse())

    try:
        if args.initial is not None:
            await session.submit(Pulse(text=args.initial))
        if args.idle_seconds:
            tick = asyncio.create_task(idle())
        if args.media is not None:
            media = asyncio.create_task(play(session, args.media, args.speed))
        if not args.media_only:
            while line := await asyncio.to_thread(sys.stdin.readline):
                value = line.rstrip("\r\n")
                if value == "/quit":
                    if media is not None and not media.done():
                        media.cancel()
                    break
                if value == "/wait":
                    await session.flush()
                elif value == "/interrupt":
                    await session.interrupt()
                elif value == "/resume":
                    await session.resume()
                elif value.startswith(("/feedback ", "/revoke ")):
                    command, _, payload = value.partition(" ")
                    operation = Feedback if command == "/feedback" else Revocation
                    try:
                        receipt = await session.feedback(operation(**json.loads(payload)))
                    except (ValueError, TypeError) as exc:
                        print(str(exc), file=sys.stderr, flush=True)
                    else:
                        print(f"Memory revision {receipt['receipt']['version']}", file=sys.stderr, flush=True)
                elif value == "/tick":
                    await session.submit(Pulse())
                elif value:
                    await session.submit(Pulse(text=value))
        if media is not None and not media.cancelled():
            if not media.cancelling():
                await media
        if tick is not None:
            tick.cancel()
        await session.flush()
    finally:
        for task in (tick, media):
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(*(task for task in (tick, media) if task is not None), return_exceptions=True)
        await session.close()
        if args.trace:
            with args.trace.open("x", encoding="utf-8") as stream:
                json.dump({"checkpoint_sha256": file_sha256(args.checkpoint), "events": list(session.journal)},
                          stream, indent=2, ensure_ascii=False, allow_nan=False)
                stream.write("\n")
    if sys.stdout.isatty():
        print(flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/duplex_bpe8k.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument("--media", type=Path)
    parser.add_argument("--media-only", action="store_true")
    parser.add_argument("--initial")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--idle-seconds", type=float, default=0.0)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--memory", type=Path)
    args = parser.parse_args()
    if args.media_only and args.media is None:
        parser.error("--media-only requires --media")
    if not math.isfinite(args.speed) or not math.isfinite(args.idle_seconds) or args.speed <= 0 or args.idle_seconds < 0:
        parser.error("invalid media speed or idle interval")
    if args.trace is not None and args.trace.exists():
        parser.error("trace already exists")
    if args.media is not None:
        try:
            import av
        except ImportError:
            parser.error("media playback requires PyAV")
    model, checkpoint = load_checkpoint(args.checkpoint, args.tokenizer)
    if checkpoint["stage"] != "interaction":
        parser.error("an interaction checkpoint is required")
    model.to(args.device)
    tokenizer = DuplexTokenizer.load(args.tokenizer)
    precision = "float16" if args.device == "cuda" else "float32"
    memory = ledger = None
    if args.memory is not None:
        args.memory.parent.mkdir(parents=True, exist_ok=True)
        memory = NativeMemory(model, tokenizer, args.checkpoint, precision=precision)
        ledger = OnlineLearningSession(memory, args.memory)
    engine = DuplexEngine(model, tokenizer, precision=precision, auxiliary_memory=memory)
    try:
        asyncio.run(serve(engine, args, ledger))
    finally:
        if ledger is not None:
            ledger.close()


if __name__ == "__main__":
    main()
