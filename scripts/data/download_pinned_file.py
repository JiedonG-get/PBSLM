"""Fetch bounded byte ranges with exact offsets, checksums and resumable receipts."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import file_digest
import json
import os
from pathlib import Path
import time
import urllib.request


def read_range(url, first, last):
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
            with urllib.request.urlopen(request, timeout=90) as response:
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {first}-{last}/"):
                    raise ValueError("source did not honor the requested exact byte range")
                raw = response.read()
            if len(raw) != last - first + 1:
                raise OSError("downloaded range was truncated")
            return raw
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-bytes", type=int, default=2097152)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1 or args.chunk_bytes < 4096:
        parser.error("new output and positive transfer dimensions are required")
    request = urllib.request.Request(args.url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        header = response.headers.get("Content-Range", "")
        if response.status != 206 or not header.startswith("bytes 0-0/"):
            raise ValueError("source does not support exact ranged downloads")
        size = int(header.split("/")[1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(args.output.suffix + ".partial")
    receipt = args.output.with_suffix(args.output.suffix + ".transfer.json")
    completed = set()
    if receipt.exists():
        saved = json.loads(receipt.read_bytes())
        if saved["url"] != args.url or saved["sha256"] != args.sha256 or saved["size"] != size or saved["chunk_bytes"] != args.chunk_bytes:
            raise ValueError("download receipt belongs to a different source")
        completed = set(saved["completed"])
    ranges = [(index, start, min(size, start + args.chunk_bytes) - 1)
              for index, start in enumerate(range(0, size, args.chunk_bytes)) if index not in completed]
    descriptor = os.open(pending, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        os.ftruncate(descriptor, size)

        def download(item):
            index, first, last = item
            raw = read_range(args.url, first, last)
            position = 0
            while position < len(raw):
                position += os.pwrite(descriptor, raw[position:], first + position)
            return index

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(download, item) for item in ranges]):
                completed.add(future.result())
                state = {"url": args.url, "size": size, "sha256": args.sha256, "chunk_bytes": args.chunk_bytes,
                         "completed": sorted(completed)}
                temporary = receipt.with_suffix(".tmp")
                temporary.write_text(json.dumps(state) + "\n")
                temporary.replace(receipt)
                if len(completed) % 16 == 0:
                    print({"completed_chunks": len(completed), "total_bytes": size}, flush=True)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    with pending.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != args.sha256:
        raise ValueError("download checksum does not match the pinned source")
    pending.replace(args.output)
    print({"downloaded": str(args.output), "bytes": size, "sha256": actual}, flush=True)


if __name__ == "__main__":
    main()
