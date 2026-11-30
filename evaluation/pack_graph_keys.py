"""Re-encode a verified graph bank as independently compressed exact key pages."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from models.duplex_lm import file_sha256
from models.graph_codes import GraphCodes
from models.graph_degree_offsets import write_degree_offsets
from models.graph_key_pages import write_key_pages
from models.graph_tail_pages import write_tail_pages
from training.train_duplex_text import write_json


def pack(source, output, page_size, *, sparse_offsets=False, tail_page_size=None):
    if output.exists():
        raise FileExistsError(output)
    with GraphCodes(source, exact_membership=True) as graph:
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".pack-graph-") as temporary:
            staging = Path(temporary) / "graph"
            staging.mkdir()
            write_key_pages(staging / "keys.pages", graph.keys, page_size=page_size)
            if tail_page_size is None:
                shutil.copyfile(source / "tails.u32", staging / "tails.u32")
            else:
                write_tail_pages(staging / "tails.pages", graph.tails, page_size=tail_page_size)
            if sparse_offsets:
                write_degree_offsets(staging / "offsets.sparse", graph.offsets)
            else:
                shutil.copyfile(source / "offsets.u32", staging / "offsets.u32")
            manifest = {**graph.manifest, "files": {
                "triples.tsv.gz": graph.manifest["files"]["triples.tsv.gz"]
            }, "key_paging": {"keys_per_page": page_size, "compression": "zlib of byte-transposed unsigned deltas",
                              "original_key_sha256": graph.manifest["files"]["keys.u64"]["sha256"]}}
            if sparse_offsets:
                offsets = staging / "offsets.sparse"
                manifest["files"][offsets.name] = {"bytes": offsets.stat().st_size, "sha256": file_sha256(offsets)}
                manifest["original_offsets_sha256"] = graph.manifest["files"]["offsets.u32"]["sha256"]
            else:
                manifest["files"]["offsets.u32"] = graph.manifest["files"]["offsets.u32"]
            packed = staging / "keys.pages"
            manifest["files"][packed.name] = {"bytes": packed.stat().st_size, "sha256": file_sha256(packed)}
            if tail_page_size is None:
                manifest["files"]["tails.u32"] = graph.manifest["files"]["tails.u32"]
            else:
                packed_tails = staging / "tails.pages"
                manifest["files"][packed_tails.name] = {
                    "bytes": packed_tails.stat().st_size, "sha256": file_sha256(packed_tails),
                }
                manifest["tail_paging"] = {
                    "objects_per_page": tail_page_size,
                    "compression": "zlib of uint32 IDs",
                    "original_tail_sha256": graph.manifest["files"]["tails.u32"]["sha256"],
                }
            write_json(staging / "manifest.json", manifest)
            with GraphCodes(staging, packed_exact=True):
                pass
            staging.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--page-size", type=int, default=128)
    parser.add_argument("--sparse-offsets", action="store_true")
    parser.add_argument("--tail-page-size", type=int)
    args = parser.parse_args()
    result = pack(args.source, args.output, args.page_size, sparse_offsets=args.sparse_offsets,
                  tail_page_size=args.tail_page_size)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
