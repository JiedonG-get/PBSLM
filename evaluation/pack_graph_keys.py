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
from training.train_duplex_text import write_json


def pack(source, output, page_size, *, sparse_offsets=False):
    if output.exists():
        raise FileExistsError(output)
    with GraphCodes(source, exact_membership=True) as graph:
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".pack-graph-") as temporary:
            staging = Path(temporary) / "graph"
            staging.mkdir()
            write_key_pages(staging / "keys.pages", graph.keys, page_size=page_size)
            shutil.copyfile(source / "tails.u32", staging / "tails.u32")
            if sparse_offsets:
                write_degree_offsets(staging / "offsets.sparse", graph.offsets)
            else:
                shutil.copyfile(source / "offsets.u32", staging / "offsets.u32")
            manifest = {**graph.manifest, "files": {
                name: graph.manifest["files"][name] for name in ("triples.tsv.gz", "tails.u32")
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
    args = parser.parse_args()
    print(json.dumps(pack(args.source, args.output, args.page_size, sparse_offsets=args.sparse_offsets), indent=2))


if __name__ == "__main__":
    main()
