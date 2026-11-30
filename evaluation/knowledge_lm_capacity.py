"""Mount the complete concept catalog and measure generation state as shard storage grows."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import torch

from evaluation.provenance import capture
from evaluation.verify_knowledge_shards import populate, subject
from evaluation.verify_mutable_graph import atomic_json, check, quantiles
from models.file_hash import file_sha256
from runtime.concept_memory import ALIAS, alias_candidates
from runtime.knowledge_lm import KnowledgeCache, KnowledgeDecoder, read_facts
from runtime.knowledge_lm_cli import load_language_model
from runtime.knowledge_shards import KnowledgeShards
from runtime.mutable_graph import Edit, MutableGraph


def count_catalog(catalog):
    with catalog.snapshot() as view:
        return {name: view.db.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
                for name in ("entities", "graph_events", "graph_sources")}


def cache_size(decoder):
    text_bytes = sum(item.numel() * item.element_size() for layer in decoder.state.layers
                     for item in (layer.key, layer.value, layer.memory))
    return {"text_state_bytes": text_bytes, "active_knowledge_bytes": decoder.memory.cache_bytes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shards", type=int, default=128)
    parser.add_argument("--per-shard", type=int, default=1024)
    args = parser.parse_args()
    if args.shards < 2 or not 2 <= args.per_shard <= 4096:
        parser.error("provide multiple shards and two to 4,096 facts per range")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "catalog.sqlite"
    check(args.catalog.is_file(), "the full concept catalog is required")
    with MutableGraph(args.catalog, page_shift=7) as source, MutableGraph(path, page_shift=7) as target:
        source.db.backup(target.db)
    model, vocabulary = load_language_model(args.model, args.device)
    stages = []
    counts = sorted({1, max(1, args.shards // 8), args.shards // 2, args.shards})
    per_shard = args.per_shard
    with MutableGraph(path, page_shift=7) as catalog:
        reference = count_catalog(catalog)
        check(reference["entities"] > 100_000, "the complete catalog was not mounted")
        with catalog.snapshot() as view:
            previous = alias_candidates(view, "en", "bank", "noun")
            check(len(previous) >= 2, "the catalog lacks the ambiguous bank control")
            original_edge = next(edge for edges in previous.values() for edge in edges if edge[1] == ALIAS)
        root = args.output / "first-volume"
        extension = args.output / "second-volume"
        storage = KnowledgeShards(root, catalog=catalog)
        decoder = KnowledgeDecoder(KnowledgeCache(model, lambda text: [int(text) % (len(vocabulary) - 1) + 1, 0],
                                                 entries=2))
        decoder.push([1, 2, 3, 4])
        for current in range(1, counts[-1] + 1):
            if current == args.shards // 2 + 1:
                storage.add_volume(extension, first_shard=current)
            populate(storage, current, per_shard)
            if current not in counts:
                continue
            if torch.device(args.device).type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(20):
                addresses = ((subject(1, 0), 1), (subject(current, per_shard - 1), 1))
                started = perf_counter_ns()
                working = read_facts(storage, addresses, max_facts=2)
                decoder.refresh(working)
                times.append(perf_counter_ns() - started)
                check(working.complete and len(working.facts) == 2, "wrong fact-window size")
                check(tuple(fact.target for fact in working.facts) == (1, per_shard), "old or new facts were lost")
                with storage.revision_fence(working.version) as valid:
                    check(valid, "current fact window was stale")
                    decoder.propose()
            with storage.snapshot() as view:
                check(original_edge[-1] in view.row(*original_edge[:2]), "mounted catalog edge disappeared")
            totals = count_catalog(catalog)
            check(totals == reference, "the mounted catalog changed during growth")
            stages.append({"shards": current, "appended_facts": per_shard * current,
                           "mounted_catalog_bytes": path.stat().st_size, "catalog_counts": totals,
                           "additional_disk_bytes": sum(file.stat().st_size for volume in (root, extension)
                                                        for file in volume.rglob("*.sqlite")),
                           "lookup_and_compile_latency": quantiles(times), **cache_size(decoder),
                           "peak_cuda_bytes": torch.cuda.max_memory_allocated() if torch.device(
                               args.device).type == "cuda" else 0})
        last_subject = subject(args.shards, per_shard - 1)
        tag = storage.apply("replace", (Edit(last_subject, 1, per_shard, "synthetic corpus", False),
                                        Edit(last_subject, 1, per_shard + 1, "replacement", True)))
        with storage.revision_fence(working.version) as fresh:
            check(not fresh, "a changed remote shard passed the revision fence")
        storage.revoke("restore", tag)
        reopened = read_facts(KnowledgeShards(root, catalog=catalog), addresses, max_facts=2)
        check(reopened.facts == working.facts, "remote shard undo did not recover the facts")
    atomic_json(args.output / "report.json", {"phase": "complete", "stages": stages, "reopened_after_undo": True,
                "model_sha256": file_sha256(args.model), "volumes": 2, "device": args.device,
                "provenance": capture(("evaluation/knowledge_lm_capacity.py", "runtime/knowledge_shards.py",
                                       "runtime/knowledge_lm.py"))})


if __name__ == "__main__":
    main()
