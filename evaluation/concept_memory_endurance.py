"""Audit concept intake, association, restoration and ambiguity over a timed run."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
import random
import resource
from shutil import disk_usage
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter_ns, sleep

from evaluation.verify_mutable_graph import atomic_json, quantiles
from runtime.concept_memory import Binding, concept_path, ingest_concept_fact, register_concept, resolve_concept, withdraw_concept_support
from runtime.graph_archive import export_archive, restore_archive
from runtime.mutable_graph import Edit, MutableGraph


FIXTURES = (
    ("en", "seal", "sea mammal", "ocean waves fish colony", "stamp", "document ink paper impression",
     "harbor", "coast docks ships"),
    ("en", "bank", "lender", "deposit credit mortgage loan", "riverside", "river shore mud reeds",
     "branch", "office desk service"),
    ("zh", "苹果", "苹果果实", "果园里采摘酸甜水果", "苹果公司", "公司发布智能手机硬件",
     "记录", "文档存档确认"),
    ("zh", "桥", "桥梁", "河流两岸汽车通行", "桥接", "网络交换设备连接",
     "节点", "终端设备联网"),
)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def round_trip(root, seed, *, archive, check_lexical_edits):
    rng = random.Random(seed)
    lang, word, first, left, other, right, target_word, target_context = rng.choice(FIXTURES)
    source = f"fixture:{seed}"
    notes = [(first, left), (other, right)]
    rng.shuffle(notes)
    latencies = []
    with TemporaryDirectory(dir=root) as folder:
        directory = Path(folder)
        filename = directory / "graph.sqlite"
        with MutableGraph(filename, page_shift=7) as graph:
            ids = {}
            for concept, evidence in notes:
                ids[concept] = register_concept(graph, concept, f"{lang}/{concept}", [(lang, word), (lang, concept)],
                                                source=source, examples=[(lang, evidence)])["concept"]
            destination = register_concept(graph, "destination", "role:target", [(lang, target_word)], source=source,
                                           examples=[(lang, target_context)])["concept"]
            terminal = graph.entity_id("role:conclusion")
            graph.apply("downstream", [Edit(destination, 2, terminal, "confirmed", True)])
            with graph.snapshot() as view:
                for surface, evidence, intended in ((word, left, first), (word, right, other), (first, left, first)):
                    now = perf_counter_ns()
                    outcome = resolve_concept(view, Binding(surface, evidence, lang))
                    latencies.append(perf_counter_ns() - now)
                    require(outcome["concept"] == ids[intended], "contextual identity mapping changed")
                base_version = view.version
            reference = Binding(target_word, target_context, lang)
            refused = ingest_concept_fact(graph, "ambiguous", Binding(word, f"{left} {right}", lang), 1, reference,
                                          source="original")
            require(refused["status"] == "deferred" and refused["version"] == base_version,
                    "ambiguous context caused a write")
            snapshot = Binding(word, left, lang)
            saved = ingest_concept_fact(graph, "original", snapshot, 1, reference, source="original")
            require(saved["status"] == "committed", "clear evidence did not produce a fact")
            supported = graph.reason(ids[first], (1, 2), remember=True)
            require(supported["targets"] == [terminal], "association failed on a committed concept edge")
            require(graph.reason(ids[other], (1, 2))["targets"] == [], "homonym leaked into the other concept")
            graph.revoke("retract", "original")
            require(graph.reason(ids[first], (1, 2))["targets"] == [], "retraction left a cached conclusion")
            recovered = ingest_concept_fact(graph, "restore", snapshot, 1, reference, source="original")
            require(recovered["status"] == "committed", "confirmed observation could not be reintroduced")
            if check_lexical_edits:
                query = Binding(first, left, lang)
                require(concept_path(graph, query, (1, 2))["target"] == terminal, "contextual association failed")
                withdraw_concept_support(graph, "withdraw-alias", ids[first], aliases=[(lang, word)], source=source)
                require(concept_path(graph, query, (1, 2))["target"] is None,
                        "withdrawn intake alias still supported an observation")
                graph.revoke("undo-withdrawal", "withdraw-alias")
                require(concept_path(graph, query, (1, 2))["target"] == terminal,
                        "reinstated intake alias did not recover its observation")
            if archive:
                export_archive(graph, directory / "export.gz")
        if archive:
            filename = directory / "restored.sqlite"
            restore_archive(directory / "export.gz", filename)
        with MutableGraph(filename, page_shift=7) as graph:
            require(graph.reason(ids[first], (1, 2))["targets"] == [terminal], "reopen changed the association")
            with graph.snapshot() as view:
                require(view.sources(ids[first], 1, destination) == ("original",), "reopen changed the fact's sources")
                require(resolve_concept(view, Binding(word, right, lang))["concept"] == ids[other],
                        "reopen changed a concept ID")
    return lang, latencies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--seed", type=int, default=626393)
    parser.add_argument("--check-lexical-edits", action="store_true")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("provide a positive runtime")
    args.output.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    report_at = started
    rounds = 0
    totals = Counter()
    timings = []
    code_hashes = {}
    checkout = Path(__file__).resolve().parent.parent
    for name in ("runtime/concept_memory.py", "runtime/mutable_graph.py", "evaluation/concept_memory_endurance.py"):
        with (checkout / name).open("rb") as input_stream:
            code_hashes[name] = file_digest(input_stream, "sha256").hexdigest()
    while True:
        require(disk_usage(args.output).free >= 4 << 30, "insufficient disk for the concept audit")
        archive = rounds % 16 == 0
        language, latencies = round_trip(args.output, args.seed + rounds, archive=archive, check_lexical_edits=args.check_lexical_edits)
        rounds += 1
        totals[language] += 1
        totals.update(bindings=4, ambiguity_deferrals=1, associations=4, restores=1, archives=int(archive))
        if args.check_lexical_edits:
            totals.update(lexical_withdrawal_recoveries=1, checked_concept_paths=3)
        timings.extend(latencies)
        now = monotonic()
        finished = now - started >= args.seconds
        if finished or now >= report_at:
            atomic_json(args.output / "progress.json", {
                "phase": "complete" if finished else "running", "rounds": rounds, "counts": dict(totals),
                "elapsed_seconds": now - started, "required_seconds": args.seconds, "seed": args.seed,
                "updated_utc": datetime.now(timezone.utc).isoformat(), "recent_binding_latency": quantiles(timings),
                "available_disk_bytes": disk_usage(args.output).free,
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "source_sha256": code_hashes,
            })
            report_at = now + 30
            timings.clear()
        if finished:
            break
        sleep(min(.25, max(0, args.seconds - (now - started))))


if __name__ == "__main__":
    main()
