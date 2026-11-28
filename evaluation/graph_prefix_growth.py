"""Test one frozen bilingual reader across successively larger exact graph banks."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from evaluation.graph_queries import FORMS
from evaluation.provenance import capture
from models.address_reader import load_reader
from models.file_hash import file_sha256
from models.graph_codes import GraphCodes
from training.train_duplex_text import write_json


RELATION_MASK = (1 << 20) - 1


def collect_addresses(exact, count, rng, prior=None):
    keys = []
    for index in rng.sample(range(len(exact.keys)), min(len(exact.keys), count * 8)):
        key = int(exact.keys[index])
        address = (key >> 20, key & RELATION_MASK)
        if prior is None or prior.answer(*address) is None:
            keys.append(address)
        if len(keys) == count:
            return sorted(keys)
    raise ValueError("the requested cohort is too large for the sampled graph expansion")


def evaluate(exact, packed, addresses, reader, rng, phrasing):
    parsed = []
    forms = [rng.randrange(len(FORMS[phrasing])) for _ in addresses]
    texts = [FORMS[phrasing][choice].format(site=site, region=relation)
             for choice, (site, relation) in zip(forms, addresses, strict=True)]
    for begin in range(0, len(texts), 128):
        parsed.extend(reader.read(texts[begin:begin + 128]))
    per_graph = []
    reference = []
    for site, relation in addresses:
        reference.append([oracle.answer(site, relation) for oracle in exact])
    for stage, bank in enumerate(packed):
        counts = Counter()
        by_language = {"en": Counter(), "zh": Counter()}
        latency = []
        for (site, relation), address, targets, form in zip(addresses, parsed, reference, forms, strict=True):
            target = targets[stage]
            started = perf_counter()
            packed_answer = bank.answer(site, relation)
            latency.append(perf_counter() - started)
            if packed_answer != target:
                raise RuntimeError("compressed knowledge differs from the exact source")
            prediction = bank.answer(address.site, address.region) if address is not None else None
            result = dict(queries=1, known=target is not None, answered=prediction is not None,
                          correct=prediction is not None and prediction == target,
                          false_answers=prediction is not None and prediction != target,
                          correct_address=address is not None and (address.site, address.region) == (site, relation))
            counts.update(result)
            by_language["en" if form == 0 else "zh"].update(result)
            if stage and targets[stage - 1] is not None:
                counts["old_answers_contained"] += set(targets[stage - 1]).issubset(packed_answer or ())
                counts["old_known"] += 1
                counts["old_answer_unchanged"] += targets[stage - 1] == packed_answer
        latency.sort()
        per_graph.append({**counts, "by_language": by_language, "lookup_median_seconds": latency[len(latency) // 2],
                          "lookup_p95_seconds": latency[int(.95 * (len(latency) - 1))]})
    return per_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--exact", nargs=3, required=True, type=Path)
    parser.add_argument("--packed", nargs=3, required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--queries", type=int, default=4096)
    parser.add_argument("--phrasing", choices=("evaluation", "challenge", "fresh"), default="evaluation")
    args = parser.parse_args()
    if args.queries < 1:
        parser.error("query count must be positive")
    torch.set_num_threads(2)
    reader, _ = load_reader(args.checkpoint)
    if reader.address_kind != "graph":
        raise ValueError("a frozen graph-address reader is required")
    rng = random.Random(308141)
    with ExitStack() as stack:
        exact = [stack.enter_context(GraphCodes(folder, exact_membership=True)) for folder in args.exact]
        packed = [stack.enter_context(GraphCodes(folder, packed_exact=True)) for folder in args.packed]
        stages = []
        for oracle, bank in zip(exact, packed, strict=True):
            if oracle.manifest["files"]["triples.tsv.gz"] != bank.manifest["files"]["triples.tsv.gz"]:
                raise ValueError("each packed graph must pair with its exact source")
            stages.append({key: bank.manifest[key] for key in ("triples", "addresses", "source_rows")})
            stages[-1]["manifest_sha256"] = file_sha256(bank.directory / "manifest.json")
            stages[-1]["compressed_bytes"] = sum((bank.directory / name).stat().st_size for name in (
                "manifest.json", "keys.pages", "offsets.sparse", "tails.u32"))
        if any(before["triples"] >= after["triples"] for before, after in zip(stages, stages[1:])):
            raise ValueError("the source graph must grow at every stage")
        groups = {"initial": collect_addresses(exact[0], args.queries, rng),
                  "first_expansion": collect_addresses(exact[1], args.queries, rng, exact[0]),
                  "second_expansion": collect_addresses(exact[2], args.queries, rng, exact[1])}
        missing = set()
        while len(missing) < args.queries:
            subject = rng.randrange(1, 100_000_000)
            relation = int(exact[2].keys[rng.randrange(len(exact[2].keys))]) & RELATION_MASK
            if exact[2].answer(subject, relation) is None:
                missing.add((subject, relation))
        groups["unknown"] = sorted(missing)
        outcomes = {name: evaluate(exact, packed, rows, reader, rng, args.phrasing) for name, rows in groups.items()}
    write_json(args.output, {
        "phase": "finished", "reader_sha256": file_sha256(args.checkpoint),
        "reader_bytes": args.checkpoint.stat().st_size, "parameters": sum(param.numel() for param in reader.parameters()),
        "device": "cpu", "stages": stages, "results": outcomes,
        "seed": 308141, "queries_per_cohort": args.queries, "phrasing": args.phrasing,
        "scope": "Wikidata training-prefix growth, bilingual held-out phrasing with explicit entity and relation IDs",
        "provenance": capture(("evaluation/graph_prefix_growth.py", "evaluation/graph_queries.py",
                               "models/graph_codes.py", "models/address_reader.py")),
    })


if __name__ == "__main__":
    main()
