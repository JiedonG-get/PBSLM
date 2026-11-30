"""Check quantized concept proposals against annotated contexts and live alias changes."""

import argparse
from collections import Counter
from pathlib import Path
import resource
from time import perf_counter_ns

import torch

from evaluation.concept_inventory import FILES, targets, wordnet
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.file_hash import file_sha256
from runtime.concept_memory import withdraw_concept_support
from runtime.concept_proposer import ConceptProposer
from runtime.mutable_graph import MutableGraph


def measure(graph, proposer, examples, senses):
    times = []
    counts = Counter()
    check_case = None
    for identifier, lemma, pos, words, position, gold in examples:
        start = perf_counter_ns()
        result = proposer.propose(graph, list(words), position, form=lemma.replace("_", " "), part_of_speech=pos)
        times.append(perf_counter_ns() - start)
        candidates = result["candidates"]
        expected = {f"wordnet3.0:{part}:{offset}" for key in gold if key in senses for part, offset in [senses[key]]}
        counts.update(queries=1, proposed=bool(candidates), candidates=len(candidates),
                      gold_retrieved=any(item["key"] in expected for item in candidates),
                      top_correct=bool(candidates and candidates[0]["key"] in expected))
        if candidates and check_case is None:
            check_case = (lemma, pos, words, position, result)
    return dict(counts), quantiles(times), check_case


def verify_edits(graph, proposer, check_case):
    lemma, pos, words, position, before = check_case
    form = lemma.replace("_", " ")
    candidate = before["candidates"][0]["concept"]
    withdrawal = withdraw_concept_support(graph, "benchmark-withdraw", candidate, aliases=(("en", form),),
                                          source="wordnet3.0", part_of_speech=pos)
    after = proposer.propose(graph, list(words), position, form=form, part_of_speech=pos)
    assert after["version"] == withdrawal["version"]
    assert candidate not in {row["concept"] for row in after["candidates"]}
    revocation = graph.revoke("benchmark-restore", "benchmark-withdraw")
    restored = proposer.propose(graph, list(words), position, form=form, part_of_speech=pos)
    assert restored["version"] == revocation["version"]
    assert restored["candidates"] == before["candidates"]
    return {"before": before, "after": after, "restored": restored}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--metric", type=Path, required=True)
    parser.add_argument("--single-pass", type=Path)
    parser.add_argument("--gloss", type=Path)
    parser.add_argument("--gloss-limit", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--examples", type=int, default=256)
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("provide a positive number of examples")
    for filename in ("wordnet-3.0.tar.gz", "ALLamended.data.xml", "ALLamended.gold.key.txt"):
        if file_sha256(args.inputs / filename) != FILES[filename]:
            raise ValueError(f"frozen input changed for {filename}")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    examples = targets(args.inputs, "ALLamended")[::19][:args.examples]
    _, keys, _ = wordnet(args.inputs / "wordnet-3.0.tar.gz", set())
    proposer = ConceptProposer(args.encoder, args.metric, args.device, single_pass=args.single_pass,
                               gloss_checkpoint=args.gloss, gloss_limit=args.gloss_limit)
    if proposer.encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(proposer.encoder.device)
    path = args.output / "probe.sqlite"
    with MutableGraph(args.database, page_shift=7) as original, MutableGraph(path, page_shift=7) as graph:
        original.db.backup(graph.db)
        counts, latency, check_case = measure(graph, proposer, examples, keys)
        trace = verify_edits(graph, proposer, check_case)
    path.unlink()
    modules = [proposer.encoder.model]
    if proposer.gloss_ranker is not None:
        modules.append(proposer.gloss_ranker)
    if proposer.single_pass is None:
        modules.append(proposer.metric)
    parameters = {id(parameter): parameter for mod in modules for parameter in mod.parameters()}
    deployed = sum(parameter.numel() for parameter in parameters.values())
    if proposer.single_pass is not None:
        deployed += sum(tensor.numel() for tensor in proposer.single_pass)
    atomic_json(args.output / "report.json", {"phase": "complete", "heldout_candidates": counts,
                "single_request_latency": latency, "lexical_update_probe": trace,
                "active_parameters": deployed,
                "prototype_tensor_bytes": proposer.codes.numel() * proposer.codes.element_size(),
                "database_bytes": args.database.stat().st_size, "metric_sha256": file_sha256(args.metric),
                "single_pass_sha256": file_sha256(args.single_pass) if args.single_pass else None,
                "gloss_sha256": file_sha256(args.gloss) if args.gloss else None,
                "gloss_limit": args.gloss_limit if args.gloss else None,
                "encoder_parameters": sum(parameter.numel() for parameter in proposer.encoder.model.parameters()),
                "metric_parameters": sum(parameter.numel() for parameter in proposer.metric.parameters()),
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "peak_cuda_bytes": torch.cuda.max_memory_allocated(proposer.encoder.device)
                if proposer.encoder.device.type == "cuda" else 0,
                "provenance": capture(("evaluation/concept_proposer_audit.py", "runtime/concept_proposer.py"))})


if __name__ == "__main__":
    main()
