"""Compare one concept mean with multiple labeled usage examples."""

import argparse
from pathlib import Path
import resource
from time import perf_counter_ns

import torch

from evaluation.concept_inventory import DATASETS, FILES, choose, summarize, targets, wordnet
from evaluation.concept_prototypes import SEMCOR_HASH, collect_examples, quantize, sentence_digest
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.file_hash import file_sha256
from runtime.concept_proposer import ConceptProposer


def build_bank(proposer, examples, *, width):
    usages = list(dict.fromkeys(usage for records in examples.values() for usage in records))
    offsets = {usage: index for index, usage in enumerate(usages)}
    vectors = proposer.query_vector(usages)
    banks = {}
    for sense, records in sorted(examples.items()):
        if (key := f"wordnet3.0:{sense[0]}:{sense[1]}") not in proposer.positions:
            continue
        rows = torch.tensor([offsets[usage] for usage in dict.fromkeys(records)])
        sample = vectors[rows]
        centroid = torch.nn.functional.normalize(sample.mean(dim=0), dim=0)
        positive = int((sample @ centroid).argmax())
        others = [positive]
        while len(others) < min(width, len(sample)):
            best = (sample @ sample[others].T).max(dim=1).values
            best[others] = torch.inf
            others.append(int(best.argmin()))
        banks[sense] = torch.cat((centroid[None, :], sample[others]))
    return banks, len(usages)


def rank_corpus(proposer, rows, order, key_senses, banks):
    contexts = list(dict.fromkeys((tokens, index) for _, _, _, tokens, index, _ in rows))
    index_by_context = {context: index for index, context in enumerate(contexts)}
    query_vectors = proposer.query_vector(contexts)
    diagnostics = []
    timings = []
    for identifier, lemma, part, tokens, anchor, labels in rows:
        correct = {key_senses[label] for label in labels if label in key_senses}
        candidates = sorted({sense for _, _, sense in order.get((lemma, part), ()) if sense in banks})
        record = {"id": identifier, "gold_in_bank": bool(correct.intersection(candidates)), "predictions": {}}
        diagnostics.append(record)
        if not candidates:
            continue
        features = query_vectors[index_by_context[tokens, anchor]]
        now = perf_counter_ns()
        evidence = {sense: banks[sense] @ features for sense in candidates}
        measures = {
            "centroid": {sense: float(values[0]) for sense, values in evidence.items()},
            "nearest_exemplar": {sense: float(values[1:].max()) for sense, values in evidence.items()},
            "centroid_plus_nearest": {sense: float((values[0] + values[1:].max()) * .5)
                                      for sense, values in evidence.items()},
            "best_two_plus_centroid": {sense: float((values[0] + values[1:].topk(min(2, len(values) - 1)).values.mean()) * .5)
                                       for sense, values in evidence.items()},
        }
        timings.append(perf_counter_ns() - now)
        for name, scores in measures.items():
            sense, margin = choose(scores)
            record["predictions"][name] = {"sense": sense, "margin": margin, "correct": sense in correct}
    return diagnostics, quantiles(timings)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--metric", type=Path, required=True)
    parser.add_argument("--single-pass", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--seed", type=int, default=944771)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not 1 <= args.width <= 12:
        parser.error("use a bank width between one and twelve")
    for filename, expected in {**FILES, "semcor.zip": SEMCOR_HASH}.items():
        if file_sha256(args.inputs / filename) != expected:
            raise ValueError(f"frozen input hash differs for {filename}")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    data = {dataset: targets(args.inputs, dataset) for dataset in DATASETS}
    rows = [row for records in data.values() for row in records]
    requested = {(row[1], row[2]) for row in rows}
    order, key_senses, _ = wordnet(args.inputs / "wordnet-3.0.tar.gz", requested)
    examples, _, metadata = collect_examples(args.inputs / "semcor.zip", requested, key_senses,
                                               exclude={sentence_digest(row[3]) for row in rows}, maximum=12,
                                               seed=args.seed)
    proposer = ConceptProposer(args.encoder, args.metric, args.device, single_pass=args.single_pass)
    if proposer.encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(proposer.encoder.device)
    banks, samples = build_bank(proposer, examples, width=args.width)
    archive = args.output / "exemplars.pt"
    offsets, lengths = [], []
    for bank in banks.values():
        offsets.append(sum(lengths))
        lengths.append(len(bank))
    vectors = torch.cat(tuple(banks.values()))
    encoded, scales = quantize(vectors)
    torch.save({"format": "pbslm.concept_exemplars.v1", "concepts": tuple(banks), "offsets": offsets,
                "lengths": lengths, "codes": encoded, "scales": scales,
                "metric_sha256": file_sha256(args.metric), "encoder_projection_sha256": file_sha256(args.single_pass)}, archive)
    packed = torch.nn.functional.normalize(encoded.float() * scales.float()[:, None], dim=1)
    banks = {sense: packed[offset:offset + count] for sense, offset, count in zip(banks, offsets, lengths, strict=True)}
    models = ("centroid", "nearest_exemplar", "centroid_plus_nearest", "best_two_plus_centroid")
    results = {}
    for corpus, evaluated in data.items():
        predictions, timings = rank_corpus(proposer, evaluated, order, key_senses, banks)
        results[corpus] = {
            "scoring_latency": timings, "gold_in_bank": sum(row["gold_in_bank"] for row in predictions),
            "methods": {name: summarize(predictions, name) for name in models},
            "selective": {name: {cut: summarize(predictions, name, cut) for cut in (.025, .05, .1, .15)}
                          for name in models},
        }
    atomic_json(args.output / "report.json", {
        "phase": "complete", "seed": args.seed, "width": args.width, "training_contexts": samples,
        "training_filter": metadata, "concepts": len(banks), "encoded_vectors": len(vectors),
        "archive_bytes": archive.stat().st_size, "archive_sha256": file_sha256(archive), "results": results,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(proposer.encoder.device)
        if proposer.encoder.device.type == "cuda" else 0,
        "provenance": capture(("evaluation/concept_exemplar_bank.py", "runtime/concept_proposer.py")),
    })


if __name__ == "__main__":
    main()
