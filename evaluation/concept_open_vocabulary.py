"""Check whether compressed concept retrieval transfers without a registered word form."""

import argparse
from pathlib import Path
import resource
from time import perf_counter_ns

import torch

from evaluation.concept_inventory import DATASETS, FILES, targets, wordnet
from evaluation.concept_prototypes import SEMCOR_HASH, collect_examples, sentence_digest
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.file_hash import file_sha256
from runtime.concept_proposer import ConceptProposer


K = (1, 5, 10, 32)


@torch.inference_mode()
def compare(proposer, data, dictionary, keys, *, mask, context_bank=None):
    rows = []
    truth = []
    aliases = []
    position = proposer.positions
    for _, lemma, part, tokens, anchor, gold in data:
        query = list(tokens)
        if mask and context_bank is None:
            query[anchor] = "[MASK]"
        rows.append((query, anchor))
        eligible = {keys[key] for key in gold if key in keys}
        truth.append({position[identity] for pos, offset in eligible
                      if (identity := f"wordnet3.0:{pos}:{offset}") in position})
        aliases.append([position[identity] for _, _, (pos, offset) in sorted(dictionary.get((lemma, part), ()))
                        if (identity := f"wordnet3.0:{pos}:{offset}") in position])
    if context_bank is None:
        bench = torch.nn.functional.normalize(proposer.codes.float(), dim=1)
        vectors = proposer.query_vector(rows)
    else:
        bench = context_bank
        vectors = proposer.encoder.encode(rows, mask_target=True).flatten(1)
        vectors = torch.nn.functional.normalize(vectors, dim=1)
    overall = {k: 0 for k in K}
    typed = {k: 0 for k in K}
    checked = 0
    timing = []
    for base in range(0, len(rows), 64):
        began = perf_counter_ns()
        values = (vectors[base:base + 64] @ bench.T).topk(max(K), dim=1).indices.tolist()
        timing.append((perf_counter_ns() - began) // len(values))
        for current, ranked in enumerate(values, base):
            expected = truth[current]
            if not expected:
                continue
            checked += 1
            eligible = aliases[current]
            ranking = []
            if eligible:
                order = (bench[eligible] @ vectors[current]).argsort(descending=True).tolist()
                ranking = [eligible[index] for index in order]
            for k in K:
                overall[k] += bool(expected.intersection(ranked[:k]))
                typed[k] += bool(expected.intersection(ranking[:k]))
    return {"mentions": len(data), "gold_in_bank": checked, "all_candidate_recall_counts": overall,
            "alias_candidate_recall_counts": typed, "matrix_search_latency_per_query": quantiles(timing)}


@torch.inference_mode()
def masked_bank(proposer, samples):
    ordered = [None] * len(proposer.positions)
    for sense, cases in samples.items():
        key = f"wordnet3.0:{sense[0]}:{sense[1]}"
        if key in proposer.positions:
            ordered[proposer.positions[key]] = cases
    if any(group is None for group in ordered):
        raise ValueError("the matched masked bank must cover the same concepts as the original bank")
    occurrences = list(dict.fromkeys(row for group in ordered for row in group))
    offsets = {row: index for index, row in enumerate(occurrences)}
    encoded = proposer.encoder.encode(occurrences, mask_target=True).flatten(1)
    bank = torch.stack([encoded[[offsets[row] for row in group]].mean(dim=0) for group in ordered])
    return torch.nn.functional.normalize(bank, dim=1), len(occurrences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--metric", type=Path, required=True)
    parser.add_argument("--single-pass", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--matched-mask", action="store_true")
    args = parser.parse_args()
    for name, digest in FILES.items():
        if file_sha256(args.inputs / name) != digest:
            raise ValueError(f"frozen input differs for {name}")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    data = {name: targets(args.inputs, name) for name in DATASETS}
    entries = [row for rows in data.values() for row in rows]
    requested = {(row[1], row[2]) for row in entries}
    dictionary, keys, _ = wordnet(args.inputs / "wordnet-3.0.tar.gz", requested)
    proposer = ConceptProposer(args.encoder, args.metric, args.device, single_pass=args.single_pass)
    if proposer.encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(proposer.encoder.device)
    results = {name: {label: compare(proposer, rows, dictionary, keys, mask=mask)
                      for label, mask in (("word_visible", False), ("word_masked", True))}
               for name, rows in data.items()}
    masked_train = 0
    if args.matched_mask:
        corpus = args.inputs / "semcor.zip"
        if file_sha256(corpus) != SEMCOR_HASH:
            raise ValueError("SemCor archive differs")
        samples, _, _ = collect_examples(corpus, requested, keys, maximum=12, seed=666767,
                                          exclude={sentence_digest(row[3]) for row in entries})
        bank, masked_train = masked_bank(proposer, samples)
        for name, rows in data.items():
            results[name]["matched_mask"] = compare(proposer, rows, dictionary, keys, mask=True, context_bank=bank)
    atomic_json(args.output / "report.json", {"phase": "complete", "input_sha256": FILES,
                "prototypes": len(proposer.positions), "metric_sha256": file_sha256(args.metric),
                "masked_training_instances": masked_train,
                "projection_sha256": file_sha256(args.single_pass), "results": results,
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "peak_cuda_bytes": torch.cuda.max_memory_allocated(proposer.encoder.device)
                if proposer.encoder.device.type == "cuda" else 0,
                "provenance": capture(("evaluation/concept_open_vocabulary.py", "runtime/concept_proposer.py"))})


if __name__ == "__main__":
    main()
