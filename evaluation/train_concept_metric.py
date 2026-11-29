"""Train and evaluate a contrastive projection with compact sense prototypes."""

import argparse
from collections import defaultdict
from pathlib import Path
import random
import resource
from time import perf_counter

import torch

from evaluation.concept_inventory import DATASETS, FILES, choose, summarize, targets, wordnet
from evaluation.concept_prototypes import SEMCOR_HASH, collect_examples, context_vectors, quantize, sentence_digest
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from models.concept_context_encoder import ConceptContextEncoder
from models.concept_metric import ConceptMetric
from models.file_hash import file_sha256


def communities(order, samples):
    results = []
    for candidates in order.values():
        senses = sorted({sense for _, _, sense in candidates if len(samples.get(sense, ())) >= 2})
        if len(senses) >= 2:
            results.append(senses)
    return results


def train(features, groups, positions, epochs, seed, device):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    metric = ConceptMetric(features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(metric.parameters(), lr=.0005)
    losses = []
    for _ in range(epochs):
        choices = []
        for senses in groups:
            for index, sense in enumerate(senses):
                for _ in range(8):
                    left, same = rng.sample(positions[sense], 2)
                    alternate = rng.choice(senses[:index] + senses[index + 1:])
                    different = rng.choice(positions[alternate])
                    choices.extend(((left, same, 1.), (left, different, 0.)))
        rng.shuffle(choices)
        total = 0.
        for first in range(0, len(choices), 512):
            left, right, labels = zip(*choices[first:first + 512], strict=True)
            loss = metric.loss(features[list(left)].to(device), features[list(right)].to(device),
                               torch.tensor(labels, device=device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
        losses.append(total / len(choices))
    return metric.eval(), losses


@torch.inference_mode()
def project(metric, features, device):
    return torch.cat([metric(batch.to(device)).cpu() for batch in features.split(1024)])


def centers(vectors, positions, senses):
    means = torch.stack([vectors[positions[sense]].mean(dim=0) for sense in senses])
    return torch.nn.functional.normalize(means, dim=1)


def evaluate(entries, positions, vectors, banks, order, key_senses, senses):
    offsets = {sense: index for index, sense in enumerate(senses)}
    rows = []
    for identifier, lemma, part, tokens, index, gold in entries:
        expected = {key_senses[key] for key in gold if key in key_senses}
        candidates = sorted(order.get((lemma, part), ()))
        selected = [sense for _, _, sense in candidates if sense in offsets]
        columns = [offsets[sense] for sense in selected]
        results = {}
        if candidates:
            first = candidates[0][2]
            results["wordnet_order"] = {"sense": first, "margin": None, "correct": first in expected}
        if columns:
            for name, matrix in banks.items():
                query = vectors[name][positions[tokens, index]]
                values = matrix[columns] @ query
                identity, margin = choose(dict(zip(selected, values.tolist(), strict=True)))
                results[name] = {"sense": identity, "margin": margin, "correct": identity in expected}
        rows.append({"id": identifier, "predictions": results, "gold_prototype": bool(expected.intersection(offsets))})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=666767)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("provide at least one epoch")
    for name, expected in {**FILES, "semcor.zip": SEMCOR_HASH}.items():
        if file_sha256(args.inputs / name) != expected:
            raise ValueError(f"inputs differ for {name}")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    suites = {name: targets(args.inputs, name) for name in DATASETS}
    entries = [row for rows in suites.values() for row in rows]
    dictionary, keys, _ = wordnet(args.inputs / "wordnet-3.0.tar.gz", {(row[1], row[2]) for row in entries})
    samples, _, metadata = collect_examples(args.inputs / "semcor.zip", set(dictionary), keys,
                                             exclude={sentence_digest(row[3]) for row in entries},
                                             maximum=12, seed=args.seed)
    groups = communities(dictionary, samples)
    occurrences = list(dict.fromkeys(item for group in samples.values() for item in group))
    offsets = {item: index for index, item in enumerate(occurrences)}
    positions = {sense: [offsets[item] for item in dict.fromkeys(rows)] for sense, rows in samples.items()}
    groups = [[sense for sense in group if len(positions[sense]) >= 2] for group in groups]
    groups = [group for group in groups if len(group) > 1]
    encoder = ConceptContextEncoder(args.encoder, args.device)
    device = encoder.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    moment = perf_counter()
    training = context_vectors(encoder, occurrences)
    metric, losses = train(training, groups, positions, args.epochs, args.seed, device)
    learned = project(metric, training, device)
    senses = sorted(samples)
    raw_means = centers(training, positions, senses)
    learned_means = centers(learned, positions, senses)
    codes, scale = quantize(learned_means)
    rounded = torch.nn.functional.normalize(codes.float() * scale.float()[:, None], dim=1)
    filename = args.output / "metric.pt"
    torch.save({"format": "pbslm.concept_metric.v1", "weights": metric.state_dict(), "codes": codes, "scales": scale,
                "senses": senses}, filename)
    banks = {"untrained_context": raw_means, "trained_projection": learned_means, "quantized_projection": rounded}
    predictions = {}
    for name, rows in suites.items():
        occurrences = list(dict.fromkeys((tokens, index) for _, _, _, tokens, index, _ in rows))
        offsets = {item: index for index, item in enumerate(occurrences)}
        raw = context_vectors(encoder, occurrences)
        mapped = project(metric, raw, device)
        vectors = {"untrained_context": raw, "trained_projection": mapped, "quantized_projection": mapped}
        predictions[name] = evaluate(rows, offsets, vectors, banks, dictionary, keys, senses)
    methods = ("wordnet_order", *banks)
    outcome = {}
    for name, rows in predictions.items():
        outcome[name] = {"results": {method: summarize(rows, method) for method in methods},
                         "projected_selective": {cut: summarize(rows, "quantized_projection", cut)
                                                 for cut in (.01, .03, .05, .075, .10, .15, .20)}}
        print(name, outcome[name]["results"], flush=True)
    atomic_json(args.output / "report.json", {
        "phase": "complete", "seed": args.seed, "results": outcome, "curves": losses,
        "encoder_parameters": sum(parameter.numel() for parameter in encoder.model.parameters()),
        "metric_parameters": sum(parameter.numel() for parameter in metric.parameters()),
        "training_sentences_and_targets": len(training), "contrastive_same_lemma_groups": len(groups),
        "encoded_concepts": len(senses), "archive_bytes": filename.stat().st_size,
        "archive_sha256": file_sha256(filename), "training_and_evaluation_seconds": perf_counter() - moment,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "training_filter": metadata,
        "provenance": capture(("evaluation/train_concept_metric.py", "models/concept_metric.py",
                               "evaluation/concept_prototypes.py")),
    })


if __name__ == "__main__":
    main()
