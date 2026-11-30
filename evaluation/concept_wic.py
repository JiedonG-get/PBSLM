"""Measure same-sense decisions and false merges on the official WiC partitions."""

import argparse
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter
from zipfile import ZipFile

import torch

from evaluation.coded_risk import risk_upper
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.concept_context_encoder import ConceptContextEncoder, ConceptPairHead, pair_features
from models.file_hash import file_sha256
from runtime.concept_memory import features, normalized


WIC_HASH = "f1a2fb67d903c5b9b1180f1035d4228f7c0254e8f5f868d556235457046bd4b2"
CUTS = (.5, .55, .6, .7, .8, .9, .95, .975, .99)


@dataclass(frozen=True)
class Example:
    word: str
    part_of_speech: str
    left: tuple
    right: tuple
    same: bool


def load_splits(path):
    if file_sha256(path) != WIC_HASH:
        raise ValueError("provide the frozen original WiC archive")
    results = {}
    with ZipFile(path) as archive:
        for split in ("train", "dev", "test"):
            records = archive.read(f"{split}/{split}.data.txt").decode().splitlines()
            labels = archive.read(f"{split}/{split}.gold.txt").decode().splitlines()
            examples = []
            for record, gold in zip(records, labels, strict=True):
                word, part, positions, left, right = record.split("\t")
                a, b = (int(position) for position in positions.split("-"))
                examples.append(Example(word, part, (tuple(left.split()), a), (tuple(right.split()), b), gold == "T"))
            results[split] = examples
    return results


def lexical(example):
    left, _ = example.left
    right, _ = example.right
    a, b = (features(" ".join(tokens), normalized(example.word)) for tokens in (left, right))
    return len(a & b) / max(len(a | b), 1)


def paired(encoder, data, *, mask_target):
    rows = list(dict.fromkeys(row for example in data for row in (example.left, example.right)))
    offsets = {row: index for index, row in enumerate(rows)}
    values = encoder.encode(rows, mask_target=mask_target)
    left = values[[offsets[example.left] for example in data]]
    right = values[[offsets[example.right] for example in data]]
    similarity = (left * right).sum(dim=-1)[:, 1]
    return pair_features(left, right), similarity.tolist()


def fit(vectors, training, validation, development, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    fit_labels = torch.tensor([example.same for example in training], dtype=torch.float32)
    dev_labels = torch.tensor([example.same for example in development], dtype=torch.float32)
    head = ConceptPairHead(vectors.shape[1])
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001)
    best = -1.
    saved = None
    for _ in range(16):
        head.train()
        for batch in torch.randperm(len(training), generator=rng).split(128):
            logits = head(vectors[batch])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, fit_labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.inference_mode():
            margin = torch.nn.functional.binary_cross_entropy_with_logits(head(validation), dev_labels).item()
        if -margin > best or saved is None:
            best = -margin
            saved = {key: value.detach().clone() for key, value in head.state_dict().items()}
    head.load_state_dict(saved)
    return head


def counts(examples, scores, merge, separate=None):
    guessed = [(example.same, score >= merge) for example, score in zip(examples, scores, strict=True)
               if score >= merge or separate is None or score <= separate]
    predicted_merge = [true for true, proposed in guessed if proposed]
    errors = sum(true != predicted for true, predicted in guessed)
    false_merges = sum(not label for label in predicted_merge)
    return {"examples": len(examples), "decided": len(guessed), "errors": errors, "accepted_merges": len(predicted_merge),
            "false_merges": false_merges, "coverage": len(guessed) / len(examples) if examples else 0.,
            "conditional_error": errors / len(guessed) if guessed else None,
            "false_merge_rate": false_merges / len(predicted_merge) if predicted_merge else None,
            "false_merge_upper_95": risk_upper(false_merges, len(predicted_merge), .05)}


def evaluate(data, scores, *, grid):
    selection = max(grid, key=lambda value: -counts(data["dev"], scores["dev"], value)["errors"])
    known = {(example.word, example.part_of_speech) for example in data["train"]}
    unseen_indices = [index for index, example in enumerate(data["test"])
                      if (example.word, example.part_of_speech) not in known]
    return {"decision_threshold": selection, "heldout": counts(data["test"], scores["test"], selection),
            "heldout_unseen_lemmas": counts([data["test"][index] for index in unseen_indices],
                                            [scores["test"][index] for index in unseen_indices], selection),
            "development_merge_only": {cut: counts(data["dev"], scores["dev"], cut, separate=-2) for cut in grid},
            "heldout_merge_only": {cut: counts(data["test"], scores["test"], cut, separate=-2) for cut in grid}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=146477)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    data = load_splits(args.data)
    encoder = ConceptContextEncoder(args.encoder, args.device)
    if encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(encoder.device)
    results, prediction_rows, timings = {}, {}, {}
    exact = {split: [1.] * len(examples) for split, examples in data.items()}
    lexical_scores = {split: [lexical(example) for example in examples] for split, examples in data.items()}
    for label, computed in (("surface_only", exact), ("lexical_overlap", lexical_scores)):
        results[label] = evaluate(data, computed, grid=(0., .01, .05, .1, .15, .2, .3, .5, .7, .9))
        prediction_rows[label] = computed
    for label, mask in (("target_visible", False), ("target_masked", True)):
        start = perf_counter()
        inputs, cosine = {}, {}
        for split, examples in data.items():
            inputs[split], cosine[split] = paired(encoder, examples, mask_target=mask)
        timings[label + "_embedding_seconds"] = perf_counter() - start
        model = fit(inputs["train"], data["train"], inputs["dev"], data["dev"], args.seed)
        path = args.output / f"{label}.pt"
        torch.save({"format": "pbslm.concept_pair.v1", "weights": model.state_dict(),
                    "width": inputs["test"].shape[1], "mask_target": mask}, path)
        head_scores = {}
        with torch.inference_mode():
            for split, matrix in inputs.items():
                head_scores[split] = model(matrix).sigmoid().tolist()
        results[label + "_cosine"] = evaluate(data, cosine, grid=tuple(i / 20 for i in range(8, 20)))
        results[label + "_learned"] = {**evaluate(data, head_scores, grid=CUTS),
                                       "head_parameters": sum(value.numel() for value in model.parameters()),
                                       "head_sha256": file_sha256(path), "head_bytes": path.stat().st_size}
        prediction_rows[label + "_learned"] = head_scores
        prediction_rows[label + "_cosine"] = cosine
        print(label, results[label + "_learned"]["heldout"], flush=True)
    from time import perf_counter_ns

    latencies = []
    for example in data["test"][:32]:
        start = perf_counter_ns()
        paired(encoder, [example], mask_target=True)
        latencies.append(perf_counter_ns() - start)
    predictions = args.output / "predictions.json.gz"
    with gzip.GzipFile(filename=str(predictions), mode="wb", mtime=0) as stream:
        stream.write(json.dumps({"scores": prediction_rows, "labels": {k: [x.same for x in v] for k, v in data.items()}},
                                separators=(",", ":")).encode())
    atomic_json(args.output / "report.json", {
        "phase": "complete", "dataset_sha256": WIC_HASH, "seed": args.seed, "predictions_sha256": file_sha256(predictions),
        "fold_counts": {split: len(examples) for split, examples in data.items()}, "results": results,
        "encoder_parameters": sum(parameter.numel() for parameter in encoder.model.parameters()),
        "device": str(encoder.device), "timings": timings, "single_pair_embedding_latency": quantiles(latencies),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(encoder.device) if encoder.device.type == "cuda" else 0,
        "provenance": capture(("evaluation/concept_wic.py", "models/concept_context_encoder.py",
                               "runtime/concept_memory.py")),
    })


if __name__ == "__main__":
    main()
