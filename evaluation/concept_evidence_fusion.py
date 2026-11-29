"""Test whether definitions, prototypes, and frequency jointly resolve rare senses."""

import argparse
from hashlib import sha256
from math import log1p
from pathlib import Path
import resource

import numpy as np
import torch

from evaluation.concept_inventory import DATASETS, FILES, targets, wordnet
from evaluation.concept_prototypes import context_vectors
from evaluation.open_qa_evidence_calibration import fit
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from models.concept_context_encoder import ConceptContextEncoder
from models.concept_metric import ConceptMetric
from models.file_hash import file_sha256
from runtime.concept_memory import features


FEATURES = (
    "dictionary_rank", "log_frequency", "definition_similarity", "definition_lexical_overlap",
    "has_observed_prototype", "prototype_similarity", "projected_similarity", "relative_definition",
    "relative_prototype", "relative_projection",
)


def normalized_bank(data):
    return torch.nn.functional.normalize(data["codes"].float() * data["scales"].float().unsqueeze(1), dim=1)


def load_banks(prototypes, metric):
    first = torch.load(prototypes, weights_only=True, map_location="cpu")
    second = torch.load(metric, weights_only=True, map_location="cpu")
    if first["format"] != "pbslm.concept_prototypes.v1" or second["format"] != "pbslm.concept_metric.v1":
        raise ValueError("prototype checkpoint formats differ")
    original = normalized_bank(first)
    compact = normalized_bank(second)
    projector = ConceptMetric(original.shape[1], compact.shape[1])
    projector.load_state_dict(second["weights"])
    offsets = {sense: index for index, sense in enumerate(first["senses"])}
    relative = {sense: index for index, sense in enumerate(second["senses"])}
    return offsets, relative, original, compact, first["frequencies"], projector.eval()


def rows(encoder, entries, order, key_senses, glosses, banks):
    keys, metric_keys, centroids, projected, frequency, projector = banks
    texts = list(dict.fromkeys((tokens, anchor) for _, _, _, tokens, anchor, _ in entries))
    positions = {item: index for index, item in enumerate(texts)}
    senses = {identity: index for index, identity in enumerate(glosses)}
    with torch.inference_mode():
        gloss_vectors = encoder.encode([(tuple(gloss.split()), 0) for _, gloss in glosses.values()])[:, 2]
        vectors = context_vectors(encoder, texts)
        transformed = projector(vectors)
    gloss_features = {sense: features(gloss, "") for sense, (_, gloss) in glosses.items()}
    results = []
    for identifier, lemma, pos, tokens, anchor, gold in entries:
        truths = {key_senses[key] for key in gold if key in key_senses}
        rank = sorted(order.get((lemma, pos), ()))
        location = positions[tokens, anchor]
        semantic = vectors[location]
        lexical = features(" ".join(tokens), lemma)
        candidates = []
        for rank_, _, sense in rank:
            terms = gloss_features[sense]
            known = sense in keys
            encoded_similarity = float(centroids[keys[sense]] @ semantic) if known else 0.
            reduced_similarity = float(projected[metric_keys[sense]] @ transformed[location]) if sense in metric_keys else 0.
            vector = [
                1. / rank_, log1p(frequency[keys[sense]]) if known else 0.,
                float(gloss_vectors[senses[sense]] @ semantic[-gloss_vectors.shape[1]:]) * (3 ** .5),
                len(lexical & terms) / max(1, len(lexical | terms)), float(known),
                encoded_similarity, reduced_similarity,
            ]
            candidates.append((sense, vector, sense in truths))
        if candidates:
            average = np.asarray([values for _, values, _ in candidates]).mean(axis=0)
            for _, values, _ in candidates:
                values.extend(values[index] - average[index] for index in (2, 5, 6))
        results.append((identifier, lemma, candidates))
    return results


def group_cut(row):
    return sha256(f"concept-fusion:{row[1]}".encode()).digest()[0] < 160


def learn(fitting, selected):
    selected = np.asarray(selected)
    examples = [(np.asarray(values)[selected], correct) for _, _, candidates in fitting
                for _, values, correct in candidates]
    x, y = zip(*examples, strict=True)
    mean, scale, weights = fit(np.stack(x), np.asarray(y))
    return lambda values: weights[0] + ((values[:, selected] - mean) / scale) @ weights[1:]


def stats(data, score):
    chosen = []
    for _, _, choices in data:
        if choices:
            values = score(np.asarray([row[1] for row in choices]))
            best = sorted(range(len(values)), key=lambda index: (-values[index], index))
            hit = choices[best[0]][2]
            margin = float(values[best[0]] - values[best[1]]) if len(best) > 1 else None
            chosen.append((hit, margin))
    result = {"answered": len(chosen), "correct": sum(value[0] for value in chosen), "rows": len(data)}
    for cutoff in (.1, .25, .5, 1., 2.):
        answered = [hit for hit, gap in chosen if gap is not None and gap >= cutoff]
        result[f"margin_{cutoff}"] = {"answered": len(answered), "incorrect": len(answered) - sum(answered)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--prototypes", type=Path, required=True)
    parser.add_argument("--metric", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for name, digest in FILES.items():
        if file_sha256(args.inputs / name) != digest:
            raise ValueError(f"frozen input changed for {name}")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    suites = {name: targets(args.inputs, name) for name in DATASETS}
    all_rows = [row for corpus in suites.values() for row in corpus]
    candidates, senses, glosses = wordnet(args.inputs / "wordnet-3.0.tar.gz", {(row[1], row[2]) for row in all_rows})
    encoder = ConceptContextEncoder(args.encoder, args.device)
    if encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(encoder.device)
    banks = load_banks(args.prototypes, args.metric)
    generated = rows(encoder, all_rows, candidates, senses, glosses, banks)
    source_offset = 0
    for name, examples in suites.items():
        suites[name] = generated[source_offset:source_offset + len(examples)]
        source_offset += len(examples)
    fitting = [row for row in suites["S10amended"] if group_cut(row)]
    evaluation = {"calibration": [row for row in suites["S10amended"] if not group_cut(row)],
                  "ALLamended": suites["ALLamended"], "42D": suites["42D"]}
    experiments = {
        "wordnet_order": lambda matrix: matrix[:, 0],
        "frequency": lambda matrix: matrix[:, 1],
        "observed_prototype": lambda matrix: matrix[:, 5],
        "fusion_without_priors": learn(fitting, tuple(range(2, len(FEATURES)))),
        "fused": learn(fitting, tuple(range(len(FEATURES)))),
    }
    output = {name: {label: stats(dataset, model) for label, model in experiments.items()}
              for name, dataset in evaluation.items()}
    atomic_json(args.output / "report.json", {"phase": "complete", "fitting_rows": len(fitting),
                "features": FEATURES, "results": output, "input_sha256": FILES,
                "prototype_sha256": file_sha256(args.prototypes), "metric_sha256": file_sha256(args.metric),
                "encoder_parameters": sum(parameter.numel() for parameter in encoder.model.parameters()),
                "projection_parameters": sum(parameter.numel() for parameter in banks[-1].parameters()),
                "fusion_parameters": len(FEATURES) + 1, "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "peak_cuda_bytes": torch.cuda.max_memory_allocated(encoder.device) if encoder.device.type == "cuda" else 0,
                "provenance": capture(("evaluation/concept_evidence_fusion.py", "evaluation/concept_prototypes.py"))})


if __name__ == "__main__":
    main()
