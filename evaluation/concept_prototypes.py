"""Measure small supervised concept prototypes on independent sense annotations."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
import resource
from time import perf_counter_ns
from xml.etree import ElementTree
from zipfile import ZipFile

import torch

from evaluation.concept_inventory import DATASETS, FILES, POS, choose, summarize, targets, wordnet
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.concept_context_encoder import ConceptContextEncoder
from models.file_hash import file_sha256


SEMCOR_HASH = "126fa2e829ab63edd5b3fd9de45ef1d60d6880e01e25abc55b5ac7918a824655"
SCALES = (.00, .025, .05, .10, .20, .40)


def sentence_digest(tokens):
    return sha256(" ".join(words.casefold() for words in tokens).encode()).digest()


def collect_examples(path, requested, sense_keys, *, exclude, maximum, seed):
    rng = random.Random(seed)
    examples = defaultdict(list)
    frequencies = Counter()
    excluded, documents = 0, 0
    with ZipFile(path) as archive:
        names = sorted(name for name in archive.namelist() if "/tagfiles/" in name and name.endswith(".xml"))
        for name in names:
            documents += 1
            with archive.open(name) as raw:
                for _, sentence in ElementTree.iterparse(raw, events=("end",)):
                    if sentence.tag != "s":
                        continue
                    tokens = tuple((token.text or "").replace("_", " ").strip() for token in sentence)
                    if not tokens or not all(tokens):
                        sentence.clear()
                        continue
                    if sentence_digest(tokens) in exclude:
                        excluded += 1
                        sentence.clear()
                        continue
                    for position, token in enumerate(sentence):
                        lemma, signature = token.get("lemma"), token.get("lexsn")
                        if not lemma or not signature or signature[0] not in POS:
                            continue
                        pos = POS[signature[0]][0]
                        if (lemma, pos) not in requested:
                            continue
                        sense = sense_keys.get(f"{lemma}%{signature}")
                        if sense is None:
                            continue
                        frequencies[sense] += 1
                        saved = examples[sense]
                        if len(saved) < maximum:
                            saved.append((tokens, position))
                        else:
                            selected = rng.randrange(frequencies[sense])
                            if selected < maximum:
                                saved[selected] = (tokens, position)
                    sentence.clear()
    return examples, frequencies, {"training_documents": documents, "excluded_matching_sentences": excluded}


def build(encoder, examples):
    occurrences = list(dict.fromkeys(pair for samples in examples.values() for pair in samples))
    offsets = {entry: position for position, entry in enumerate(occurrences)}
    visible = encoder.encode(occurrences)[:, :2].flatten(1)
    masked = encoder.encode(occurrences, mask_target=True)[:, 2]
    features = torch.nn.functional.normalize(torch.cat((visible, masked), dim=1), dim=-1)
    identities = sorted(examples)
    centroids = torch.stack([features[[offsets[item] for item in examples[sense]]].mean(dim=0) for sense in identities])
    return identities, torch.nn.functional.normalize(centroids, dim=-1)


def quantize(values):
    scales = values.abs().amax(dim=1).clamp_min(1e-6) / 127
    return (values / scales[:, None]).round().clamp(-127, 127).to(torch.int8), scales.to(torch.float16)


def score_corpus(encoder, entries, candidates, reference_keys, identities, centers, counts, confine, scales=SCALES):
    unique = list(dict.fromkeys((tokens, position) for _, _, _, tokens, position, _ in entries))
    offsets = {entry: position for position, entry in enumerate(unique)}
    visible = encoder.encode(unique)[:, :2].flatten(1)
    masked = encoder.encode(unique, mask_target=True)[:, 2]
    vectors = torch.nn.functional.normalize(torch.cat((visible, masked), dim=1), dim=-1)
    encoded, scale = quantize(centers)
    rounded = torch.nn.functional.normalize(encoded.float() * scale.float().unsqueeze(1), dim=1)
    prototypes = {identity: index for index, identity in enumerate(identities)}
    latencies, records = [], []
    for id_, lemma, pos, words, position, expected in entries:
        gold = {reference_keys[key] for key in expected if key in reference_keys}
        senses = sorted(candidates.get((lemma, pos), ()))
        row = {"id": id_, "same_lemma_examples": sum(counts[sense] for _, _, sense in senses),
               "gold_prototype": bool(gold.intersection(prototypes)), "predictions": {}, "senses": len(senses)}
        records.append(row)
        if not senses:
            continue
        started = perf_counter_ns()
        seen = [sense for _, _, sense in senses if sense in prototypes]
        prototype_ids = [prototypes[sense] for sense in seen]
        query = vectors[offsets[words, position]]
        exact = dict(zip(seen, (centers[prototype_ids] @ query).tolist(), strict=True))
        short = dict(zip(seen, (rounded[prototype_ids] @ query).tolist(), strict=True))
        latencies.append(perf_counter_ns() - started)
        prior = {sense: torch.log1p(torch.tensor(float(counts[sense]))).item() for _, _, sense in senses}
        first = senses[0][2]
        ranking = {"wordnet_order": (first, None), "semcor_frequency": choose(prior)}
        if seen:
            ranking["prototype_only"] = choose(exact)
            ranking["prototype_int8"] = choose(short)
            for weight in scales:
                for name, vectors_ in (("fp32", exact), ("int8", short)):
                    ranking[f"{name}_frequency_{weight:.3f}"] = choose(
                        {sense: score + weight * prior[sense] for sense, score in vectors_.items()})
        if confine:
            ranking = {key: value for key, value in ranking.items() if key in confine}
        for key, (answer, margin) in ranking.items():
            row["predictions"][key] = {"sense": answer, "margin": margin, "correct": answer in gold}
    return records, latencies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=664613)
    parser.add_argument("--max-examples", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.max_examples < 1:
        parser.error("the prototype budget must be positive")
    files = {**FILES, "semcor.zip": SEMCOR_HASH}
    for name, expected in files.items():
        if file_sha256(args.inputs / name) != expected:
            raise ValueError(f"wrong SHA-256 for {name}")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    suites = {name: targets(args.inputs, name) for name in DATASETS}
    entries = [row for rows in suites.values() for row in rows]
    requested = {(row[1], row[2]) for row in entries}
    forbidden = {sentence_digest(row[3]) for row in entries}
    order, key_senses, glosses = wordnet(args.inputs / "wordnet-3.0.tar.gz", requested)
    examples, counts, metadata = collect_examples(args.inputs / "semcor.zip", requested, key_senses, exclude=forbidden,
                                                   maximum=args.max_examples, seed=args.seed)
    encoder = ConceptContextEncoder(args.encoder, args.device)
    if encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(encoder.device)
    ids, values = build(encoder, examples)
    evidence, scales = quantize(values)
    path = args.output / "prototypes.pt"
    torch.save({"format": "pbslm.concept_prototypes.v1", "senses": ids, "codes": evidence, "scales": scales,
                "frequencies": [counts[sense] for sense in ids]}, path)
    reference_methods = ("wordnet_order", "semcor_frequency", "prototype_only", "prototype_int8")
    development, dev_latency = score_corpus(encoder, suites["S10amended"], order, key_senses, ids, values, counts, ())
    candidate_methods = [f"fp32_frequency_{weight:.3f}" for weight in SCALES]
    best = min(candidate_methods, key=lambda name: summarize(development, name)["wrong"])
    chosen_methods = (*reference_methods, best, best.replace("fp32", "int8"))
    reports, traces = {}, {}
    for name, selected in suites.items():
        rows, timings = (development, dev_latency) if name == "S10amended" else score_corpus(
            encoder, selected, order, key_senses, ids, values, counts, chosen_methods)
        traces[name] = rows
        tests = {model: summarize(rows, model) for model in dict.fromkeys(chosen_methods)}
        cutoff = {threshold: summarize(rows, best, threshold) for threshold in (.01, .025, .05, .075, .10, .15)}
        reports[name] = {"results": tests, "selective": cutoff, "query_latency": quantiles(timings),
                         "gold_has_prototype": sum(row["gold_prototype"] for row in rows)}
        print(name, tests[best], flush=True)
    raw = args.output / "predictions.json.gz"
    with gzip.GzipFile(filename=str(raw), mode="wb", mtime=0) as stream:
        stream.write(json.dumps(traces, separators=(",", ":")).encode())
    atomic_json(args.output / "report.json", {
        "phase": "complete", "input_sha256": files, "seed": args.seed, "results": reports, "selected_on_s10": best,
        "labeled_training_occurrences": sum(counts.values()), "stored_training_samples": sum(map(len, examples.values())),
        "per_concept_reservoir": args.max_examples, "concept_count": len(ids), "inventory_count": len(glosses),
        "prototype_archive_bytes": path.stat().st_size, "prototype_sha256": file_sha256(path),
        "prototype_fp32_payload_bytes": values.numel() * values.element_size(),
        "predictions_sha256": file_sha256(raw),
        "encoder_parameters": sum(value.numel() for value in encoder.model.parameters()),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(encoder.device) if encoder.device.type == "cuda" else 0,
        "training_filter": metadata, "provenance": capture(("evaluation/concept_prototypes.py",
                                                             "models/concept_context_encoder.py")),
    })


if __name__ == "__main__":
    main()
