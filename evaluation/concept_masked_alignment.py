"""Learn concept retrieval without the target surface form from labeled contexts and glosses."""

import argparse
from hashlib import sha256
from pathlib import Path
import random
import resource
from time import perf_counter

import torch

from evaluation.concept_inventory import DATASETS, FILES, targets, wordnet
from evaluation.concept_prototypes import SEMCOR_HASH, collect_examples, quantize, sentence_digest
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from models.concept_context_encoder import ConceptContextEncoder
from models.concept_metric import ConceptMetric
from models.file_hash import file_sha256


TOP_K = (1, 5, 10, 32)


def encode_contexts(encoder, occurrences):
    return encoder.encode(occurrences, mask_target=True).flatten(1)


def encode_definitions(encoder, glosses):
    descriptions = [(tuple(gloss.split()), 0) for _, gloss in glosses]
    return encoder.encode(descriptions)[:, 2]


def prepare(encoder, samples, definitions, identifiers):
    samples = {sense: samples[sense] for sense in identifiers if sense in samples}
    occurrences = list(dict.fromkeys(row for records in samples.values() for row in records))
    positions = {row: index for index, row in enumerate(occurrences)}
    keys = {sense: index for index, sense in enumerate(identifiers)}
    grouped = {keys[sense]: torch.tensor([positions[row] for row in dict.fromkeys(records)])
               for sense, records in samples.items()}
    return encode_contexts(encoder, occurrences), encode_definitions(encoder, definitions), grouped


def fit(contexts, glosses, groups, *, steps, seed, device, output):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    contextual = ConceptMetric(contexts.shape[1]).to(device)
    definitional = ConceptMetric(glosses.shape[1]).to(device)
    optimizer = torch.optim.AdamW((*contextual.parameters(), *definitional.parameters()), lr=.001)
    concepts = tuple(sorted(groups))
    running = 0.
    logs = []
    for step in range(1, steps + 1):
        ids = rng.sample(concepts, min(128, len(concepts)))
        sample = [rng.choices(groups[index].tolist(), k=2) for index in ids]
        transfer = contextual(contexts[[row[0] for row in sample]].to(device))
        usage = contextual(contexts[[row[1] for row in sample]].to(device))
        definition = definitional(glosses[ids].to(device))
        identity = torch.arange(len(ids), device=device)
        pair = 15 * (transfer @ definition.T)
        self_supervised = 15 * (transfer @ usage.T)
        loss = (torch.nn.functional.cross_entropy(pair, identity)
                + torch.nn.functional.cross_entropy(pair.T, identity)
                + torch.nn.functional.cross_entropy(self_supervised, identity)) / 3
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running += loss.item()
        if step % 100 == 0 or step == steps:
            count = step - (logs[-1]["step"] if logs else 0)
            progress = {"step": step, "mean_loss": running / count}
            logs.append(progress)
            running = 0.
            atomic_json(output / "training-progress.json", progress)
            print(progress, flush=True)
    return contextual.eval(), definitional.eval(), logs


@torch.inference_mode()
def project(model, matrix, device):
    return torch.cat([model(batch.to(device)).cpu() for batch in matrix.split(1024)])


def make_banks(context_map, definition_map, contexts, glosses, groups, device):
    definitions = project(definition_map, glosses, device)
    context_vectors = project(context_map, contexts, device)
    seen = sorted(groups)
    centroids = torch.stack([context_vectors[groups[index]].mean(dim=0) for index in seen])
    normalized = torch.nn.functional.normalize(centroids, dim=1)
    mixed = definitions.clone()
    mixed[seen] = torch.nn.functional.normalize(definitions[seen] + normalized, dim=1)
    observed = torch.zeros_like(definitions)
    observed[seen] = normalized
    return {"definitions": definitions, "mixed": mixed, "observed_only": observed}


def measure(ranks, gold):
    return {k: sum(bool(expected.intersection(prediction[:k]))
                   for prediction, expected in zip(ranks, gold, strict=True)) for k in TOP_K}


def evaluate(encoder, model, data, banks, dictionary, keys, identities, seen, device):
    occurrences = list(dict.fromkeys((tokens, index) for _, _, _, tokens, index, _ in data))
    positions = {row: index for index, row in enumerate(occurrences)}
    concepts = {sense: index for index, sense in enumerate(identities)}
    gold, vectors, restricted = [], [], []
    contextual = project(model, encode_contexts(encoder, occurrences), device)
    for _, lemma, pos, tokens, index, senses in data:
        gold.append({concepts[keys[sense]] for sense in senses if sense in keys and keys[sense] in concepts})
        vectors.append(contextual[positions[tokens, index]])
        restricted.append([concepts[sense] for _, _, sense in dictionary.get((lemma, pos), ()) if sense in concepts])
    queries = torch.stack(vectors)
    outcome = {}
    truth_indices = [index for index, expected in enumerate(gold) if expected]
    rare_indices = [index for index in truth_indices if not (gold[index] & seen)]
    for name, bank in banks.items():
        pool = sorted(seen) if name == "observed_only" else list(range(len(bank)))
        relevant = bank[pool]
        results = []
        for part in queries.split(128):
            local_ranking = (part @ relevant.T).topk(min(max(TOP_K), len(pool)), dim=1).indices.tolist()
            results.extend([pool[index] for index in prediction] for prediction in local_ranking)
        aliases = []
        for query, candidates in zip(queries, restricted, strict=True):
            picks = [column for column in candidates if name != "observed_only" or column in seen]
            ranking = (bank[picks] @ query).argsort(descending=True).tolist()
            aliases.append([picks[index] for index in ranking])
        outcome[name] = {
            "global": measure(results, gold),
            "alias_restricted": measure(aliases, gold),
            "global_only_unseen": measure([results[index] for index in rare_indices], [gold[index] for index in rare_indices]),
            "alias_only_unseen": measure([aliases[index] for index in rare_indices], [gold[index] for index in rare_indices]),
        }
    return {"mentions": len(gold), "in_inventory": len(truth_indices), "gold_with_no_labeled_context": len(rare_indices),
            "results": outcome}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=798007)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("a positive training budget is required")
    source = {**FILES, "semcor.zip": SEMCOR_HASH}
    for name, expected in source.items():
        if file_sha256(args.inputs / name) != expected:
            raise ValueError(f"unexpected input for {name}")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    data = {name: targets(args.inputs, name) for name in DATASETS}
    all_rows = [row for rows in data.values() for row in rows]
    requested = {(row[1], row[2]) for row in all_rows}
    dictionary, keys, glosses = wordnet(args.inputs / "wordnet-3.0.tar.gz", requested)
    samples, _, training_filter = collect_examples(args.inputs / "semcor.zip", requested, keys, maximum=12,
                                                   exclude={sentence_digest(row[3]) for row in all_rows}, seed=args.seed)
    encoder = ConceptContextEncoder(args.encoder, args.device)
    device = encoder.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    identities = sorted(glosses)
    started = perf_counter()
    contexts, definitions, groups = prepare(encoder, samples, [glosses[sense] for sense in identities], identities)
    model, definition_model, losses = fit(contexts, definitions, groups, steps=args.steps, seed=args.seed,
                                          device=device, output=args.output)
    banks = make_banks(model, definition_model, contexts, definitions, groups, device)
    zero_point, scales = quantize(banks["mixed"])
    banks["quantized_mixed"] = torch.nn.functional.normalize(zero_point.float() * scales.float()[:, None], dim=1)
    weights = args.output / "masked-alignment.pt"
    torch.save({"format": "pbslm.concept_masked_alignment.v1", "query_projection": model.state_dict(),
                "identities": identities, "codes": zero_point, "scales": scales}, weights)
    test = {name: evaluate(encoder, model, rows, banks, dictionary, keys, identities, set(groups), device)
            for name, rows in data.items()}
    atomic_json(args.output / "report.json", {"phase": "complete", "input_sha256": source, "seed": args.seed,
                "training_filter": training_filter, "encoded_contexts": len(contexts), "concepts": len(identities),
                "concepts_with_labeled_context": len(groups), "steps": args.steps, "training_loss": losses,
                "results": test, "artifact_sha256": file_sha256(weights), "artifact_bytes": weights.stat().st_size,
                "known_dictionary_inventory_sha256": sha256(str(identities).encode()).hexdigest(),
                "deploy_parameters": sum(p.numel() for part in (encoder.model, model) for p in part.parameters()),
                "wall_seconds": perf_counter() - started, "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                "provenance": capture(("evaluation/concept_masked_alignment.py", "models/concept_metric.py"))})


if __name__ == "__main__":
    main()
