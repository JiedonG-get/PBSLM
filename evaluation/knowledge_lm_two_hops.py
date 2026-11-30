"""Test two-hop composition with held-out relation pairs and the same generation prompt."""

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import json
from itertools import permutations
from pathlib import Path
import random
from time import perf_counter_ns

import torch

from evaluation.knowledge_lm_data import FIELD_WIDTH, RELATIONS, VOCAB, Episode, encode_words, fact_prefix, freeze, names
from evaluation.provenance import capture
from evaluation.train_knowledge_lm import decoded, fact_tensors, generate, train
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.duplex_lm import DuplexConfig
from models.file_hash import file_sha256
from models.knowledge_lm import KnowledgeLM


def fixtures(split, count, seed):
    rng = random.Random(f"two-hop:{split}:{seed}")
    choices = list(permutations(RELATIONS, 2))
    withheld = choices[::4]
    allowed = withheld if split == "test" else [pair for pair in choices if pair not in withheld]
    output = []
    for index in range(count):
        first, second = rng.choice(allowed)
        source, bridge, target, decoy1, decoy2, decoy3, decoy4 = rng.sample(names()[split], 7)
        absent = index % 7 == 0
        facts = [(source, first, bridge, 1.), (bridge, second, target, .01 if absent else 1.),
                 (decoy1, second, decoy2, 1.), (source, second, decoy3, 1.),
                 (decoy4, first, bridge, 1.), (bridge, first, decoy1, 1.)]
        rng.shuffle(facts)
        prompt = f"<bos> which record for {source} {first} {second} . <answer>"
        sentence = "there is no confirmed answer . <end>" if absent else (
            f"according to the record {source} {first} {bridge} . {bridge} {second} {target} . <end>")
        output.append(Episode(prompt, sentence, tuple(facts), len(facts), source, first, None if absent else target))
    return output, allowed


def guided(row):
    tokens = row.question.split()
    source, first, second = row.subject, tokens[-4], tokens[-3]
    confirmed = {(head, rel): tail for head, rel, tail, support in row.facts if support >= .5}
    bridge = confirmed.get((source, first))
    target = confirmed.get((bridge, second))
    if target is None:
        facts = ((source, first, bridge, .001), (source, first, bridge, .001))
    else:
        facts = ((source, first, bridge, 1.), (bridge, second, target, 1.))
    return Episode(row.question, row.answer, facts, len(facts), row.subject, row.relation, row.target)


@torch.inference_mode()
def evaluate(model, rows, device, *, mode, oracle):
    counts, predictions, latency = Counter(), [], []
    for row in rows:
        prompt = encode_words(row.question)
        given = guided(row) if oracle else row
        if mode == "prefix":
            prompt = fact_prefix(given.facts) + prompt
        started = perf_counter_ns()
        memory = None if mode == "prefix" else model.compile(*fact_tensors([given], device))
        result = decoded(generate(model, prompt, device, memory, max_tokens=40))
        latency.append(perf_counter_ns() - started)
        exact = result == row.answer
        counts.update(cases=1, exact=exact, absent=row.target is None,
                      correct_refusal=exact and row.target is None,
                      correct_terminal=row.target is not None and result.endswith(f"{row.target} . <end>"))
        predictions.append({"question": row.question, "facts": given.facts, "output": result, "expected": row.answer})
    return {**counts, "latency": quantiles(latency)}, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--seed", type=int, default=371275)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    training, seen = fixtures("train", 24000, args.seed)
    heldout, unseen = fixtures("test", 192, args.seed)
    data, fixture_hash = freeze(heldout)
    (args.output / "heldout.json").write_bytes(data)
    if set(seen) & set(unseen):
        raise ValueError("invalid relationship split or vocabulary")
    results, traces = {}, {}
    for mode, oracle in (("kv", False), ("pointer", False), ("prefix", False), ("pointer", True)):
        label = mode if not oracle else "pointer_with_path"
        torch.manual_seed(args.seed)
        config = DuplexConfig(vocab=len(VOCAB), width=96 if mode != "prefix" else 112, depth=2, heads=4, window=96)
        model = KnowledgeLM(config, FIELD_WIDTH, knowledge=mode != "prefix", pointer=mode == "pointer").to(device)
        source = [guided(row) for row in training] if oracle else training
        history = train(model, source, mode=mode, device=device, steps=args.steps, seed=args.seed)
        model.eval()
        weights = args.output / f"{label}.pt"
        torch.save({"format": "pbslm.knowledge_lm.v1", "config": asdict(config), "field_width": FIELD_WIDTH,
                    "mode": mode, "vocabulary": VOCAB, "state": model.state_dict()}, weights)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        result, examples = evaluate(model, heldout, device, mode=mode, oracle=oracle)
        results[label] = {"metrics": result, "history": history, "weights_sha256": file_sha256(weights),
                          "parameters": sum(p.numel() for p in model.parameters()),
                          "peak_cuda_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0}
        traces[label] = examples
        print(label, result, flush=True)
    path = args.output / "predictions.json.gz"
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as stream:
        stream.write(json.dumps(traces, separators=(",", ":")).encode())
    atomic_json(args.output / "report.json", {"phase": "complete", "steps": args.steps, "seed": args.seed,
                "train_pairs": seen, "heldout_pairs": unseen, "test_sha256": fixture_hash,
                "predictions_sha256": file_sha256(path), "results": results,
                "provenance": capture(("evaluation/knowledge_lm_two_hops.py", "evaluation/train_knowledge_lm.py"))})


if __name__ == "__main__":
    main()
