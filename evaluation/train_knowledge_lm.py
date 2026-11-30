"""Train and compare structured knowledge attention and a textual fact prefix."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import random
import resource
from time import perf_counter_ns

import torch

from evaluation.knowledge_lm_data import END, FIELD_WIDTH, PAD, VOCAB, dataset, encode_field, encode_words, fact_prefix, freeze
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.duplex_lm import DuplexConfig
from models.file_hash import file_sha256
from models.knowledge_lm import KnowledgeLM


def fact_tensors(rows, device):
    facts = [[tuple(encode_field(value) for value in row[:3]) for row in case.facts] for case in rows]
    support = torch.tensor([[row[3] for row in case.facts] for case in rows], device=device)
    return torch.tensor(facts, dtype=torch.long, device=device), torch.ones_like(support, dtype=torch.bool), support


def batch(rows, device, mode):
    sequence = []
    labels = []
    for row in rows:
        prompt = encode_words(row.question)
        if mode == "prefix":
            prompt = fact_prefix(row.facts) + prompt
        answer = encode_words(row.answer)
        sequence.append(prompt + answer[:-1])
        labels.append([-100] * (len(prompt) - 1) + answer)
    maximum = max(map(len, sequence))
    tokens = torch.tensor([items + [PAD] * (maximum - len(items)) for items in sequence], device=device)
    expected = torch.tensor([items + [-100] * (maximum - len(items)) for items in labels], device=device)
    return tokens, expected


def train(model, rows, *, mode, device, steps, seed):
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    losses = []
    current = 0.
    model.train()
    for step in range(1, steps + 1):
        episodes = rng.choices(rows, k=48)
        tokens, labels = batch(episodes, device, mode)
        memory = model.compile(*fact_tensors(episodes, device)) if model.knowledge else None
        logits, _ = model(tokens, memory=memory)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        current += loss.item()
        if step % 50 == 0 or step == steps:
            size = step - (losses[-1]["step"] if losses else 0)
            losses.append({"step": step, "loss": current / size})
            print(mode, losses[-1], flush=True)
            current = 0.
    return losses


@torch.inference_mode()
def generate(model, prompt, device, memory=None, *, state=None, hidden=None, max_tokens=20):
    if hidden is None:
        inputs = torch.tensor([prompt], device=device)
        hidden, state = model.encode(inputs, state=state, keep_state=True)
        hidden = hidden[:, -1:]
    output = []
    for _ in range(max_tokens):
        token = model.logits(hidden, memory)[:, -1].argmax(dim=-1).item()
        output.append(token)
        if token == END:
            break
        hidden, state = model.encode(torch.tensor([[token]], device=device), state=state, keep_state=True)
    return output


def decoded(sequence):
    return " ".join(VOCAB[token] for token in sequence)


def evaluate(model, episodes, device, mode, *, no_knowledge=False):
    results = Counter()
    examples = []
    times = []
    peak_cache = 0
    for episode in episodes:
        prompt = encode_words(episode.question)
        if mode == "prefix":
            prompt = fact_prefix(episode.facts) + prompt
        started = perf_counter_ns()
        memory = model.compile(*fact_tensors([episode], device)) if model.knowledge and not no_knowledge else None
        generated = generate(model, prompt, device, memory)
        times.append(perf_counter_ns() - started)
        prediction = decoded(generated)
        expected = episode.answer
        positive = episode.target is not None
        exact = prediction == expected
        factual_span = f" {episode.relation} {episode.target} "
        grounded = positive and factual_span in f" {prediction} "
        results.update(examples=1, exact=exact, factual=grounded, known=positive, unknown=not positive,
                       unknown_refused=not positive and exact, ended=generated[-1] == END)
        if memory is not None:
            peak_cache = max(peak_cache, memory.cache_bytes)
        examples.append({"question": episode.question, "expected": expected, "generated": prediction})
    return {**results, "generation_latency": quantiles(times), "knowledge_cache_bytes": peak_cache}, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--test-cases", type=int, default=128)
    parser.add_argument("--seed", type=int, default=825703)
    parser.add_argument("--modes", nargs="+", choices=("kv", "pointer", "prefix", "text"),
                        default=("kv", "prefix", "text"))
    args = parser.parse_args()
    if min(args.steps, args.test_cases) < 1:
        parser.error("positive evaluation and training budgets are required")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    train_data = dataset(args.seed, "train", 12000)
    tests = {name: dataset(args.seed, "test", args.test_cases, withheld_template=withheld)
             for name, withheld in (("heldout_entities", False), ("heldout_entities_and_wording", True))}
    reports, traces, frozen = {}, {}, {}
    for name, rows in tests.items():
        data, digest = freeze(rows)
        (args.output / f"{name}.json").write_bytes(data)
        frozen[name] = digest
    for mode in args.modes:
        torch.manual_seed(args.seed)
        knowledge = mode in ("kv", "pointer")
        config = DuplexConfig(vocab=len(VOCAB), width=96 if knowledge else 112, depth=2, heads=4, window=96)
        model = KnowledgeLM(config, FIELD_WIDTH, knowledge=knowledge, pointer=mode == "pointer").to(device)
        losses = train(model, train_data, mode=mode, device=device, steps=args.steps, seed=args.seed)
        path = args.output / f"{mode}.pt"
        torch.save({"format": "pbslm.knowledge_lm.v1", "config": asdict(config), "mode": mode,
                    "field_width": FIELD_WIDTH, "vocabulary": VOCAB, "state": model.state_dict()}, path)
        model.eval()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        variants = {}
        traces[mode] = {}
        for name, rows in tests.items():
            variants[name], traces[mode][name] = evaluate(model, rows, device, mode)
        if knowledge:
            variants["disable_knowledge"], traces[mode]["disable_knowledge"] = evaluate(
                model, tests["heldout_entities"], device, mode, no_knowledge=True)
        reports[mode] = {"parameters": sum(tensor.numel() for tensor in model.parameters()),
                         "weights_bytes": path.stat().st_size, "weights_sha256": file_sha256(path),
                         "peak_cuda_inference_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                         "losses": losses, "results": variants}
        atomic_json(args.output / "partial.json", {"phase": "running", "results": reports})
        print(mode, {label: value["exact"] for label, value in variants.items()}, flush=True)
        del model
    atomic_json(args.output / "predictions.json", traces)
    atomic_json(args.output / "report.json", {"phase": "complete", "seed": args.seed, "steps_per_mode": args.steps,
                "train_examples": len(train_data), "frozen_test_sha256": frozen, "predictions_sha256":
                file_sha256(args.output / "predictions.json"), "results": reports, "device": str(device),
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "provenance": capture(("evaluation/train_knowledge_lm.py", "evaluation/knowledge_lm_data.py",
                                       "models/knowledge_lm.py", "models/duplex_lm.py"))})


if __name__ == "__main__":
    main()
