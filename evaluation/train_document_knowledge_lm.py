"""Use frozen document facts to evaluate byte-level names and source-backed generation."""

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import random
import resource
from time import perf_counter_ns

import torch

from evaluation.graph_relation_documents import load_splits
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.duplex_lm import DuplexConfig
from models.file_hash import file_sha256
from models.knowledge_lm import KnowledgeLM


PREDICATES = {17: "is in the country", 27: "is a citizen of", 131: "is located in", 150: "includes the region",
              175: "was performed by", 361: "is part of", 463: "is a member of", 527: "has the component",
              710: "involved", 800: "is known for", 1001: "applies within", 1344: "participated in",
              159: "is based in", 276: "is located at"}
PAD, START, END = 0, 1, 2
WIDTH = 24
COUNT = 4
REFUSAL = "The available records do not support an answer."
LEAD = "The record shows that "


def text_ids(text):
    return [byte + 3 for byte in text.encode()]


def field(text):
    data = text_ids(text)
    if not 1 <= len(data) <= WIDTH:
        raise ValueError("field exceeds the compact byte buffer")
    return data + [PAD] * (WIDTH - len(data))


def canonical(entity):
    labels = [" ".join(mention["name"].strip().split()).casefold() for mention in entity]
    labels = [name for name in labels if 1 <= len(name.encode()) <= WIDTH]
    return max(labels, key=lambda name: (len(name), name), default="")


def prepare(documents, seed, *, previously_seen=(), maximum=None):
    randomizer = random.Random(seed)
    encounters = set()
    cases = []
    stats = Counter()
    for doc_id, document in documents:
        entities = [canonical(mentions) for mentions in document["vertexSet"]]
        edges = {}
        targets = {}
        for label in document["labels"]:
            identifier = int(label["r"][1:])
            if identifier not in PREDICATES or not label["evidence"]:
                continue
            subject, target = entities[label["h"]], entities[label["t"]]
            if not subject or not target or subject == target:
                continue
            pair = subject, PREDICATES[identifier]
            targets.setdefault(pair, set()).add(target)
            edges[(*pair, target)] = sorted(set(label["evidence"]))
        options = sorted(edge for edge in edges if len(targets[edge[:2]]) == 1)
        randomizer.shuffle(options)
        for desired in options:
            subject, predicate, target = desired
            if subject in previously_seen or target in previously_seen:
                stats["shared_entity_skips"] += 1
                continue
            others = [edge for edge in edges if edge[:2] != desired[:2]]
            if len(others) < COUNT - 1:
                continue
            others = randomizer.sample(others, COUNT - 1)
            facts = sorted([desired, *others])
            randomizer.shuffle(facts)
            active = [True] * COUNT
            absent = len(cases) % 6 == 0
            if absent:
                active[facts.index(desired)] = False
            cases.append({"document": doc_id, "subject": subject, "predicate": predicate, "target": target,
                          "facts": facts, "evidence": [edges[edge] for edge in facts], "active": active,
                          "answer": REFUSAL if absent else f"{LEAD}{subject} {predicate} {target}.",
                          "absent": absent})
            encounters.update(value for fact in facts for value in (fact[0], fact[2]))
        if maximum is not None and len(cases) >= maximum:
            break
    cases = cases if maximum is None else cases[:maximum]
    stats["examples"] = len(cases)
    return cases, encounters, dict(stats)


def prompt(case, mode):
    facts = ""
    if mode == "prefix":
        facts = "".join(" | ".join(edge) + "\n" for edge, keep in zip(case["facts"], case["active"], strict=True) if keep)
    return [START, *text_ids(f"{facts}Which entity matches this record: {case['subject']} / {case['predicate']}?\n")]


def compile_batch(model, rows, device, *, focus=False):
    ids = torch.tensor([[[field(value) for value in edge] for edge in row["facts"]] for row in rows], device=device)
    enabled = torch.tensor([row["active"] for row in rows], dtype=torch.bool, device=device)
    support = enabled.float()
    if focus:
        address_matches = [[edge[:2] == (row["subject"], row["predicate"]) for edge in row["facts"]] for row in rows]
        matching = torch.tensor(address_matches, dtype=torch.bool, device=device)
        support = torch.where(matching, support, support * .01)
    return model.compile(ids, enabled, support)


def expected_alignment(row, prompt_length, width):
    answer_length = len(text_ids(row["answer"])) + 1
    slots = [-100] * width
    if row["absent"]:
        return slots
    desired = row["subject"], row["predicate"], row["target"]
    fact_index = row["facts"].index(desired)
    position = prompt_length - 1 + len(text_ids(LEAD))
    for role, part in enumerate(desired):
        addresses = [fact_index * 3 * WIDTH + role * WIDTH + index for index in range(len(text_ids(part)))]
        slots[position:position + len(addresses)] = addresses
        position += len(addresses) + 1
    if position >= prompt_length + answer_length:
        raise AssertionError("field alignment lies outside the supervised response")
    return slots


def train(model, dataset, *, mode, steps, seed, device, supervised=False):
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
    loss_total = 0.
    metrics = []
    for step in range(1, steps + 1):
        rows = rng.choices(dataset, k=24)
        prefixes = [prompt(row, mode) for row in rows]
        answers = [[*text_ids(row["answer"]), END] for row in rows]
        tokens = [prefix + target[:-1] for prefix, target in zip(prefixes, answers, strict=True)]
        labels = [[-100] * (len(prefix) - 1) + target for prefix, target in zip(prefixes, answers, strict=True)]
        width = max(map(len, tokens))
        x = torch.tensor([item + [PAD] * (width - len(item)) for item in tokens], device=device)
        y = torch.tensor([item + [-100] * (width - len(item)) for item in labels], device=device)
        memory = compile_batch(model, rows, device, focus=mode == "focused_pointer") if model.knowledge else None
        if supervised:
            hidden, _ = model.encode(x)
            values, alignment, gate = model.logits(hidden, memory, return_alignment=True)
        else:
            values, _ = model(x, memory=memory)
        loss = torch.nn.functional.cross_entropy(values.flatten(0, 1), y.flatten())
        if supervised:
            slots = torch.tensor([expected_alignment(row, len(prefix), width)
                                  for row, prefix in zip(rows, prefixes, strict=True)], device=device)
            copied = slots >= 0
            if copied.any():
                loss += .4 * torch.nn.functional.cross_entropy(alignment[copied], slots[copied])
            answer_positions = y >= 0
            loss += .15 * torch.nn.functional.binary_cross_entropy_with_logits(
                gate[answer_positions], copied[answer_positions].float())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        loss_total += loss.item()
        if step % 100 == 0 or step == steps:
            previous = metrics[-1]["step"] if metrics else 0
            metrics.append({"step": step, "loss": loss_total / (step - previous)})
            print(mode, metrics[-1], flush=True)
            loss_total = 0.
    return metrics


@torch.inference_mode()
def render(model, case, mode, device):
    tokens = torch.tensor([prompt(case, mode)], device=device)
    memory = compile_batch(model, [case], device, focus=mode == "focused_pointer") if model.knowledge else None
    hidden, state = model.encode(tokens, keep_state=True)
    hidden = hidden[:, -1:]
    value = []
    ended = False
    for _ in range(100):
        token = int(model.logits(hidden, memory)[0, -1].argmax())
        if token == END:
            ended = True
            break
        if token >= 3:
            value.append(token - 3)
        hidden, state = model.encode(torch.tensor([[token]], device=device), state=state, keep_state=True)
    return bytes(value).decode(errors="replace"), ended, memory.cache_bytes if memory else 0


def evaluate(model, dataset, mode, device):
    counts = Counter()
    times = []
    variants = []
    max_cache = 0
    for row in dataset:
        start = perf_counter_ns()
        text, ended, cache_bytes = render(model, row, mode, device)
        times.append(perf_counter_ns() - start)
        max_cache = max(max_cache, cache_bytes)
        exact = text == row["answer"] and ended
        marker = f"{row['predicate']} {row['target']}"
        counts.update(questions=1, exact=int(exact), absent=int(row["absent"]), terminated=int(ended),
                      correct_refusals=int(exact and row["absent"]),
                      positive_fact_correct=int(not row["absent"] and marker in text))
        variants.append({"document": row["document"], "output": text, "exact": exact, "ended": ended})
    return {**counts, "latency": quantiles(times), "peak_compiled_bytes": max_cache}, variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2200)
    parser.add_argument("--seed", type=int, default=370163)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--modes", nargs="+", choices=("pointer", "supervised_pointer", "focused_pointer", "prefix"),
                        default=("pointer", "prefix"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    baseline = json.loads(args.baseline.read_bytes())
    documents = load_splits(args.data, baseline["document_counts"], baseline["seed"])
    training, names, train_stats = prepare(documents["train"], args.seed, maximum=6000)
    heldout, _, test_stats = prepare(documents["test"], args.seed + 2, previously_seen=names, maximum=160)
    if len(training) < 50 or len(heldout) < 20:
        raise RuntimeError("too few evidence-backed examples satisfy the frozen filters")
    path = args.output / "heldout.json"
    atomic_json(path, heldout)
    device = torch.device(args.device)
    reports = {}
    predictions = {}
    for mode in args.modes:
        torch.manual_seed(args.seed)
        knowledge = mode != "prefix"
        config = DuplexConfig(vocab=259, width=80 if knowledge else 128, depth=2, heads=4, window=448)
        model = KnowledgeLM(config, WIDTH, knowledge=knowledge, pointer=knowledge).to(device)
        losses = train(model, training, mode=mode, steps=args.steps, seed=args.seed, device=device,
                       supervised=mode in ("supervised_pointer", "focused_pointer"))
        checkpoint = args.output / f"{mode}.pt"
        torch.save({"format": "pbslm.document_knowledge_lm.v1", "config": asdict(config), "mode": mode,
                    "field_width": WIDTH, "state": model.state_dict()}, checkpoint)
        model.eval()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        receipt, rows = evaluate(model, heldout, mode, device)
        predictions[mode] = rows
        reports[mode] = {"parameters": sum(parameter.numel() for parameter in model.parameters()),
                         "checkpoint_sha256": file_sha256(checkpoint), "checkpoint_bytes": checkpoint.stat().st_size,
                         "peak_cuda_inference_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                         "training": losses, **receipt}
        print(mode, receipt, flush=True)
        del model
    traces = args.output / "predictions.json.gz"
    with gzip.GzipFile(filename=str(traces), mode="wb", mtime=0) as archive:
        archive.write(json.dumps(predictions, separators=(",", ":")).encode())
    atomic_json(args.output / "report.json", {"phase": "complete", "train": train_stats, "test": test_stats,
                "case_sha256": file_sha256(path), "predictions_sha256": file_sha256(traces),
                "device": str(device), "seed": args.seed, "steps": args.steps, "result": reports,
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "provenance": capture(("evaluation/train_document_knowledge_lm.py", "models/knowledge_lm.py"))})


if __name__ == "__main__":
    main()
