"""Learn next-token language and fact selection with a sequential field copy action."""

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
from evaluation.train_document_knowledge_lm import END, LEAD, PAD, WIDTH, compile_batch, prepare, prompt, text_ids
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.duplex_lm import DuplexConfig
from models.file_hash import file_sha256
from models.knowledge_lm import KnowledgeLM
from runtime.knowledge_lm import FIELD_ACTIONS, FIRST_FIELD_ACTION


QUESTION_FORMS = (
    "What is the object in the record where {subject} {predicate} something?\n",
    "Please name the entity that {subject} {predicate}.\n",
    "In the available records, what does {subject} link to through the relation '{predicate}'?\n",
    "Could you tell me which answer is supported when the subject is {subject} and the relation means {predicate}?\n",
)


def question(case, form=None):
    if form is None:
        return prompt(case, "pointer")
    text = QUESTION_FORMS[form].format(subject=case["subject"], predicate=case["predicate"])
    return [1, *text_ids(text)]


def targets(row):
    addresses = None
    if row["absent"]:
        tokens = [*text_ids(row["answer"]), END]
    else:
        desired = row["subject"], row["predicate"], row["target"]
        addresses = row["facts"].index(desired)
        space, = text_ids(" ")
        dot, = text_ids(".")
        tokens = [*text_ids(LEAD), FIELD_ACTIONS[0], space, FIELD_ACTIONS[1], space, FIELD_ACTIONS[2], dot, END]
    return tokens, addresses


def batch(rows, device, forms):
    prefixes = [question(case, form) for case, form in zip(rows, forms, strict=True)]
    answers = [targets(case) for case in rows]
    tokens = [left + right[:-1] for left, (right, _) in zip(prefixes, answers, strict=True)]
    maximum = max(map(len, tokens))
    inputs = torch.tensor([row + [PAD] * (maximum - len(row)) for row in tokens], device=device)
    labels, facts = [], []
    for prefix, (expected, address) in zip(prefixes, answers, strict=True):
        offset = len(prefix) - 1
        padding = maximum - offset - len(expected)
        labels.append([-100] * offset + expected + [-100] * padding)
        facts.append([-100] * offset + [address if token in FIELD_ACTIONS else -100 for token in expected] + [-100] * padding)
    return inputs, torch.tensor(labels, device=device), torch.tensor(facts, device=device)


def train(model, dataset, device, *, steps, seed, focus, natural=False):
    rng = random.Random(seed)
    wording = random.Random(seed + 1981)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
    training = []
    recent = 0.
    for step in range(1, steps + 1):
        rows = rng.choices(dataset, k=24)
        forms = [wording.randrange(3) if natural else None for _ in rows]
        x, y, selected = batch(rows, device, forms)
        kv = compile_batch(model, rows, device, focus=focus)
        hidden, _ = model.encode(x)
        logits, attention = model.logits(hidden, kv, return_attention=True)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
        action = selected >= 0
        if action.any():
            loss += .5 * torch.nn.functional.cross_entropy(attention[action], selected[action])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        recent += loss.item()
        if step % 100 == 0 or step == steps:
            start = training[-1]["step"] if training else 0
            training.append({"step": step, "loss": recent / (step - start)})
            print(training[-1], flush=True)
            recent = 0.
    return training


@torch.inference_mode()
def generate(model, case, device, *, focus, form=None):
    memory = compile_batch(model, [case], device, focus=focus)
    hidden, state = model.encode(torch.tensor([question(case, form)], device=device), keep_state=True)
    emitted = bytearray()
    witnessed = []
    for _ in range(100):
        logits, scores = model.logits(hidden[:, -1:], memory, return_attention=True)
        token = int(logits[0, -1].argmax())
        if token == END:
            return emitted.decode(errors="replace"), True, witnessed, memory.cache_bytes
        if token in FIELD_ACTIONS:
            address = int(scores[0, -1].argmax())
            if address < len(case["facts"]) and case["active"][address]:
                part = token - FIRST_FIELD_ACTION
                emitted.extend(case["facts"][address][part].encode())
                witnessed.append((address, part))
        elif token >= 3:
            emitted.append(token - 3)
        hidden, state = model.encode(torch.tensor([[token]], device=device), state=state, keep_state=True)
    return emitted.decode(errors="replace"), False, witnessed, memory.cache_bytes


def evaluate(model, cases, device, focus, form=None):
    counts, traces, times = Counter(), [], []
    cache_bytes = 0
    for row in cases:
        started = perf_counter_ns()
        sentence, ended, evidence, size = generate(model, row, device, focus=focus, form=form)
        times.append(perf_counter_ns() - started)
        _, gold = targets(row)
        proof = [(gold, role) for role in range(3)]
        exact = sentence == row["answer"] and ended
        counts.update(cases=1, exact=exact, correct_refusals=exact and row["absent"], absent=row["absent"],
                      ordered_witness=not row["absent"] and evidence == proof,
                      unsupported_fact=row["absent"] and bool(evidence), terminated=ended)
        traces.append({"document": row["document"], "sentence": sentence, "expected": row["answer"], "witness": evidence,
                       "evidence_sentences": [row["evidence"][index] for index, _ in evidence]})
        cache_bytes = max(cache_bytes, size)
    return {**counts, "compiled_cache_bytes": cache_bytes, "generation_latency": quantiles(times)}, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2200)
    parser.add_argument("--seed", type=int, default=370163)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--focus", action="store_true")
    parser.add_argument("--natural-questions", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("use a positive step count")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    baseline = json.loads(args.baseline.read_bytes())
    docs = load_splits(args.data, baseline["document_counts"], baseline["seed"])
    training, names, train_stats = prepare(docs["train"], args.seed, maximum=6000)
    heldout, _, test_stats = prepare(docs["test"], args.seed + 2, previously_seen=names, maximum=160)
    path = args.output / "heldout.json"
    atomic_json(path, heldout)
    device = torch.device(args.device)
    config = DuplexConfig(vocab=262, width=80, depth=2, heads=4, window=448)
    model = KnowledgeLM(config, WIDTH).to(device)
    losses = train(model, training, device, steps=args.steps, seed=args.seed, focus=args.focus,
                   natural=args.natural_questions)
    checkpoint = args.output / "field-actions.pt"
    torch.save({"format": "pbslm.knowledge_lm_field_actions.v1", "config": asdict(config), "field_width": WIDTH,
                "focus": args.focus, "state": model.state_dict()}, checkpoint)
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    receipt, traces = evaluate(model, heldout, device, args.focus, form=0 if args.natural_questions else None)
    matched = None
    if args.natural_questions:
        matched, alternate = evaluate(model, heldout, device, args.focus, form=3)
        traces = {"training_wording": traces, "heldout_wording": alternate}
    predictions = args.output / "predictions.json.gz"
    with gzip.GzipFile(filename=str(predictions), mode="wb", mtime=0) as stream:
        stream.write(json.dumps(traces, separators=(",", ":")).encode())
    atomic_json(args.output / "report.json", {"phase": "complete", "focus": args.focus, "steps": args.steps,
                "seed": args.seed, "train": train_stats, "test": test_stats, "case_sha256": file_sha256(path),
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                "weights_sha256": file_sha256(checkpoint), "weights_bytes": checkpoint.stat().st_size,
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "peak_cuda_inference_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                "losses": losses, "result": receipt, "heldout_wording": matched,
                "natural_questions": args.natural_questions, "prediction_sha256": file_sha256(predictions),
                "provenance": capture(("evaluation/knowledge_lm_field_actions.py", "models/knowledge_lm.py"))})


if __name__ == "__main__":
    main()
