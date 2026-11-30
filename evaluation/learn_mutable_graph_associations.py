"""Learn a text-to-edge selector and evaluate the compiled graph on unseen chains."""

import argparse
from collections import Counter, defaultdict
from hashlib import blake2b
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

import torch

from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check
from models.file_hash import file_sha256
from runtime.mutable_graph import Edit, MutableGraph


VOCABULARY = 8192
ENTITY = re.compile(r"\[([A-Z][0-9]{7})\]")
WORD = re.compile(r"[a-z]+")
SUPPORT = {
    "dispatch": (
        ("{a} sends its dispatch to {b}", "Dispatch from {a} is received at {b}", "{b} receives dispatch from {a}"),
        ("{a} routes the dispatch through {b}", "The dispatch recipient of {a} is {b}"),
        ("The destination for dispatches leaving {a} is {b}", "{b} is where {a} forwards its dispatch"),
    ),
    "referral": (
        ("{a} sends its referral to {b}", "Referral from {a} is received at {b}", "{b} receives referrals from {a}"),
        ("{a} routes the referral through {b}", "The referral recipient of {a} is {b}"),
        ("The destination for referrals leaving {a} is {b}", "{b} is where {a} forwards its referral"),
    ),
    "transfer": (
        ("{a} sends its transfer to {b}", "Transfer from {a} is received at {b}", "{b} receives transfers from {a}"),
        ("{a} routes the transfer through {b}", "The transfer recipient of {a} is {b}"),
        ("The destination for transfers leaving {a} is {b}", "{b} is where {a} forwards its transfer"),
    ),
    "handover": (
        ("{a} sends its handover to {b}", "Handover from {a} is received at {b}", "{b} receives handovers from {a}"),
        ("{a} routes the handover through {b}", "The handover recipient of {a} is {b}"),
        ("The destination for handovers leaving {a} is {b}", "{b} is where {a} forwards its handover"),
    ),
}
TERMINAL = (
    ("{a} marks the end of the {kind} chain", "The {kind} terminates at {a}"),
    ("The final endpoint of the {kind} is {a}", "No {kind} follows beyond {a}"),
    ("The {kind} finishes at {a}", "{a} is the final {kind} stop"),
)
DISTRACTORS = (
    ("{b} is a backup for the {kind} from {a}", "{a} asked {b} about the {kind}", "{a} does not send the {kind} to {b}"),
    ("{a} considered {b} for the {kind}", "{b} is a possible alternate for the {kind} from {a}"),
    ("For the {kind}, {a} has never sent anything to {b}", "{b} keeps a copy of the {kind} proposed by {a}"),
)
LABELS = ("ignore", "edge", "terminal")
NAMESPACES = ("A", "B", "C")


def features(note, subject, target, relation):
    def marker(match):
        name = match[1]
        if name == subject:
            return " head "
        if name == target:
            return " tail "
        return " otherentity "

    text = ENTITY.sub(marker, note).lower()
    text = re.sub(rf"\b{relation}s?\b", " requestedrelation ", text)
    for alternative in SUPPORT.keys() - {relation}:
        text = re.sub(rf"\b{alternative}s?\b", " otherrelation ", text)
    words = ["start", *WORD.findall(text), "end"]
    tokens = [" ".join(words[first:first + width]) for width in (1, 2, 3) for first in range(len(words) - width + 1)]
    return [int.from_bytes(blake2b(token.encode(), digest_size=8).digest(), "little") % VOCABULARY for token in tokens]


def candidate_rows(note, relation, featurize=features):
    names = tuple(dict.fromkeys(ENTITY.findall(note)))
    if len(names) == 1:
        return [(featurize(note, names[0], None, relation), names[0], None)]
    return [(featurize(note, head, tail, relation), head, tail) for head in names for tail in names if head != tail]


def batch(rows):
    lengths = [len(row[0]) for row in rows]
    offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(dim=0).tolist()[:-1]], dtype=torch.long)
    indices = torch.tensor([item for row in rows for item in row[0]], dtype=torch.long)
    return indices, offsets


def make_note(rng, kind, relation, head, tail, split):
    if kind == 2:
        template = rng.choice(TERMINAL[split])
    elif kind == 1:
        template = rng.choice(SUPPORT[relation][split])
    else:
        template = rng.choice(DISTRACTORS[split])
    return template.format(a=f"[{head}]", b=f"[{tail}]", kind=relation) + "."


def examples(seed, split, count, *, featurize=features, template_split=None):
    rng = random.Random(seed)
    wording_rng = random.Random(seed ^ 88873)
    rows = []
    for index in range(count):
        head = f"{NAMESPACES[split]}{index * 2:07d}"
        tail = f"{NAMESPACES[split]}{index * 2 + 1:07d}"
        relation = rng.choice(list(SUPPORT))
        kind = index % 3
        note = make_note(rng, kind, relation, head, tail, split)
        if template_split is not None:
            note = make_note(wording_rng, kind, relation, head, tail, template_split)
        for requested in (relation, rng.choice(sorted(SUPPORT.keys() - {relation}))):
            for values, candidate, other in candidate_rows(note, requested, featurize):
                label = kind if candidate == head and requested == relation else 0
                rows.append((values, candidate, other, label))
    return rows


def infer(model, rows):
    predicted = []
    with torch.inference_mode():
        for first in range(0, len(rows), 512):
            logits = model(*batch(rows[first:first + 512]))
            predicted.extend(logits.argmax(dim=1).tolist())
    return predicted


def scores(model, rows):
    results = Counter()
    for row, predicted in zip(rows, infer(model, rows), strict=True):
        expected = row[3]
        results.update(examples=1, correct=int(predicted == expected), actual_assertions=int(expected != 0),
                       emitted_assertions=int(predicted != 0), correct_assertions=int(predicted == expected != 0))
    return dict(results)


def train(seed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = torch.nn.EmbeddingBag(VOCABULARY, len(LABELS), mode="sum")
    torch.nn.init.zeros_(model.weight)
    train_rows = examples(seed, 0, 1500)
    validation = examples(seed + 1, 1, 450)
    optim = torch.optim.AdamW(model.parameters(), lr=.02)
    best = None
    best_correct = -1
    for _ in range(16):
        rng.shuffle(train_rows)
        for first in range(0, len(train_rows), 256):
            rows = train_rows[first:first + 256]
            logits = model(*batch(rows))
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor([item[3] for item in rows]))
            optim.zero_grad()
            loss.backward()
            optim.step()
        result = scores(model, validation)
        if result["correct"] > best_correct:
            best = model.weight.detach().clone()
            best_correct = result["correct"]
    with torch.no_grad():
        model.weight.copy_(best)
    return model, scores(model, validation)


def chain_fixture(seed):
    rng = random.Random(seed)
    cases = []
    for index, depth in enumerate((2, 4, 8, 16) * 12):
        relation = list(SUPPORT)[(index // 4) % len(SUPPORT)]
        start = index * 30
        names = [f"D{start + step:07d}" for step in range(depth + 1)]
        variant = ("complete", "complete", "complete", "missing", "cycle", "unrelated")[(index // 4) % 6]
        notes = []
        for step, (head, tail) in enumerate(zip(names, names[1:])):
            requested = relation
            if step == depth // 2:
                if variant == "missing":
                    continue
                if variant == "cycle":
                    tail = names[0]
                if variant == "unrelated":
                    requested = rng.choice(sorted(SUPPORT.keys() - {relation}))
            notes.append(make_note(rng, 1, requested, head, tail, 2))
            notes.append(make_note(rng, 0, relation, head, f"D{start + depth + step + 1:07d}", 2))
        notes.append(make_note(rng, 2, relation, names[-1], None, 2))
        rng.shuffle(notes)
        cases.append({"kind": variant, "depth": depth, "query": relation, "start": names[0],
                      "expected": names[-1] if variant == "complete" else None, "notes": notes})
    return cases


def apply_chain(model, graph, record, index, *, featurize=features, predict=infer):
    relation = record["query"]
    candidates = [item for note in record["notes"] for item in candidate_rows(note, relation, featurize)]
    predicted = predict(model, candidates)
    edges = defaultdict(set)
    for (_, head, tail), label in zip(candidates, predicted, strict=True):
        if label == 1 and tail is not None:
            edges[head, 1].add(tail)
        elif label == 2 and tail is None:
            edges[head, 2].add(head)
    names = {record["start"]}
    for (head, _), tails in edges.items():
        names.add(head)
        names.update(tails)
    names = sorted(names)
    ids = dict(zip(names, graph.entity_ids(names), strict=True))
    if edges:
        graph.apply(f"case-{index}", [Edit(ids[head], kind, ids[tail], "learned-text",
                                         True) for (head, kind), tails in sorted(edges.items()) for tail in sorted(tails)])
    reached = graph.reason(ids[record["start"]], (1,), transitive=True, remember=True)
    with graph.snapshot() as current:
        endpoints = [graph.entity_name(entity) for entity in reached["targets"] if current.row(entity, 2) == (entity,)]
        conflicting = any(len(current.row(entity, 1)) > 1 for entity in [ids[record["start"]], *reached["targets"]])
    endpoint = endpoints[0] if len(endpoints) == 1 and not conflicting and reached["complete"] else None
    hit = graph.reason(ids[record["start"]], (1,), transitive=True)["cache_hit"]
    return {**record, "answer": endpoint, "correct": endpoint == record["expected"], "compiled_rows": len(edges),
            "cache_reused": hit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=(381271, 483389, 716731))
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    all_cases, reports = {}, {}
    for seed in args.seeds:
        model, validation = train(seed)
        result = scores(model, examples(seed + 2, 2, 600))
        with TemporaryDirectory(dir=args.output) as directory:
            with MutableGraph(Path(directory) / "links.sqlite") as graph:
                cases = [apply_chain(model, graph, case, i) for i, case in enumerate(chain_fixture(seed + 3))]
                check(all(case["cache_reused"] for case in cases), "compiled query was not reused")
        checkpoint = args.output / f"linker-{seed}.pt"
        torch.save(model.state_dict(), checkpoint)
        all_cases[str(seed)] = cases
        groups = defaultdict(Counter)
        for case in cases:
            groups[f'{case["kind"]}-{case["depth"]}'].update(cases=1, correct=int(case["correct"]),
                                                           answered=int(case["answer"] is not None))
        reports[str(seed)] = {"validation": validation, "heldout_facts": result, "chains": groups,
                              "checkpoint_sha256": file_sha256(checkpoint), "checkpoint_bytes": checkpoint.stat().st_size}
    atomic_json(args.output / "cases.json", all_cases)
    atomic_json(args.output / "report.json", {"phase": "complete", "parameters": VOCABULARY * len(LABELS),
                "results": reports, "case_sha256": file_sha256(args.output / "cases.json"),
                "provenance": capture(("evaluation/learn_mutable_graph_associations.py", "runtime/mutable_graph.py"))})


if __name__ == "__main__":
    main()
