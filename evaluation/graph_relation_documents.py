"""Train and audit relation proposals against frozen Re-DocRED documents."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
import resource
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import torch

from evaluation.coded_risk import risk_upper
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.file_hash import file_sha256
from models.graph_relation_text import GraphRelationText, Mention, bags, candidates
from runtime.graph_association import PathProgram, association
from runtime.mutable_graph import Edit, MutableGraph


REVISION = "ccfb54f5ddf5836027c87badda10f6dfc56efaac"
DATA_HASHES = {
    "train": "c40a137a1c57f3e2daaf5ebf511eaa1518f9305ffaa3052d46271921a91826f2",
    "dev": "051ee1d057204a5d08ef5502beacdadf191245b5eaf0e29ec2c607cf002c016f",
    "test": "ea673b7ef91e16510d7eb88863d3903e47318dc5653ef361266f27ae3b84723c",
}
THRESHOLDS = (.2, .35, .5, .65, .8, .9, .95, .98, .99)


def title_key(doc):
    return " ".join(doc["title"].casefold().split())


def text_key(doc):
    raw = " ".join(token for sentence in doc["sents"] for token in sentence).casefold().encode()
    return sha256(raw).hexdigest()


def load_splits(root, limit, seed):
    data = {}
    excluded_titles, excluded_texts = set(), set()
    for split in ("test", "dev", "train"):
        file = root / f"{split}.json"
        if file_sha256(file) != DATA_HASHES[split]:
            raise ValueError(f"Re-DocRED hash differs for {split}")
        documents = json.loads(file.read_bytes())
        selected = []
        order = list(range(len(documents)))
        random.Random(f"{seed}:{split}").shuffle(order)
        for index in order:
            document = documents[index]
            title, digest = title_key(document), text_key(document)
            if title in excluded_titles or digest in excluded_texts:
                continue
            excluded_titles.add(title)
            excluded_texts.add(digest)
            selected.append((index, document))
            if len(selected) >= limit[split]:
                break
        data[split] = selected
    return data


def annotations(doc, relations):
    gold = defaultdict(set)
    for label in doc["labels"]:
        relation = int(label["r"][1:])
        if relation in relations:
            gold[label["h"] + 1, relation, label["t"] + 1].update(label["evidence"])
    return dict(gold)


def observations(doc, relations, *, types_only):
    for sentence, (words, mentions) in sentence_mentions(doc):
        for head, tail, features in candidates(words, mentions, types_only=types_only):
            yield sentence, head, tail, features


def sentence_mentions(doc):
    mentions = defaultdict(list)
    for entity, spans in enumerate(doc["vertexSet"], 1):
        for span in spans:
            mentions[span["sent_id"]].append(Mention(entity, *span["pos"], span["type"]))
    return [(sentence, (doc["sents"][sentence], spans)) for sentence, spans in sorted(mentions.items()) if len(spans) >= 2]


def training_rows(docs, relations, *, types_only, seed):
    rng = random.Random(seed)
    rows = []
    for _, doc in docs:
        gold = annotations(doc, relations)
        known = {(head, tail) for head, _, tail in gold}
        labels = defaultdict(set)
        for (head, relation, tail), lines in gold.items():
            for line in lines:
                labels[head, tail, line].add(relation)
        for sentence, head, tail, features in observations(doc, relations, types_only=types_only):
            label = labels.get((head, tail, sentence))
            if label:
                rows.append((features, label))
            elif (head, tail) not in known and rng.random() < .15:
                rows.append((features, ()))
    return rows


def fit(rows, relations, *, types_only, seed, epochs):
    torch.manual_seed(seed)
    model = GraphRelationText(relations, types_only=types_only)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = random.Random(seed)
    order = list(range(len(rows)))
    relation_columns = {value: index for index, value in enumerate(relations)}
    labels = torch.zeros((len(rows), len(relations)))
    for row, (_, values) in enumerate(rows):
        for relation in values:
            labels[row, relation_columns[relation]] = 1
    losses = []
    for _ in range(epochs):
        rng.shuffle(order)
        total = 0.
        for first in range(0, len(order), 256):
            indices = order[first:first + 256]
            inputs = bags([rows[index][0] for index in indices])
            logits = model(*inputs)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        losses.append(total / len(rows))
    return model.eval(), losses


def score_document(model, doc):
    rows = list(observations(doc, model.relations, types_only=model.types_only))
    entries = {}
    for (sentence, head, tail, _), values in zip(rows, model.probabilities([row[3] for row in rows]).tolist(), strict=True):
        for relation, score in zip(model.relations, values, strict=True):
            edge = head, relation, tail
            if edge not in entries or entries[edge][0] < score:
                entries[edge] = score, sentence
    return entries


def measure_edges(scored, threshold):
    counts = Counter()
    for gold, predictions in scored:
        accepted = {edge: line for edge, (score, line) in predictions.items() if score >= threshold}
        matched = gold.keys() & accepted.keys()
        counts.update(gold=len(gold), emitted=len(accepted), matched=len(matched),
                      supported=sum(accepted[edge] in gold[edge] for edge in matched))
    precision = counts["matched"] / max(1, counts["emitted"])
    recall = counts["matched"] / max(1, counts["gold"])
    return {**counts, "precision": precision, "recall": recall, "f1": 2 * precision * recall / max(1e-9, precision + recall)}


def observed_paths(gold, length, *, evidence=False):
    outgoing = defaultdict(list)
    for edge, lines in gold.items():
        if not evidence or lines:
            outgoing[edge[0]].append(edge)
    paths = [(edge,) for edges in outgoing.values() for edge in edges]
    for _ in range(1, length):
        paths = [(*path, edge) for path in paths for edge in outgoing[path[-1][-1]]
                 if edge[-1] not in {part[0] for part in path}]
    return paths


def choose_chain(gold, relation_set, seed, index, length):
    adjacency = defaultdict(set)
    for (head, relation, tail), _ in gold.items():
        adjacency[head, relation].add(tail)

    def endpoints(start, path):
        current = {start}
        for relation in path:
            current = {tail for head in current for tail in adjacency[head, relation]}
        return current

    possible = []
    for edges in observed_paths(gold, length, evidence=True):
        start = edges[0][0]
        end = edges[-1][-1]
        path = tuple(edge[1] for edge in edges)
        if len(set(path)) < 2 or len(set().union(*(gold[edge] for edge in edges))) < 2 or endpoints(start, path) != {end}:
            continue
        bad = next(((*path[:-1], other) for other in relation_set
                    if other != path[-1] and not endpoints(start, (*path[:-1], other))), None)
        if bad is not None:
            possible.append((start, path, end, bad))
    if possible:
        possible = sorted(set(possible))
        return random.Random(f"{seed}:{index}:{length}").choice(possible)
    return None


def assess_chains(root, scored, docs, relations, threshold, seed):
    counts = Counter()
    audits = []
    write_times, read_times = [], []
    with MutableGraph(root / "chains.sqlite") as graph:
        for (index, _), (gold, raw) in zip(docs, scored, strict=True):
            links = {edge: line for edge, (score, line) in raw.items() if score >= threshold}
            chosen = choose_chain(gold, relations, seed, index, 3) or choose_chain(gold, relations, seed, index, 2)
            if chosen is None:
                continue
            start, relations_path, target, control = chosen
            base = (index + 1) * (1 << 14)
            start_time = perf_counter_ns()
            if links:
                graph.apply(f"document-{index}", [
                    Edit(base + head, relation, base + tail, f"redocred/{index}#{line}", True)
                    for (head, relation, tail), line in sorted(links.items())
                ])
            write_times.append(perf_counter_ns() - start_time)
            started = perf_counter_ns()
            answers = [association(graph, base + start, (PathProgram(path),)) for path in (relations_path, control)]
            read_times.append((perf_counter_ns() - started) // 2)
            for answer, expected in zip(answers, (target, None), strict=True):
                output = answer["target"] - base if answer["target"] is not None else None
                evidence = []
                for alternative in answer["alternatives"]:
                    if answer["status"] == "answered":
                        for proof in alternative["proofs"]:
                            for step in proof:
                                head, relation, tail = step["edge"]
                                evidence.append(((head - base, relation, tail - base), int(step["sources"][0].rsplit("#", 1)[1])))
                chain_ok = (output == expected and expected is not None and len(evidence) == len(relations_path)
                            and all(sentence in gold.get(edge, ()) for edge, sentence in evidence))
                counts.update(queries=1, positives=int(expected is not None), answered=int(output is not None),
                              correct=int(output is not None and output == expected), complete_evidence=int(chain_ok),
                              false_answers=int(output is not None and output != expected))
                audits.append({"index": index, "start": start, "relation_path": relations_path if expected is not None else control,
                               "expected": expected, "prediction": output, "status": answer["status"], "version": answer["version"],
                               "evidence": evidence, "complete_evidence": chain_ok})
    results = {**counts, "coverage": counts["answered"] / max(counts["queries"], 1),
               "answered_error": counts["false_answers"] / counts["answered"] if counts["answered"] else None,
               "knowledge_bytes": (root / "chains.sqlite").stat().st_size,
               "write_latency": quantiles(write_times) if write_times else {},
               "path_latency": quantiles(read_times) if read_times else {}}
    return results, audits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=901707)
    parser.add_argument("--train-documents", type=int, default=600)
    parser.add_argument("--dev-documents", type=int, default=250)
    parser.add_argument("--test-documents", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if min(args.train_documents, args.dev_documents, args.test_documents, args.epochs) < 1:
        parser.error("document counts and epochs must be positive")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    sizes = {"train": args.train_documents, "dev": args.dev_documents, "test": args.test_documents}
    selected = load_splits(args.data, sizes, args.seed)
    counts = Counter(int(label["r"][1:]) for _, doc in selected["train"] for label in doc["labels"])
    relations = tuple(key for key, _ in counts.most_common(16))
    results, partitions = {}, {name: [index for index, _ in docs] for name, docs in selected.items()}
    atomic_json(args.output / "partitions.json", partitions)
    for name, types_only in (("types_only", True), ("context", False)):
        rows = training_rows(selected["train"], relations, types_only=types_only, seed=args.seed)
        model, losses = fit(rows, relations, types_only=types_only, seed=args.seed, epochs=args.epochs)
        print(name, "trained", len(rows), "last_loss", round(losses[-1], 4), flush=True)
        scored = {}
        timings = []
        for split in ("dev", "test"):
            scored[split] = []
            for _, doc in selected[split]:
                started = perf_counter_ns()
                scored[split].append((annotations(doc, relations), score_document(model, doc)))
                if split == "test":
                    timings.append(perf_counter_ns() - started)
        development = {value: measure_edges(scored["dev"], value) for value in THRESHOLDS}
        threshold = max(development, key=lambda value: (development[value]["f1"], value))
        strict_threshold = max(THRESHOLDS)
        with TemporaryDirectory(dir=args.output) as folder:
            chains, audits = assess_chains(Path(folder), scored["test"], selected["test"], relations, threshold, args.seed)
            # Questions are paired by document. Use the marginal positive control for an exact binomial report.
            positive_answered = [row for row in audits if row["expected"] is not None and row["prediction"] is not None]
            chains["positive_wrong_upper_95"] = risk_upper(
                sum(row["prediction"] != row["expected"] for row in positive_answered), len(positive_answered), .05)
        weights = args.output / f"{name}.pt"
        torch.save(model.checkpoint(threshold), weights)
        with gzip.GzipFile(filename=str(args.output / f"{name}-chains.json.gz"), mode="wb", mtime=0) as output:
            output.write(json.dumps(audits, separators=(",", ":")).encode())
        results[name] = {"parameters": sum(parameter.numel() for parameter in model.parameters()),
                         "weights_bytes": weights.stat().st_size, "weights_sha256": file_sha256(weights),
                         "fit_pairs": len(rows), "epoch_losses": losses, "threshold": threshold,
                         "development": development, "heldout_edges": measure_edges(scored["test"], threshold),
                         "heldout_edges_at_099": measure_edges(scored["test"], strict_threshold),
                         "chains": chains, "propose_latency_per_document": quantiles(timings)}
        print(name, "edge_f1", round(results[name]["heldout_edges"]["f1"], 4), "chains", chains, flush=True)
    atomic_json(args.output / "report.json", {
        "phase": "complete", "revision": REVISION, "input_sha256": DATA_HASHES, "seed": args.seed,
        "relations": relations, "document_counts": {name: len(indices) for name, indices in partitions.items()},
        "partitions_sha256": file_sha256(args.output / "partitions.json"), "results": results,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, "inference_device": "cpu",
        "provenance": capture(("evaluation/graph_relation_documents.py", "models/graph_relation_text.py",
                               "runtime/graph_association.py", "runtime/mutable_graph.py")),
    })


if __name__ == "__main__":
    main()
