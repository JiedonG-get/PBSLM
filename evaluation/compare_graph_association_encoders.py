"""Match text association controls across familiar and withheld wordings."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import AutoModel, AutoTokenizer

from evaluation.learn_mutable_graph_associations import (
    ENTITY, LABELS, VOCABULARY, apply_chain, chain_fixture, examples, infer, train,
)
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check
from models.file_hash import file_sha256
from runtime.mutable_graph import MutableGraph


BGE_SHA256 = "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"
def paired_text(note, head, tail, relation):
    names = {head: "Alice", tail: "Bob"}
    evidence = ENTITY.sub(lambda match: names[match[1]], note)
    claim = f"Alice sends the {relation} to Bob." if tail else f"The {relation} ends at Alice."
    return evidence, claim


class FrozenTextEncoder:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).eval()
        self.vectors = {}

    def matrix(self, rows):
        keys = [row[0] for row in rows]
        unique = list(dict.fromkeys(key for key in keys if key not in self.vectors))
        with torch.inference_mode():
            for first in range(0, len(unique), 32):
                pairs = unique[first:first + 32]
                evidence, claim = zip(*pairs, strict=True)
                inputs = self.tokenizer(list(evidence), list(claim), padding=True, return_tensors="pt")
                pooled = self.model(**inputs).last_hidden_state[:, 0].clone()
                self.vectors.update(zip(pairs, pooled, strict=True))
        return torch.stack([self.vectors[key] for key in keys])

    def predict(self, classifier, rows):
        if not rows:
            return []
        values = self.matrix(rows)
        with torch.inference_mode():
            return classifier(values).argmax(dim=1).tolist()

    def fit(self, seed):
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        train_rows = examples(seed, 0, 1500, featurize=paired_text)
        validation = examples(seed + 1, 1, 450, featurize=paired_text)
        inputs = self.matrix(train_rows)
        targets = torch.tensor([row[3] for row in train_rows], dtype=torch.long)
        classifier = torch.nn.Linear(inputs.shape[1], len(LABELS))
        optimizer = torch.optim.AdamW(classifier.parameters(), lr=.003)
        best = None
        rank = (-1, -1)
        for _ in range(24):
            for batch in torch.randperm(len(targets), generator=generator).split(256):
                logits = classifier(inputs[batch])
                loss = torch.nn.functional.cross_entropy(logits, targets[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            scores = breakdown(validation, self.predict(classifier, validation))
            current = scores["correct"], -scores["false_assertions"]
            if current > rank:
                rank = current
                best = {name: tensor.detach().clone() for name, tensor in classifier.state_dict().items()}
        classifier.load_state_dict(best)
        return classifier, breakdown(validation, self.predict(classifier, validation))


def breakdown(rows, predictions):
    totals = Counter()
    by_label = defaultdict(Counter)
    for row, predicted in zip(rows, predictions, strict=True):
        expected = row[3]
        totals.update(examples=1, correct=int(expected == predicted),
                      emitted_assertions=int(predicted != 0),
                      correct_assertions=int(expected == predicted and expected != 0),
                      false_assertions=int(predicted != 0 and expected != predicted))
        by_label[LABELS[expected]].update(examples=1, correct=int(expected == predicted))
    return {**totals, "by_label": dict(by_label)}


def assess(classifier, predict, featurize, seed, directory):
    options = {} if featurize is None else {"featurize": featurize}
    familiar = examples(seed + 2, 2, 600, template_split=0, **options)
    withheld = examples(seed + 2, 2, 600, **options)
    check(Counter(row[1:] for row in familiar) == Counter(row[1:] for row in withheld),
          "wording controls differ in candidate identities")
    with TemporaryDirectory(dir=directory) as working:
        with MutableGraph(Path(working) / "graph.sqlite") as graph:
            cases = [apply_chain(classifier, graph, case, index, predict=predict, **options)
                     for index, case in enumerate(chain_fixture(seed + 3))]
    check(all(case["cache_reused"] for case in cases), "reasoning failed to materialize the result")
    chains = defaultdict(Counter)
    for case in cases:
        chains[case["kind"]].update(cases=1, correct=int(case["correct"]), answered=int(case["answer"] is not None))
    return {"familiar_wording": breakdown(familiar, predict(classifier, familiar)),
            "withheld_wording": breakdown(withheld, predict(classifier, withheld)), "chains": dict(chains)}, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=(381271, 483389, 716731))
    args = parser.parse_args()
    torch.set_num_threads(2)
    model_files = {path.name: file_sha256(path) for path in args.encoder.iterdir()
                   if path.suffix in (".json", ".safetensors", ".txt") and not path.name.endswith(".transfer.json")}
    check(model_files.get("model.safetensors") == BGE_SHA256, "BGE checkpoint differs from the pinned revision")
    args.output.mkdir(parents=True, exist_ok=False)
    encoder = FrozenTextEncoder(args.encoder)
    reports, cases = {}, {}
    for seed in args.seeds:
        ngram, ngram_validation = train(seed)
        semantic, semantic_validation = encoder.fit(seed)
        lexical, lexical_cases = assess(ngram, infer, None, seed, args.output)
        encoded, encoded_cases = assess(semantic, encoder.predict, paired_text, seed, args.output)
        checkpoint = args.output / f"encoder-head-{seed}.pt"
        torch.save(semantic.state_dict(), checkpoint)
        reports[str(seed)] = {"ngram": {"validation": ngram_validation, **lexical},
                              "encoder": {"validation": semantic_validation, **encoded,
                                          "head_sha256": file_sha256(checkpoint)}}
        cases[str(seed)] = {"ngram": lexical_cases, "encoder": encoded_cases}
    atomic_json(args.output / "cases.json", cases)
    atomic_json(args.output / "report.json", {
        "phase": "complete", "ngram_parameters": VOCABULARY * len(LABELS),
        "encoder_parameters": sum(parameter.numel() for parameter in encoder.model.parameters()),
        "head_parameters": sum(parameter.numel() for parameter in semantic.parameters()),
        "encoder_files_sha256": model_files, "results": reports,
        "cases_sha256": file_sha256(args.output / "cases.json"),
        "provenance": capture(("evaluation/compare_graph_association_encoders.py",
                               "evaluation/learn_mutable_graph_associations.py", "runtime/mutable_graph.py")),
    })


if __name__ == "__main__":
    main()
