"""Retrieve additional passages conditioned on a proposed answer and compare their support."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
from itertools import islice
import json
from pathlib import Path
import re
from shutil import disk_usage
from threading import local
from time import perf_counter

import numpy as np
import torch

from evaluation.prepare_evidence_sets import scope
from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import LexicalKnowledge, benchmark_normalizer, fts_expression, query_terms
from training.train_duplex_text import write_json


WITNESS_FIELDS = ("witnesses_examined", "witness_title_count", "witness_best_question_overlap",
                  "witness_semantic_max", "witness_semantic_mean", "witness_in_competing_passage")
REREAD_FIELDS = ("witness_reread_agreement", "witness_reread_margin", "witness_reread_agreement_best")
WORDS = re.compile(r"[^\W_]+")


def normalize_title(title):
    return " ".join(title.casefold().split())


class WitnessSearch:
    def __init__(self, path):
        self.path = path
        self._workspace = local()
        self.databases = []

    def lookup(self, row, normalize):
        if not hasattr(self._workspace, "knowledge"):
            self._workspace.knowledge = LexicalKnowledge(self.path)
            self.databases.append(self._workspace.knowledge)
        database = self._workspace.knowledge
        question = row["question"]
        evidence = row["prediction"]["evidence"]
        known_titles = {normalize_title(item["title"]) for item in evidence if item["title"]}
        known_texts = {" ".join(item["text"].casefold().split()) for item in evidence}
        # Multiple windows proposing the same surface answer share one lookup.
        answers = {}
        for item in evidence:
            if key := normalize(item["answer"]):
                answers.setdefault(key, item["answer"])
        results = []
        for index, (key, surface) in enumerate(islice(answers.items(), 6)):
            phrase = " ".join(WORDS.findall(surface.casefold()))
            if not phrase or len(phrase) > 100:
                continue
            terms = [value for value in query_terms(question) if value not in phrase.split()]
            if not terms:
                continue
            expression = f'"{phrase}" AND ({fts_expression(terms)})'
            available = database.passages_by_id(database._ranked(expression, 12))
            distinct = set()
            supported = []
            for candidate in available:
                title = normalize_title(candidate["title"])
                text_key = " ".join(candidate["text"].casefold().split())
                if title in known_titles or title in distinct or text_key in known_texts:
                    continue
                matches = list(WORDS.finditer(candidate["text"]))
                phrase_parts = phrase.split()
                lower = [value[0].casefold() for value in matches]
                first = next((j for j in range(len(matches)) if lower[j:j + len(phrase_parts)] == phrase_parts), None)
                if first is None:
                    continue
                start, stop = matches[first].start(), matches[first + len(phrase_parts) - 1].end()
                window = candidate["text"][max(0, start - 240):stop + 240]
                if not any(term in query_terms(window) for term in terms):
                    continue
                distinct.add(title)
                supported.append({**candidate, "text": window, "passage_id": candidate["id"]})
                if len(supported) == 2:
                    break
            results.append((index, key, surface, len(available), supported))
        return results

    def close(self):
        for database in self.databases:
            database.close()


def query_rows(args, receipt):
    path = args.source / "predictions.jsonl.gz"
    if file_sha256(path) != receipt["source_prediction_sha256"]:
        raise ValueError("witness retrieval requires the same frozen candidate stream")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from (row for row in map(json.loads, stream) if scope(row) is not None)


def flush(values, jobs, verifier, stats, reader, normalize):
    from runtime.open_qa_reranker import verifier_prompt

    prepared = []
    for row, question, options in jobs:
        for index, _, answer, examined, contexts in options:
            terms = set(query_terms(question)) - set(query_terms(answer))
            overlaps = [len(terms.intersection(query_terms(context["text"]))) / max(len(terms), 1) for context in contexts]
            values[row, index, :3] = (examined / 12, len(contexts), max(overlaps, default=0.))
            for context in contexts:
                prepared.append((row, index, verifier_prompt(question, answer), context["text"]))
    scores = {}
    for start in range(0, len(prepared), 128):
        batch = prepared[start:start + 128]
        inputs = verifier.tokenizer([item[2] for item in batch], [item[3] for item in batch], padding=True,
                                    truncation=True, max_length=160, return_tensors="pt")
        with torch.inference_mode():
            result = verifier.model(**{key: value.to(verifier.device) for key, value in inputs.items()})
            logits = result.logits.float().flatten().cpu().tolist()
        for (i, answer, _, _), score in zip(batch, logits, strict=True):
            scores.setdefault((i, answer), []).append(score)
    for identity, entries in scores.items():
        values[identity][3:5] = max(entries), sum(entries) / len(entries)
    for row, _, options in jobs:
        use = [(index, {item["passage_id"] for item in passages}) for index, _, _, _, passages in options]
        for index, passages in use:
            competing = set().union(*(value for alternative, value in use if alternative != index))
            values[row, index, 5] = bool(passages & competing)
        stats.update(questions=1, questions_with_witness=any(items for _, items in use),
                     answers_checked=len(use), answers_with_witness=sum(bool(items) for _, items in use))
    if reader is not None:
        for row, question, options in jobs:
            for index, key, _, _, contexts in options:
                prediction = reader.answer(question, contexts, maximum_tokens=192, evidence_limit=len(contexts))
                agreeing = [item["margin"] for item in prediction["evidence"] if normalize(item["answer"]) == key]
                best = prediction["answer"]
                values[row, index, -3:] = (len(agreeing), np.clip(max(agreeing, default=0.), -30., 30.),
                                          best is not None and normalize(best) == key)
                stats.update(answers_confirmed_by_reread=bool(agreeing))
    jobs.clear()


def run(args):
    from runtime.open_qa_reranker import PassageReranker

    torch.set_num_threads(2)
    frozen = json.loads((args.data / "report.json").read_bytes())
    data_path = args.data / "arrays.npz"
    if file_sha256(data_path) != frozen["arrays_sha256"]:
        raise ValueError("candidate array hash differs from its receipt")
    model_hash = file_sha256(args.verifier / "model.safetensors")
    if frozen["verifier_sha256"] != model_hash:
        raise ValueError("candidate scores and witness scores must come from the same verifier")
    names = WITNESS_FIELDS
    reader, reader_hash = None, None
    if args.reader is not None:
        from runtime.open_qa import ExtractiveReader

        reader_hash = file_sha256(args.reader / "model.safetensors")
        source = json.loads((args.source / "report.json").read_bytes())
        if source["reader_files"]["model.safetensors"]["sha256"] != reader_hash:
            raise ValueError("rereading must use the original reader within the parameter budget")
        reader = ExtractiveReader(args.reader, device="cuda")
        names += REREAD_FIELDS
    verifier = PassageReranker(args.verifier, device="cuda")
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    if disk_usage(args.output).free < 10 * (1 << 30):
        raise RuntimeError("witness preprocessing reached the disk reserve")
    with np.load(data_path) as archive:
        arrays = {name: archive[name] for name in archive.files}
    answers = arrays["answers"]
    values = np.zeros((*answers.shape, len(names)), dtype=np.float32)
    stats = Counter()
    search = WitnessSearch(args.knowledge)
    normalize = benchmark_normalizer(frozen["dataset"])
    jobs = []
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = iter(query_rows(args, frozen))
            count = 0
            while batch := list(islice(rows, 64)):
                lookups = pool.map(lambda row: search.lookup(row, normalize), batch)
                for row, options in zip(batch, lookups, strict=True):
                    jobs.append((count, row["question"], options))
                    count += 1
                flush(values, jobs, verifier, stats, reader, normalize)
                if count % 1024 == 0:
                    print(json.dumps({"dataset": frozen["dataset"], "questions": count, **stats}), flush=True)
    finally:
        search.close()
    if count != len(values):
        raise ValueError("witness generator did not visit every audited row")
    witness_features = np.take_along_axis(values, answers.clip(min=0)[..., None], axis=1)
    arrays["features"] = np.concatenate((arrays["features"], witness_features), axis=2)
    path = args.output / "arrays.npz"
    np.savez_compressed(path, **arrays)
    write_json(args.output / "report.json", {**frozen, "arrays_sha256": file_sha256(path),
               "feature_names": [*frozen["feature_names"], *names], "witness_features": list(names),
               "witness_reread_sha256": reader_hash,
               "witness_knowledge_sha256": file_sha256(args.knowledge), "witness_stats": dict(stats),
               "witness_seconds": perf_counter() - started, "witness_peak_cuda_bytes": torch.cuda.max_memory_allocated(),
               "witness_provenance": capture(("evaluation/find_qa_witnesses.py",))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "source", "knowledge", "verifier", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--reader", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    run(args)


if __name__ == "__main__":
    main()
