"""Compare learned and lexical evidence on frozen NQ and TriviaQA questions."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from math import log1p
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.abstract_reader_direct import partitions
from evaluation.cache_abstract_reader_evidence import signature
from evaluation.dense_memory_index import DenseEncoder, DenseIndex
from evaluation.open_qa_cache import RetrievalCache
from evaluation.open_qa_candidate_calibration import candidate_features, fit_question_ranking, predict
from evaluation.open_qa_evidence_calibration import fit, study
from evaluation.provenance import capture
from evaluation.learn_dense_query_adapter import QueryAdapter
from evaluation.quantize_dense_memory_index import QuantizedDenseIndex
from models.file_hash import file_sha256
from runtime.open_qa import ExtractiveReader, LexicalKnowledge, benchmark_normalizer, exact_match
from training.train_duplex_text import write_json


LIMIT = 10
SETTINGS = ("bm25", "dense", "mixed")


def merge(lexical, dense):
    votes = defaultdict(float)
    for passages in (lexical, dense):
        for index, row in enumerate(passages, 1):
            votes[row["id"]] += 1 / (20 + index)
    by_id = {row["id"]: row for row in [*lexical, *dense]}
    return [by_id[key] for key in sorted(votes, key=lambda key: (-votes[key], key))[:LIMIT]]


def choose(evidence, passages, normalize):
    available = {row["id"]: index for index, row in enumerate(passages, 1)}
    labels, sources = {}, defaultdict(set)
    for row in evidence:
        if row["passage_id"] not in available or not (name := normalize(row["answer"])):
            continue
        position = available[row["passage_id"]]
        score = row["margin"] - .4 * log1p(position - 1)
        if name not in labels or score > labels[name][0]:
            labels[name] = score, position, row["answer"], row["margin"]
        sources[name].add(row["title"].casefold())
    if not labels:
        return None, [0.] * 6
    ranked = sorted(labels, key=lambda key: labels[key][0] + .4 * log1p(len(sources[key]) - 1), reverse=True)
    best = ranked[0]
    score, position, answer, margin = labels[best]
    gap = score - labels[ranked[1]][0] if len(ranked) > 1 else 0.
    return answer, [score, gap, margin, log1p(position), log1p(len(sources[best])), log1p(len(answer.split()))]


def ranking_rows(row, evidence, groups, baseline, normalize):
    lexical = {item["id"]: position for position, item in enumerate(groups["bm25"], 1)}
    dense = {item["id"]: position for position, item in enumerate(groups["dense"], 1)}
    mixed = {item["id"]: position for position, item in enumerate(groups["mixed"], 1)}
    filtered = [item for item in evidence if normalize(item["answer"])]
    wrapped = {**row, "prediction": {"answer": baseline, "evidence": filtered}}
    features = list(candidate_features(wrapped, normalize))
    for option, (values, _) in zip(filtered, features, strict=True):
        identifier = option["passage_id"]
        values.extend(1 / ranks[identifier] if identifier in ranks else 0. for ranks in (lexical, dense, mixed))
    return features, exact_match(baseline, row["aliases"], normalize=normalize), baseline is not None


def measure_ranker(splits):
    flat = [values for candidates, _, _ in splits["fit"] for values, _ in candidates]
    if not flat:
        raise ValueError("ranking requires candidates in the fit split")
    mean = np.asarray(flat).mean(axis=0)
    scale = np.asarray(flat).std(axis=0).clip(min=1e-6)
    model = fit_question_ranking(splits["fit"], mean, scale)

    @torch.no_grad()
    def rank(values):
        return model(torch.tensor((values - mean) / scale, dtype=torch.float32)).numpy().ravel()

    results = {name: predict(rows, rank) for name, rows in splits.items()}
    train, cert, test = (results[name] for name in ("fit", "cert", "test"))
    return {"counts": {name: result[3] for name, result in results.items()},
            "parameters": sum(item.numel() for item in model.parameters()),
            "risk": study(train[0][train[2]], cert[0], test[0], cert[1:3], test[1:3])}


def evaluate_group(rows, knowledge, cache, encoder, index, reader, normalize, name, learn_ranking=False, adapter=None):
    results = {setting: (Counter(), []) for setting in SETTINGS}
    training_rows = []
    for first in range(0, len(rows), 64):
        batch = rows[first:first + 64]
        queries = encoder.encode([row["question"] for row in batch], query=True, maximum=72)
        if adapter is not None:
            with torch.inference_mode():
                queries = adapter(queries)
        ids, scores = index.search(queries, 20)
        for row, dense_ids, dense_scores in zip(batch, ids, scores, strict=True):
            question = row["question"]
            lexical = cache.lookup(knowledge, question)
            if lexical is None:
                raise ValueError("frozen BM25 cache is incomplete")
            dense = knowledge.passages_by_id(zip(dense_ids.tolist(), dense_scores.tolist(), strict=True))
            groups = {"bm25": lexical[:LIMIT], "dense": dense[:LIMIT], "mixed": merge(lexical, dense)}
            all_rows = list({p["id"]: p for available in groups.values() for p in available}.values())
            evidence = reader.answer(question, all_rows, maximum_tokens=256, evidence_limit=2 * len(all_rows),
                                     spans_per_passage=2)["evidence"]
            aliases = {" " + label + " " for item in row["aliases"] if (label := normalize(item))}
            for setting, passages in groups.items():
                counts, records = results[setting]
                answer, features = choose(evidence, passages, normalize)
                answerable = any(any(s in f" {text} " for s in aliases) for text in (normalize(p["text"]) for p in passages))
                correct = exact_match(answer, row["aliases"], normalize=normalize)
                counts.update(questions=1, retrieval_recall=answerable, exact=correct, answered=answer is not None)
                records.append((features, correct, answer is not None))
                if setting == "mixed" and learn_ranking:
                    training_rows.append(ranking_rows(row, evidence, groups, answer, normalize))
        if first % 512 == 0 or first + len(batch) == len(rows):
            print(json.dumps({"split": name, "completed": first + len(batch), "total": len(rows),
                              "counts": {label: counts for label, (counts, _) in results.items()}}), flush=True)
    return results, training_rows


def scores(records):
    values, correct, eligible = zip(*records, strict=True)
    return np.asarray(values), np.asarray(correct), np.asarray(eligible)


def load_query_adapter(path, reference, audit, encoder, encoder_hash, index):
    receipt = json.loads((path / "report.json").read_bytes())
    expected = (reference["dataset"], audit["prediction_sha256"], encoder_hash, file_sha256(index.path / "report.json"))
    observed = (receipt["dataset"], receipt["frozen_questions_sha256"], receipt["encoder_sha256"], receipt["index_sha256"])
    weights = path / "adapter.pt"
    if observed != expected or receipt["adapter_sha256"] != file_sha256(weights):
        raise ValueError("query adapter belongs to different fitted data or index")
    adapter = QueryAdapter(encoder.width, 48).to(index.device)
    adapter.load_state_dict(torch.load(weights, map_location=index.device, weights_only=True)["model"])
    return adapter.eval(), receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("questions", "knowledge", "lexical-cache", "encoder", "index", "reader", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--calibration-preview", type=int)
    parser.add_argument("--learn-ranking", action="store_true")
    parser.add_argument("--query-adapter", type=Path)
    parser.add_argument("--distillation-receipt", type=Path)
    args = parser.parse_args()
    if args.calibration_preview is not None and args.calibration_preview < 1:
        parser.error("preview count must be positive")
    torch.set_num_threads(2)
    began = perf_counter()
    reference, audit, shared = partitions(args.questions)
    retrieval = signature(args.knowledge)
    encoder_hash = file_sha256(args.encoder / "model.safetensors")
    reader_hash = file_sha256(args.reader / "model.safetensors")
    distillation = json.loads(args.distillation_receipt.read_bytes()) if args.distillation_receipt else None
    if distillation and (distillation["phase"] != "finished" or distillation["student_sha256"] != encoder_hash):
        raise ValueError("query encoder differs from its distillation receipt")
    index_encoder_hash = distillation["teacher_sha256"] if distillation else encoder_hash
    encoder = DenseEncoder(args.encoder, args.device)
    index_report = json.loads((args.index / "report.json").read_bytes())
    index_type = QuantizedDenseIndex if index_report.get("layout") == "product_quantization" else DenseIndex
    index = index_type(args.index, retrieval["knowledge_sha256"], index_encoder_hash, args.device)
    reader = ExtractiveReader(args.reader, device=args.device)
    adapter, adapter_receipt = (load_query_adapter(args.query_adapter, reference, audit, encoder, encoder_hash, index)
                                if args.query_adapter else (None, None))
    adapter_parameters = 0 if adapter is None else sum(item.numel() for item in adapter.parameters())
    normalize = benchmark_normalizer(reference["dataset"])
    groups = ("fit",) if args.calibration_preview else ("fit", "cert", "test")
    with (closing(LexicalKnowledge(args.knowledge)) as knowledge,
          closing(RetrievalCache(args.lexical_cache, retrieval)) as lexical):
        evaluated = {name: evaluate_group(shared[name][:args.calibration_preview], knowledge, lexical, encoder, index,
                                          reader, normalize, name, args.learn_ranking, adapter) for name in groups}
    results = {}
    for setting in SETTINGS:
        reports = {name: evaluated[name][0][setting][0] for name in groups}
        if not args.calibration_preview:
            fitting, cert, test = (scores(evaluated[name][0][setting][1]) for name in groups)
            scale = fitting[2]
            mean, deviation, weights = fit(fitting[0][scale], fitting[1][scale])

            def gate(matrix):
                return weights[0] + ((matrix - mean) / deviation) @ weights[1:]

            reports["risk"] = study(gate(fitting[0][scale]), gate(cert[0]), gate(test[0]), cert[1:], test[1:])
        results[setting] = reports
    if args.learn_ranking and not args.calibration_preview:
        results["fitted_candidate_ranker"] = measure_ranker({name: evaluated[name][1] for name in groups})
    ranker_parameters = results.get("fitted_candidate_ranker", {}).get("parameters", 0)
    total_parameters = encoder.parameters + reader.parameters + adapter_parameters + 7 * len(SETTINGS) + ranker_parameters
    if total_parameters >= 100_000_000:
        raise ValueError("experiment exceeds the agreed parameter budget")
    write_json(args.output, {"phase": "finished", "dataset": reference["dataset"],
               "stage": "calibration_preview" if args.calibration_preview else "heldout",
               "question_audit_sha256": audit["prediction_sha256"], "knowledge_sha256": retrieval["knowledge_sha256"],
               "encoder_sha256": encoder_hash, "reader_sha256": reader_hash, "evidence_limit": LIMIT,
               "index_encoder_sha256": index_encoder_hash, "distillation": distillation,
               "reader_parameters": reader.parameters, "encoder_parameters": encoder.parameters,
               "total_parameters": total_parameters, "query_adapter": adapter_receipt,
               "peak_gpu_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
               "index": index.meta, "seconds": perf_counter() - began, "results": results,
               "provenance": capture(("evaluation/eval_dense_memory_qa.py", "evaluation/dense_memory_index.py", "runtime/open_qa.py"))})


if __name__ == "__main__":
    main()
