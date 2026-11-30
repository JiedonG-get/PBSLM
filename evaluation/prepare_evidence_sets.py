"""Build question-level evidence sets from independently audited QA predictions."""

import argparse
from collections import Counter
from contextlib import nullcontext
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import disk_usage

import numpy as np

from evaluation.open_qa_candidate_calibration import FEATURES, candidate_calibration_partition, candidate_features
from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import benchmark_normalizer, exact_match, normalized, query_terms
from training.train_duplex_text import write_json


LIMIT = 40
CONTEXT = re.compile(r"[.!?;]+")
PARTITIONS = ("learn", "validate", "gate", "cert", "test")
EXTENDED_FEATURES = (*FEATURES, "sentence_question_overlap", "answer_in_title", "source_answer_count",
                     "source_score_gap", "verifier_original", "verifier_answer_masked", "verifier_question_removed")


def scope(row):
    identity = normalized(row["question"])
    if row["split"] == "test":
        return None if row["overlaps_declared_fit_questions"] else "test"
    if row["split"] != "calibration":
        raise ValueError("unknown QA split")
    if candidate_calibration_partition(identity) == "cert":
        return "cert"
    bucket = sha256(f"pbslm-evidence-20261129:{identity}".encode()).digest()[0]
    return "validate" if bucket < 36 else "gate" if bucket < 72 else "learn"


def source_groups(candidates):
    # A title or an identical passage body links the supporting articles.
    parents = list(range(len(candidates)))
    known = {}

    def root(index):
        while parents[index] != index:
            index = parents[index]
        return index

    for index, item in enumerate(candidates):
        signals = [("text", " ".join(item["text"].casefold().split()))]
        title = " ".join(item["title"].casefold().split())
        if title:
            signals.append(("title", title))
        for signal in signals:
            prior = known.setdefault(signal, index)
            parents[root(index)] = root(prior)
    return [root(index) for index in range(len(candidates))]


def sentence(item):
    text = item["text"]
    begin, stop = item["offset"]
    left = max((p.end() for p in CONTEXT.finditer(text, 0, begin)), default=0)
    ending = CONTEXT.search(text, stop)
    right = ending.start() if ending is not None else len(text)
    return text[max(left, begin - 160):min(right, stop + 160)]


def records(row, normalize):
    prediction = row["prediction"]
    evidence = [item for item in prediction["evidence"] if normalize(item["answer"])]
    if len(evidence) > LIMIT:
        raise ValueError("frozen candidate count exceeds the evidence format")
    origins = source_groups(evidence)
    answers = {}
    alternatives = {}
    for item, origin in zip(evidence, origins, strict=True):
        answer = answers.setdefault(normalize(item["answer"]), len(answers))
        scores = alternatives.setdefault(origin, {})
        scores[answer] = max(scores.get(answer, -1000.), item["margin"])
    question_terms = set(query_terms(row["question"]))
    stats = []
    pairs = []
    for item, origin, (features, exact) in zip(evidence, origins, candidate_features(
            {**row, "prediction": {**prediction, "evidence": evidence}}, normalize), strict=True):
        answer = answers[normalize(item["answer"])]
        other = max((value for key, value in alternatives[origin].items() if key != answer), default=item["margin"])
        context = sentence(item)
        features[2] = np.log1p(features[2])
        values = [*features, len(question_terms.intersection(query_terms(context))) / max(len(question_terms), 1),
                  float(normalize(item["answer"]) in normalize(item["title"])),
                  len(alternatives[origin]), float(np.clip(item["margin"] - other, -30., 30.))]
        stats.append((answer, origin, exact, values))
        begin, end = item["offset"]
        text = item["text"]
        pairs.append((item, text[max(0, begin - 240):min(len(text), end + 240)],
                      text[max(0, begin - 240):begin] + " [MASK] " + text[end:min(len(text), end + 240)]))
    return stats, pairs


def add_verification(values, verifier, pending):
    from runtime.open_qa_reranker import verifier_prompt
    import torch

    if not pending:
        return
    # Three comparable views. Masking can alter true support, so it is a feature instead of a supervision label.
    prompts = [value for _, question, _, answer, _, _ in pending
               for value in (verifier_prompt(question, answer), verifier_prompt(question, answer), verifier_prompt("", answer))]
    texts = [value for _, _, _, _, window, masked in pending for value in (window, masked, window)]
    with torch.inference_mode():
        encoded = verifier.tokenizer(prompts, texts, padding=True, truncation=True, max_length=160, return_tensors="pt")
        logits = verifier.model(**{key: value.to(verifier.device) for key, value in encoded.items()}).logits
        logits = logits.float().reshape(-1, 3).cpu().numpy()
    for (row_index, _, span_index, _, _, _), row_scores in zip(pending, logits, strict=True):
        values[row_index, span_index, -3:] = row_scores
    pending.clear()


def prepare(args):
    import torch

    torch.set_num_threads(2)
    report_path = args.run / "report.json"
    predictions = args.run / "predictions.jsonl.gz"
    report = json.loads(report_path.read_bytes())
    audit = json.loads((args.run / "independent-audit.json").read_bytes())
    if (not audit["verified"] or not audit["partition_integrity"] or not audit["evidence_span_integrity"]
            or audit["report_sha256"] != file_sha256(report_path)
            or audit["prediction_sha256"] != file_sha256(predictions)):
        raise ValueError("evidence set must match the independently audited prediction file")
    verifier = None
    parameters = 0
    weights_hash = None
    if args.verifier:
        from runtime.open_qa_reranker import PassageReranker

        weights_hash = file_sha256(args.verifier / "model.safetensors")
        receipt = json.loads((args.verifier / "report.json").read_bytes())
        declared = {item["sha256"] for item in report["test_exclusion_hashes"]}
        if (receipt["best_sha256"] != weights_hash or receipt["phase"] not in ("finished", "snapshot")
                or not {receipt["settings"][f"{split}_sha256"] for split in ("training", "validation")} <= declared):
            raise ValueError("verifier source or declared exclusions differ from the audit")
        if receipt.get("phase") == "snapshot" and not receipt["settings"].get("fit_prediction_sha256"):
            raise ValueError("a snapshot must record all archives used for fitting")
        verifier = PassageReranker(args.verifier, device=args.device)
        parameters = verifier.parameters
    if report["neural_parameters"] + parameters >= 100_000_000:
        raise ValueError("reader and verifier exceed the parameter budget")
    args.output.mkdir(parents=True, exist_ok=False)
    normalize = benchmark_normalizer(report["dataset"])
    total = sum(audit["questions"].values()) if isinstance(audit["questions"], dict) else int(audit["questions"])
    features = np.zeros((total, LIMIT, len(EXTENDED_FEATURES)), dtype=np.float32)
    targets = np.zeros((total, LIMIT), dtype=bool)
    answer_ids = np.full((total, LIMIT), -1, dtype=np.int8)
    source_ids = np.full_like(answer_ids, -1)
    groups = np.zeros(total, dtype=np.uint8)
    baseline = np.zeros(total, dtype=bool)
    retrieved = np.zeros(total, dtype=bool)
    identities = {}
    summary = Counter()
    pending = []
    out_index = 0
    with gzip.open(predictions, "rt", encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            split = scope(row)
            if split is None:
                continue
            identity = normalized(row["question"])
            if identities.setdefault(identity, split) != split:
                raise ValueError("normalized question overlap across splits")
            groups[out_index] = PARTITIONS.index(split)
            baseline[out_index] = exact_match(row["prediction"]["answer"], row["aliases"], normalize=normalize)
            retrieved[out_index] = row["retrieval_answer_present"]
            samples, windows = records(row, normalize)
            for index, ((answer, origin, exact, values), (item, window, masked)) in enumerate(zip(samples, windows, strict=True)):
                answer_ids[out_index, index] = answer
                source_ids[out_index, index] = origin
                targets[out_index, index] = exact
                features[out_index, index, :len(values)] = values
                if verifier is not None:
                    pending.append((out_index, row["question"], index, item["answer"], window, masked))
                    if len(pending) >= 48:
                        add_verification(features, verifier, pending)
            summary[split] += 1
            out_index += 1
            if out_index % 1000 == 0:
                print(json.dumps({"dataset": report["dataset"], "questions": out_index, "splits": dict(summary)}), flush=True)
    add_verification(features, verifier, pending)
    if set(summary) != set(PARTITIONS) or disk_usage(args.output).free < 10 * (1 << 30):
        raise ValueError("incomplete partition or insufficient disk headroom")
    path = args.output / "arrays.npz"
    np.savez_compressed(path, features=features[:out_index], targets=targets[:out_index], answers=answer_ids[:out_index],
                        sources=source_ids[:out_index], partitions=groups[:out_index],
                        baseline=baseline[:out_index], retrieved=retrieved[:out_index])
    partition_hashes = {
        name: sha256(json.dumps(sorted(identity for identity, split in identities.items() if split == name),
                                ensure_ascii=False).encode()).hexdigest()
        for name in PARTITIONS
    }
    write_json(args.output / "report.json", {"dataset": report["dataset"], "splits": dict(summary), "feature_names": EXTENDED_FEATURES,
               "question_partitions": partition_hashes,
               "reader_parameters": report["neural_parameters"], "verifier_parameters": parameters, "verifier_sha256": weights_hash,
               "source_prediction_sha256": audit["prediction_sha256"], "arrays_sha256": file_sha256(path),
               "peak_cuda_bytes": torch.cuda.max_memory_allocated() if verifier is not None and args.device == "cuda" else 0,
               "provenance": capture(("evaluation/prepare_evidence_sets.py", "evaluation/open_qa_candidate_calibration.py"))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verifier", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
