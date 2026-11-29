"""Audit concept merge decisions on held-out Chinese contexts."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
from zipfile import ZipFile

import torch

from evaluation.concept_wic import CUTS, Example, evaluate, fit, lexical, paired
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from models.concept_context_encoder import BGE_CHINESE_WEIGHTS, ConceptContextEncoder
from models.file_hash import file_sha256
from runtime.concept_memory import TOKEN


INPUT_HASH = "595008e12a88c701850ddd0ca1e42d2a3385d51a6bac451f358f2d770b0ce6e0"
GOLD_HASH = "e94a0acbf035610c86efa327dcf156159159e2c37627e78b64098a7242f11e62"


def marked(sentence, start, end):
    if not 0 <= start < end <= len(sentence):
        raise ValueError("Chinese target range is invalid")
    before = TOKEN.findall(sentence[:start])
    after = TOKEN.findall(sentence[end:])
    return tuple((*before, sentence[start:end], *after)), len(before)


def load(data_file, gold_file):
    data = {}
    if file_sha256(data_file) != INPUT_HASH or file_sha256(gold_file) != GOLD_HASH:
        raise ValueError("use the pinned Chinese benchmark files")
    with ZipFile(data_file) as corpus, ZipFile(gold_file) as test:
        for part, folder in (("dev", "dev"), ("test", "test")):
            name = f"{part}.zh-zh"
            members = f"MCL-WiC/{folder}/multilingual/{name}"
            rows = json.loads(corpus.read(members + ".data").decode("utf-8-sig"))
            raw_gold = corpus.read(members + ".gold") if part == "dev" else test.read(name + ".gold")
            labels = {row["id"]: row["tag"] == "T" for row in json.loads(raw_gold.decode("utf-8-sig"))}
            data[part] = []
            for row in rows:
                x = marked(row["sentence1"], int(row["start1"]), int(row["end1"]))
                y = marked(row["sentence2"], int(row["start2"]), int(row["end2"]))
                data[part].append((row["id"], Example(row["lemma"], row["pos"], x, y, labels[row["id"]])))
    return data


def split(raw):
    ids = {fold: [] for fold in ("train", "dev", "test")}
    groups = {fold: [] for fold in ids}
    for source, rows in raw.items():
        for identifier, example in rows:
            fold = source
            if source == "dev" and sha256(example.word.encode()).digest()[0] < 177:
                fold = "train"
            groups[fold].append(example)
            ids[fold].append(identifier)
    return groups, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    data, ids = split(load(args.data, args.gold))
    encoder = ConceptContextEncoder(args.encoder, args.device, expected_weights=BGE_CHINESE_WEIGHTS)
    if encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(encoder.device)
    prediction_rows = {"surface": {k: [1.] * len(v) for k, v in data.items()},
                       "lexical": {k: [lexical(ex) for ex in v] for k, v in data.items()}}
    results = {key: evaluate(data, scores, grid=(0., .01, .025, .05, .1, .2, .3, .5, .7))
               for key, scores in prediction_rows.items()}
    for label, masked in (("visible", False), ("masked", True)):
        values, cosine = {}, {}
        for part, examples in data.items():
            values[part], cosine[part] = paired(encoder, examples, mask_target=masked)
        model = fit(values["train"], data["train"], values["dev"], data["dev"], 413659)
        with torch.inference_mode():
            predicted = {part: model(matrix).sigmoid().tolist() for part, matrix in values.items()}
        results[label + "_cosine"] = evaluate(data, cosine, grid=tuple(i / 20 for i in range(8, 20)))
        results[label + "_learned"] = evaluate(data, predicted, grid=CUTS)
        prediction_rows[label + "_cosine"] = cosine
        prediction_rows[label + "_learned"] = predicted
        print(label, results[label + "_learned"]["heldout"], flush=True)
    path = args.output / "predictions.json.gz"
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as stream:
        stream.write(json.dumps({"ids": ids, "scores": prediction_rows}, separators=(",", ":")).encode())
    atomic_json(args.output / "report.json", {
        "phase": "complete", "data_sha256": INPUT_HASH, "gold_sha256": GOLD_HASH,
        "encoder_sha256": BGE_CHINESE_WEIGHTS, "predictions_sha256": file_sha256(path),
        "governance": "lemma hash-split original development for fitting and thresholds; untouched official zh-zh test",
        "partitions": {name: len(rows) for name, rows in data.items()}, "results": results,
        "encoder_parameters": sum(parameter.numel() for parameter in encoder.model.parameters()),
        "head_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(encoder.device) if encoder.device.type == "cuda" else 0,
        "provenance": capture(("evaluation/concept_chinese_wic.py", "models/concept_context_encoder.py")),
    })


if __name__ == "__main__":
    main()
