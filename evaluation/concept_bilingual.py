"""Compare shared concept IDs and learned cross-language alignment on MCL-WiC."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
from tarfile import open as tar_open
from zipfile import ZipFile

import numpy as np
import torch

from evaluation.concept_chinese_wic import GOLD_HASH, INPUT_HASH, marked
from evaluation.concept_inventory import FILES, POS
from evaluation.concept_wic import Example, counts
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from models.concept_context_encoder import BGE_CHINESE_WEIGHTS, ConceptContextEncoder
from models.file_hash import file_sha256
from runtime.concept_memory import TOKEN, alias_candidates, normalized, registration
from runtime.mutable_graph import MutableGraph


COW_HASH = "2226978e713f820dbd6154281ac6ec52528ca2334df3237846047952ff4df6bb"
POS_TYPES = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}


def mark_chinese_ranges(sentence, ranges):
    spans = [tuple(map(int, span.split("-"))) for span in ranges.split(",")]
    if len(spans) == 1:
        start, end = spans[0]
        return normalized(sentence[start:end]), marked(sentence, start, end)
    cursor = 0
    target = []
    surrounding = []
    anchor = len(TOKEN.findall(sentence[:spans[0][0]]))
    for start, end in spans:
        if not cursor <= start < end <= len(sentence):
            raise ValueError("invalid discontinuous target positions")
        target.append(sentence[start:end])
        surrounding.extend(TOKEN.findall(sentence[cursor:start]))
        cursor = end
    surrounding.extend(TOKEN.findall(sentence[cursor:]))
    surface = normalized("".join(target))
    surrounding.insert(anchor, surface)
    return surface, (tuple(surrounding), anchor)


def load(directory):
    with ZipFile(directory / "mcl-wic.zip") as source:
        data = json.loads(source.read("MCL-WiC/test/crosslingual/test.en-zh.data").decode("utf-8-sig"))
    with ZipFile(directory / "mcl-wic-gold.zip") as source:
        gold = {row["id"]: row["tag"] == "T" for row in json.loads(source.read("test.en-zh.gold").decode("utf-8-sig"))}
    rows = []
    for row in data:
        left = marked(row["sentence1"], *map(int, row["ranges1"].split("-")))
        surface, right = mark_chinese_ranges(row["sentence2"], row["ranges2"])
        rows.append((row["id"], surface, Example(normalized(row["lemma"].replace("_", " ")),
                                                 row["pos"], left, right, gold[row["id"]])))
    return rows


def dictionaries(root):
    chinese, english = defaultdict(set), defaultdict(set)
    with (root / "wn-data-cmn.tab").open(encoding="utf-8") as source:
        for line in source:
            if not line.strip() or line.startswith("#"):
                continue
            sense, _, word = line.rstrip("\n").split("\t", 2)
            chinese[sense].add(normalized(word.replace("_", " ")))
    with tar_open(root / "wordnet-3.0.tar.gz", "r:gz") as source:
        for line in source.extractfile("WordNet-3.0/dict/index.sense"):
            key, offset, _, _ = line.decode().split()
            word, tag = key.split("%")
            sense = f"{offset}-{POS[tag[0]][0]}"
            english[sense].add(normalized(word.replace("_", " ")))
    return english, chinese


def reverse(dictionary):
    index = defaultdict(set)
    for sense, aliases in dictionary.items():
        for alias in aliases:
            index[alias, sense.rsplit("-", 1)[1]].add(sense)
    return index


def compile_probe(graph, left, right, senses):
    edits = []
    for sense in sorted(senses):
        offset, pos = sense.split("-")
        aliases = [("en", word) for word in sorted(left.get(sense, ()))]
        aliases.extend(("zh", word) for word in sorted(right.get(sense, ())))
        _, statements = registration(graph, f"wordnet3.0:{pos}:{offset}", aliases, part_of_speech=pos,
                                     source="wordnet3.0+cmn1.4")
        edits.extend(statements)
        if len(edits) >= 700:
            graph.apply(f"shared-{sense}", edits)
            edits.clear()
    if edits:
        graph.apply("shared-final", edits)


def aligned(left_model, right_model, english, chinese, blocked, rows, sample):
    rng = random.Random(843101)
    available = sorted((english.keys() & chinese.keys()) - blocked)
    anchors = rng.sample(available, min(sample, len(available)))
    pairs = [(rng.choice(sorted(english[sense])), rng.choice(sorted(chinese[sense]))) for sense in anchors]
    left = left_model.encode([((text,), 0) for text, _ in pairs])[:, 2]
    right = right_model.encode([((text,), 0) for _, text in pairs])[:, 2]
    left_mean, right_mean = left.mean(dim=0), right.mean(dim=0)
    u, _, v = torch.linalg.svd((right - right_mean).T @ (left - left_mean), full_matrices=False)
    weight = u @ v
    output = {}
    for label, mask in (("visible", False), ("masked", True)):
        first = left_model.encode([row.left for _, _, row in rows], mask_target=mask)[:, 2]
        last = right_model.encode([row.right for _, _, row in rows], mask_target=mask)[:, 2]
        a = torch.nn.functional.normalize(first - left_mean, dim=1)
        b = torch.nn.functional.normalize((last - right_mean) @ weight, dim=1)
        output[label] = (a * b).sum(dim=1).tolist()
    return output, len(anchors)


def auc(yes, scores):
    positives = np.array([score for label, score in zip(yes, scores, strict=True) if label])
    negatives = np.array([score for label, score in zip(yes, scores, strict=True) if not label])
    differences = positives[:, None] - negatives[None, :]
    return float(np.mean((differences > 0) + .5 * (differences == 0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--english", type=Path, required=True)
    parser.add_argument("--chinese", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alignment-anchors", type=int, default=4096)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.alignment_anchors < 1:
        parser.error("provide a positive anchor budget")
    files = {"wordnet-3.0.tar.gz": FILES["wordnet-3.0.tar.gz"], "wn-data-cmn.tab": COW_HASH,
             "mcl-wic.zip": INPUT_HASH, "mcl-wic-gold.zip": GOLD_HASH}
    for name, digest in files.items():
        if file_sha256(args.inputs / name) != digest:
            raise ValueError(f"unexpected input hash {name}")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = load(args.inputs)
    english, chinese = dictionaries(args.inputs)
    lookup_english, lookup_chinese = reverse(english), reverse(chinese)
    excluded = set()
    for _, surface, example in rows:
        part = POS_TYPES[example.part_of_speech]
        excluded.update(lookup_english[example.word, part])
        excluded.update(lookup_chinese[surface, part])
    graph_path = args.output / "bilingual.sqlite"
    matched, inspected, traces = [], [], []
    with MutableGraph(graph_path, page_shift=7) as graph:
        compile_probe(graph, english, chinese, excluded)
        with graph.snapshot() as view:
            for identifier, surface, example in rows:
                part = POS_TYPES[example.part_of_speech]
                left = alias_candidates(view, "en", example.word, part)
                right = alias_candidates(view, "zh", surface, part)
                common = left.keys() & right.keys()
                expected = lookup_english[example.word, part] & lookup_chinese[surface, part]
                assert len(common) == len(expected)
                matched.append(float(bool(common)))
                inspected.append(bool(left and right))
                traces.append({"id": identifier, "en": len(left), "zh": len(right), "common": sorted(common),
                               "same": example.same})
    left_model = ConceptContextEncoder(args.english, args.device)
    right_model = ConceptContextEncoder(args.chinese, args.device, expected_weights=BGE_CHINESE_WEIGHTS)
    if left_model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(left_model.device)
    similarity, fitting_count = aligned(left_model, right_model, english, chinese, excluded, rows, args.alignment_anchors)
    truth = [example.same for _, _, example in rows]
    for index, trace in enumerate(traces):
        trace["similarity"] = {name: values[index] for name, values in similarity.items()}
    trace_path = args.output / "traces.json.gz"
    with gzip.GzipFile(filename=str(trace_path), mode="wb", mtime=0) as stream:
        stream.write(json.dumps(traces, separators=(",", ":")).encode())
    atomic_json(args.output / "report.json", {"phase": "complete", "input_sha256": files, "examples": len(rows),
                "both_languages_bound": sum(inspected), "graph_concepts": len(excluded), "graph_bytes": graph_path.stat().st_size,
                "concept_intersection": counts([example for _, _, example in rows], matched, .5, separate=-1.),
                "aligned_auc": {setting: auc(truth, values) for setting, values in similarity.items()},
                "alignment_anchors": fitting_count, "excluded_test_concepts_from_alignment": len(excluded),
                "parameters": sum(parameter.numel() for model in (left_model, right_model)
                                  for parameter in model.model.parameters()) + 384 ** 2 + 2 * 384,
                "peak_cuda_bytes": torch.cuda.max_memory_allocated(left_model.device)
                if left_model.device.type == "cuda" else 0,
                "traces_sha256": file_sha256(trace_path), "provenance": capture(("evaluation/concept_bilingual.py",))})


if __name__ == "__main__":
    main()
