"""Compare concept binding across independently annotated synonyms."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random

import torch

from evaluation.concept_induction import sentence_key
from evaluation.concept_inventory import DATASETS, FILES, targets, wordnet
from evaluation.concept_wic import CUTS, Example, evaluate, lexical, load_splits, paired
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from models.concept_context_encoder import ConceptContextEncoder, ConceptPairHead
from models.file_hash import file_sha256


def sample_pairs(rows, keys, candidates, excluded, seed):
    by_sense = defaultdict(list)
    by_lemma = defaultdict(list)
    for identifier, lemma, pos, tokens, anchor, labels in rows:
        if sentence_key(tokens) in excluded:
            continue
        known = {keys[key] for key in labels if key in keys}
        if len(known) == 1:
            (sense,) = known
            entry = (identifier, lemma, pos, (tokens, anchor), sense)
            by_sense[sense].append(entry)
            by_lemma[lemma, pos].append(entry)
    rng = random.Random(seed)
    result = []
    for known, occurrences in sorted(by_sense.items()):
        by_form = {}
        for entry in occurrences:
            by_form.setdefault(entry[1], entry)
        if len(by_form) < 2:
            continue
        forms = list(by_form.values())
        rng.shuffle(forms)
        for left, right in zip(forms, forms[1:]):
            if left[3][0] == right[3][0]:
                continue
            same_form = [entry for entry in by_lemma[right[1], right[2]] if entry[4] != known
                         and entry[3][0] != left[3][0]]
            other_lemmas = list({candidate[2] for candidate in candidates[right[1], right[2]]} - {known})
            alternatives = same_form or [
                entry for alternate in sorted(other_lemmas) for entry in by_sense[alternate]
                if entry[1] != left[1] and entry[3][0] != left[3][0]
            ]
            if not alternatives:
                continue
            negative = rng.choice(alternatives)
            for partner, relation in ((right, True), (negative, False)):
                result.append({"left": left[0], "right": partner[0],
                               "left_lemma": left[1], "right_lemma": partner[1],
                               "shared_dictionary_concept": bool(
                                   {sense for _, _, sense in candidates[left[1], left[2]]}
                                   & {sense for _, _, sense in candidates[partner[1], partner[2]]}),
                               "same_negative_lemma": left[1] != partner[1] and partner[1] == right[1],
                               "example": Example(left[1], left[2], left[3], partner[3], relation)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--wic", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for name, digest in FILES.items():
        if file_sha256(args.inputs / name) != digest:
            raise ValueError(f"frozen input differs for {name}")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    wic = load_splits(args.wic)
    excluded = {sentence_key(tokens) for fold in ("train", "dev") for example in wic[fold]
                for tokens, _ in (example.left, example.right)}
    labeled = {name: targets(args.inputs, name) for name in DATASETS}
    by_lemma, keys, _ = wordnet(args.inputs / "wordnet-3.0.tar.gz",
                               {(row[1], row[2]) for group in labeled.values() for row in group})
    audits = {name: sample_pairs(rows, keys, by_lemma, excluded, 166819) for name, rows in labeled.items()}
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved["format"] != "pbslm.concept_pair.v1" or not saved["mask_target"]:
        raise ValueError("use the masked-sense WiC checkpoint")
    ranker = ConceptPairHead(saved["width"]).eval()
    ranker.load_state_dict(saved["weights"])
    encoder = ConceptContextEncoder(args.encoder, args.device)
    reports = {}
    for name in ("ALLamended", "42D"):
        comparisons = audits[name]
        calibration = audits["S10amended"]
        if not comparisons or not calibration:
            reports[name] = {"pairs": len(comparisons), "calibration_pairs": len(calibration)}
            continue
        data = {"train": wic["train"], "dev": [row["example"] for row in calibration],
                "test": [row["example"] for row in comparisons]}
        variants = {
            "shared_dictionary_concept": {key: [float(row["shared_dictionary_concept"]) for row in rows]
                                          for key, rows in (("dev", calibration), ("test", comparisons))},
            "lexical": {key: [lexical(example) for example in data[key]] for key in ("dev", "test")},
        }
        dense = {}
        with torch.inference_mode():
            for key in ("dev", "test"):
                features, _ = paired(encoder, data[key], mask_target=True)
                dense[key] = ranker(features).sigmoid().tolist()
        variants["contextual"] = dense
        reports[name] = {"pairs": len(comparisons), "calibration_pairs": len(calibration),
                         "matched_negative_lemmas": sum(row["same_negative_lemma"] and not row["example"].same
                                                       for row in comparisons),
                         "results": {key: evaluate(data, values, grid=CUTS) for key, values in variants.items()}}
        for index, row in enumerate(comparisons):
            row["scores"] = {method: output["test"][index] for method, output in variants.items()}
    output = args.output / "pairs.json.gz"
    with gzip.GzipFile(filename=str(output), mode="wb", mtime=0) as stream:
        stream.write(json.dumps({name: [{**row, "example": row["example"].same} for row in rows]
                                 for name, rows in audits.items()}, separators=(",", ":")).encode())
    atomic_json(args.output / "report.json", {"phase": "complete", "input_sha256": FILES,
                "checkpoint_sha256": file_sha256(args.checkpoint), "pairs_sha256": file_sha256(output),
                "results": reports, "provenance": capture(("evaluation/concept_alias_transfer.py",
                                                           "evaluation/concept_wic.py"))})


if __name__ == "__main__":
    main()
