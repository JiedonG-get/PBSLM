"""Compile WordNet senses into the exact concept graph and audit annotated contexts."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import resource
from tarfile import open as tar_open
from time import perf_counter_ns
from xml.etree import ElementTree

import torch

from evaluation.coded_risk import risk_upper
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.concept_context_encoder import ConceptContextEncoder
from models.file_hash import file_sha256
from runtime.concept_memory import Binding, features, registration, resolve_concept
from runtime.mutable_graph import MutableGraph


FILES = {
    "wordnet-3.0.tar.gz": "640db279c949a88f61f851dd54ebbb22d003f8b90b85267042ef85a3781d3a52",
    "42D.data.xml": "45ae38a0f3758c03ca4a568e5d031ac0baa09784b70cb257bbd64e3a1be5cf1a",
    "ALLamended.data.xml": "7b91e0cccc6372b0482f63bf030321ed12688bc91a169d3ef81f73afcaad58b4",
    "S10amended.data.xml": "33a0dd961328a4da1e76edfa84d7e507fe955e1fc93d1c26f9b523478d5fb117",
    "42D.gold.key.txt": "d6b1a81dec6f6418238a880727f033cca8a3317142a25012183483f731d53c78",
    "ALLamended.gold.key.txt": "5ec23245272cf6a278284daae37e853a945066247b8664b8b8ceb7573fb9be2d",
    "S10amended.gold.key.txt": "403e08c099360344b5230b3781b75c2dc3514a4954387cf3490e4a209fa58dd9",
}
DATASETS = ("S10amended", "ALLamended", "42D")
TYPES = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}
POS = {"1": ("n", "noun"), "2": ("v", "verb"), "3": ("a", "adj"), "4": ("r", "adv"), "5": ("a", "adj")}


def targets(directory, name):
    keys = {(parts := line.split())[0]: parts[1:]
            for line in (directory / f"{name}.gold.key.txt").read_text().splitlines() if line.strip()}
    annotated = []
    root = ElementTree.parse(directory / f"{name}.data.xml")
    for sentence in root.iter("sentence"):
        tokens = tuple((word.text or "").strip() for word in sentence)
        if not all(tokens):
            continue
        for index, word in enumerate(sentence):
            id_ = word.get("id")
            if id_ in keys and word.get("pos") in TYPES:
                annotated.append((id_, word.get("lemma").casefold(), TYPES[word.get("pos")], tokens, index, keys[id_]))
    return annotated


def wordnet(path, requested):
    by_lemma = defaultdict(list)
    key_senses = {}
    glosses = {}
    with tar_open(path, "r:gz") as archive:
        index = archive.extractfile("WordNet-3.0/dict/index.sense")
        for line in index:
            key, offset, order, count = line.decode().split()
            lemma, tag = key.split("%")
            pos, section = POS[tag[0]]
            sense = (pos, offset)
            key_senses[key] = sense
            if (lemma, pos) in requested:
                by_lemma[lemma, pos].append((int(order), int(count), sense))
        wanted = {sense for senses in by_lemma.values() for _, _, sense in senses}
        for pos, section in dict(POS.values()).items():
            for line in archive.extractfile(f"WordNet-3.0/dict/data.{section}"):
                if line.startswith(b" ") or b"|" not in line:
                    continue
                data, gloss = line.decode("ascii").split("|", 1)
                fields = data.split()
                identity = pos, fields[0]
                if identity in wanted:
                    lexical_count = int(fields[3], 16)
                    aliases = tuple(fields[4 + 2 * index].replace("_", " ") for index in range(lexical_count))
                    glosses[identity] = aliases, gloss.strip()
    return by_lemma, key_senses, glosses


def compile_inventory(graph, glosses):
    keys = {}
    pending = []
    started = perf_counter_ns()
    for number, ((pos, offset), (words, gloss)) in enumerate(sorted(glosses.items()), 1):
        identity, edits = registration(graph, f"wordnet3.0:{pos}:{offset}", [("en", word) for word in words],
                                       source="wordnet3.0", examples=[("en", gloss)], part_of_speech=pos)
        keys[(pos, offset)] = identity
        pending.extend(edits)
        if number % 128 == 0:
            graph.apply(f"wordnet-{number}", pending)
            pending.clear()
    if pending:
        graph.apply("wordnet-final", pending)
    return keys, (perf_counter_ns() - started) / 1e9


def vectors(encoder, entries, glosses):
    offset = {sense: index for index, sense in enumerate(glosses)}
    descriptions = [(tuple(gloss.split()), 0) for _, gloss in glosses.values()]
    definition = encoder.encode(descriptions)[:, 2, :]
    occurrences = list(dict.fromkeys((tokens, index) for _, _, _, tokens, index, _ in entries))
    positions = {key: index for index, key in enumerate(occurrences)}
    contexts = encoder.encode(occurrences, mask_target=True)[:, 2, :]
    return {sense: definition[index] for sense, index in offset.items()}, {
        key: contexts[index] for key, index in positions.items()}


def choose(scores):
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    first, score = ordered[0]
    return first, score - ordered[1][1] if len(ordered) > 1 else None


def analyze(graph, entries, by_lemma, key_senses, glosses, keys, definitions, contexts):
    findings = []
    lookup_times = []
    for id_, lemma, pos, words, index, gold in entries:
        allowed = sorted(by_lemma.get((lemma, pos), ()))
        good = {key_senses[key] for key in gold if key in key_senses}
        row = {"id": id_, "lemma": lemma, "pos": pos, "senses": len(allowed), "gold_covered": False, "predictions": {}}
        if not allowed or not good:
            findings.append(row)
            continue
        candidates = {sense for _, _, sense in allowed}
        row["gold_covered"] = bool(candidates & good)
        context = " ".join(words)
        lexical = features(context, lemma.replace("_", " "))
        scores = {}
        for _, _, sense in allowed:
            _, gloss = glosses[sense]
            tokens = features(gloss, lemma.replace("_", " "))
            overlap = len(lexical & tokens) / max(1, len(lexical | tokens))
            similarity = torch.dot(contexts[words, index], definitions[sense]).item()
            scores[sense] = (overlap, similarity)
        rankings = {"dictionary_order": (allowed[0][2], None)}
        for name, column in (("gloss_overlap", 0), ("masked_encoder", 1)):
            rankings[name] = choose({sense: values[column] for sense, values in scores.items()})
        rankings["hybrid"] = choose({sense: values[1] + .4 * values[0] for sense, values in scores.items()})
        started = perf_counter_ns()
        with graph.snapshot() as view:
            untyped = resolve_concept(view, Binding(lemma.replace("_", " "), context, "en"))
            bound = resolve_concept(view, Binding(lemma.replace("_", " "), context, "en", pos))
        lookup_times.append(perf_counter_ns() - started)
        candidates_by_id = {keys[sense]: sense for sense in candidates}
        rankings["runtime_overlap"] = (candidates_by_id.get(bound["concept"]), None)
        rankings["runtime_untyped_overlap"] = (candidates_by_id.get(untyped["concept"]), None)
        row["runtime_candidates"] = {"typed": len(bound["candidates"]), "untyped": len(untyped["candidates"])}
        for name, (prediction, margin) in rankings.items():
            row["predictions"][name] = {"sense": prediction, "id": keys.get(prediction), "margin": margin,
                                         "correct": prediction in good}
        findings.append(row)
    return findings, lookup_times


def summarize(rows, method, margin=None):
    answered = [answer for row in rows if (answer := row["predictions"].get(method))
                and answer["sense"] is not None and (margin is None or
                                                    answer["margin"] is not None and answer["margin"] >= margin)]
    wrong = sum(not item["correct"] for item in answered)
    return {"rows": len(rows), "answered": len(answered), "wrong": wrong,
            "coverage": len(answered) / max(1, len(rows)), "false_merge_upper_95": risk_upper(wrong, len(answered), .05),
            "wrong_fraction": wrong / len(answered) if answered else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for name, digest in FILES.items():
        if file_sha256(args.inputs / name) != digest:
            raise ValueError(f"{name} differs from the frozen input")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    sets = {name: targets(args.inputs, name) for name in DATASETS}
    entries = [row for corpus in sets.values() for row in corpus]
    requested = {(row[1], row[2]) for row in entries}
    by_lemma, gold_keys, glosses = wordnet(args.inputs / "wordnet-3.0.tar.gz", requested)
    encoder = ConceptContextEncoder(args.encoder, args.device)
    if encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(encoder.device)
    definitions, contexts = vectors(encoder, entries, glosses)
    path = args.output / "inventory.sqlite"
    results, traces = {}, {}
    with MutableGraph(path, page_shift=7) as graph:
        keys, build_seconds = compile_inventory(graph, glosses)
        with graph.snapshot() as view:
            named, = view.db.execute("SELECT COUNT(*) FROM entities").fetchone()
        for name, selected in sets.items():
            rows, times = analyze(graph, selected, by_lemma, gold_keys, glosses, keys, definitions, contexts)
            traces[name] = rows
            ambiguous = [row for row in rows if row["senses"] > 1]
            summaries = {model: summarize(rows, model) for model in (
                "dictionary_order", "gloss_overlap", "masked_encoder", "hybrid", "runtime_overlap", "runtime_untyped_overlap")}
            results[name] = {
                "gold_in_inventory": sum(row["gold_covered"] for row in rows), "total": len(rows),
                "forced_or_runtime": summaries,
                "ambiguous_mentions": len(ambiguous),
                "runtime_candidate_totals": {mode: sum(row.get("runtime_candidates", {}).get(mode, 0) for row in rows)
                                             for mode in ("typed", "untyped")},
                "hybrid_selective_ambiguous": {cut: summarize(ambiguous, "hybrid", cut)
                                               for cut in (.01, .025, .05, .075, .1, .15)},
                "runtime_latency": quantiles(times),
            }
            print(name, len(rows), summaries["hybrid"], flush=True)
    traces_file = args.output / "predictions.json.gz"
    with gzip.GzipFile(filename=str(traces_file), mode="wb", mtime=0) as stream:
        stream.write(json.dumps(traces, separators=(",", ":")).encode())
    atomic_json(args.output / "report.json", {
        "phase": "complete", "input_sha256": FILES, "predictions_sha256": file_sha256(traces_file),
        "concepts": len(keys), "lexical_entries": len(by_lemma), "identifier_rows": named,
        "build_seconds": build_seconds, "knowledge_bytes": path.stat().st_size, "results": results,
        "encoder_parameters": sum(parameter.numel() for parameter in encoder.model.parameters()),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(encoder.device) if encoder.device.type == "cuda" else 0,
        "provenance": capture(("evaluation/concept_inventory.py", "models/concept_context_encoder.py",
                               "runtime/concept_memory.py")),
    })


if __name__ == "__main__":
    main()
