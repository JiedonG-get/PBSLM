"""Compile and verify a bilingual concept catalog at the full WordNet scale."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import resource
from shutil import disk_usage
from tarfile import open as tar_open
from tempfile import TemporaryDirectory
from time import perf_counter

from evaluation.concept_bilingual import COW_HASH, dictionaries, reverse
from evaluation.concept_inventory import FILES
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check
from models.file_hash import file_sha256
from runtime.concept_memory import ACTIVE, DEFINITION, alias_candidates, node, registration
from runtime.graph_archive import export_archive, restore_archive
from runtime.mutable_graph import MutableGraph


def definitions(filename):
    result = {}
    with tar_open(filename, "r:gz") as source:
        for part, file in (("n", "noun"), ("v", "verb"), ("a", "adj"), ("r", "adv")):
            for raw in source.extractfile(f"WordNet-3.0/dict/data.{file}"):
                if raw.startswith(b" ") or b"|" not in raw:
                    continue
                left, description = raw.decode("ascii").split("|", 1)
                offset = left.split(maxsplit=1)[0]
                result[f"{offset}-{part}"] = description.strip()
    return result


def build(graph, english, chinese, descriptions, output):
    edits = []
    identifiers = {}
    union = sorted(english.keys() | chinese.keys())
    for number, sense in enumerate(union, 1):
        offset, part = sense.split("-")
        en = [("en", alias) for alias in sorted(english.get(sense, ()))]
        meaning = [("en", descriptions[sense])] if sense in descriptions else ()
        key = f"wordnet3.0:{part}:{offset}"
        identity, additions = registration(graph, key, en, definitions=meaning, source="wordnet3.0", part_of_speech=part)
        identifiers[sense] = identity
        edits.extend(additions)
        if sense in chinese:
            zh = [("zh", alias) for alias in sorted(chinese[sense])]
            other, additions = registration(graph, key, zh, source="chinese-open-wordnet:1.4", part_of_speech=part)
            check(other == identity, "language imports disagree about concept identity")
            edits.extend(additions)
        if len(edits) >= 1800 or number == len(union):
            graph.apply(f"catalog-{number}", edits)
            edits.clear()
        if number % 8192 == 0:
            check(disk_usage(output).free > 4 << 30, "insufficient disk for catalog compilation")
            atomic_json(output / "progress.json", {"phase": "running", "compiled": number, "total": len(union)})
    return identifiers


def verify(graph, catalog, english, chinese, descriptions):
    sha = sha256()
    counts = defaultdict(int)
    with graph.snapshot() as view:
        for sense, identity in catalog.items():
            offset, part = sense.split("-")
            check(identity in view.row(identity, ACTIVE), "catalog concept is inactive")
            name, = view.db.execute("SELECT name FROM entities WHERE id=?", (identity,)).fetchone()
            check(name == node("identity", f"wordnet3.0:{part}:{offset}"), "catalog concept key differs")
            expected = descriptions.get(sense)
            stored = [record[0] for definition in view.row(identity, DEFINITION)
                      for record in view.db.execute("SELECT name FROM entities WHERE id=?", (definition,))]
            check(stored == ([node("definition", "en", expected)] if expected else []), "definition recovery differs")
            counts["checked_definitions"] += bool(expected)
            counts["concepts"] += 1
            sha.update(f"{sense}\t{identity}\n".encode())
        for language, aliases in (("en", english), ("zh", chinese)):
            index = reverse(aliases)
            for (form, part), senses in sorted(index.items()):
                actual = alias_candidates(view, language, form, part)
                expected = {catalog[sense] for sense in senses}
                check(set(actual) == expected, "typed alias maps to the wrong concept")
                counts[language + "_typed_aliases"] += 1
                counts[language + "_memberships"] += len(expected)
    return dict(counts), sha.hexdigest()


def audit_archive(archive, output, english, chinese, descriptions, reference):
    check(file_sha256(archive) == reference["archive_sha256"], "catalog archive differs from its receipt")
    started = perf_counter()
    with TemporaryDirectory(dir=output) as directory:
        path = Path(directory) / "restored.sqlite"
        receipt = restore_archive(archive, path)
        restored = perf_counter()
        identifiers = {}
        with MutableGraph(path, page_shift=7) as graph:
            for sense in sorted(english.keys() | chinese.keys()):
                offset, part = sense.split("-")
                name = node("identity", f"wordnet3.0:{part}:{offset}")
                identity, = graph.db.execute("SELECT id FROM entities WHERE name=?", (name,)).fetchone()
                identifiers[sense] = identity
            counts, digest = verify(graph, identifiers, english, chinese, descriptions)
            check(graph.db.execute("PRAGMA quick_check").fetchone() == ("ok",), "restored database is not integral")
        size = path.stat().st_size
    check(counts == reference["counts"] and digest == reference["concept_ids_sha256"],
          "catalog archive did not recover all sense IDs and memberships")
    return {"phase": "complete", "archive_sha256": reference["archive_sha256"], "restored_counts": counts,
            "concept_ids_sha256": digest, "restore_seconds": restored - started, "restored_database_bytes": size,
            "receipt": receipt, "total_audit_seconds": perf_counter() - started,
            "provenance": capture(("evaluation/concept_catalog.py", "runtime/graph_archive.py"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-archive", nargs=2, type=Path, metavar=("ARCHIVE", "REFERENCE"))
    args = parser.parse_args()
    base = args.inputs / "wordnet-3.0.tar.gz"
    chinese_file = args.inputs / "wn-data-cmn.tab"
    check(file_sha256(base) == FILES[base.name] and file_sha256(chinese_file) == COW_HASH,
          "supplied dictionaries differ from the frozen versions")
    args.output.mkdir(parents=True, exist_ok=False)
    english, chinese = dictionaries(args.inputs)
    descriptions = definitions(base)
    if args.verify_archive:
        source, expected = args.verify_archive
        outcome = audit_archive(source, args.output, english, chinese, descriptions, json.loads(expected.read_bytes()))
        atomic_json(args.output / "report.json", outcome)
        return
    path = args.output / "concepts.sqlite"
    archive = args.output / "catalog.jsonl.gz"
    started = perf_counter()
    with MutableGraph(path, page_shift=7) as graph:
        identifiers = build(graph, english, chinese, descriptions, args.output)
    built = perf_counter()
    with MutableGraph(path, page_shift=7) as graph:
        counts, digest = verify(graph, identifiers, english, chinese, descriptions)
        verified = perf_counter()
        export_archive(graph, archive)
    outcome = {"phase": "complete", "counts": counts, "concept_ids_sha256": digest,
               "shared_language_concepts": len(english.keys() & chinese.keys()),
               "compile_seconds": built - started, "verification_seconds": verified - built,
               "archive_bytes": archive.stat().st_size, "archive_sha256": file_sha256(archive),
               "knowledge_bytes": path.stat().st_size,
               "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
               "provenance": capture(("evaluation/concept_catalog.py", "runtime/concept_memory.py"))}
    atomic_json(args.output / "report.json", outcome)
    atomic_json(args.output / "progress.json", outcome)


if __name__ == "__main__":
    main()
