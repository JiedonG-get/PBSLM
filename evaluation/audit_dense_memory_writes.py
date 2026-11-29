"""Compare frozen QA retrieval before and after appending newly encoded text."""

import argparse
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.abstract_reader_direct import partitions
from evaluation.dense_memory_index import DenseEncoder
from evaluation.learn_dense_query_adapter import aliases, has_alias
from evaluation.write_dense_memory import AppendedDenseIndex
from models.file_hash import file_sha256
from runtime.open_qa import LexicalKnowledge, benchmark_normalizer
from training.train_duplex_text import write_json


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    started = perf_counter()
    benchmark, prior, groups = partitions(args.questions)
    encoder_hash = file_sha256(args.encoder / "model.safetensors")
    knowledge_hash = file_sha256(args.knowledge)
    encoder = DenseEncoder(args.encoder)
    indexes = {stage: AppendedDenseIndex(args.base, knowledge_hash, encoder_hash) for stage in ("base", "first", "both")}
    indexes["first"].attach(args.journal, excluded_batch="second")
    indexes["both"].attach(args.journal)
    normalize = benchmark_normalizer(benchmark["dataset"])
    counts = {stage: Counter() for stage in indexes}
    heldout = groups["test"]
    with closing(LexicalKnowledge(args.knowledge)) as knowledge:
        for first in range(0, len(heldout), 64):
            batch = heldout[first:first + 64]
            vectors = encoder.encode([row["question"] for row in batch], query=True, maximum=72)
            candidates = {stage: index.search(vectors, 10)[0] for stage, index in indexes.items()}
            previous = np.zeros(len(batch), dtype=bool)
            for stage, sequence in candidates.items():
                found = []
                for row, ids in zip(batch, sequence, strict=True):
                    expected = aliases(row, normalize)
                    passages = knowledge.passages_by_id([(value, 0.) for value in ids.tolist()])
                    found.append(any(has_alias(item["text"], expected, normalize) for item in passages))
                matches = np.asarray(found)
                counts[stage].update(queries=len(batch), hits=int(matches.sum()), gained=int((matches & ~previous).sum()),
                                     lost=int((previous & ~matches).sum()))
                previous = matches
            if first % 512 == 0 or first + len(batch) == len(heldout):
                print(f"{first + len(batch)}/{len(heldout)} {counts}", flush=True)
    write_json(args.output, {"phase": "finished", "dataset": benchmark["dataset"], "question_audit_sha256": prior["prediction_sha256"],
                             "knowledge_sha256": knowledge_hash, "encoder_sha256": encoder_hash,
                             "base_sha256": file_sha256(args.base / "report.json"), "journal_sha256": file_sha256(args.journal),
                             "passages": {stage: len(index.ids) for stage, index in indexes.items()}, "results": counts,
                             "elapsed_seconds": perf_counter() - started, "peak_gpu_bytes": torch.cuda.max_memory_allocated()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("knowledge", "encoder", "base", "journal", "questions", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
