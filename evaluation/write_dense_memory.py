"""Encode new passages with a previously learned codebook and store reversible batches."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
import torch
import torch

from evaluation.audit_dense_memory_growth import versions
from evaluation.dense_memory_index import DenseEncoder
from evaluation.quantize_dense_memory_index import QuantizedDenseIndex
from models.file_hash import file_sha256
from runtime.open_qa import LexicalKnowledge
from training.train_duplex_text import write_json


class DenseWrites:
    def __init__(self, database, index):
        self.index = index
        self.database = sqlite3.connect(database)
        self.width = index.codes.shape[1]
        self.database.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS batches (name TEXT PRIMARY KEY, active INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS codes (
                id INTEGER PRIMARY KEY, name TEXT REFERENCES batches(name), code BLOB NOT NULL
            );
        """)
        fingerprint = file_sha256(index.path / "report.json")
        self.database.execute("INSERT OR IGNORE INTO metadata VALUES ('index', ?)", (fingerprint,))
        stored = self.database.execute("SELECT value FROM metadata WHERE key = 'index'").fetchone()[0]
        if stored != fingerprint:
            self.database.close()
            raise ValueError("write journal belongs to a different base index")
        self.database.commit()

    def add(self, name, identifiers, codes):
        if codes.dtype != np.uint8 or codes.shape != (len(identifiers), self.width):
            raise ValueError("writes must be encoded with the base index's layout")
        if np.intersect1d(self.index.ids, identifiers, assume_unique=True).size:
            raise ValueError("new passage identifiers overlap the base index")
        with self.database:
            self.database.execute("INSERT INTO batches VALUES (?, 1)", (name,))
            self.database.executemany("INSERT INTO codes VALUES (?, ?, ?)",
                                      ((int(key), name, item.tobytes()) for key, item in zip(identifiers, codes, strict=True)))

    def restore(self, name, active):
        with self.database:
            cursor = self.database.execute("UPDATE batches SET active = ? WHERE name = ?", (int(active), name))
            if cursor.rowcount != 1:
                raise ValueError("unknown write batch")

    def load(self, excluded_batch=None):
        ids = []
        journal = bytearray()
        for key, data in self.database.execute(
            """SELECT id, code FROM codes JOIN batches ON codes.name = batches.name
               WHERE active AND (? IS NULL OR batches.name != ?) ORDER BY id""", (excluded_batch, excluded_batch)
        ):
            ids.append(key)
            journal.extend(data)
        return np.asarray(ids, dtype=np.int64), np.frombuffer(journal, dtype=np.uint8).reshape(len(ids), self.width)

    def close(self):
        self.database.close()


class AppendedDenseIndex(QuantizedDenseIndex):
    """Search a snapshot of the active journal together with the base passage codes."""

    def attach(self, database, *, excluded_batch=None):
        with closing(DenseWrites(database, self)) as journal:
            extra_ids, codes = journal.load(excluded_batch)
        ids = np.concatenate((self.ids, extra_ids))
        order = np.argsort(ids, kind="stable")
        additions = torch.as_tensor(codes, device=self.device)
        self.codes = torch.cat((self.codes, additions))[torch.as_tensor(order, device=self.device)]
        self.ids = ids[order]


def mask(args, knowledge):
    ids = np.load(args.ids, mmap_mode="r")
    buckets = versions(knowledge, ids)
    if args.mask.exists():
        raise FileExistsError(args.mask)
    np.save(args.mask, buckets < 7)


def append(args, knowledge):
    encoder_hash = file_sha256(args.encoder / "model.safetensors")
    index = QuantizedDenseIndex(args.base, file_sha256(args.knowledge), encoder_hash)
    encoder = DenseEncoder(args.encoder)
    ids = np.load(args.ids, mmap_mode="r")
    buckets = versions(knowledge, ids)
    if not np.array_equal(ids[buckets < 7], index.ids):
        raise ValueError("codebook must have been fitted with the base article mask")
    args.output.mkdir(exist_ok=False)
    store = args.output / "writes.sqlite3"
    changes = {}
    for label, lower, upper in (("first", 7, 9), ("second", 9, 10)):
        chosen = ids[(buckets >= lower) & (buckets < upper)]
        codes = np.empty((len(chosen), index.codes.shape[1]), dtype=np.uint8)
        began = perf_counter()
        for offset in range(0, len(chosen), 192):
            batch = chosen[offset:offset + 192]
            passages = knowledge.passages_by_id([(key, 0.) for key in batch.tolist()])
            encoded = encoder.encode([f"{row['title']}. {row['text']}" for row in passages])
            codes[offset:offset + len(batch)] = index.encode(encoded).cpu().numpy()
            if offset % (192 * 50) == 0:
                print(f"{label} batch encoded {offset + len(batch)} of {len(chosen)}", flush=True)
        with closing(DenseWrites(store, index)) as log:
            old_ids, old_codes = log.load()
            log.add(label, chosen, codes)
            active_ids, active_codes = log.load()
            active_positions = np.searchsorted(active_ids, chosen)
            np.testing.assert_array_equal(active_ids[active_positions], chosen)
            np.testing.assert_array_equal(active_codes[active_positions], codes)
            log.restore(label, False)
            rolled_back_ids, rolled_back_codes = log.load()
            np.testing.assert_array_equal(old_ids, rolled_back_ids)
            np.testing.assert_array_equal(old_codes, rolled_back_codes)
            log.restore(label, True)
        changes[label] = {"new_passages": len(chosen), "encoded_bytes": int(codes.nbytes), "seconds": perf_counter() - began}
    with closing(DenseWrites(store, index)) as log:
        active_ids, _ = log.load()
        np.testing.assert_array_equal(active_ids, ids[buckets >= 7])
    write_json(args.output / "report.json", {"phase": "finished", "base_passages": len(index.ids), "writes": changes,
                                            "database_bytes": store.stat().st_size, "restored_old_codes_exactly": True,
                                            "base_index_sha256": file_sha256(args.base / "report.json"),
                                            "encoder_sha256": encoder_hash, "journal_sha256": file_sha256(store)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--mask", type=Path)
    for name in ("base", "encoder", "output"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.mask is None and not all((args.base, args.encoder, args.output)):
        parser.error("provide a mask path or a base, encoder and output path")
    torch.set_num_threads(2)
    with closing(LexicalKnowledge(args.knowledge)) as knowledge:
        if args.mask is not None:
            mask(args, knowledge)
        else:
            append(args, knowledge)


if __name__ == "__main__":
    main()
