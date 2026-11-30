"""Versioned compressed graph overlays and dependent path results."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import zlib

from runtime.graph_overlay_codec import decode_page, encode_page
from runtime.graph_target_blocks import GraphTargetBlocks, SCHEMA as TARGET_BLOCK_SCHEMA


BASE_SOURCE = "@base"
MAX_ID = (1 << 63) - 1
LOCAL_ID_START = 1 << 32
FORMAT = 1
TARGET_BLOCK_FORMAT = 2


class GraphVersionChanged(RuntimeError):
    """A write based on a stale read snapshot must be reconsidered."""


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def checked_id(value):
    if type(value) is not int or not 0 < value <= MAX_ID:
        raise ValueError("graph IDs must be positive signed 64-bit integers")
    return value


def checked_text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected nonempty text")
    return value


@dataclass(frozen=True)
class Edit:
    subject: int
    relation: int
    target: int
    source: str
    present: bool

    def key(self):
        return self.subject, self.relation, self.target, self.source

    def __post_init__(self):
        for value in (self.subject, self.relation, self.target):
            checked_id(value)
        checked_text(self.source)
        if type(self.present) is not bool:
            raise ValueError("edge presence must be boolean")


def stored_payload(payload):
    compressed = b"\x00" + zlib.compress(payload, level=3)
    return compressed if len(compressed) < len(payload) else payload


SCHEMA = """
CREATE TABLE IF NOT EXISTS graph_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS entities (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS graph_events (
    version INTEGER PRIMARY KEY, token TEXT NOT NULL UNIQUE, payload BLOB NOT NULL, receipt BLOB NOT NULL,
    revoked_version INTEGER UNIQUE REFERENCES graph_events(version)
);
CREATE TABLE IF NOT EXISTS graph_history (
    version INTEGER NOT NULL REFERENCES graph_events(version),
    subject INTEGER NOT NULL, relation INTEGER NOT NULL, target INTEGER NOT NULL, source TEXT NOT NULL,
    present INTEGER NOT NULL, PRIMARY KEY (version,subject,relation,target,source)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS history_by_source ON graph_history (subject,relation,target,source,version DESC);
CREATE TABLE IF NOT EXISTS graph_sources (
    subject INTEGER NOT NULL, relation INTEGER NOT NULL, target INTEGER NOT NULL, source TEXT NOT NULL,
    present INTEGER NOT NULL, version INTEGER NOT NULL, PRIMARY KEY (subject,relation,target,source)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS graph_pages (shard INTEGER PRIMARY KEY, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS graph_results (query BLOB PRIMARY KEY, outcome BLOB NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS graph_dependencies (
    subject INTEGER NOT NULL, relation INTEGER NOT NULL, query BLOB NOT NULL REFERENCES graph_results(query) ON DELETE CASCADE,
    PRIMARY KEY (subject,relation,query)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS dependencies_by_query ON graph_dependencies (query);
"""


class GraphSnapshot:
    def __init__(self, db, base, page_shift, version, target_block_rows=0):
        self.db = db
        self.base = base
        self.page_shift = page_shift
        self.version = version
        self.page = lru_cache(maxsize=24)(self.page)
        self.target_blocks = GraphTargetBlocks(db, target_block_rows) if target_block_rows else None

    def page(self, index):
        result = self.db.execute("SELECT data FROM graph_pages WHERE shard=?", (index,)).fetchone()
        return decode_page(result[0] if result else None)

    def row(self, subject, relation):
        key = checked_id(subject), checked_id(relation)
        current = set(self.base.get(key, ()))
        if self.target_blocks is not None and self.target_blocks.contains_row(key):
            patches = self.target_blocks.patches(key)
        else:
            patches = (self.page(subject >> self.page_shift).get(key, {}),)
        for patch in patches:
            for target, present in patch.items():
                if present:
                    current.add(target)
                else:
                    current.discard(target)
        return tuple(sorted(current))

    def targets(self, subject, relation, *, after=0):
        """Stream ordered targets for a single address in the writable graph."""
        address = checked_id(subject), checked_id(relation)
        if after != 0:
            checked_id(after)
        if self.base:
            yield from (target for target in self.row(*address) if target > after)
        else:
            rows = self.db.execute(
                """SELECT DISTINCT target FROM graph_sources
                   WHERE subject=? AND relation=? AND target>? AND present=1 ORDER BY target""", (*address, after))
            yield from (value for value, in rows)

    def sources(self, subject, relation, target):
        key = tuple(checked_id(value) for value in (subject, relation, target))
        rows = dict(self.db.execute(
            "SELECT source,present FROM graph_sources WHERE subject=? AND relation=? AND target=?", key
        ))
        return tuple(sorted(effective_sources(self.base, key, rows)))

    def path(self, start, relations, *, repeat=False, max_rows=4096, max_edges=65536):
        """Read a fixed or repeated path against this pinned graph revision."""
        checked_id(start)
        path = tuple(checked_id(relation) for relation in relations)
        if not path or any(type(value) is not int or value < 1 for value in (max_rows, max_edges)):
            raise ValueError("a nonempty path and positive query budgets are required")
        return traverse(self, start, path, repeat, max_rows, max_edges)


def effective_sources(base, edge, overrides):
    sources = {source for source, present in overrides.items() if present}
    if BASE_SOURCE not in overrides and edge[2] in base.get(edge[:2], ()):
        sources.add(BASE_SOURCE)
    return sources


class MutableGraph:
    """Store the exact current overlay, reversible edit log, and cached reasoning."""

    def __init__(self, path, *, base=None, base_identity=None, page_shift=10, target_block_rows=0):
        if type(page_shift) is not int or not 1 <= page_shift <= 24:
            raise ValueError("page shift must be between 1 and 24")
        if (base is None) != (base_identity is None):
            raise ValueError("an external base must have an immutable identity")
        if type(target_block_rows) is not int or target_block_rows < 0 or target_block_rows == 1:
            raise ValueError("target block limit must be zero or at least two")
        self.path = Path(path)
        self.base = {} if base is None else base
        self.page_shift = page_shift
        self.target_block_rows = target_block_rows
        self.db = self.connect()
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.executescript(SCHEMA + (TARGET_BLOCK_SCHEMA if target_block_rows else ""))
            values = [FORMAT, page_shift, base_identity]
            if target_block_rows:
                values = [TARGET_BLOCK_FORMAT, page_shift, base_identity, target_block_rows]
            config = json_bytes(values).decode()
            with self.transaction() as db:
                db.execute("INSERT OR IGNORE INTO graph_meta VALUES ('config',?)", (config,))
                saved, = db.execute("SELECT value FROM graph_meta WHERE key='config'").fetchone()
                if saved != config:
                    raise ValueError("graph database was opened with a different configuration or base")
        except BaseException:
            self.db.close()
            raise

    def connect(self, *, check_same_thread=True):
        db = sqlite3.connect(self.path, isolation_level=None, timeout=30, check_same_thread=check_same_thread)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self.db
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    @staticmethod
    def version(db):
        version, = db.execute("SELECT COALESCE(MAX(version),0) FROM graph_events").fetchone()
        return version

    @contextmanager
    def snapshot(self):
        db = self.connect()
        try:
            db.execute("BEGIN")
            yield GraphSnapshot(db, self.base, self.page_shift, self.version(db), self.target_block_rows)
        finally:
            db.close()

    @contextmanager
    def revision_fence(self, expected):
        """Serialize delivery of a result with graph writes."""
        with self.transaction() as db:
            yield self.version(db) == expected

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def entity_id(self, name):
        return self.entity_ids((name,))[0]

    def entity_ids(self, names):
        names = tuple(checked_text(name) for name in names)
        allocated = []
        with self.transaction() as db:
            highest, = db.execute("SELECT COALESCE(MAX(id),?) FROM entities", (LOCAL_ID_START - 1,)).fetchone()
            for name in names:
                entry = db.execute("SELECT id FROM entities WHERE name=?", (name,)).fetchone()
                if entry:
                    allocated.append(entry[0])
                    continue
                highest = checked_id(highest + 1)
                db.execute("INSERT INTO entities VALUES (?,?)", (highest, name))
                allocated.append(highest)
        return tuple(allocated)

    def entity_name(self, identity):
        result = self.db.execute("SELECT name FROM entities WHERE id=?", (checked_id(identity),)).fetchone()
        return result[0] if result else None

    def apply(self, token, edits, *, expected_version=None, metadata=None):
        edits = tuple(edits)
        if not edits or len({edit.key() for edit in edits}) != len(edits):
            raise ValueError("each batch must have one or more distinct edge/source edits")
        payload = {"edits": [asdict(edit) for edit in edits]}
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise ValueError("the event metadata must be an object")
            payload["metadata"] = metadata
        return self._change(token, json_bytes(payload), edits, expected_version=expected_version)

    def revoke(self, token, target_token):
        return self._change(token, json_bytes({"revoke": checked_text(target_token)}), (), target_token)

    @staticmethod
    def event_payload(saved):
        return zlib.decompress(saved[1:]) if saved.startswith(b"\x00") else saved

    def _change(self, token, payload, edits, target_token=None, *, expected_version=None):
        checked_text(token)
        with self.transaction() as db:
            previous = db.execute("SELECT payload,receipt FROM graph_events WHERE token=?", (token,)).fetchone()
            if previous:
                if self.event_payload(previous[0]) != payload:
                    raise ValueError("an event token can only be replayed with the original payload")
                return {**json.loads(previous[1]), "replayed": True}
            prior_version = self.version(db)
            if expected_version is not None and expected_version != prior_version:
                raise GraphVersionChanged("graph changed before the write could be committed")
            version = prior_version + 1
            revoked = None
            if target_token is not None:
                previous = db.execute(
                    "SELECT version,revoked_version FROM graph_events WHERE token=?", (target_token,)
                ).fetchone()
                if (previous is None or previous[1] is not None or db.execute(
                        "SELECT 1 FROM graph_events WHERE revoked_version=?", (previous[0],)).fetchone()):
                    raise ValueError("revocation requires an active edit batch")
                revoked = previous[0]
            db.execute("INSERT INTO graph_events VALUES (?,?,?,?,?)", (version, token, stored_payload(payload), b"", revoked))
            if revoked is None:
                keys = [edit.key() for edit in edits]
                db.executemany("INSERT INTO graph_history VALUES (?,?,?,?,?,?)",
                               ((version, *edit.key(), edit.present) for edit in edits))
                db.executemany("INSERT OR REPLACE INTO graph_sources VALUES (?,?,?,?,?,?)",
                               ((*edit.key(), edit.present, version) for edit in edits))
            else:
                keys = db.execute("SELECT subject,relation,target,source FROM graph_history WHERE version=?",
                                  (revoked,)).fetchall()
                for key in keys:
                    latest = db.execute(
                        """SELECT h.present,h.version FROM graph_history h
                           WHERE h.subject=? AND h.relation=? AND h.target=? AND h.source=?
                           AND NOT EXISTS (SELECT 1 FROM graph_events e WHERE e.revoked_version=h.version)
                           ORDER BY h.version DESC LIMIT 1""", key,
                    ).fetchone()
                    if latest:
                        db.execute("INSERT OR REPLACE INTO graph_sources VALUES (?,?,?,?,?,?)", (*key, *latest))
                    else:
                        db.execute("DELETE FROM graph_sources WHERE subject=? AND relation=? AND target=? AND source=?", key)
            receipt = self._refresh(db, {key[:3] for key in keys}, version)
            db.execute("UPDATE graph_events SET receipt=? WHERE version=?", (json_bytes(receipt), version))
            return receipt

    def _refresh(self, db, edges, version):
        pages = {}
        rows = {edge[:2] for edge in edges}
        changed_rows = set()
        target_blocks = GraphTargetBlocks(db, self.target_block_rows) if self.target_block_rows else None
        hot_rows = {key for key in rows if target_blocks and target_blocks.contains_row(key)}
        blocks = {}
        for subject, relation, target in sorted(edges):
            key = subject, relation
            shard = subject >> self.page_shift
            if key in hot_rows:
                first, blob = target_blocks.load(key, target)
                address = (*key, first)
                if address not in blocks:
                    blocks[address] = blob, decode_page(blob)
                _, page = blocks[address]
            else:
                if shard not in pages:
                    saved = db.execute("SELECT data FROM graph_pages WHERE shard=?", (shard,)).fetchone()
                    blob = saved[0] if saved else None
                    pages[shard] = blob, decode_page(blob)
                _, page = pages[shard]
            patch = page.setdefault(key, {})
            base_edge = target in self.base.get(key, ())
            sources = dict(db.execute(
                "SELECT source,present FROM graph_sources WHERE subject=? AND relation=? AND target=?",
                (subject, relation, target),
            ))
            present = any(sources.values()) or (BASE_SOURCE not in sources and base_edge)
            if present != patch.get(target, base_edge):
                changed_rows.add(key)
            if present == base_edge:
                patch.pop(target, None)
            else:
                patch[target] = present
            if not patch:
                page.pop(key)
        # Cached witnesses contain edge IDs. Current source records are read from the requested snapshot.
        invalidated = 0
        for key in sorted(changed_rows):
            cursor = db.execute(
                "DELETE FROM graph_results WHERE query IN (SELECT query FROM graph_dependencies WHERE subject=? AND relation=?)",
                key,
            )
            invalidated += cursor.rowcount
        touched, written, rewrites = 0, 0, 0
        promoted = 0
        if target_blocks is not None:
            for key in sorted(rows - hot_rows):
                _, page = pages[key[0] >> self.page_shift]
                if len(page.get(key, ())) > self.target_block_rows:
                    written += target_blocks.promote(key, page.pop(key))
                    promoted += 1
        for shard, (old, page) in pages.items():
            new = encode_page(page) if page else None
            if new == old:
                continue
            rewrites += 1
            touched += len(old or b"")
            written += len(new or b"")
            if new is None:
                db.execute("DELETE FROM graph_pages WHERE shard=?", (shard,))
            else:
                db.execute("INSERT OR REPLACE INTO graph_pages VALUES (?,?)", (shard, new))
        block_rewrites = 0
        for (subject, relation, first), (old, block) in blocks.items():
            new_bytes, changed = target_blocks.replace_block((subject, relation), first, old, block.get((subject, relation), {}))
            if changed:
                block_rewrites += 1
                touched += len(old or b"")
                written += new_bytes
        receipt = {"version": version, "rows_examined": len(rows), "shards_examined": len(pages), "shards_rewritten": rewrites,
                   "compressed_bytes_replaced": touched, "compressed_bytes_written": written,
                   "invalidated_queries": invalidated, "replayed": False}
        if target_blocks is not None:
            receipt.update(target_blocks_examined=len(blocks), target_blocks_rewritten=block_rewrites, promoted_rows=promoted)
        return receipt

    def reason(self, start, relations, *, transitive=False, repeat=False, max_rows=4096, max_edges=65536, remember=False,
               targets_only=False, shared_proofs=False):
        """Find endpoints of a typed path, a transitive relation, or a repeated typed path."""
        checked_id(start)
        relations = tuple(checked_id(value) for value in relations)
        if not relations or (transitive and len(relations) != 1):
            raise ValueError("transitive traversal requires exactly one declared relation")
        if transitive and repeat:
            raise ValueError("select either single-relation transitivity or repeated path traversal")
        if any(type(value) is not int or value < 1 for value in (max_rows, max_edges)):
            raise ValueError("query budgets must be positive integers")
        if targets_only and shared_proofs:
            raise ValueError("shared proofs require witness output")
        signature = [start, relations, transitive, max_rows, max_edges]
        if repeat:
            signature.append("repeat")
        if targets_only:
            signature.append("targets_only")
        if shared_proofs:
            signature.append("shared_proofs")
        query = json_bytes(signature)
        with self.snapshot() as snapshot:
            cached = snapshot.db.execute("SELECT outcome FROM graph_results WHERE query=?", (query,)).fetchone()
            if cached:
                return {**json.loads(cached[0]), "version": snapshot.version, "cache_hit": True}
            found = traverse(snapshot, start, relations, transitive or repeat, max_rows, max_edges,
                             targets_only=targets_only, shared_proofs=shared_proofs)
            version = snapshot.version
        # Publish the result and its dependencies only while the read version is still current.
        if remember and found["complete"]:
            with self.transaction() as db:
                if self.version(db) == version:
                    db.execute("INSERT OR IGNORE INTO graph_results VALUES (?,?)", (query, json_bytes(found)))
                    db.executemany("INSERT OR IGNORE INTO graph_dependencies VALUES (?,?,?)",
                                   ((subject, relation, query) for subject, relation in found["read_rows"]))
        return {**found, "version": version, "cache_hit": False}


def unpack_proof(proof):
    edges = []
    while proof is not None:
        edge, proof = proof
        edges.append(list(edge))
    edges.reverse()
    return edges


def pack_proofs(proofs):
    """Encode each retained prefix once, with its parent preceding it."""
    nodes = []
    roots = []
    indices = {id(None): -1}
    for proof in proofs:
        pending = []
        while id(proof) not in indices:
            pending.append(proof)
            _, proof = proof
        parent = indices[id(proof)]
        for step in reversed(pending):
            edge, _ = step
            nodes.append([parent, *edge])
            parent = len(nodes) - 1
            indices[id(step)] = parent
        roots.append(parent)
    return {"proof_nodes": nodes, "proof_roots": roots}


def traverse(snapshot, start, relations, repeat, max_rows, max_edges, *, targets_only=False, shared_proofs=False):
    """Read sparse rows and preserve one ordered evidence path per output."""
    frontier = {start: None}
    read_rows = {}
    reached_by_phase = [{} for _ in relations] if repeat else []
    reached = reached_by_phase[0] if repeat else {}
    edges_read = 0
    level = 0

    def result(complete, witnesses):
        targets = sorted(witnesses)
        found = {"complete": complete, "targets": targets, "proofs": [],
                 "read_rows": sorted([list(key) for key in read_rows]), "edges_read": edges_read}
        proofs = (witnesses[target] for target in targets)
        if shared_proofs:
            found.update(pack_proofs(proofs))
        elif not targets_only:
            found["proofs"] = [unpack_proof(proof) for proof in proofs]
        return found

    while frontier and (repeat or level < len(relations)):
        phase = level % len(relations)
        relation = relations[phase]
        prior_targets = reached_by_phase[(phase + 1) % len(relations)] if repeat else {}
        next_frontier = {}
        for subject, proof in frontier.items():
            key = subject, relation
            if key not in read_rows:
                if len(read_rows) >= max_rows:
                    return result(False, reached)
                neighbors = snapshot.row(*key)
                read_rows[key] = neighbors
            else:
                neighbors = read_rows[key]
            for target in neighbors:
                if edges_read >= max_edges:
                    return result(False, reached)
                edges_read += 1
                if target in next_frontier or target in prior_targets:
                    continue
                next_frontier[target] = None if targets_only else ((subject, relation, target), proof)
        frontier = next_frontier
        if repeat:
            prior_targets.update(frontier)
        level += 1
    return result(True, reached if repeat else frontier)
