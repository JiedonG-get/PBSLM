"""Grow retained graph facts across disk files addressed by subject range."""

from contextlib import ExitStack, closing, contextmanager, nullcontext
from bisect import bisect_right
from dataclasses import dataclass
from fcntl import LOCK_EX, LOCK_SH, flock
from heapq import merge
from itertools import groupby
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from runtime.concept_memory import ConceptEvidenceView, concept_label
from runtime.mutable_graph import GraphSnapshot, MutableGraph, checked_id


@dataclass(frozen=True)
class ShardEdit:
    shard: int
    token: str
    receipt: dict


class KnowledgeShards:
    """Single-shard writes and consistent reads spanning disk shards and a mounted catalog."""

    def __init__(self, directory, *, catalog=None, subject_shift=12, target_block_rows=None):
        if type(subject_shift) is not int or not 1 <= subject_shift <= 62:
            raise ValueError("subject shift must be in [1, 62]")
        if target_block_rows is not None and (type(target_block_rows) is not int or target_block_rows == 1
                                              or target_block_rows < 0):
            raise ValueError("target block limit must be zero or at least two")
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.catalog = catalog
        self.subject_shift = subject_shift
        with self.lock(exclusive=True):
            format_file = self.directory / "subject-shift"
            if format_file.exists() and format_file.read_text().strip() != str(subject_shift):
                raise ValueError("the subject ranges differ from those of the existing store")
            if not format_file.exists():
                stage = format_file.with_suffix(".tmp")
                stage.write_text(f"{subject_shift}\n")
                stage.replace(format_file)
            block_file = self.directory / "target-block-rows"
            if block_file.exists():
                existing = int(block_file.read_text())
                if target_block_rows is not None and target_block_rows != existing:
                    raise ValueError("the target block limit differs from the existing store")
                target_block_rows = existing
            elif target_block_rows:
                if any(self.directory.glob("*/*.sqlite")) or (self.directory / "volumes.json").exists():
                    raise ValueError("enable target blocks when creating a store")
                stage = block_file.with_suffix(".tmp")
                stage.write_text(f"{target_block_rows}\n")
                stage.replace(block_file)
            self.target_block_rows = target_block_rows or 0
        self.page_shift = min(7, self.subject_shift)

    @contextmanager
    def lock(self, *, exclusive=False):
        with (self.directory / "write.lock").open("a+b") as handle:
            flock(handle, LOCK_EX if exclusive else LOCK_SH)
            yield

    def shard_for(self, subject):
        return checked_id(subject) >> self.subject_shift

    def file(self, shard):
        mount_file = self.directory / "volumes.json"
        placements = json.loads(mount_file.read_text()) if mount_file.exists() else []
        index = bisect_right([item["first_shard"] for item in placements], shard) - 1
        directory = self.directory
        if index >= 0:
            item = placements[index]
            directory = Path(item["path"])
            identity = directory / "knowledge-volume-id"
            if not identity.is_file() or identity.read_text().strip() != item["identity"]:
                raise FileNotFoundError(f"knowledge volume unavailable for shard {shard}: {directory}")
        return directory / f"{shard >> 8:014x}" / f"{shard & 255:02x}.sqlite"

    def add_volume(self, directory, *, first_shard):
        """Route future subject ranges to another mounted directory."""
        if type(first_shard) is not int or not 0 < first_shard <= ((1 << 63) - 1) >> self.subject_shift:
            raise ValueError("provide a valid first shard for the new volume")
        directory = Path(directory).resolve()
        if directory == self.directory.resolve():
            raise ValueError("provide a separate directory for the new volume")
        with self.lock(exclusive=True):
            manifest = self.directory / "volumes.json"
            placements = json.loads(manifest.read_text()) if manifest.exists() else []
            if placements and first_shard <= placements[-1]["first_shard"]:
                raise ValueError("volumes must be added in increasing range order")
            origin = Path(placements[-1]["path"]) if placements else self.directory
            for path in origin.glob("*/*.sqlite"):
                try:
                    shard = (int(path.parent.name, 16) << 8) | int(path.stem, 16)
                except ValueError:
                    continue
                if shard >= first_shard:
                    raise ValueError("the requested range already contains facts")
            directory.mkdir(parents=True, exist_ok=True)
            if any(directory.iterdir()):
                raise ValueError("provide an empty directory for a new volume")
            identity = uuid4().hex
            (directory / "knowledge-volume-id").write_text(identity + "\n")
            placements.append({"first_shard": first_shard, "path": str(directory), "identity": identity})
            stage = manifest.with_suffix(".tmp")
            stage.write_text(json.dumps(placements) + "\n")
            stage.replace(manifest)

    def apply(self, token, edits):
        edits = tuple(edits)
        shards = {self.shard_for(edit.subject) for edit in edits}
        if len(shards) != 1:
            raise ValueError("a transaction must address a single subject range")
        shard, = shards
        with self.lock(exclusive=True):
            path = self.file(shard)
            path.parent.mkdir(parents=True, exist_ok=True)
            with MutableGraph(path, page_shift=self.page_shift, target_block_rows=self.target_block_rows) as graph:
                return ShardEdit(shard, token, graph.apply(token, edits))

    def revoke(self, token, event):
        with self.lock(exclusive=True):
            path = self.file(event.shard)
            if not path.is_file():
                raise ValueError("the edited subject range is missing")
            with MutableGraph(path, page_shift=self.page_shift, target_block_rows=self.target_block_rows) as graph:
                return ShardEdit(event.shard, token, graph.revoke(token, event.token))

    @contextmanager
    def snapshot(self):
        with self.lock(), ExitStack() as stack:
            catalog = stack.enter_context(self.catalog.snapshot()) if self.catalog is not None else None
            yield ShardSnapshot(self, catalog, stack)

    @contextmanager
    def revision_fence(self, expected):
        """Validate touched shards without rebuilding the candidate set."""
        catalog_revision, versions = expected
        catalog_fence = self.catalog.revision_fence(catalog_revision) if self.catalog else nullcontext(True)
        with self.lock(), catalog_fence as valid:
            if valid:
                valid = all(self.shard_version(shard) == revision for shard, revision in versions)
            yield valid

    def shard_version(self, shard):
        path = self.file(shard)
        if not path.is_file():
            return 0
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            return MutableGraph.version(db)


class ShardSnapshot:
    def __init__(self, store, catalog, stack):
        self.store = store
        self.catalog = ConceptEvidenceView(catalog) if catalog is not None else None
        self.stack = stack
        self.shards = {}

    @property
    def version(self):
        catalog = self.catalog.version if self.catalog is not None else None
        return catalog, tuple(sorted((key, view.version if view is not None else 0) for key, view in self.shards.items()))

    def shard(self, subject):
        key = self.store.shard_for(subject)
        if key not in self.shards:
            path = self.store.file(key)
            view = None
            if path.is_file():
                db = self.stack.enter_context(closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)))
                db.execute("BEGIN")
                view = ConceptEvidenceView(GraphSnapshot(db, {}, self.store.page_shift, MutableGraph.version(db),
                                                         target_block_rows=self.store.target_block_rows))
            self.shards[key] = view
        return self.shards[key]

    def row(self, subject, relation):
        return tuple(target for target in self.targets(subject, relation) if self.sources(subject, relation, target))

    def targets(self, subject, relation, *, after=0):
        view = self.shard(subject)
        local = view.view.targets(subject, relation, after=after) if view is not None else ()
        base = self.catalog.view.targets(subject, relation, after=after) if self.catalog is not None else ()
        yield from (target for target, _ in groupby(merge(local, base)))

    def sources(self, subject, relation, target):
        if self.catalog is not None and not (self.catalog.usable_node(subject) and self.catalog.usable_node(target)):
            return ()
        view = self.shard(subject)
        sources = set()
        if self.catalog is not None:
            sources.update(self.catalog.sources(subject, relation, target))
        if view is not None:
            current = view.view.db.execute(
                "SELECT source FROM graph_sources WHERE subject=? AND relation=? AND target=?",
                (subject, relation, target),
            )
            sources.difference_update(source for source, in current)
            sources.update(view.sources(subject, relation, target))
        return tuple(sorted(sources))

    def label(self, identity):
        if self.catalog is not None:
            row = self.catalog.view.db.execute("SELECT name FROM entities WHERE id=?", (identity,)).fetchone()
            if row is not None:
                return concept_label(row[0])
        return str(identity)
