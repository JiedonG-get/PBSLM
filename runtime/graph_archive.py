"""Stream an exact archive of stable IDs and reversible edits."""

from contextlib import closing
from hashlib import sha256
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from runtime.mutable_graph import FORMAT, TARGET_BLOCK_FORMAT, Edit, MutableGraph, json_bytes


ARCHIVE_FORMAT = "pbslm.mutable_graph.archive.v1"


def export_archive(graph, path):
    """Copy the logical graph state from one reader snapshot."""
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as work:
        pending = Path(work) / "archive.gz"
        with pending.open("xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as archive:
            digest = sha256()

            def write(value):
                entry = json_bytes(value) + b"\n"
                digest.update(entry)
                archive.write(entry)

            with graph.snapshot() as view:
                config, = view.db.execute("SELECT value FROM graph_meta WHERE key='config'").fetchone()
                write(["header", ARCHIVE_FORMAT, json.loads(config)])
                entities = 0
                for identity, name in view.db.execute("SELECT id,name FROM entities ORDER BY id"):
                    write(["entity", identity, name])
                    entities += 1
                for version, token, payload in view.db.execute("SELECT version,token,payload FROM graph_events ORDER BY version"):
                    write(["event", version, token, json.loads(graph.event_payload(payload))])
                outcome = {"entities": entities, "events": view.version, "sha256": digest.hexdigest()}
            archive.write(json_bytes(["footer", outcome]) + b"\n")
        path.hardlink_to(pending)
    return outcome


def restore_archive(path, database, *, base=None, base_identity=None):
    """Replay an archive in staging and publish only after validating its checksum."""
    database = Path(database)
    if database.exists():
        raise FileExistsError(database)
    with TemporaryDirectory(dir=database.parent) as work:
        pending = Path(work) / "graph.sqlite"
        digest = sha256()
        with closing(gzip.open(path, "rb")) as archive:
            header = archive.readline()
            kind, format_name, config = json.loads(header)
            if len(config) == 3 and config[0] == FORMAT:
                _, page_shift, identity = config
                target_block_rows = 0
            elif len(config) == 4 and config[0] == TARGET_BLOCK_FORMAT:
                _, page_shift, identity, target_block_rows = config
            else:
                raise ValueError("unsupported graph archive storage configuration")
            if (kind, format_name, identity) != ("header", ARCHIVE_FORMAT, base_identity):
                raise ValueError("graph archive format or immutable base identity differs")
            digest.update(header)
            with MutableGraph(pending, base=base, base_identity=base_identity, page_shift=page_shift,
                              target_block_rows=target_block_rows) as graph:
                receipt = replay_archive(archive, graph, digest)
                saved, = graph.db.execute("SELECT value FROM graph_meta WHERE key='config'").fetchone()
                if json.loads(saved) != config:
                    raise ValueError("archive configuration differs from the replayed store")
                graph.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        database.hardlink_to(pending)
    return receipt


def replay_archive(archive, graph, digest):
    entities = version = 0
    pending = []

    def flush_entities():
        if pending:
            expected, names = zip(*pending, strict=True)
            if graph.entity_ids(names) != expected:
                raise ValueError("entity order or IDs differ during archive replay")
            pending.clear()

    for raw in archive:
        entry = json.loads(raw)
        if entry[0] == "footer":
            flush_entities()
            expected = {"entities": entities, "events": version, "sha256": digest.hexdigest()}
            if entry[1:] != [expected] or archive.read(1):
                raise ValueError("graph archive checksum or logical record count differs")
            return expected
        digest.update(raw)
        if entry[0] == "entity" and version == 0:
            pending.append(tuple(entry[1:]))
            entities += 1
            if len(pending) == 4096:
                flush_entities()
            continue
        if entry[0] != "event":
            raise ValueError("unexpected graph archive record")
        flush_entities()
        _, next_version, token, payload = entry
        if set(payload) in ({"edits"}, {"edits", "metadata"}):
            receipt = graph.apply(token, [Edit(**item) for item in payload["edits"]], metadata=payload.get("metadata"))
        elif set(payload) == {"revoke"}:
            receipt = graph.revoke(token, payload["revoke"])
        else:
            raise ValueError("unexpected graph archive action")
        version += 1
        if receipt["replayed"] or receipt["version"] != next_version or version != next_version:
            raise ValueError("graph archive event order differs")
    raise ValueError("graph archive has no checksum footer")
