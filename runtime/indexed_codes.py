"""Locally updated, indexed knowledge codes with an append-only transactional audit."""

from dataclasses import asdict
import hashlib
import json
import sqlite3
from threading import RLock

from runtime.online_learning import Feedback


def wire(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def pack_address(key):
    site, region, attribute = key
    return (site << 5) | (region << 1) | attribute


def unpack_address(value):
    return value >> 5, (value >> 1) & 15, value & 1


class IndexedCodes:
    def __init__(self, database):
        self.database = database

    def get(self, key):
        row = self.database.execute("SELECT value FROM code_current WHERE address = ?", (pack_address(key),)).fetchone()
        return row[0] if row is not None else None

    def items(self):
        return ((unpack_address(key), value) for key, value in self.database.execute("SELECT address, value FROM code_current"))


class IndexedCodeSession:
    """Commit one affected code and one audit event with a bounded SQLite page cache."""

    def __init__(self, adapter, database):
        self.adapter = adapter
        self._lock = RLock()
        self._db = sqlite3.connect(database, check_same_thread=False, isolation_level=None)
        try:
            if self._db.execute("SELECT 1 FROM sqlite_master WHERE name = 'adapter_state'").fetchone():
                raise ValueError("this is a snapshot journal; select its snapshot mode")
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.execute("PRAGMA synchronous = FULL")
            self._db.execute("PRAGMA cache_size = -4096")
            self._db.execute("PRAGMA journal_size_limit = 8388608")
            self._open()
        except BaseException:
            self._db.close()
            raise
        adapter._overlay = IndexedCodes(self._db)

    def _open(self):
        self._db.execute("BEGIN IMMEDIATE")
        self._db.execute("CREATE TABLE IF NOT EXISTS code_meta (singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
                         "fingerprint TEXT NOT NULL, version INTEGER NOT NULL, commitment TEXT NOT NULL, active INTEGER NOT NULL)")
        self._db.execute("CREATE TABLE IF NOT EXISTS code_events (version INTEGER PRIMARY KEY, event_id TEXT UNIQUE NOT NULL, "
                         "action TEXT NOT NULL, receipt TEXT NOT NULL)")
        self._db.execute("CREATE TABLE IF NOT EXISTS code_current (address INTEGER PRIMARY KEY, "
                         "value INTEGER NOT NULL CHECK(value BETWEEN 0 AND 15), event_version INTEGER NOT NULL)")
        self._db.execute("CREATE INDEX IF NOT EXISTS code_slot ON code_events "
                         "(json_extract(action, '$.slot'), version DESC) WHERE json_extract(action, '$.operation') = 'apply'")
        self._db.execute("CREATE UNIQUE INDEX IF NOT EXISTS code_revocations ON code_events "
                         "(json_extract(action, '$.target_id')) WHERE json_extract(action, '$.operation') = 'revoke'")
        row = self._db.execute("SELECT fingerprint, version FROM code_meta").fetchone()
        if row is None:
            initial = hashlib.sha256(self.adapter.fingerprint.encode()).hexdigest()
            self._db.execute("INSERT INTO code_meta VALUES (1, ?, 0, ?, 0)", (self.adapter.fingerprint, initial))
            self._version = 0
        else:
            if row[0] != self.adapter.fingerprint:
                raise ValueError("indexed knowledge journal belongs to a different reader or base code")
            self._version = row[1]
        self._db.commit()

    def close(self):
        with self._lock:
            self._db.close()

    @property
    def version(self):
        with self._lock:
            return self._version

    def require_current(self, expected_version=None):
        with self._lock:
            if expected_version is not None and expected_version != self._version:
                raise RuntimeError("knowledge revision expired before inference")
            (current,) = self._db.execute("SELECT version FROM code_meta").fetchone()
            if current != self._version:
                raise RuntimeError("indexed knowledge changed through another session; reopen it")

    def generate(self, messages, *, max_new_tokens=96, expected_version=None, question=None):
        with self._lock:
            self._db.execute("BEGIN")
            try:
                self.require_current(expected_version)
                if question is None:
                    raise ValueError("a question is required for discrete knowledge generation")
                answer, metrics = self.adapter.generate_for(question, messages, max_new_tokens=max_new_tokens)
                self._db.commit()
                return answer, {**metrics, "adapter_version": self._version}
            except BaseException:
                self._db.rollback()
                raise

    def audit(self):
        with self._lock:
            return [{"action": json.loads(action), **json.loads(receipt)}
                    for action, receipt in self._db.execute("SELECT action, receipt FROM code_events ORDER BY version")]

    def statistics(self):
        with self._lock:
            version, commitment, active = self._db.execute("SELECT version, commitment, active FROM code_meta").fetchone()
            pages = self._db.execute("PRAGMA page_count").fetchone()[0]
            page_size = self._db.execute("PRAGMA page_size").fetchone()[0]
            return {"version": version, "state_commitment": commitment, "active_codes": active,
                    "database_page_bytes": pages * page_size, "configured_cache_bytes": 4096 * 1024}

    def apply(self, feedback):
        if not isinstance(feedback, Feedback):
            raise TypeError("Feedback required")
        return self._update({"operation": "apply", **asdict(feedback)})

    def revoke(self, event_id, *, target_id, source):
        if any(not isinstance(item, str) or not item.strip() for item in (event_id, target_id, source)):
            raise ValueError("revocation identifiers and source must be nonempty text")
        return self._update({"operation": "revoke", "event_id": event_id, "target_id": target_id, "source": source})

    def _update(self, action):
        with self._lock:
            payload = wire(action)
            self._db.execute("BEGIN IMMEDIATE")
            try:
                prior = self._db.execute("SELECT action, receipt FROM code_events WHERE event_id = ?", (action["event_id"],)).fetchone()
                if prior is not None:
                    if prior[0] != payload:
                        raise ValueError("feedback event ID already has a different payload")
                    self._db.rollback()
                    return {**json.loads(prior[1]), "replayed": True}
                self.require_current()
                version, previous, active = self._db.execute("SELECT version, commitment, active FROM code_meta").fetchone()
                next_version = version + 1
                if action["operation"] == "apply":
                    record = Feedback(**{key: value for key, value in action.items() if key != "operation"})
                    address = self.adapter.reader.read([record.question])[0]
                    key, value = self.adapter.checked_code(record, address)
                    packed = pack_address(key)
                    prior_code = self._db.execute("SELECT 1 FROM code_current WHERE address = ?", (packed,)).fetchone()
                    active += prior_code is None
                    self._db.execute("INSERT INTO code_current VALUES (?, ?, ?) ON CONFLICT(address) DO UPDATE SET "
                                     "value = excluded.value, event_version = excluded.event_version", (packed, value, next_version))
                    slot = record.slot
                else:
                    saved = self._db.execute(
                        "SELECT version, action, receipt FROM code_events WHERE event_id = ? "
                        "AND json_extract(action, '$.operation') = 'apply' "
                        "AND NOT EXISTS (SELECT 1 FROM code_events AS revoke "
                        "WHERE json_extract(revoke.action, '$.target_id') = ?)",
                        (action["target_id"], action["target_id"]),
                    ).fetchone()
                    if saved is None:
                        raise ValueError("revocation must target an existing unrevoked update")
                    target_version, target_action, target_receipt = saved
                    slot = json.loads(target_action)["slot"]
                    key = tuple(json.loads(target_receipt)["address"])
                    packed = pack_address(key)
                    current = self._db.execute("SELECT value, event_version FROM code_current WHERE address = ?", (packed,)).fetchone()
                    if current is not None and current[1] == target_version:
                        previous_code = self._db.execute(
                            "SELECT entry.version, json_extract(entry.action, '$.answer') FROM code_events AS entry "
                            "WHERE json_extract(entry.action, '$.slot') = ? AND entry.version < ? "
                            "AND json_extract(entry.action, '$.operation') = 'apply' "
                            "AND NOT EXISTS (SELECT 1 FROM code_events AS revoke "
                            "WHERE json_extract(revoke.action, '$.target_id') = entry.event_id) "
                            "ORDER BY entry.version DESC LIMIT 1", (slot, target_version),
                        ).fetchone()
                        if previous_code is None:
                            self._db.execute("DELETE FROM code_current WHERE address = ?", (packed,))
                            active -= 1
                        else:
                            self._db.execute("UPDATE code_current SET value = ?, event_version = ? WHERE address = ?",
                                             (int(previous_code[1]), previous_code[0], packed))
                    row = self._db.execute("SELECT value FROM code_current WHERE address = ?", (packed,)).fetchone()
                    value = row[0] if row else None
                commitment = hashlib.sha256(bytes.fromhex(previous) + payload.encode()).hexdigest()
                receipt = {"version": next_version, "slot": slot, "address": key,
                           "state_commitment": commitment, "previous_commitment": previous,
                           "confirmed_answer": str(value) if value is not None else None,
                           "active_codes": active, "training": {"local_code_updates": 1, "gradient_steps": 0}}
                self._db.execute("INSERT INTO code_events VALUES (?, ?, ?, ?)",
                                 (next_version, action["event_id"], payload, wire(receipt)))
                self._db.execute("UPDATE code_meta SET version = ?, commitment = ?, active = ?",
                                 (next_version, commitment, active))
                self._db.commit()
                self._version = next_version
            except BaseException:
                self._db.rollback()
                raise
            return {**receipt, "replayed": False}
