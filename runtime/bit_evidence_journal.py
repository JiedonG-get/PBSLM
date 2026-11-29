"""Persist reversible XOR masks while rewriting only the affected evidence pages."""

from hashlib import sha256
import sqlite3

from runtime.bit_evidence import BitEvidence, decode_page, encode_page


class BitEvidenceJournal:
    def __init__(self, path, base):
        self.base = base
        self.pages = dict(base.pages)
        self.database = sqlite3.connect(path, isolation_level=None)
        try:
            self.database.execute("PRAGMA journal_mode = WAL")
            self.database.execute("PRAGMA synchronous = FULL")
            self.database.execute("BEGIN IMMEDIATE")
            self.database.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY CHECK(id=1), digest TEXT)")
            self.database.execute("CREATE TABLE IF NOT EXISTS pages (page INTEGER PRIMARY KEY, mode INTEGER, delta BLOB)")
            self.database.execute("CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, delta BLOB NOT NULL, active INTEGER NOT NULL)")
            digest = sha256(base.dumps()).hexdigest()
            row = self.database.execute("SELECT digest FROM metadata WHERE id=1").fetchone()
            if row is None:
                self.database.execute("INSERT INTO metadata VALUES (1, ?)", (digest,))
            elif row != (digest,):
                raise ValueError("bit evidence journal belongs to another base")
            self.database.commit()
        except BaseException:
            self.database.close()
            raise

    def close(self):
        self.database.close()

    def read(self):
        changes = ((page, decode_page(mode, payload)) for page, mode, payload in self.database.execute(
            "SELECT page, mode, delta FROM pages ORDER BY page"
        ))
        return self.base ^ BitEvidence(self.base.size, tuple(changes))

    def _flip(self, delta):
        for page, bits in delta.pages:
            row = self.database.execute("SELECT mode, delta FROM pages WHERE page=?", (page,)).fetchone()
            if row is not None:
                bits ^= decode_page(*row)
            if bits:
                mode, payload = encode_page(bits)
                self.database.execute("INSERT OR REPLACE INTO pages VALUES (?, ?, ?)", (page, mode, payload))
            else:
                self.database.execute("DELETE FROM pages WHERE page=?", (page,))

    def apply(self, event_id, delta):
        if not event_id or delta.size != self.base.size:
            raise ValueError("an event ID and a matching address universe are required")
        payload = delta.dumps()
        self.database.execute("BEGIN IMMEDIATE")
        try:
            row = self.database.execute("SELECT delta FROM events WHERE id=?", (event_id,)).fetchone()
            if row is not None and row[0] != payload:
                raise ValueError("event ID is already bound to another delta")
            if row is None:
                self._flip(delta)
                self.database.execute("INSERT INTO events VALUES (?, ?, 1)", (event_id, payload))
            self.database.commit()
            return row is None
        except BaseException:
            self.database.rollback()
            raise

    def revoke(self, event_id):
        self.database.execute("BEGIN IMMEDIATE")
        try:
            row = self.database.execute("SELECT delta, active FROM events WHERE id=?", (event_id,)).fetchone()
            if row is None:
                raise ValueError("revocation must identify an existing XOR event")
            payload, active = row
            if active:
                self._flip(BitEvidence.loads(payload))
                self.database.execute("UPDATE events SET active=0 WHERE id=?", (event_id,))
            self.database.commit()
            return bool(active)
        except BaseException:
            self.database.rollback()
            raise
