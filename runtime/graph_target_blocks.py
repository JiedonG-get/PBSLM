"""Ordered chunks for mutable rows with large numbers of target IDs."""

from runtime.graph_overlay_codec import decode_page, encode_page


SCHEMA = """
CREATE TABLE IF NOT EXISTS graph_hubs (
    subject INTEGER NOT NULL, relation INTEGER NOT NULL, PRIMARY KEY (subject,relation)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS graph_target_pages (
    subject INTEGER NOT NULL, relation INTEGER NOT NULL, first INTEGER NOT NULL, data BLOB NOT NULL,
    PRIMARY KEY (subject,relation,first),
    FOREIGN KEY (subject,relation) REFERENCES graph_hubs(subject,relation)
) WITHOUT ROWID;
"""


def target_chunks(targets, limit):
    """Split a row into blocks with headroom for localized inserts."""
    ordered = sorted(targets)
    width = max(1, limit * 3 // 4)
    for start in range(0, len(ordered), width):
        batch = ordered[start:start + width]
        yield batch[0], {target: targets[target] for target in batch}


class GraphTargetBlocks:
    def __init__(self, db, limit):
        self.db = db
        self.limit = limit

    def contains_row(self, key):
        return self.db.execute("SELECT 1 FROM graph_hubs WHERE subject=? AND relation=?", key).fetchone() is not None

    def patches(self, key):
        for data, in self.db.execute(
            "SELECT data FROM graph_target_pages WHERE subject=? AND relation=? ORDER BY first", key
        ):
            yield decode_page(data)[key]

    def promote(self, key, targets):
        self.db.execute("INSERT INTO graph_hubs VALUES (?,?)", key)
        return self.write_blocks(key, target_chunks(targets, self.limit))

    def load(self, key, target):
        record = self.db.execute(
            """SELECT first,data FROM graph_target_pages WHERE subject=? AND relation=? AND first<=?
               ORDER BY first DESC LIMIT 1""", (*key, target),
        ).fetchone()
        if record is None:
            return 0, None
        return record

    def write_blocks(self, key, blocks):
        written = 0
        for low, targets in blocks:
            data = encode_page({key: targets})
            self.db.execute("INSERT OR REPLACE INTO graph_target_pages VALUES (?,?,?,?)", (*key, low, data))
            written += len(data)
        return written

    def replace_block(self, key, first, original, targets):
        if not targets:
            if original is not None:
                self.db.execute("DELETE FROM graph_target_pages WHERE subject=? AND relation=? AND first=?", (*key, first))
            return 0, original is not None
        if len(targets) <= self.limit:
            data = encode_page({key: targets})
            if data == original:
                return 0, False
            self.db.execute("INSERT OR REPLACE INTO graph_target_pages VALUES (?,?,?,?)", (*key, first, data))
            return len(data), True
        if original is not None:
            self.db.execute("DELETE FROM graph_target_pages WHERE subject=? AND relation=? AND first=?", (*key, first))
        return self.write_blocks(key, target_chunks(targets, self.limit)), True
