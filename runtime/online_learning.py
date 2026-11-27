"""Persistent explicit feedback, adapter revisions, and selective revocation."""

from dataclasses import asdict, dataclass
import hashlib
import json
import sqlite3
import threading


QA_INSTRUCTION = (
    "Answer the current question briefly. Use currently confirmed information. "
    "If the answer is unknown, say that you don't know."
)


def question_messages(question, evidence=""):
    content = f"Question: {question}"
    if evidence:
        content = f"Confirmed observations, in arrival order:\n{evidence}\n\n{content}"
    return [{"role": "system", "content": QA_INSTRUCTION}, {"role": "user", "content": content}]


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _require_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")


@dataclass(frozen=True)
class Feedback:
    event_id: str
    slot: str
    question: str
    answer: str
    source: str

    def __post_init__(self):
        for field, value in asdict(self).items():
            _require_text(value, field)


def active_feedback(actions):
    """Resolve the latest unrevoked feedback for each slot in arrival order."""
    records = {}
    revoked = set()
    for action in actions:
        if action["operation"] == "apply":
            event = Feedback(**{field: value for field, value in action.items() if field != "operation"})
            records[event.event_id] = event
        elif action["operation"] == "revoke":
            target_id = action["target_id"]
            if target_id not in records or target_id in revoked:
                raise ValueError("revocation must target an existing, unrevoked feedback event")
            revoked.add(target_id)
        else:
            raise ValueError("unknown feedback operation")
    active = {}
    for event_id, event in records.items():
        if event_id not in revoked:
            active.pop(event.slot, None)
            active[event.slot] = event
    return tuple(active.values())


class OnlineLearningSession:
    """Serialize inference and updates against a versioned, frozen-base adapter.

    A feedback source identifies the explicit authority that supplied a label.
    The application retains responsibility for authenticating that authority.
    """

    def __init__(self, adapter, database, *, capacity=16):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.adapter = adapter
        self.capacity = capacity
        self._lock = threading.RLock()
        self._db = sqlite3.connect(database, check_same_thread=False, isolation_level=None)
        self._version = 0
        try:
            self._open()
        except BaseException:
            self._db.close()
            raise

    def _open(self):
        self._db.execute("BEGIN IMMEDIATE")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS adapter_state ("
            "singleton INTEGER PRIMARY KEY CHECK (singleton = 1), "
            "config TEXT NOT NULL, version INTEGER NOT NULL, "
            "sha256 TEXT NOT NULL, weights BLOB NOT NULL)"
        )
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS updates ("
            "version INTEGER PRIMARY KEY, event_id TEXT UNIQUE NOT NULL, "
            "action TEXT NOT NULL, receipt TEXT NOT NULL)"
        )
        config = _json({"schema": 1, "fingerprint": self.adapter.fingerprint, "capacity": self.capacity})
        current = self._db.execute("SELECT config, version, sha256, weights FROM adapter_state").fetchone()
        if current is None:
            weights = self.adapter.checkpoint()
            self._db.execute(
                "INSERT INTO adapter_state VALUES (1, ?, 0, ?, ?)",
                (config, hashlib.sha256(weights).hexdigest(), weights),
            )
        else:
            saved_config, self._version, checksum, weights = current
            if saved_config != config or checksum != hashlib.sha256(weights).hexdigest():
                raise ValueError("feedback database configuration or adapter checksum mismatch")
            self.adapter.restore(weights)
        self._db.commit()

    def close(self):
        with self._lock:
            self._db.close()

    @property
    def version(self):
        with self._lock:
            return self._version

    def audit(self):
        with self._lock:
            return [
                {"action": json.loads(action), **json.loads(receipt)}
                for action, receipt in self._db.execute("SELECT action, receipt FROM updates ORDER BY version")
            ]

    def _require_current_version(self, expected_version=None):
        if expected_version is not None and expected_version != self._version:
            raise RuntimeError("adapter revision expired before inference")
        (stored_version,) = self._db.execute("SELECT version FROM adapter_state").fetchone()
        if stored_version != self._version:
            raise RuntimeError("feedback database changed through another session; reopen it")

    def generate(self, messages, *, max_new_tokens=96, expected_version=None, question=None):
        with self._lock:
            self._require_current_version(expected_version)
            route = getattr(self.adapter, "generate_for", None)
            if question is not None and route is not None:
                answer, metrics = route(question, messages, max_new_tokens=max_new_tokens)
            else:
                answer, metrics = self.adapter.generate(messages, max_new_tokens=max_new_tokens)
            return answer, {**metrics, "adapter_version": self._version}

    @property
    def supports_streaming(self):
        return callable(getattr(self.adapter, "generate_stream", None))

    def generate_stream(self, messages, *, max_new_tokens, on_text, stop_event, question=None,
                        answer_prefix=""):
        with self._lock:
            self._require_current_version()
            answer, metrics = self.adapter.generate_stream(
                messages, max_new_tokens=max_new_tokens, on_text=on_text,
                stop_event=stop_event, question=question, answer_prefix=answer_prefix,
            )
            return answer, {**metrics, "adapter_version": self._version}

    def generate_frozen(self, messages, *, max_new_tokens):
        """Run a model call with the session's LoRA changes disabled."""
        with self._lock:
            answer, metrics = self.adapter.generate_frozen(messages, max_new_tokens=max_new_tokens)
            return answer, {**metrics, "adapter_version": None}

    def apply(self, feedback):
        if not isinstance(feedback, Feedback):
            raise TypeError("Feedback required")
        return self._update({"operation": "apply", **asdict(feedback)})

    def revoke(self, event_id, *, target_id, source):
        action = {"operation": "revoke", "event_id": event_id, "target_id": target_id, "source": source}
        for field, value in action.items():
            _require_text(value, field)
        return self._update(action)

    def _update(self, action):
        with self._lock:
            event_id = action["event_id"]
            payload = _json(action)
            self._db.execute("BEGIN IMMEDIATE")
            previous_weights = None
            try:
                prior = self._db.execute(
                    "SELECT action, receipt FROM updates WHERE event_id = ?", (event_id,),
                ).fetchone()
                if prior is not None:
                    if prior[0] != payload:
                        raise ValueError("feedback event ID already has a different payload")
                    self._db.rollback()
                    return {**json.loads(prior[1]), "replayed": True}
                version, previous_hash, weights = self._db.execute(
                    "SELECT version, sha256, weights FROM adapter_state",
                ).fetchone()
                if version != self._version:
                    raise RuntimeError("feedback database changed through another session; reopen it")
                actions = [json.loads(row[0]) for row in self._db.execute(
                    "SELECT action FROM updates ORDER BY version",
                )]
                old_active = active_feedback(actions)
                active = active_feedback((*actions, action))
                if len(active) > self.capacity:
                    raise ValueError("active feedback capacity exceeded")
                slot = action.get("slot")
                if slot is None:
                    slot = next(item["slot"] for item in actions if item["event_id"] == action["target_id"])
                if active == old_active:
                    training = {"steps": 0}
                    new_weights = weights
                else:
                    previous_weights = weights
                    training = self.adapter.fit(active)
                    new_weights = self.adapter.checkpoint()
                checksum = hashlib.sha256(new_weights).hexdigest()
                confirmed_answer = next((record.answer for record in active if record.slot == slot), None)
                receipt = {
                    "version": version + 1,
                    "before_sha256": previous_hash,
                    "adapter_sha256": checksum,
                    "slot": slot,
                    "active_feedback_ids": [record.event_id for record in active],
                    "confirmed_answer": confirmed_answer,
                    "training": training,
                }
                self._db.execute("INSERT INTO updates VALUES (?, ?, ?, ?)", (
                    receipt["version"], event_id, payload, _json(receipt),
                ))
                self._db.execute(
                    "UPDATE adapter_state SET version = ?, sha256 = ?, weights = ? WHERE singleton = 1",
                    (receipt["version"], checksum, new_weights),
                )
                self._db.commit()
                self._version = receipt["version"]
            except BaseException:
                self._db.rollback()
                if previous_weights is not None:
                    self.adapter.restore(previous_weights)
                raise
            return {**receipt, "replayed": False}
