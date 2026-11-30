"""Durable interpreted observations and compositional answers with exact source revocation."""

from dataclasses import asdict
import hashlib
import json

from models.relational_program import RelationalProgram
from runtime.online_learning import Feedback, OnlineLearningSession


class NarrativeMemory:
    """Serialize active operation codes while the shared ledger retains original evidence."""

    def __init__(self, reader, checkpoint_sha256, *, threshold=0.):
        self.reader = reader.eval()
        self.threshold = threshold
        self.fingerprint = hashlib.sha256(f"pbslm.narrative.memory.v1:{checkpoint_sha256}:{threshold}".encode()).hexdigest()
        self.program = RelationalProgram()
        self.operations = []
        self.unresolved_sources = []

    def checkpoint(self):
        return json.dumps(self.operations, ensure_ascii=False, separators=(",", ":")).encode()

    def restore(self, raw):
        from models.narrative_reader import Instruction

        codes = json.loads(raw)
        if not isinstance(codes, list):
            raise ValueError("narrative snapshot must contain instruction codes")
        program = RelationalProgram()
        unresolved = []
        for code in codes:
            if set(code) != {"instruction", "event_id"} or not isinstance(code["event_id"], str):
                raise ValueError("invalid narrative instruction code")
            if code["instruction"] is None:
                unresolved.append(code["event_id"])
                continue
            instruction = Instruction(**code["instruction"])
            if instruction.operation in ("query", "before_query"):
                raise ValueError("queries cannot be stored as observations")
            program.apply(instruction, code["event_id"])
        self.program, self.operations, self.unresolved_sources = program, codes, unresolved

    def fit(self, records):
        instructions = self.reader.read([record.question for record in records]) if records else []
        codes = []
        for record, instruction in zip(records, instructions, strict=True):
            if record.slot != f"observation:{record.event_id}" or record.answer != "observed":
                raise ValueError("a narrative observation needs its own source slot and observed marker")
            if instruction is not None and instruction.operation in ("query", "before_query"):
                raise ValueError("confirmed narrative observations must contain an update")
            compiled = asdict(instruction) if instruction is not None and instruction.confidence >= self.threshold else None
            codes.append({"instruction": compiled, "event_id": record.event_id})
        self.restore(json.dumps(codes).encode())
        return {"instructions": len(codes), "compiled_snapshot_bytes": len(self.checkpoint()), "gradient_steps": 0}

    def generate_for(self, question, messages, *, max_new_tokens):
        instruction = self.reader.read([question])[0]
        answer = None
        evidence = ()
        if not self.unresolved_sources and instruction is not None and instruction.confidence >= self.threshold and instruction.operation in ("query", "before_query"):
            answer, evidence = self.program.apply(instruction, "query")
        return answer or "不确定", {"evidence": evidence, "operation": instruction.operation if instruction else None,
                                  "confidence": instruction.confidence if instruction else 0.,
                                  "unresolved_sources": tuple(self.unresolved_sources),
                                  "state_bytes": len(json.dumps(self.program.snapshot()).encode())}


def observation(event_id, text, source):
    return Feedback(event_id, f"observation:{event_id}", text, "observed", source)


class NarrativeSession:
    def __init__(self, reader, checkpoint_sha256, database, *, threshold=0., capacity=2048):
        self.adapter = NarrativeMemory(reader, checkpoint_sha256, threshold=threshold)
        self.ledger = OnlineLearningSession(self.adapter, database, capacity=capacity)

    def observe(self, event_id, text, source):
        return self.ledger.apply(observation(event_id, text, source))

    def revoke(self, event_id, target_id, source):
        return self.ledger.revoke(event_id, target_id=target_id, source=source)

    def answer(self, question):
        return self.ledger.generate([], question=question, expected_version=self.ledger.version)

    def close(self):
        self.ledger.close()
