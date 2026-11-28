"""Measure confirmed native updates, selective revocation, and retained text behavior."""

import argparse
from contextlib import closing
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch

from evaluation.provenance import capture
from models.duplex_lm import file_sha256, load_checkpoint
from runtime.duplex import DuplexEngine, Pulse, THINK_EVERY
from runtime.duplex_memory import NativeMemory
from runtime.duplex_tokens import SPEAK, DuplexTokenizer
from runtime.online_learning import Feedback, OnlineLearningSession
from training.train_duplex_text import write_json


DEVELOPMENT = (
    {"id": "en-badge", "language": "en", "train": "Where should I pick up the coral badge?",
     "query": "Where should I pick up the coral badge?", "paraphrase": "Where do I collect the coral badge?",
     "old": "Birch Arcade", "wrong": "Marble Pavilion"},
    {"id": "en-tablet", "language": "en", "train": "Where is the assigned collection spot for a tablet?",
     "query": "Where is the assigned collection spot for a tablet?",
     "paraphrase": "Where do I go to collect the tablet?",
     "old": "Frost Alcove", "wrong": "Apricot Gate"},
    {"id": "zh-tool", "language": "zh", "train": "请问蓝色工具箱的领取点在哪里？",
     "query": "请问蓝色工具箱的领取点在哪里？", "paraphrase": "我要领蓝色工具箱，该去哪儿？",
     "old": "秋杉廊", "wrong": "雨桥亭"},
    {"id": "zh-lamp", "language": "zh", "train": "领走纸灯应该去哪里？",
     "query": "领走纸灯应该去哪里？", "paraphrase": "纸灯的领取地方在哪里？",
     "old": "浅云台", "wrong": "石竹门"},
)
HOLDOUT = (
    {"id": "en-key", "language": "en", "train": "Where should I pick up the velvet key?",
     "query": "Where should I pick up the velvet key?", "paraphrase": "Where can the velvet key be collected?",
     "old": "Willow Rotunda", "wrong": "Topaz Studio"},
    {"id": "en-pass", "language": "en", "train": "Where is the pickup desk for the ferry pass?",
     "query": "Where is the pickup desk for the ferry pass?", "paraphrase": "Where do I get the ferry pass?",
     "old": "Linden Courtyard", "wrong": "Ochre Deck"},
    {"id": "zh-scroll", "language": "zh", "train": "请问墨卷的领取点在哪里？",
     "query": "请问墨卷的领取点在哪里？", "paraphrase": "我要领墨卷，得去哪里呢？",
     "old": "云苇阁", "wrong": "竹泉亭"},
    {"id": "zh-umbrella", "language": "zh", "train": "领走花伞该去哪里？",
     "query": "领走花伞该去哪里？", "paraphrase": "花伞的领取地方在哪里？",
     "old": "池桐院", "wrong": "早榆门"},
)
PRESERVATION = (("en", "What is the capital of France?"), ("en", "Say hello."),
                ("zh", "中国的首都是哪里？"), ("zh", "请说你好。"))
SOURCES = (
    "evaluation/duplex_memory_replay.py", "runtime/duplex.py", "runtime/duplex_memory.py",
    "runtime/online_learning.py", "models/duplex_lm.py", "runtime/duplex_tokens.py",
)


@torch.inference_mode()
def answer(engine, language, text):
    cursor = engine.initial(language)
    ids, _, _ = Pulse(text=text).wire(engine.tokenizer)
    cursor = engine.advance(cursor, [*ids, SPEAK], copy_positions=range(1, len(ids) - 1))
    words = []
    budget = 32
    tokens_since_thought = 0
    while budget:
        if tokens_since_thought >= THINK_EVERY:
            cursor = engine.candidate(cursor, thought=True, token_budget=budget).cursor
            tokens_since_thought = 0
        candidate = engine.candidate(cursor, token_budget=budget)
        if candidate.ended:
            break
        words.append(candidate.text)
        tokens_since_thought += candidate.tokens
        budget -= candidate.tokens
        cursor = candidate.cursor
    return "".join(words)


def hit(text, reference):
    return reference.casefold() in text.casefold()


def evidence_fit(model, tokenizer, checkpoint, precision, directory, cases):
    memory = NativeMemory(model, tokenizer, checkpoint, precision=precision)
    engine = DuplexEngine(model, tokenizer, precision=precision, auxiliary_memory=memory)
    path = directory / "ledger.sqlite3"
    observations = []

    def material(stage):
        return {
            "stage": stage,
            "cases": [
                {"id": case["id"], "old": case["old"], "wrong": case["wrong"],
                 "exact_question": answer(engine, case["language"], case["query"]),
                 "paraphrase": answer(engine, case["language"], case["paraphrase"])}
                for case in cases
            ],
            "preservation": [answer(engine, language, question) for language, question in PRESERVATION],
        }

    source = "synthetic verified feedback"
    with closing(OnlineLearningSession(memory, path)) as learner:
        observations.append(material("before"))
        for case in cases:
            learner.apply(Feedback(f"{case['id']}-old", case["id"], case["train"], case["old"], source))
        observations.append(material("learn"))
        prior = learner.audit()[-1]["adapter_sha256"]
        changed = cases[0]
        learner.apply(Feedback("incorrect", changed["id"], changed["train"], changed["wrong"], source))
        observations.append(material("incorrect"))
        receipt = learner.revoke("undo", target_id="incorrect", source=source)
        observations.append(material("revoke"))
        audit = learner.audit()
    restored = NativeMemory(model, tokenizer, checkpoint, precision=precision)
    with closing(OnlineLearningSession(restored, path)) as reopened:
        engine.auxiliary_memory = restored
        observations.append(material("reopen"))
        persisted = reopened.version == receipt["version"] and reopened.audit() == audit
    for stage in observations:
        stage["exact_question_old_hits"] = sum(hit(row["exact_question"], row["old"]) for row in stage["cases"])
        stage["paraphrase_old_hits"] = sum(hit(row["paraphrase"], row["old"]) for row in stage["cases"])
        stage["corrupted_slot_reports_wrong_value"] = hit(stage["cases"][0]["exact_question"], cases[0]["wrong"])
        stage["preservation_identical"] = sum(
            result == initial for result, initial in zip(stage["preservation"], observations[0]["preservation"], strict=True)
        )
    return {
        "observations": observations, "audit": audit, "undo_restored_checkpoint_bytes": receipt["adapter_sha256"] == prior,
        "reopened_ledger_identical": persisted, "reopened_predictions_identical":
            observations[-1]["cases"] == observations[-2]["cases"],
        "mean_feedback_model_seconds": mean(row["training"]["seconds"] for row in audit),
        "ledger_bytes": path.stat().st_size,
        "scope": "Forced-speak diagnostic for an auxiliary readout. The route policy is not evaluated here.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("provide a new output path")
    model, _ = load_checkpoint(args.checkpoint, args.tokenizer)
    tokenizer = DuplexTokenizer.load(args.tokenizer)
    model.to(args.device)
    precision = "float16" if args.device == "cuda" else "float32"
    with TemporaryDirectory() as root:
        results = evidence_fit(model, tokenizer, args.checkpoint, precision, Path(root),
                               DEVELOPMENT if args.development else HOLDOUT)
    write_json(args.output, {
        "format": "pbslm.duplex.memory_replay.v1", "checkpoint_sha256": file_sha256(args.checkpoint),
        "tokenizer_sha256": file_sha256(args.tokenizer), "device": args.device,
        "provenance": capture(SOURCES), "split": "development" if args.development else "holdout", **results,
    })


if __name__ == "__main__":
    main()
