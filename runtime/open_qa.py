"""Offline lexical retrieval and auditable sub-100M extractive open-domain QA."""

from collections import Counter
from hashlib import sha256
from math import exp
from pathlib import Path
import re
import sqlite3
import string
from threading import RLock
import zlib

import torch


STOP_WORDS = frozenset("a an the is are was were be been being do does did of in on at to for and or by with from what which who whom whose when where how why as it its this that these those".split())


def normalized(text):
    text = text.lower().replace("_", " ")
    text = "".join(character for character in text if character not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(answer, aliases):
    return bool(answer) and any(normalized(answer) == normalized(alias) for alias in aliases)


def token_f1(answer, aliases):
    prediction = normalized(answer).split()
    best = 0.
    for alias in aliases:
        target = normalized(alias).split()
        intersection = sum((Counter(prediction) & Counter(target)).values())
        if intersection:
            precision, recall = intersection / len(prediction), intersection / len(target)
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


class LexicalKnowledge:
    def __init__(self, path):
        self.path = Path(path)
        self.database = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
        self._lock = RLock()
        self.database.execute("PRAGMA cache_size = -32768")
        self.database.execute("PRAGMA mmap_size = 0")

    def retrieve(self, question, limit=10, *, rerank=False):
        terms = list(dict.fromkeys(word.lower() for word in re.findall(r"[\w]+", question)
                                   if word.lower() not in STOP_WORDS and len(word) > 1))[:24]
        if not terms:
            return []
        query = " OR ".join('"' + word.replace('"', '') + '"' for word in terms)
        with self._lock:
            results = self.database.execute("SELECT rowid,bm25(search,2.0,1.0) AS score FROM search WHERE search MATCH ? "
                                            "ORDER BY score LIMIT ?", (query, max(limit, 50) if rerank else limit)).fetchall()
            passages = []
            for identity, score in results:
                row = self.database.execute("SELECT passages.text,documents.title,documents.source "
                                            "FROM passages JOIN documents ON documents.id=passages.document WHERE passages.id=?", (identity,)).fetchone()
                passages.append({"id": identity, "score": score, "text": zlib.decompress(row[0]).decode(),
                                 "title": row[1], "source": row[2]})
        if rerank:
            wanted = set(terms)
            for passage in passages:
                present = set(re.findall(r"[\w]+", passage["text"].lower()))
                title = set(re.findall(r"[\w]+", passage["title"].lower()))
                # A fixed feature score adds query coverage without consulting answer annotations.
                passage["coverage_score"] = len(wanted & present) / len(wanted) + .2 * len(wanted & title) / len(wanted)
                passage["hybrid_score"] = -passage["score"] * (1 + passage["coverage_score"])
            passages.sort(key=lambda item: item["hybrid_score"], reverse=True)
        return passages[:limit]

    def close(self):
        with self._lock:
            self.database.close()


class ExtractiveReader:
    def __init__(self, directory, *, device="cpu"):
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.directory = Path(directory)
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForQuestionAnswering.from_pretrained(directory, local_files_only=True).eval().to(device)
        self.device = device
        if device == "cuda":
            self.model.half()
        self.parameters = sum(parameter.numel() for parameter in self.model.parameters())
        if self.parameters >= 100000000:
            raise ValueError("open-QA reader exceeds the specified parameter budget")

    @torch.inference_mode()
    def _scores(self, question, passages, maximum_tokens):
        encoded = self.tokenizer([question] * len(passages), [item["text"] for item in passages],
                                 padding=True, truncation="only_second", max_length=maximum_tokens,
                                 return_offsets_mapping=True, return_tensors="pt")
        offsets = encoded.pop("offset_mapping")
        sequences = [encoded.sequence_ids(index) for index in range(len(passages))]
        output = self.model(**{name: value.to(self.device) for name, value in encoded.items()})
        starts, ends = output.start_logits.float().cpu(), output.end_logits.float().cpu()
        return starts, ends, offsets, sequences

    @torch.inference_mode()
    def answer(self, question, passages, *, maximum_tokens=384, maximum_answer=30):
        if not passages:
            return {"answer": None, "confidence": 0., "margin": None, "evidence": [], "agreement": 0}
        starts, ends, offsets, sequences = self._scores(question, passages, maximum_tokens)
        candidates = []
        for index, passage in enumerate(passages):
            valid = torch.tensor([sequence == 1 for sequence in sequences[index]]) & (offsets[index, :, 1] > offsets[index, :, 0])
            start = starts[index].masked_fill(~valid, -torch.inf)
            end = ends[index].masked_fill(~valid, -torch.inf)
            top_start = start.topk(min(16, int(valid.sum()))).indices.tolist()
            top_end = end.topk(min(16, int(valid.sum()))).indices.tolist()
            best = None
            for left in top_start:
                for right in top_end:
                    if left <= right < left + maximum_answer:
                        span_score = float(start[left] + end[right])
                        if best is None or span_score > best[0]:
                            best = span_score, left, right
            if best is None:
                continue
            span, left, right = best
            begin, finish = int(offsets[index, left, 0]), int(offsets[index, right, 1])
            answer = passage["text"][begin:finish]
            null = float(starts[index, 0] + ends[index, 0])
            margin = span - null
            candidates.append({"answer": answer, "margin": margin, "passage_id": passage["id"],
                               "offset": [begin, finish], "title": passage["title"], "retrieval_score": passage["score"],
                               "text": passage["text"], "source": passage["source"]})
        if not candidates:
            return {"answer": None, "confidence": 0., "margin": None, "evidence": [], "agreement": 0}
        best = max(candidates, key=lambda item: item["margin"])
        agreement = len({candidate["title"].lower() for candidate in candidates
                         if normalized(candidate["answer"]) == normalized(best["answer"])})
        confidence = 1 / (1 + exp(-max(-60., min(60., best["margin"]))))
        return {"answer": best["answer"], "confidence": confidence, "margin": best["margin"],
                "evidence": sorted(candidates, key=lambda item: item["margin"], reverse=True)[:3], "agreement": agreement}


class NativeExtractiveReader(ExtractiveReader):
    def __init__(self, checkpoint, tokenizer, *, device="cpu"):
        from models.native_qa_reader import load_native_reader
        from runtime.duplex_tokens import DuplexTokenizer

        self.model, self.checkpoint = load_native_reader(checkpoint, device)
        if self.checkpoint["settings"]["tokenizer_sha256"] != sha256(Path(tokenizer).read_bytes()).hexdigest():
            raise ValueError("native reader tokenizer differs from its training source")
        self.tokenizer = DuplexTokenizer.load(tokenizer)
        self.device = device
        self.parameters = sum(parameter.numel() for parameter in self.model.parameters())
        if self.parameters >= 100000000:
            raise ValueError("native reader exceeds the specified parameter budget")

    @torch.inference_mode()
    def _scores(self, question, passages, maximum_tokens):
        from runtime.duplex_tokens import START

        sequences, offsets, ids, question_lengths = [], [], [], []
        for passage in passages:
            text = f"Question: {question}\nContext: {passage['text']}"
            begin = len(text) - len(passage["text"])
            encoded = self.tokenizer.encode_with_offsets(text)
            tokens = [START, *encoded.ids[:maximum_tokens - 1]]
            source_offsets = [(0, 0), *encoded.offsets[:maximum_tokens - 1]]
            question_lengths.append(sum(last <= begin for first, last in source_offsets))
            offsets.append([(max(0, first - begin), max(0, last - begin)) if first >= begin else (0, 0)
                            for first, last in source_offsets])
            sequences.append([1 if first >= begin and last > first else None for first, last in source_offsets])
            ids.append(tokens)
        lengths = torch.tensor([len(tokens) for tokens in ids])
        inputs = torch.zeros(len(ids), int(lengths.max()), dtype=torch.long, device=self.device)
        coordinates = torch.zeros(len(ids), inputs.size(1), 2, dtype=torch.long)
        for index, tokens in enumerate(ids):
            inputs[index, :len(tokens)] = torch.tensor(tokens, device=self.device)
            coordinates[index, :len(tokens)] = torch.tensor(offsets[index])
            sequences[index].extend([None] * (inputs.size(1) - len(tokens)))
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
            logits = self.model(inputs, lengths, torch.tensor(question_lengths)).float().cpu()
        return logits[..., 0], logits[..., 1], coordinates, sequences
