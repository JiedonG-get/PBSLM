"""Offline lexical retrieval and auditable sub-100M extractive open-domain QA."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from math import exp, log1p
from pathlib import Path
import re
import sqlite3
import string
from threading import RLock
import zlib

import torch


STOP_WORDS = frozenset("a an the is are was were be been being do does did of in on at to for and or by with from what which who whom whose when where how why as it its this that these those".split())


def query_terms(question):
    return tuple(dict.fromkeys(word.lower() for word in re.findall(r"[^\W_]+", question)
                               if word.lower() not in STOP_WORDS and len(word) > 1))[:24]


def fts_expression(terms):
    return " OR ".join(f'"{term}"' for term in terms)


def normalized(text):
    text = text.lower().replace("_", " ")
    text = "".join(character for character in text if character not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def benchmark_normalizer(dataset):
    if dataset == "trivia_qa":
        remove = str.maketrans({character: " " for character in string.punctuation + "‘’´`"})
    elif dataset == "nq_open":
        remove = str.maketrans("", "", string.punctuation)
    else:
        return normalized

    def normalize(text):
        return " ".join(re.sub(r"\b(a|an|the)\b", " ", text.lower().translate(remove)).split())

    return normalize


def exact_match(answer, aliases, *, normalize=normalized):
    return bool(answer) and any(normalize(answer) == normalize(alias) for alias in aliases)


def token_f1(answer, aliases, *, normalize=normalized):
    prediction = normalize(answer).split()
    best = 0.
    for alias in aliases:
        target = normalize(alias).split()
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
        self._term_lookup = False
        self.database.execute("PRAGMA cache_size = -32768")
        self.database.execute("PRAGMA mmap_size = 0")
        self._paged = self.database.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='passage_pages'"
        ).fetchone() is not None
        if self._paged:
            self._page = lru_cache(maxsize=16)(self._page)

    def retrieve(self, question, limit=10, *, rerank=False, focused=False):
        if limit < 1 or (rerank and focused):
            raise ValueError("choose one retrieval policy and a positive result count")
        terms = query_terms(question)
        if not terms:
            return []
        with self._lock:
            if focused:
                return self._focused(terms, limit)
            passages = [self._passage(identity, score) for identity, score in
                        self._ranked(fts_expression(terms), max(limit, 50) if rerank else limit)]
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

    def _ranked(self, query, limit):
        return self.database.execute(
            "SELECT rowid,bm25(search,2.0,1.0) AS score FROM search WHERE search MATCH ? "
            "ORDER BY score, rowid LIMIT ?", (query, limit),
        ).fetchall()

    def _passage(self, identity, score):
        if self._paged:
            page, start, finish, title, source = self.database.execute(
                "SELECT p.page,p.first_byte,p.last_byte,d.title,d.source FROM passages AS p "
                "JOIN passage_pages AS g ON g.id=p.page JOIN documents AS d ON d.id=g.document WHERE p.id=?",
                (identity,),
            ).fetchone()
            text = self._page(page)[start:finish]
        else:
            blob, title, source = self.database.execute(
                "SELECT passages.text,documents.title,documents.source FROM passages "
                "JOIN documents ON documents.id=passages.document WHERE passages.id=?", (identity,),
            ).fetchone()
            text = zlib.decompress(blob)
        return {"id": identity, "score": score, "text": text.decode(),
                "title": title, "source": source}

    def _page(self, page):
        (blob,) = self.database.execute("SELECT body FROM passage_pages WHERE id=?", (page,)).fetchone()
        return zlib.decompress(blob)

    def passages_by_id(self, positions):
        with self._lock:
            return [self._passage(identity, score) for identity, score in positions]

    def _frequencies(self, terms):
        if not self._term_lookup:
            self.database.execute("CREATE VIRTUAL TABLE temp.query_tokens USING fts5(text, tokenize='porter unicode61')")
            self.database.execute("CREATE VIRTUAL TABLE temp.query_terms USING fts5vocab(temp,query_tokens,'instance')")
            self.database.execute("CREATE VIRTUAL TABLE temp.search_terms USING fts5vocab(main,search,'row')")
            self._term_lookup = True
        self.database.execute("DELETE FROM temp.query_tokens")
        self.database.executemany("INSERT INTO temp.query_tokens(rowid,text) VALUES (?,?)", enumerate(terms, 1))
        frequencies = {}
        stems = self.database.execute("SELECT doc,term FROM temp.query_terms").fetchall()
        for index, stem in stems:
            row = self.database.execute("SELECT doc FROM temp.search_terms WHERE term=?", (stem,)).fetchone()
            if row:
                frequencies[terms[index - 1]] = row[0]
        return frequencies

    def _focused(self, terms, limit):
        frequencies = self._frequencies(terms)
        if not frequencies:
            return []
        rare = sorted(frequencies, key=frequencies.get)
        anchors = rare[:min(3, (len(rare) + 1) // 2)]
        other = [term for term in terms if term in frequencies and term not in anchors]
        anchor_query = fts_expression(anchors)
        searches = [(anchor_query, 1.)]
        if other:
            searches.insert(0, (f"({anchor_query}) AND ({fts_expression(other)})", 1.))
            searches.append((f"title : ({anchor_query}) AND ({fts_expression(other)})", .7))
        scores = {}
        for query, weight in searches:
            for rank, (identity, bm25) in enumerate(self._ranked(query, max(24, limit * 4)), 1):
                prior, _ = scores.get(identity, (0., bm25))
                scores[identity] = (prior + weight / (12 + rank), bm25)
        candidates = []
        weights = {term: 1. / log1p(frequency) for term, frequency in frequencies.items()}
        total_weight = sum(weights.values())
        for identity, (rank_score, bm25) in scores.items():
            passage = self._passage(identity, bm25)
            present = set(re.findall(r"[^\W_]+", passage["text"].lower()))
            title = set(re.findall(r"[^\W_]+", passage["title"].lower()))
            coverage = sum(weights[term] for term in weights.keys() & present) / total_weight
            title_coverage = sum(weights[term] for term in weights.keys() & title) / total_weight
            candidates.append((rank_score * (1 + .8 * coverage + .15 * title_coverage), passage))
        # Overlapping windows from the same article share evidence. Retain at most
        # two initially, then fill any remaining places from the ordered pool.
        ranked = sorted(candidates, key=lambda item: (-item[0], item[1]["id"]))
        by_title = Counter()
        selected, deferred = [], []
        for _, passage in ranked:
            title = normalized(passage["title"])
            if by_title[title] >= 2:
                deferred.append(passage)
            else:
                selected.append(passage)
                by_title[title] += 1
        return (selected + deferred)[:limit]

    def close(self):
        with self._lock:
            if self._paged:
                self._page.cache_clear()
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
    def answer(self, question, passages, *, maximum_tokens=384, maximum_answer=30, evidence_limit=3,
               spans_per_passage=1):
        if spans_per_passage < 1:
            raise ValueError("spans_per_passage must be positive")
        if not passages:
            return {"answer": None, "confidence": 0., "margin": None, "evidence": [], "agreement": 0}
        starts, ends, offsets, sequences = self._scores(question, passages, maximum_tokens)
        candidates = []
        for index, passage in enumerate(passages):
            valid = torch.tensor([sequence == 1 for sequence in sequences[index]]) & (offsets[index, :, 1] > offsets[index, :, 0])
            start = starts[index].masked_fill(~valid, -torch.inf)
            end = ends[index].masked_fill(~valid, -torch.inf)
            count = min(16, int(valid.sum()))
            if count == 0:
                continue
            top_start = start.topk(count)
            top_end = end.topk(count)
            width = top_end.indices[None, :] - top_start.indices[:, None]
            legal = (width >= 0) & (width < maximum_answer)
            if not legal.any():
                continue
            pairs = top_start.values[:, None] + top_end.values[None, :]
            scores = pairs.masked_fill(~legal, -torch.inf)
            null = float(starts[index, 0] + ends[index, 0])
            flat = scores.flatten()
            choices = ([int(flat.argmax())] if spans_per_passage == 1
                       else flat.argsort(descending=True, stable=True).tolist())
            seen = set()
            for choice in choices:
                left_index, right_index = divmod(choice, count)
                if not legal[left_index, right_index]:
                    break
                left, right = int(top_start.indices[left_index]), int(top_end.indices[right_index])
                begin, finish = int(offsets[index, left, 0]), int(offsets[index, right, 1])
                answer = passage["text"][begin:finish]
                key = normalized(answer)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append({"answer": answer, "margin": float(flat[choice]) - null,
                                   "passage_id": passage["id"], "offset": [begin, finish],
                                   "title": passage["title"], "retrieval_score": passage["score"],
                                   "text": passage["text"], "source": passage["source"]})
                if len(seen) == spans_per_passage:
                    break
        if not candidates:
            return {"answer": None, "confidence": 0., "margin": None, "evidence": [], "agreement": 0}
        best = max(candidates, key=lambda item: item["margin"])
        agreement = len({candidate["title"].lower() for candidate in candidates
                         if normalized(candidate["answer"]) == normalized(best["answer"])})
        confidence = 1 / (1 + exp(-max(-60., min(60., best["margin"]))))
        return {"answer": best["answer"], "confidence": confidence, "margin": best["margin"],
                "evidence": sorted(candidates, key=lambda item: item["margin"], reverse=True)[:evidence_limit],
                "agreement": agreement}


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
