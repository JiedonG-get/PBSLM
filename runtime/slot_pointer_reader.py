"""Decode typed span-pointer scores back into exact evidence text."""

from collections import defaultdict
from math import exp, log1p

import numpy as np
import torch

from runtime.open_qa import normalized
from runtime.slot_pointer import MAX_SPAN, QUERY_LENGTH, WINDOW, SlotPointer, represent, symbols, tokenize, window_starts


class SlotPointerReader:
    def __init__(self, checkpoint, *, device="cpu"):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.device = torch.device(device)
        self.model = SlotPointer(lexical=state["settings"]["lexical"]).to(self.device).eval()
        self.model.load_state_dict(state["model"])
        self.parameters = sum(parameter.numel() for parameter in self.model.parameters())
        if self.parameters != state["settings"]["parameters"]:
            raise ValueError("span pointer parameter count differs from its training settings")
        self.steps = state["steps"]

    @torch.inference_mode()
    def batch(self, questions, passages, *, evidence_limit=32):
        pairs = []
        for index, (question, retrieved) in enumerate(zip(questions, passages, strict=True)):
            query, variables = symbols(question)
            query = represent(query[:QUERY_LENGTH], variables)
            for rank, passage in enumerate(retrieved, 1):
                pieces = tokenize(passage["text"])
                context = represent(pieces, variables)
                for offset in window_starts(len(context)):
                    pairs.append((index, rank, passage, query, context[offset:offset + WINDOW], pieces[offset:offset + WINDOW]))

        spans = [defaultdict(dict) for _ in questions]
        for start in range(0, len(pairs), 128):
            subset = pairs[start:start + 128]
            query = np.zeros((len(subset), QUERY_LENGTH, 2), dtype=np.int16)
            context = np.zeros((len(subset), WINDOW, 2), dtype=np.int16)
            for row, (_, _, _, q, p, _) in enumerate(subset):
                if q:
                    query[row, :len(q)] = q
                if p:
                    context[row, :len(p)] = p
            scores, null = self.model(torch.as_tensor(query, device=self.device, dtype=torch.long),
                                      torch.as_tensor(context, device=self.device, dtype=torch.long))
            values, positions = (scores.flatten(1) - null[:, None]).topk(8, dim=1)
            for local, (index, rank, passage, _, _, pieces) in enumerate(subset):
                text = passage["text"]
                for value, position in zip(values[local].tolist(), positions[local].tolist(), strict=True):
                    first, length = divmod(position, MAX_SPAN)
                    last = first + length
                    if last >= len(pieces) or value == -float("inf"):
                        continue
                    origin, stop = pieces[first][1], pieces[last][2]
                    answer = text[origin:stop]
                    key = normalized(answer)
                    if not key:
                        continue
                    per_source = spans[index][key]
                    title_key = normalized(passage["title"]) or str(passage["id"])
                    score = value - .35 * log1p(rank)
                    if title_key not in per_source or score > per_source[title_key]["margin"]:
                        per_source[title_key] = {"answer": answer, "margin": score, "offset": [origin, stop],
                                                "text": text, "title": passage["title"], "passage_id": passage["id"],
                                                "retrieval_score": passage["score"]}
        return [summarize(items, evidence_limit) for items in spans]

    def answer(self, question, passages, *, evidence_limit=32):
        return self.batch((question,), (passages,), evidence_limit=evidence_limit)[0]


def summarize(spans, limit):
    if not spans:
        return {"answer": None, "confidence": 0., "margin": None, "evidence": [], "agreement": 0}
    reported = []
    for candidates in spans.values():
        best = max(candidates.values(), key=lambda item: item["margin"])
        margin = best["margin"] + .25 * log1p(len(candidates) - 1)
        reported.append((margin, len(candidates), best))
    reported.sort(key=lambda item: item[0], reverse=True)
    margin, agreement, best = reported[0]
    return {"answer": best["answer"], "confidence": 1. / (1. + exp(-max(-60., min(60., margin)))),
            "margin": margin, "evidence": [entry for _, _, entry in reported[:limit]], "agreement": agreement}
