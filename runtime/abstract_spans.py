"""Generate candidate answer addresses using typed expressions in a passage."""

from collections import Counter
from functools import lru_cache
from heapq import nlargest
from math import log1p, sqrt
import re

from runtime.abstract_reader import FUNCTION, MONTHS, RELATIONS, TOKENS, TYPE_HINTS, WORD, answer_shape, slots, stem, words
from runtime.open_qa import normalized


CONNECTORS = frozenset(("of", "the", "de", "da", "van", "von", "and", "la", "le", "del", "du"))
BOUNDARIES = frozenset((".", ":", ";", "?", "!", "–"))
QUOTED = re.compile(r'"([^"\n]{2,90})"|“([^”\n]{2,90})”')
NUMERIC = re.compile(r"\b[0-9]+(?:[,.][0-9]+)*(?:\s?(?:%|million|billion|thousand))?(?!\w)", re.IGNORECASE)
EXPECTED = {"date": frozenset(("year", "month-date")), "person": frozenset(("proper-phrase",)),
            "place": frozenset(("proper-phrase",)), "quantity": frozenset(("number", "number-phrase", "year"))}


def merge_phrase(candidates, starts, ends, index, end):
    if index < end:
        candidates.add((index, end, starts[index], ends[end - 1]))


@lru_cache(maxsize=6000)
def anchors_and_spans(text):
    matches = tuple(TOKENS.finditer(text))
    tokens = tuple(match.group() for match in matches)
    starts = tuple(match.start() for match in matches)
    ends = tuple(match.end() for match in matches)
    words_lower = tuple(token.casefold() for token in tokens)
    positions = {start: i for i, start in enumerate(starts)}
    ends_at = {end: i + 1 for i, end in enumerate(ends)}
    candidates = set()
    for index, token in enumerate(tokens):
        if token[0].isupper() and token.casefold() not in FUNCTION:
            merge_phrase(candidates, starts, ends, index, index + 1)
            for end in range(index + 1, min(index + 7, len(tokens))):
                following = tokens[end]
                if following[0].isupper():
                    merge_phrase(candidates, starts, ends, index, end + 1)
                elif words_lower[end] not in CONNECTORS:
                    break
        if token.isdecimal() or words_lower[index] in MONTHS:
            merge_phrase(candidates, starts, ends, index, index + 1)
            for end in range(index + 1, min(index + 4, len(tokens))):
                if tokens[end].isdecimal() or words_lower[end] in MONTHS:
                    merge_phrase(candidates, starts, ends, index, end + 1)
                elif tokens[end] not in {",", "-"}:
                    break
        if words_lower[index] in RELATIONS:
            first = index + 1
            while first < min(len(tokens), index + 4) and words_lower[first] in FUNCTION:
                first += 1
            for end in range(first + 1, min(first + 5, len(tokens)) + 1):
                if tokens[end - 1] in BOUNDARIES:
                    break
                if WORD.match(tokens[end - 1]):
                    merge_phrase(candidates, starts, ends, first, end)
    for pattern in (NUMERIC, QUOTED):
        for match in pattern.finditer(text):
            first, stop = match.span(match.lastindex or 0)
            if first in positions and stop in ends_at:
                candidates.add((positions[first], ends_at[stop], first, stop))
    return tuple(stem(term) for term in words_lower), words_lower, tuple(token[0].isupper() for token in tokens), tuple(sorted(candidates))


def propose(question, passages, limit=64):
    intent, predicates, anchors = slots(question)
    desired = EXPECTED.get(TYPE_HINTS.get(intent), ())
    pool = []
    for rank, passage in enumerate(passages, 1):
        text = passage["text"]
        terms, lower, capitals, candidates = anchors_and_spans(text)
        title_terms = {stem(term) for term in words(passage["title"])}
        title_matches = len(anchors & title_terms)
        lexical_candidates = []
        for first, stop, start, end in candidates:
            answer = text[start:end]
            answer_words = set(lower[first:stop])
            if not answer_words.difference(FUNCTION) or not normalized(answer):
                continue
            inside = terms[first:stop]
            if inside and all(term in anchors for term in inside):
                continue
            begin, finish = max(0, first - 14), min(len(terms), stop + 14)
            local = set(terms[begin:finish])
            relation = {RELATIONS[term] for term in lower[begin:finish] if term in RELATIONS}
            near = sum(1 - distance / 9 for distance in range(1, 9)
                       if (first >= distance and terms[first - distance] in anchors)
                       or (stop + distance <= len(terms) and terms[stop + distance - 1] in anchors))
            shape = answer_shape(answer)
            if shape == "month-date" and any(term not in MONTHS and not term.isdecimal() and term not in BOUNDARIES
                                             and term not in (",", "-") for term in lower[first:stop]):
                shape = "number-phrase"
            truncated_name = shape == "proper-phrase" and (
                (first > 0 and capitals[first - 1] and terms[first - 1] not in anchors) or
                (stop < len(terms) and capitals[stop] and terms[stop] not in anchors)
            )
            prior = (1.4 * len(anchors & local) / sqrt(max(1, len(anchors))) + .34 * near + .3 * title_matches
                     + .75 * len(relation.intersection(predicates)) + .9 * (shape in desired)
                     + .38 * (shape != "phrase") - .5 * truncated_name - .08 * (stop - first) - .42 * log1p(rank))
            lexical_candidates.append((prior, start, end, answer))
        pool.extend((prior, rank, start, end, answer, passage)
                    for prior, start, end, answer in nlargest(12, lexical_candidates))
    support = Counter()
    evidence = []
    for prior, rank, start, end, answer, passage in sorted(pool, key=lambda item: (-item[0], item[1], item[2], item[3])):
        key = normalized(answer)
        if support[key] >= 3:
            continue
        support[key] += 1
        evidence.append({"answer": answer, "offset": [start, end], "text": passage["text"], "title": passage["title"],
                         "passage_id": passage["id"], "retrieval_score": passage["score"], "margin": prior})
        if len(evidence) >= limit:
            break
    answer = evidence[0]["answer"] if evidence else None
    return {"answer": answer, "evidence": evidence}
