"""Check whether an evidence address is supported by nearby token positions."""

from functools import lru_cache

from runtime.abstract_reader import RELATIONS, TOKENS, slots, stem
from runtime.bit_evidence import near


@lru_cache(maxsize=4096)
def posting_masks(text):
    words, relations, boundaries, punctuation = {}, {}, [], 0
    for index, match in enumerate(TOKENS.finditer(text)):
        token = match.group().casefold()
        bit = 1 << index
        root = stem(token)
        words[root] = words.get(root, 0) | bit
        if token in RELATIONS:
            predicate = RELATIONS[token]
            relations[predicate] = relations.get(predicate, 0) | bit
        if token in (".", ";", "?", "!"):
            punctuation |= bit
        boundaries.append((match.start(), match.end()))
    return words, relations, tuple(boundaries), punctuation


def evidence_geometry(question, passage, start, end):
    _, predicates, anchors = slots(question)
    words, relations, positions, punctuation = posting_masks(passage)
    witness = 0
    for index, (first, last) in enumerate(positions):
        if first >= end:
            break
        if last > start:
            witness |= 1 << index
    if not witness:
        return [0.] * 8
    first = (witness & -witness).bit_length() - 1
    last = witness.bit_length()
    before = (1 << first) - 1
    left_break = (punctuation & before).bit_length()
    after_breaks = punctuation >> last
    right_break = last + (after_breaks & -after_breaks).bit_length() - 1 if after_breaks else len(positions)
    clause = ((1 << right_break) - 1) ^ ((1 << left_break) - 1)
    surrounding = near(witness, 8) & clause & ~witness
    anchor_masks = [words.get(anchor, 0) for anchor in anchors]
    predicate_masks = [relations.get(predicate, 0) for predicate in predicates]
    anchors_found = sum(bool(mask & surrounding) for mask in anchor_masks)
    predicates_found = sum(bool(mask & surrounding) for mask in predicate_masks)
    same_clause = sum(bool(mask & clause & ~witness) for mask in anchor_masks)
    left = any(mask & surrounding & before for mask in anchor_masks)
    right = any(mask & surrounding & ~before for mask in anchor_masks)
    negative = bool(relations.get("negative", 0) & surrounding)
    return [anchors_found / max(1, len(anchors)), predicates_found / max(1, len(predicates)),
            same_clause / max(1, len(anchors)), float(left), float(right), float(negative),
            float(anchors_found > 0 and predicates_found > 0), float(witness.bit_count())]
