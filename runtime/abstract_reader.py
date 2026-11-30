"""Extract bounded relational features while keeping answers as evidence addresses."""

from functools import lru_cache
from hashlib import blake2s
import re


TOKENS = re.compile(r"[^\W_]+(?:['’][^\W_]+)?|[.,:;?!%–-]")
WORD = re.compile(r"[^\W_]")
FUNCTION = frozenset("a an the to of at by in on for as from with and or than was were is are be been has have had do did does".split())
RELATIONS = {
    "born": "birth", "birth": "birth", "birthplace": "birth", "died": "death", "death": "death",
    "killed": "death", "buried": "burial", "married": "marry", "wife": "marry", "husband": "marry",
    "spouse": "marry", "written": "write", "wrote": "write", "author": "write", "writer": "write",
    "write": "write", "books": "book", "book": "book", "published": "publish", "publication": "publish",
    "established": "found", "founded": "found", "founder": "found", "formed": "found", "found": "found",
    "invented": "invent", "inventor": "invent", "discovered": "discover", "discoverer": "discover",
    "directed": "direct", "director": "direct", "produced": "produce", "producer": "produce",
    "created": "create", "creator": "create", "composed": "compose", "composer": "compose",
    "portrayed": "portray", "played": "play", "actor": "play", "plays": "play",
    "stars": "play", "starred": "play", "sang": "sing", "sung": "sing", "singer": "sing",
    "released": "release", "premiered": "release", "premiere": "release", "aired": "release",
    "opened": "open", "closed": "close", "ended": "end", "began": "start", "started": "start",
    "became": "became", "named": "name", "called": "name", "means": "meaning", "meaning": "meaning",
    "capital": "capital", "located": "location", "situated": "location", "based": "location",
    "city": "city", "country": "country", "countries": "country", "island": "island", "river": "river",
    "state": "state", "county": "county", "population": "population", "language": "language",
    "president": "president", "presidential": "president", "prime": "prime", "king": "king", "queen": "queen",
    "first": "first", "last": "last", "largest": "largest", "smallest": "smallest", "longest": "longest",
    "highest": "highest", "won": "win", "wins": "win", "winner": "win", "champion": "win",
    "defeated": "defeat", "lost": "lose", "loss": "lose", "awards": "award", "award": "award",
    "episodes": "episode", "episode": "episode", "season": "season", "seasons": "season", "series": "series",
    "year": "year", "years": "year", "age": "age", "aged": "age", "date": "date", "time": "time",
    "million": "magnitude", "billion": "magnitude", "thousand": "magnitude", "percent": "percentage",
    "not": "negative", "never": "negative", "without": "negative", "no": "negative", "except": "negative",
    "song": "song", "film": "film", "movie": "film", "album": "album", "team": "team",
}
MONTHS = frozenset("january february march april may june july august september october november december".split())
QUESTION = frozenset("who whom whose when where why how which what many much long old tall far".split())
TYPE_HINTS = {"who": "person", "whom": "person", "whose": "person", "when": "date", "where": "place",
              "how many": "quantity", "how much": "quantity", "how long": "quantity", "how old": "quantity"}


def tokens(text):
    return tuple(TOKENS.findall(text))


def words(text):
    return tuple(token.casefold() for token in tokens(text) if WORD.match(token))


@lru_cache(maxsize=32768)
def stem(word):
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) >= len(suffix) + 4 and word.endswith(suffix):
            return word[:-len(suffix)]
    return word


@lru_cache(maxsize=32768)
def slots(question):
    parts = words(question)
    intent = next((" ".join(parts[i:i + 2]) if part == "how" and i + 1 < len(parts) else part
                   for i, part in enumerate(parts[:5]) if part in QUESTION), "other")
    if intent.startswith("how ") and intent not in TYPE_HINTS:
        intent = "how"
    predicates = tuple(dict.fromkeys(RELATIONS[part] for part in parts if part in RELATIONS))[:4]
    anchors = frozenset(stem(part) for part in parts if part not in FUNCTION and part not in QUESTION)
    return intent, predicates, anchors


def answer_shape(answer):
    parts = tuple(token for token in tokens(answer) if WORD.match(token))
    if not parts:
        return "empty"
    if any(part.casefold() in MONTHS for part in parts) and any(part.isdecimal() for part in parts):
        return "month-date"
    if len(parts) == 1 and parts[0].isascii() and parts[0].isdecimal():
        value = parts[0]
        return "year" if len(value) == 4 and 1000 <= int(value) <= 2100 else "number"
    if any(part.isdecimal() for part in parts):
        return "number-phrase"
    if all(part[0].isupper() for part in parts if part.casefold() not in FUNCTION):
        return "proper-phrase"
    return "phrase"


def context_token(token, anchors):
    word = token.casefold()
    if not WORD.match(token):
        return token
    if word in RELATIONS:
        return "r=" + RELATIONS[word]
    if word in FUNCTION:
        return "f=" + word
    if stem(word) in anchors:
        return "anchor"
    if word in MONTHS:
        return "month"
    if token.isdecimal():
        return "number"
    if token[0].isupper():
        return "name"
    return "word"


def encode(question, passage, answer, start, end, title):
    """Yield lexical and relation features from a small window around the evidence address."""
    intent, predicates, anchors = slots(question)
    before = tokens(passage[max(0, start - 144):start])[-10:]
    after = tokens(passage[end:end + 144])[:10]
    shape = answer_shape(answer)
    left = tuple(context_token(token, anchors) for token in before)
    right = tuple(context_token(token, anchors) for token in after)
    local_predicates = {token[2:] for token in left + right if token.startswith("r=")}
    structure = {f"intent={intent}", f"shape={shape}", f"type={intent}/{shape}",
                 f"anchor/left={left.count('anchor')}", f"anchor/right={right.count('anchor')}",
                 f"anchor/title={len(anchors & {stem(word) for word in words(title)})}"}
    for predicate in predicates:
        structure.add(f"question-relation={predicate}")
        structure.add(f"relation-present={predicate}/{int(predicate in local_predicates)}")
        structure.add(f"relation-shape={predicate}/{shape}")
    for name, side in (("left", left[::-1]), ("right", right)):
        for index, token in enumerate(side):
            bucket = min(index, 4)
            structure.add(f"{name}/{bucket}/{token}")
            if index < 3:
                structure.add(f"{name}/{index}/{shape}/{token}")
        structure.add(f"{name}/pair={'/'.join(side[:2])}")
    lexical = {f"query={word}" for word in words(question) if word not in FUNCTION}
    lexical.update(f"answer={word}" for word in words(answer))
    lexical.update(f"before={token.casefold()}" for token in before[-6:])
    lexical.update(f"after={token.casefold()}" for token in after[:6])
    lexical.update(f"title={word}" for word in words(title)[:8])
    return structure, lexical


@lru_cache(maxsize=128000)
def feature_index(feature, width):
    code = blake2s(feature.encode(), digest_size=8, person=b"PBSQA1").digest()
    return 1 + int.from_bytes(code[:7], "little") % width, 1 if code[7] & 1 else -1
