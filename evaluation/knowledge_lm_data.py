"""Generate paired, independently reproducible factual generation episodes."""

from dataclasses import dataclass
from hashlib import sha256
import random


WORDS = ("<pad>", "<bos>", "<answer>", "<end>", "<fact>", "<likely>", "<uncertain>",
         "who", "does", "the", "record", "say", "about", "for", "please", "which",
         "tell", "me", "there", "is", "no", "confirmed", "answer", "according", "to", ".")
RELATIONS = ("supervises", "visits", "supplies", "represents")
SYLLABLES = tuple(f"n{i:02d}" for i in range(20))
VOCAB = (*WORDS, *RELATIONS, *SYLLABLES)
IDS = {word: index for index, word in enumerate(VOCAB)}
FIELD_WIDTH = 2
FACTS_PER_EPISODE = 6
END = IDS["<end>"]
PAD = IDS["<pad>"]
TEMPLATES = (
    "who does {subject} {relation} . <answer>",
    "tell me which record says {subject} {relation} . <answer>",
    "which record for {subject} says who {subject} {relation} . <answer>",
)
# Both lexemes and predicate ID tokens occur in training, while the last question frame is withheld.
VOCAB = (*VOCAB, "says")
IDS["says"] = len(VOCAB) - 1


def encode_words(text):
    return [IDS[word] for word in text.split()]


def encode_field(text):
    values = encode_words(text)
    if not 1 <= len(values) <= FIELD_WIDTH:
        raise ValueError("invalid fact field")
    return [*values, *([PAD] * (FIELD_WIDTH - len(values)))]


def names():
    items = [f"{left} {right}" for left in SYLLABLES for right in SYLLABLES]
    random.Random(175667).shuffle(items)
    return {"train": tuple(items[:280]), "dev": tuple(items[280:320]), "test": tuple(items[320:])}


@dataclass(frozen=True)
class Episode:
    question: str
    answer: str
    facts: tuple
    count: int
    subject: str
    relation: str
    target: str | None


def episode(rng, entities, *, template, unknown=False):
    subject, object_, alternate, *distractors = rng.sample(entities, 12)
    relation = rng.choice(RELATIONS)
    other = rng.choice(tuple(word for word in RELATIONS if word != relation))
    facts = [(subject, other, alternate, 1.), (alternate, relation, object_, 1.),
             (subject, relation, distractors[0], .01)]
    for index in range(2):
        facts.append((distractors[2 * index + 1], rng.choice(RELATIONS), distractors[2 * index + 2], 1.))
    if unknown:
        facts.append((distractors[5], relation, object_, 1.))
        sentence = "there is no confirmed answer . <end>"
        expected = None
    else:
        facts.append((subject, relation, object_, 1.))
        sentence = f"according to the record {subject} {relation} {object_} . <end>"
        expected = object_
    rng.shuffle(facts)
    question = TEMPLATES[template].format(subject=subject, relation=relation)
    return Episode(f"<bos> {question}", sentence, tuple(facts), len(facts), subject, relation, expected)


def dataset(seed, split, count, *, withheld_template=True):
    rng = random.Random(f"{seed}:{split}")
    templates = random.Random(f"question:{seed}:{split}")
    pool = names()[split]
    return [episode(rng, pool, template=2 if split == "test" and withheld_template else templates.randrange(2),
                    unknown=index % 7 == 0) for index in range(count)]


def fact_prefix(facts):
    values = []
    for subject, relation, target, support in facts:
        marker = "<likely>" if support > .5 else "<uncertain>"
        values.extend(encode_words(f"<fact> {marker} {subject} {relation} {target}"))
    return values


def freeze(episodes):
    from dataclasses import asdict

    import json

    data = json.dumps([asdict(row) for row in episodes], ensure_ascii=False, sort_keys=True).encode()
    return data, sha256(data).hexdigest()
