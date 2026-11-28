"""Explicit multi-surface operation supervision with new names and nonassertive text."""

import random
import re

from evaluation.narrative_data import Annotation


FORMS = {
    "train": {
        "move": ("{subject} arrived at the {value}.", "The location of {subject} is now the {value}.",
                 "{subject} relocated to the {value}.", "In the {value}, {subject} is now located."),
        "take": ("{subject} now carries the {value}.", "The {value} is now held by {subject}."),
        "drop": ("{subject} put down the {value}.", "{subject} stopped carrying the {value}."),
        "query": ("Where is {subject}?", "What is the current location of {subject}?"),
        "before_query": ("Where was {subject} before the {value}?", "Before the {value}, where was {subject}?"),
        "ignore": ("{subject} did not move to the {value}.", "Maybe {subject} moved to the {value}.",
                   "The fictional story says {subject} moved to the {value}.", "{subject} looks at the {value}."),
    },
    "validation": {
        "move": ("The {value} is the current location of {subject}.", "{subject} is now located in the {value}."),
        "take": ("{subject} is carrying the {value}.",),
        "drop": ("The {value} was put down by {subject}.",),
        "query": ("Where is the {subject}?", "Where is {subject} located now?"),
        "before_query": ("Where was the {subject} before the {value}?",),
        "ignore": ("Maybe {subject} is in the {value}.", "{subject} did not arrive at the {value}."),
    },
    "holdout": {
        "move": ("{subject} is located in the {value} now.", "Now the location of {subject} is the {value}."),
        "take": ("The {value} is being carried by {subject}.",),
        "drop": ("{subject} has put down the {value}.",),
        "query": ("What is {subject}'s current location?",),
        "before_query": ("Before visiting the {value}, where was {subject}?",),
        "ignore": ("{subject} has not moved to the {value}.", "It is uncertain whether {subject} is in the {value}."),
    },
}


def generate(seed, split, count):
    rng = random.Random(seed)
    result = []
    for _ in range(count):
        operation = rng.choice(tuple(FORMS[split]))
        subject, value = ("z" + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(11)) for _ in range(2))
        text = rng.choice(FORMS[split][operation]).format(subject=subject, value=value)
        roles = []
        for token in re.finditer(r"[A-Za-z]+|[?.]", text):
            role = 1 if token.group() == subject else 2 if token.group() == value else 0
            roles.append(role if operation != "ignore" else 0)
        result.append(Annotation(text, operation, subject if operation != "ignore" else None,
                                 value if operation not in ("query", "ignore") else None, tuple(roles)))
    return result
