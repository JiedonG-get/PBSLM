"""Bilingual paraphrase and attribute-binding episodes for learned fast weights."""

from dataclasses import dataclass
from itertools import product

import torch


ATTRIBUTES = (("location", "地点"), ("material", "材质"))
LETTERS = {
    "train": ("Aster", "Beryl", "Cedar", "Dahlia", "Elm", "Flint", "Grove", "Hazel"),
    "validation": ("Indigo", "Jade", "Kite", "Linden"),
    "test": ("Mica", "Nettle", "Orchid", "Pine"),
}
FORMS = {
    "train": {
        "en": (
            "Confirmed {attribute} for {entity}.",
            "What is the {attribute} of {entity}?",
            "Tell me the recorded {attribute} for {entity}.",
        ),
        "zh": (
            "{entity}的{attribute}已经核验。",
            "请说出{entity}的{attribute}。",
            "我想查{entity}的{attribute}。",
        ),
    },
    "validation": {
        "en": (
            "Record the {attribute} associated with {entity}.",
            "For {entity}, what was the saved {attribute}?",
            "Which code belongs to the {attribute} of {entity}?",
        ),
        "zh": (
            "现在登记{entity}对应的{attribute}。",
            "之前记录过的{entity}{attribute}是什么？",
            "{entity}的{attribute}是哪个编号？",
        ),
    },
    "test": {
        "en": (
            "For {entity}, accept an update about its {attribute}.",
            "Can you recall which {attribute} we stored for {entity}?",
            "I need the value kept under {attribute} for {entity}.",
        ),
        "zh": (
            "核实了关于{entity}的一项信息，类别是{attribute}。",
            "能回忆起{entity}在{attribute}这一项的记录吗？",
            "查看{entity}，给我它的{attribute}编号。",
        ),
    },
}


@dataclass(frozen=True)
class MemoryTables:
    writes: torch.Tensor
    queries: torch.Tensor
    write_lengths: torch.Tensor
    query_lengths: torch.Tensor
    words: torch.Tensor

    def to(self, device):
        return MemoryTables(*(tensor.to(device) for tensor in vars(self).values()))


def entity_names(split):
    offsets = {"train": 11, "validation": 31, "test": 51}
    return [f"{prefix}-{offsets[split] + index}" for prefix, index in product(LETTERS[split], range(8))]


def tables(tokenizer, split):
    formatted = FORMS[split]
    entities = entity_names(split)
    writes, queries = [], []
    for language, forms in formatted.items():
        axis = ("en", "zh").index(language)
        for entity in entities:
            for attribute in ATTRIBUTES:
                encoded = [tokenizer.encode(form.format(entity=entity, attribute=attribute[axis])) for form in forms]
                writes.append(encoded[0])
                queries.extend(encoded[1:])

    def dense(sequences):
        lengths = torch.tensor([len(sequence) for sequence in sequences])
        padded = torch.zeros(len(sequences), int(lengths.max()), dtype=torch.long)
        for index, sequence in enumerate(sequences):
            padded[index, :len(sequence)] = torch.tensor(sequence)
        return padded, lengths

    write_ids, write_lengths = dense(writes)
    query_ids, query_lengths = dense(queries)
    digits = [tokenizer.encode(str(number)) for number in range(5)]
    if any(len(value) != 1 for value in digits):
        raise ValueError("the controlled protocol requires atomic answer codes")
    return MemoryTables(write_ids, query_ids, write_lengths, query_lengths,
                        torch.tensor([value[0] for value in digits]))


def trials(table, examples, rng):
    device = table.writes.device
    count = table.writes.size(0)
    lang_size = count // 2
    # Each episode has both attributes for one entity, one competing entity, and one unseen query.
    entity_rows = torch.rand((examples, lang_size // 2), generator=rng).argsort(dim=1)[:, :3] * 2
    language = torch.randint(0, 2, (examples,), generator=rng) * lang_size
    attributes = torch.randint(0, 2, (examples, 2), generator=rng)
    bindings = torch.stack((entity_rows[:, 0], entity_rows[:, 0] + 1,
                            entity_rows[:, 1] + attributes[:, 0], entity_rows[:, 2] + attributes[:, 1]), dim=1)
    bindings = (bindings + language[:, None]).to(device)
    labels = torch.randint(1, len(table.words), (examples, 4), generator=rng).to(device)
    labels[:, 1] = labels[:, 0] % (len(table.words) - 1) + 1
    labels[:, -1] = 0
    paraphrases = torch.randint(0, 2, bindings.shape, generator=rng).to(device)
    return bindings, table.words[labels], paraphrases
