"""Public synthetic bilingual queries with independent address and value seeds."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import re

import torch


ATTRIBUTES = (("colour", "color", "hue", "颜色", "色彩"),
              ("access", "entry", "permit", "通行", "准入"))
FORMS = {
    "train": (
        "What is the {attribute} of {site} in {region}?",
        "For {region}, read the {attribute} assigned to {site}.",
        "Return {site}'s {attribute}; region {region}.",
        "{region} 的 {site}，{attribute}编号是多少？",
        "查询{site}在{region}登记的{attribute}。",
        "请给出{region}内{site}的{attribute}代码。",
        "Region {region}. Item {site}. Requested field {attribute}.",
        "{attribute} requested for item {site}, belonging to {region}.",
    ),
    "validation": (
        "Find the stored {attribute} for {site} of {region}.",
        "{region}中编号{site}所对应的{attribute}是什么？",
        "I need {site}, {region}, field {attribute}.",
        "读取{site}的{attribute}，所属区域为{region}。",
    ),
    "evaluation": (
        "At {site} within {region}, which {attribute} code was recorded?",
        "能回忆起{region}的{site}在{attribute}这一项的记录吗？",
        "Look up {attribute}. The facility is {site} and the region is {region}.",
        "区域{region}，设备{site}，请返回保存的{attribute}值。",
    ),
    "challenge": (
        "I care about {attribute}, specifically for {site}, under jurisdiction {region}.",
        "关于{site}，隶属{region}，我想知道此前记下的{attribute}。",
        "Ignore the number 123. For {site} in {region}, fetch {attribute}.",
        "版本号42与问题无关。{region}的{site}，查询{attribute}。",
    ),
    "challenge_holdout": (
        "The identifier is {site}. Its jurisdiction is {region}. Which saved code refers to {attribute}?",
        "帮我核对一个条目，属于{region}，编号为{site}，需要核对的字段是{attribute}。",
        "Question 92: {attribute}. Context: {region}, item {site}. Give the recorded value.",
        "先记下区域{region}和编号{site}。我问的是该条目的{attribute}值。",
    ),
    "challenge_followup": (
        "The audit number is 864. For the unit marked {site}, which {attribute} is on file in {region}?",
        "取出设备{site}登记的{attribute}，请在{region}的台账里核查。审计编号651。",
        "I am checking the record in {region}. The requested field is {attribute} and the unit is {site}.",
        "若所属分区为{region}且编号为{site}，留档的{attribute}应当是多少？",
    ),
}
CODED_LANGUAGE_AUGMENTATION = (
    "Record number 607. Retrieve {attribute} from the entry for {site}, sector {region}.",
    "编号719的审计单与条目无关。取{site}的{attribute}，它登记在{region}。",
    "If the equipment label is {site}, locate its {attribute} among the records for {region}.",
    "管理区域写作{region}。我要求查询设施{site}以前存下的{attribute}。",
    "Provide the {attribute} already documented for {site}; consult the register of {region}.",
    "检查登记在{region}的对象{site}。只读其中的{attribute}这一栏。",
    "In sector {region}, use entry {site}. Report the field named {attribute}.",
    "第392项任务读取{attribute}。目标对象为{site}，地点在{region}。",
)
IDENTITY = re.compile(r"S[0-9]{3,8}")
REGION = re.compile(r"R[0-9]{2}")


@dataclass(frozen=True)
class Query:
    text: str
    site: int
    region: int
    attribute: int
    kind: str = "valid"

    @property
    def address(self):
        return (self.site, self.region, self.attribute) if self.attribute < 2 and self.kind == "valid" else None


def make_query(rng, split, *, site=None, region=None, attribute=None, negative=False, augmented=False):
    site = rng.randrange(1 << 23) if site is None else site
    region = rng.randrange(16) if region is None else region
    attribute = rng.randrange(2) if attribute is None else attribute
    word = rng.choice(ATTRIBUTES[attribute]) if attribute < 2 else rng.choice(("humidity", "温度", "owner"))
    forms = FORMS[split] + CODED_LANGUAGE_AUGMENTATION if augmented and split == "train" else FORMS[split]
    form = rng.choice(forms)
    text = form.format(site=f"S{site:07d}", region=f"R{region:02d}", attribute=word)
    kind = "valid" if attribute < 2 else "unsupported"
    if negative:
        text += f" Compare with S{(site + 31) % (1 << 23):07d} in R{(region + 1) % 16:02d}."
        kind = "ambiguous"
        attribute = 2
    return Query(text, site, region, attribute, kind)


def queries(seed, split, count, *, augmented=False):
    rng = random.Random(seed)
    result = []
    for _ in range(count):
        kind = rng.random()
        result.append(make_query(rng, split, attribute=2 if kind < .1 else None, negative=.1 <= kind < .2,
                                 augmented=augmented))
    return result


def encode(examples, *, attribute_spans=False, address_kind="coded"):
    sequences = [item.text.encode("utf-8") for item in examples]
    lengths = torch.tensor([len(item) for item in sequences])
    tokens = torch.zeros((len(examples), int(lengths.max())), dtype=torch.long)
    roles = torch.full_like(tokens, -100)
    for index, (example, raw) in enumerate(zip(examples, sequences, strict=True)):
        tokens[index, :len(raw)] = torch.tensor(list(raw), dtype=torch.long) + 1
        roles[index, :len(raw)] = 0
        patterns = ((1, re.compile(r"Q[0-9]{1,9}")), (2, re.compile(r"P[0-9]{1,6}"))) if address_kind == "graph" else (
            (1, IDENTITY), (2, REGION))
        for label, pattern in patterns:
            for match in pattern.finditer(example.text):
                left = len(example.text[:match.start()].encode("utf-8"))
                right = len(example.text[:match.end()].encode("utf-8"))
                roles[index, left:right] = label
        if attribute_spans:
            for attribute, words in enumerate(ATTRIBUTES):
                for word in words:
                    for match in re.finditer(re.escape(word), example.text):
                        left = len(example.text[:match.start()].encode("utf-8"))
                        right = len(example.text[:match.end()].encode("utf-8"))
                        roles[index, left:right] = attribute + 3
    return tokens, lengths, roles, torch.tensor([item.attribute for item in examples])


def save_queries(path, examples):
    with Path(path).open("x", encoding="utf-8") as target:
        for example in examples:
            target.write(json.dumps(asdict(example), ensure_ascii=False, separators=(",", ":")) + "\n")
