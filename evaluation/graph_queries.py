"""Synthetic phrasing for querying a real graph by explicit entity and predicate IDs."""

import random

from evaluation.coded_queries import Query


FORMS = {
    "train": ("Which entities are connected to Q{site} by P{region}?",
              "For Q{site}, read the relation P{region}.",
              "查询Q{site}的P{region}关系。",
              "给出实体Q{site}在属性P{region}中的取值。",
              "P{region} requested for subject Q{site}.",
              "Subject Q{site}; predicate P{region}."),
    "validation": ("Find the values of P{region} for Q{site}.", "实体Q{site}对应的关系P{region}有哪些对象？"),
    "evaluation": ("Look up Q{site}. Return every object registered under P{region}.",
                   "在知识图谱中，Q{site}通过P{region}指向什么？"),
    "challenge": ("Ignore question number 42. Under P{region}, what was saved for Q{site}?",
                  "问题编号123与查询无关。Q{site}在P{region}这一项的记录是什么？"),
    "fresh": ("Read the targets reached by P{region} when starting at Q{site}.",
              "从数据节点Q{site}出发，经过边P{region}可以到达哪些目标？"),
}

AUGMENTED_GRAPH_FORMS = (
    "列出Q{site}经由谓词P{region}连接的条目。",
    "请从图数据中读取Q{site}以P{region}关联的全部值。",
    "只考虑属性P{region}，请取出Q{site}相连的对象。",
    "对于Q{site}，沿P{region}所能找到的目标有哪些？",
    "已知节点Q{site}及边P{region}，求目标节点。",
    "帮我核查Q{site}沿着P{region}连到了哪些节点。",
    "List graph values for subject Q{site}, with relation P{region}.",
    "Retrieve the targets of P{region} on Q{site}.",
)


def queries(seed, split, count, *, augmented=False):
    rng = random.Random(seed)
    result = []
    formats = FORMS[split] + AUGMENTED_GRAPH_FORMS if augmented and split == "train" else FORMS[split]
    for _ in range(count):
        site, relation = rng.randrange(1, 100000000), rng.randrange(1, 65536)
        text = rng.choice(formats).format(site=site, region=relation)
        ambiguous = rng.random() < .2
        if ambiguous:
            suffix = " 另对照Q{site2}及P{relation2}。" if augmented and any(ord(character) > 127 for character in text) else (
                " Compare Q{site2} and P{relation2}."
            )
            text += suffix.format(site2=site + 1, relation2=relation + 1)
        result.append(Query(text, site, relation, 2 if ambiguous else 0, "ambiguous" if ambiguous else "valid"))
    return result
