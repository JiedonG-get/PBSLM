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
}


def queries(seed, split, count):
    rng = random.Random(seed)
    result = []
    for _ in range(count):
        site, relation = rng.randrange(1, 100000000), rng.randrange(1, 65536)
        text = rng.choice(FORMS[split]).format(site=site, region=relation)
        ambiguous = rng.random() < .2
        if ambiguous:
            text += f" Compare Q{site + 1} and P{relation + 1}."
        result.append(Query(text, site, relation, 2 if ambiguous else 0, "ambiguous" if ambiguous else "valid"))
    return result
