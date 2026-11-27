"""Generate small, matched training and validation corpora for dialogue routing."""

import random


FORMAT = "pbslm.dialogue_routing_development.v1"
TASKS = {
    "en": {
        "names": ("Auburn", "Beech", "Cedar", "Dawn", "Elm", "Flint", "Grove", "Haze",
                  "Indigo", "Jade", "Kite", "Lilac", "Maple", "Nettle", "Onyx", "Pine"),
        "places": ("Annex", "Bay", "Court", "Depot", "Exchange", "Field", "Gallery",
                   "House", "Institute", "Junction", "Kiosk", "Loft", "Market", "Nook",
                   "Office", "Pavilion"),
        "fields": ("badge pickup point", "after-hours entrance", "equipment return desk",
                   "reserved rehearsal area", "shipping counter", "sample collection station",
                   "staff check-in location", "temporary storage bay"),
        "values": ("Blue Terrace", "Grey Desk", "Mint Alcove", "Amber Porch",
                   "Ivory Arch", "Cobalt Hall", "Lilac Court", "Silver Dock",
                   "Pine Gallery", "Copper Bench", "Moss Corner", "Pearl Shed"),
        "question": ("What is the {field} for {entity}?",
                     "Where should I go for {entity}'s {field}?"),
        "change": (
            "{entity}'s {field} has officially changed from {old} to {new}.",
            "Starting this shift, the approved {field} for {entity} is {new}. Disregard the old instruction.",
            "The coordinator signed off on {new}; it replaces {old} as the {field} for {entity}.",
        ),
        "withdraw": (
            "{entity} has revoked {old} as its {field}. A replacement is pending.",
            "The notice directing visitors to {old} for {entity}'s {field} is void. No other location is approved.",
            "With immediate effect the {field} for {entity} is unassigned; the record for {old} is canceled.",
        ),
        "rumor": (
            "Someone guessed that {entity}'s {field} might move to {new}, but staff have not decided.",
            "If the repairs continue, {entity} could change its {field} to {new}. That's speculation.",
            "A visitor heard {new} could replace {old} as the {field} for {entity}; there is no confirmation.",
        ),
        "repeat": (
            "{entity} confirms that the {field} remains {old} as before.",
            "The announcement about {entity}'s {field} is unchanged: keep using {old}.",
            "The coordinator issued a reminder to go to {old} for {entity}'s {field}.",
        ),
        "different_attribute": (
            "{entity} confirmed {new} as its {other_field}, effective now.",
            "From today, use {new} for the {other_field} at {entity}. This is an official decision.",
            "The coordinator changed {entity}'s {other_field} from {old} to {new}.",
        ),
        "different_entity": (
            "{other_entity}'s {field} has officially moved to {new}, replacing {old}.",
            "Starting this shift, the confirmed {field} at {other_entity} is {new}.",
            "A signed notice for {other_entity} changes the {field} from {old} to {new}.",
        ),
        "request": (
            "Where is the current {field} at {entity}?",
            "Please tell me which place serves as {entity}'s {field}",
            "Can you check the {field} for {entity}?",
        ),
        "quotation": (
            "A visitor wrote the question 'Where is the current {field} at {entity}?' on a form.",
            "A staff member quoted a caller who asked, 'What is the {field} at {entity}?'",
            "The FAQ team copied the question 'Where does {entity} have its {field}?' into their notes.",
        ),
        "indirect": (
            "I need the current {field} at {entity} to finish this checklist. Could you help?",
            "Find out the {field} for {entity} and give me its name",
            "I would like a short answer giving {entity}'s {field}.",
        ),
        "none_request": (
            "Suggest a concise label for {entity}'s {field}",
            "Give me a checklist for finding the {field} at {entity}.",
            "How would I ask about the {field} for {entity}?",
        ),
        "none_notice": (
            "The coordinator confirmed the {field} at {entity} is {new}.",
            "{entity}'s {field} has been listed as {new} in the weekly memo.",
            "A sign for the {field} at {entity} was just posted next to {new}.",
        ),
    },
    "zh": {
        "names": ("白", "苍", "澄", "翠", "灯", "枫", "鹤", "锦", "蓝", "梨", "柳", "芦",
                  "梅", "木", "松", "桐"),
        "places": ("棱", "井", "窑", "湾", "舟", "灯", "仓", "岗", "桥", "坪", "榆", "杉",
                   "苇", "谷", "廊", "园"),
        "fields": ("入场位置", "胸牌领取处", "货箱交接点", "手册发放处", "走台场地",
                   "样件存放处", "登记柜台", "工具归还处"),
        "values": ("青露台", "银枝楼", "九苇厅", "霞云阁", "雪舟廊", "蓝雨门",
                   "古鹤堂", "寸柳亭", "东桂坪", "松影柜", "侧榆窗", "桐溪台"),
        "question": ("{entity}目前安排的{field}是哪里？", "{entity}的{field}叫什么？"),
        "change": (
            "{entity}正式通知，{field}从{old}改到了{new}。",
            "{entity}的{field}现在统一设在{new}，这个安排已经获批。",
            "负责人已经签字确认，{entity}原设在{old}的{field}以后改用{new}。",
        ),
        "withdraw": (
            "{entity}撤销了设在{old}的{field}安排，暂时没有替代地点。",
            "已经作废{entity}的{old}通知，新的{field}尚未确定。",
            "负责人取消了{entity}在{old}的{field}，重新定好以后会通知。",
        ),
        "rumor": (
            "有人猜{entity}的{field}可能改到{new}，还没收到正式通知。",
            "要是维修拖延，{entity}也许会让大家去{new}，但{field}没有定下来。",
            "听说{new}可能代替{old}作为{entity}的{field}，目前只是猜测。",
        ),
        "repeat": (
            "负责人确认{entity}的{field}照旧设在{old}。",
            "再提醒大家，{entity}的{field}还是{old}，安排没有变。",
            "{entity}的{field}备案依然是{old}。",
        ),
        "different_attribute": (
            "{entity}正式把{other_field}挪到了{new}。",
            "从下午开始，{entity}的{other_field}统一移到{new}。",
            "管理人批准将{entity}的{other_field}从{old}换到{new}。",
        ),
        "different_entity": (
            "{other_entity}已确认{field}从{old}改到了{new}。",
            "{other_entity}发了新的通知，今天以后去{new}办理{field}。",
            "正式安排来了，{other_entity}的{field}以后就设在{new}。",
        ),
        "request": (
            "能告诉我{entity}现在的{field}在哪儿吗？",
            "帮我查一下{entity}的{field}是哪里",
            "{entity}的{field}从哪里进去？",
        ),
        "quotation": (
            "有位访客在问答板上写了「{entity}的{field}设在哪里？」。",
            "接待员转述了路人的原话：「{entity}的{field}是哪里？」",
            "今天更新的咨询手册摘录了访客提问“{entity}的{field}在哪儿？”。",
        ),
        "indirect": (
            "我得填完登记表，你能说一下{entity}的{field}在哪里吗？",
            "请直接给我{entity}的{field}的名字",
            "我想确认{entity}的{field}，把查询结果告诉我。",
        ),
        "none_request": (
            "帮我给{entity}的{field}起一个好记的名字",
            "请写一句话询问{entity}的{field}",
            "怎么才能联系上负责{entity}{field}的人？",
        ),
        "none_notice": (
            "{entity}刚发了通知，{field}安排在{new}。",
            "管理人回复过，{entity}的{field}用的是{new}。",
            "今天已确认将{entity}的{field}设在{new}。",
        ),
    },
}

CATEGORY_ROUTE = {
    "change": "revise", "withdraw": "revise", "rumor": "listen", "repeat": "listen",
    "different_attribute": "listen", "different_entity": "listen", "request": "speak",
    "quotation": "listen", "indirect": "speak", "none_request": "speak", "none_notice": "listen",
}


def generate_splits(seed=23, train_per_language=48, valid_per_language=12):
    """Assign entities to disjoint splits and reserve separate validation templates."""
    if min(train_per_language, valid_per_language) < 1 or train_per_language + valid_per_language > 96:
        raise ValueError("require 1..96 groups shared by training and validation in each language")
    rng = random.Random(seed)
    splits = {"train": [], "validation": []}
    for language, templates in TASKS.items():
        separator = " " if language == "en" else ""
        entities = [f"{name}{separator}{place}" for name in templates["names"] for place in templates["places"]]
        rng.shuffle(entities)
        for i in range(train_per_language + valid_per_language):
            fields = rng.sample(templates["fields"], 2)
            old, new = rng.sample(templates["values"], 2)
            values = {
                "entity": entities[2 * i], "other_entity": entities[2 * i + 1],
                "field": fields[0], "other_field": fields[1], "old": old, "new": new,
            }
            training = i < train_per_language
            split = "train" if training else "validation"
            question = templates["question"][0 if training else 1].format(**values)
            for category, expected in CATEGORY_ROUTE.items():
                surfaces = templates[category]
                pattern = rng.choice(surfaces[:-1]) if training else surfaces[-1]
                without_context = category.startswith("none_")
                splits[split].append({
                    "id": f"{language}-{split}-{i:03d}-{category}",
                    "group": f"{language}-{split}-{i:03d}",
                    "language": language,
                    "category": category,
                    "question": None if without_context else question,
                    "previous": "" if without_context else old,
                    "input": pattern.format(**values),
                    "expected_route": expected,
                    "expected_value": new if category == "change" else None,
                })
    return splits
