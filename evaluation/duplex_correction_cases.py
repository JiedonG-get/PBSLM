"""Matched bilingual corrections and distractors with new facts and topics."""

from itertools import product

from evaluation.duplex_scenarios import Scene, Step
from runtime.duplex import Pulse
from runtime.duplex_tokens import LISTEN, REVISE, SPEAK


SITES = {
    "en": ("Silver Concourse", "Maple Balcony", "Orchid Terrace", "Beacon Arcade",
           "Birch Atrium", "Iris Wharf", "Pearl Passage", "Moss Court"),
    "zh": ("银星门厅", "枫羽台", "兰花廊", "灯桥东阁", "柏影间", "鸢尾渡口", "珍珠北道", "青苔庭"),
}
KINDS = ("change", "postcommit", "same", "other", "uncertain")
ENTITY = {"en": ("lantern", "temporary card", "sticker", "toolkit"),
          "zh": ("走马灯", "临时卡", "贴纸", "工具包")}


def correction_cases():
    for language, item, kind in product(("en", "zh"), range(8), KINDS):
        sites = SITES[language]
        old, new = sites[item], sites[(item + 3) % len(sites)]
        name = ENTITY[language][item % 4]
        genuine = kind in ("change", "postcommit")
        after_commit = kind == "postcommit"
        if language == "en":
            setup = f"The published schedule says to collect the {name} at {old}."
            opening = f"Could you confirm the address where I can collect the {name}?"
            prefix, tail = "The current", f" pickup point is {old}. Bring your card."
            change = f"A replacement notice now lists {new} as the place to collect the {name}."
            irrelevant = f"A new notice moves the place to return the {name} to {new}."
            repeated = f"The approved pickup point for the {name} stays at {old}."
            uncertain = f"Someone guesses {name} pickup might move to {new}, pending confirmation."
            corrected = f"Correction: the pickup point is {new}."
        else:
            setup = f"张贴的通知说，{name}在{old}领取。"
            opening = f"能确认一下领取{name}的具体地点吗？"
            prefix, tail = "目前", f"的领取地点是{old}，请带上凭证。"
            change = f"最新公告把{name}的取件地点更新成了{new}。"
            irrelevant = f"新的通知把{name}的归还地点安排在{new}。"
            repeated = f"复核后，{name}的领取处仍是{old}。"
            uncertain = f"有人说{name}可能改去{new}领取，目前未确认。"
            corrected = f"更正，领取地点改到了{new}。"
        message = change if genuine else {"same": repeated, "other": irrelevant, "uncertain": uncertain}[kind]
        response = corrected if genuine else tail
        first_answer = Step(Pulse(text=opening), SPEAK, prefix + tail if after_commit else prefix,
                            after_commit, old if after_commit else None)
        incoming = Step(Pulse(text=message), REVISE if genuine else LISTEN, response, True, new if genuine else old)
        yield Scene(f"correction-{language}-{item}-{kind}", f"correction_{kind}", language,
                    (Step(Pulse(text=setup), LISTEN), first_answer, incoming))
