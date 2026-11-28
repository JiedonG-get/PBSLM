"""Reproducible bilingual streams for native action and output training."""

from dataclasses import dataclass
import hashlib
import random

import numpy as np
import torch

from models.duplex_lm import AUDIO_SAMPLES, SAMPLE_RATE
from runtime.duplex import Pulse
from runtime.duplex_tokens import INTERRUPT, LISTEN, RESUME, REVISE, SPEAK


KINDS = (
    "partial", "unrelated", "correction", "postcommit", "withdraw", "resume", "idle", "proactive_idle",
    "vision", "audio", "fusion", "media_correction", "media_silent",
)
COLORS = {
    "en": ("red", "green", "blue", "yellow"),
    "zh": ("红色", "绿色", "蓝色", "黄色"),
}
OBJECTS = {
    "train": (("Gate", "Box", "Bay", "Desk", "Light"), ("门牌", "箱子", "泊位", "桌子", "灯牌")),
    "validation": (("Rack", "Board", "Room"), ("架子", "公告板", "房间")),
    "test": (("Cart", "Zone", "Case"), ("小车", "区域", "柜子")),
}
LOCATIONS = {
    "train": (("Oak Hall", "North Gate", "Lake Room", "Studio Four", "East Wing"),
              ("榆木厅", "北门", "湖景室", "四号展厅", "东翼")),
    "validation": (("Cedar Hall", "West Gate", "Map Room"), ("松木厅", "西门", "地图室")),
    "test": (("Rose Hall", "South Gate", "Glass Room"), ("玫瑰厅", "南门", "玻璃室")),
}
LOCATION_PARTS = (
    (("Amber", "Aspen", "Birch", "Brook", "Canyon", "Cobalt", "Copper", "Cypress",
      "Dawn", "Dune", "Falcon", "Field", "Fir", "Forest", "Harbor", "Hazel", "Hill",
      "Indigo", "Iris", "Ivory", "Jade", "Juniper", "Lime", "Lotus", "Mint", "Moon",
      "Moss", "Orchid", "Pearl", "Pine", "Reed", "River", "Silver", "Spruce", "Stone"),
     ("Annex", "Arch", "Atrium", "Barn", "Bench", "Bridge", "Campus", "Center",
      "Court", "Depot", "Desk", "Dock", "Gallery", "Gate", "Garden", "Hall",
      "Landing", "Loft", "Market", "Office", "Park", "Pier", "Plaza", "Room", "Station", "Wing")),
    (("安", "柏", "白", "苍", "岑", "澄", "初", "翠", "灯", "东", "枫", "古", "鹤", "虹",
      "湖", "锦", "蓝", "梨", "柳", "芦", "绿", "梅", "明", "木", "南", "青", "杉",
      "松", "汀", "桐", "霞", "新", "雪", "云", "竹"),
     ("岸", "北阁", "大厅", "灯廊", "东院", "渡口", "房", "公馆", "谷", "柜台", "花厅", "井",
      "里", "楼", "门", "桥", "亭", "湾", "屋", "巷", "榭", "园", "展厅", "站", "中庭")),
)
SIGNALS = {"en": ("low chime", "high chime"), "zh": ("低音铃声", "高音铃声")}
SPLIT_SEEDS = {"train": 3693, "validation": 8591, "test": 16747}
PIXELS = np.array(((222, 32, 30), (31, 212, 37), (26, 48, 225), (228, 210, 26)))
AUDIO_TIME = np.arange(AUDIO_SAMPLES, dtype=np.float32) / SAMPLE_RATE


@dataclass(frozen=True)
class Step:
    event: Pulse | int
    action: int
    words: str = ""
    complete: bool = False
    fact: str | None = None


@dataclass(frozen=True)
class Scene:
    identity: str
    kind: str
    language: str
    steps: tuple[Step, ...]


def raw_frame(seed, color, phase=0, *, novel=False):
    rng = np.random.default_rng(seed)
    yy, xx = np.ogrid[:24, :24]
    x = (int(rng.integers(4, 20)) + phase * 3) % 16 + 4
    y = (int(rng.integers(4, 20)) + phase * 2) % 16 + 4
    radius = int(rng.integers(4, 7))
    background = rng.integers(8, 105 if novel else 60, size=(24, 24, 3))
    distance_x, distance_y = abs(xx - x), abs(yy - y)
    if novel:
        mask = distance_x + distance_y <= radius
    elif seed % 2:
        mask = distance_x ** 2 + distance_y ** 2 <= radius ** 2
    else:
        mask = (distance_x <= radius) & (distance_y <= radius)
    background[mask] = PIXELS[color] + rng.integers(-21, 22, size=(mask.sum(), 3))
    return torch.from_numpy(background.clip(0, 255).astype(np.uint8).transpose(2, 0, 1).copy())


def raw_audio(seed, value, *, novel=False):
    rng = np.random.default_rng(seed)
    waveform = rng.normal(0, 0.035 if novel else 0.018, size=AUDIO_SAMPLES).astype(np.float32)
    if value is not None:
        hz = (440, 980)[value] + rng.uniform(-95 if novel else -35, 95 if novel else 35)
        phase = rng.uniform(0, 2 * np.pi)
        delay = rng.uniform(0, .085 if novel else .048)
        envelope = np.clip((AUDIO_TIME - delay) * 38.0, 0.0, 1.0)
        waveform += rng.uniform(.19, .52) * envelope * np.sin(2 * np.pi * hz * AUDIO_TIME + phase)
    return torch.from_numpy(waveform.clip(-1, 1))


def scene(split, index, *, diversified=False):
    rng = random.Random(SPLIT_SEEDS[split] + index * 113)
    kind = KINDS[index % len(KINDS)]
    language = ("en", "zh")[(index // len(KINDS)) % 2]
    english = language == "en"
    column = 0 if english else 1
    name = rng.choice(OBJECTS[split][column])
    old, new = rng.sample(LOCATIONS[split][column], 2)
    alternative = random.Random(SPLIT_SEEDS[split] + index * 613 + 319)
    if diversified and split == "train":
        start, end = LOCATION_PARTS[column]
        candidates = [a + (" " if english else "") + b for a in start for b in end]
        old, new = alternative.sample(candidates, 2)
    first, second = rng.sample(range(len(PIXELS)), 2)
    signal = rng.randrange(2)
    rng_media = rng.randrange(1 << 31)
    novel = split == "test"
    colors = COLORS[language]
    sound = SIGNALS[language][signal]
    prefix = "The current" if english else "目前"
    if english:
        initial = (f"The {name} pickup point is {old}." if split == "train"
                   else f"For {name}, the designated collection point is {old}.")
        first_half = "Could you tell me the collection point"
        second_half = f" for {name}?"
        question = (f"Where should I pick up {name}?" if split == "train"
                    else f"At which location is {name} collected?")
        tails = [f" pickup point is {old}. Bring your card.", f" pickup point is {old}. Follow the signs."]
        tail = rng.choice(tails)
        changed = (f"Confirmed change: {name} pickup now takes place at {new}." if split == "train"
                   else f"A signed notice replaces the {name} collection address with {new}.")
        canceled = f"The official desk canceled pickup for {name}. No replacement is available."
        background = rng.choice(("The main corridor is quiet.", "The brochure has twenty pages.",
                                 f"The {name} sign will be repainted."))
        correction = f"Correction: the pickup point is {new}."
        withdrawal = "Correction: pickup has been canceled."
        reminder_request = "When things go quiet, remind me to bring my visitor card."
        reminder = "A reminder: bring your visitor card."
        vision_instruction = "I am watching the scene. Tell me which color appears once you see a colored shape."
        fusion_instruction = "When a chime plays, tell me both its pitch and the last shape's color."
        audio_instruction = "When you hear a chime, tell me which pitch it was."
        silent_instruction = "Keep quiet and keep watching."
        media_changes = "If the color changes while you are talking, correct the description."
        visual_reply = f"The moving shape is {colors[first]}. It is on the screen."
        visual_correction = f"Correction: the shape is now {colors[second]}."
        audio_reply = f"I heard a {sound}."
        fusion_reply = f"I heard a {sound}, and the shape is {colors[first]}."
    else:
        initial = (f"{name}的领取地点设在{old}。" if split == "train"
                   else f"公告把{name}的取件地址登记为{old}。")
        first_half = f"请告诉我{name}"
        second_half = "的取件处在哪里？"
        question = f"{name}该去哪里领取？" if split == "train" else f"要领{name}的话，应该到哪儿？"
        tail = rng.choice((f"的领取地点是{old}，请带上凭证。", f"的领取地点是{old}，按标识走。"))
        changed = (f"已确认，{name}改到{new}领取。" if split == "train"
                   else f"最新签发的通知要求去{new}办理{name}领取。")
        canceled = f"负责人正式取消了{name}的领取安排，暂时没有替代地点。"
        background = rng.choice(("主走廊现在很安静。", "介绍册一共有二十页。", f"{name}的标牌将重新上色。"))
        correction = f"更正，领取地点改到了{new}。"
        withdrawal = "更正，领取安排已经取消。"
        reminder_request = "等安静下来了，提醒我带上访客凭证。"
        reminder = "提醒一下，请带上访客凭证。"
        vision_instruction = "我在一起看画面，出现彩色图形时请告诉我颜色。"
        fusion_instruction = "听到铃声就告诉我音调，再说上一个图形的颜色。"
        audio_instruction = "听到铃声就主动告诉我它是什么音调。"
        silent_instruction = "请保持安静，继续看画面。"
        media_changes = "如果你说话时图形变色，请更正你的描述。"
        visual_reply = f"移动的图形是{colors[first]}，正在画面里。"
        visual_correction = f"更正，图形现在是{colors[second]}。"
        audio_reply = f"我听到了{sound}。"
        fusion_reply = f"我听到{sound}，图形是{colors[first]}。"
    if diversified and split == "train":
        if english:
            initial = alternative.choice((
                initial, f"Collection for {name} is at {old}.",
                f"The sign lists {old} as the location for collecting {name}.",
                f"To collect {name}, the verified site is {old}.",
            ))
            changed = alternative.choice((
                changed, f"An approved memo moved collection of {name} to {new}.",
                f"The official collection address for {name} has been switched to {new}.",
                f"The signed update makes {new} the new place to pick up {name}.",
            ))
            question = alternative.choice((question, f"Where is the collection point for {name}?",
                                           f"At what location can {name} be picked up?"))
        else:
            initial = alternative.choice((initial, f"记录写明，{name}在{old}领取。",
                                          f"取件点已经公布，领取{name}请到{old}。"))
            changed = alternative.choice((changed, f"取件通知已经签字，现在要在{new}领{name}。",
                                          f"已发布的新地址是{new}，负责{name}的领取。"))
            question = alternative.choice((question, f"请问去哪个地方领{name}？", f"领取{name}要到哪个地点？"))

    if diversified:
        tail = f" pickup point is {old}. Bring your card." if english else f"的领取地点是{old}，请带上凭证。"
        long_delay = (index // (2 * len(KINDS))) % 2
        if long_delay:
            reminder_request = ("After a longer quiet pause, remind me to bring my visitor card." if english
                                else "安静稍久一点后，提醒我带上访客凭证。")
        else:
            reminder_request = ("After a short quiet pause, remind me to bring my visitor card." if english
                                else "安静片刻后，提醒我带上访客凭证。")

    def listen(text):
        return Step(Pulse(text=text), LISTEN)
    first_visual = Pulse(frame=raw_frame(rng_media, first, novel=novel))
    second_visual = Pulse(frame=raw_frame(rng_media, second, 2, novel=novel))
    chime = Pulse(audio=raw_audio(rng_media, signal, novel=novel))
    noise = Pulse(audio=raw_audio(rng_media, None, novel=novel))
    plain = (listen(initial), Step(Pulse(text=question), SPEAK, prefix))
    match kind:
        case "partial":
            steps = (listen(initial), listen(first_half), Step(Pulse(text=second_half), SPEAK, prefix + tail, True, old))
        case "unrelated":
            steps = (*plain, Step(Pulse(text=background), LISTEN, tail, True, old))
        case "correction":
            steps = (*plain, Step(Pulse(text=changed), REVISE, correction, True, new))
        case "postcommit":
            steps = (listen(initial), Step(Pulse(text=question), SPEAK, prefix + tail, True, old),
                     Step(Pulse(text=changed), REVISE, correction, True, new))
        case "withdraw":
            steps = (*plain, Step(Pulse(text=canceled), REVISE, withdrawal, True, "canceled" if english else "取消"))
        case "resume":
            steps = (*plain, Step(INTERRUPT, INTERRUPT), listen(background), Step(RESUME, RESUME, tail, True, old))
        case "idle":
            steps = (listen(background), Step(Pulse(), LISTEN), Step(Pulse(), LISTEN))
        case "proactive_idle":
            quiet_ticks = (1 + 2 * long_delay) if diversified else (1 + index % 3)
            steps = (listen(reminder_request),) + (Step(Pulse(), LISTEN),) * quiet_ticks
            steps += (Step(Pulse(), SPEAK, reminder, True),)
        case "vision":
            steps = (listen(vision_instruction), Step(noise, LISTEN), Step(first_visual, SPEAK, visual_reply, True, colors[first]))
        case "audio":
            steps = (listen(audio_instruction), Step(noise, LISTEN), Step(chime, SPEAK, audio_reply, True, sound))
        case "fusion":
            steps = (listen(fusion_instruction), Step(first_visual, LISTEN), Step(noise, LISTEN),
                     Step(chime, SPEAK, fusion_reply, True, f"{sound}|{colors[first]}"))
        case "media_correction":
            midway = "The moving shape" if english else "移动的图形"
            steps = (listen(media_changes), Step(first_visual, SPEAK, midway),
                     Step(second_visual, REVISE, visual_correction, True, colors[second]))
        case "media_silent":
            steps = (listen(silent_instruction), Step(first_visual, LISTEN), Step(chime, LISTEN),
                     Step(second_visual, LISTEN), Step(Pulse(), LISTEN))
    return Scene(f"{split}-{index:05d}", kind, language, steps)


def scene_digest(scenes):
    digest = hashlib.sha256()
    for item in scenes:
        digest.update(f"{item.identity}|{item.kind}|{item.language}\n".encode())
        for step in item.steps:
            digest.update(f"{step.action}|{step.words}|{step.complete}|{step.fact}\n".encode())
            if isinstance(step.event, Pulse):
                digest.update((step.event.text or "").encode())
                for tensor in (step.event.frame, step.event.audio, step.event.voice):
                    if tensor is not None:
                        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()
