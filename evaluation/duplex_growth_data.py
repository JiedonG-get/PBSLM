"""Controlled factual updates and held-out language-model prompts."""

import random


CITIES = ("Bristol", "Cardiff", "Dundee", "Exeter", "Lincoln", "Oxford", "Perth", "York",
          "Durham", "Bath", "Leeds", "Norwich")
REGIONS = ("Amber District", "Cedar District", "Silver District", "Willow District", "Granite District", "Hazel District")
PREFIXES = ("Cobalt", "Cypress", "Indigo", "Juniper", "Maple", "Marble", "Onyx", "Orchid",
            "Pearl", "Quartz", "Rowan", "Saffron", "Scarlet", "Sequoia", "Topaz", "Violet")
SUFFIXES = ("Beacon", "Bridge", "Brook", "Cove", "Field", "Gate", "Grove", "Haven",
            "Hill", "Lake", "Point", "Ridge", "Shore", "Tower", "Vale", "View")


def build_facts(seed):
    rng = random.Random(seed)
    names = [f"{first} {second}" for first in PREFIXES for second in SUFFIXES]
    rng.shuffle(names)
    districts = {city: REGIONS[i % len(REGIONS)] for i, city in enumerate(rng.sample(CITIES, len(CITIES)))}
    stations = [{"station": name, "city": rng.choice(CITIES), "batch": i // 32}
                for i, name in enumerate(names[:128])]
    unknown = names[128:152]
    corrections = {row["station"]: rng.choice(tuple(city for city in CITIES if city != row["city"]))
                   for row in stations[:12]}
    return {"seed": seed, "stations": stations, "districts": districts, "unknown": unknown, "corrections": corrections}


def station_examples(row, city, district, *, teach_composition):
    name = row["station"]
    examples = [
        (f"The latest station directory lists {name} Station in", f" {city}."),
        (f"Where is {name} Station?\nAnswer:", f" {city}."),
        (f"{name} Station belongs to the city of", f" {city}."),
    ]
    if teach_composition:
        examples.append((f"Which district serves {name} Station?\nAnswer:", f" {district}."))
    return examples


def training_examples(facts, phase):
    active_batch = min(phase, 3)
    corrected = facts["corrections"] if phase >= 4 else {}
    new, old = [], []
    for i, row in enumerate(facts["stations"]):
        if row["batch"] > active_batch:
            continue
        city = corrected.get(row["station"], row["city"])
        bucket = new if (row["station"] in corrected if phase >= 4 else row["batch"] == phase) else old
        bucket.extend(station_examples(row, city, facts["districts"][city], teach_composition=i % 4 == 0))
    old.extend((f"The city of {city} is in", f" {district}.") for city, district in facts["districts"].items())
    old.extend((f"Which district includes {city}?\nAnswer:", f" {district}.") for city, district in facts["districts"].items())
    return new, old


def evaluation_examples(facts, phase):
    rows = []
    corrected = facts["corrections"] if phase >= 4 else {}
    for i, row in enumerate(facts["stations"]):
        if row["batch"] > min(phase, 3):
            continue
        name = row["station"]
        city = corrected.get(name, row["city"])
        group = "corrected" if name in corrected else ("current" if row["batch"] == min(phase, 3) and phase < 4 else "old")
        rows.append((group, f"A traveler looking for {name} Station should go to the city of", city,
                     row["city"] if name in corrected else None))
        if i % 4 != 0:
            rows.append(("composed", f"To file a report for {name} Station, send it to", facts["districts"][city], None))
    return rows
