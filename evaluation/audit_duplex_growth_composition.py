"""Locate closed-book two-hop failures in the dense-growth checkpoints."""

import argparse
import json
from pathlib import Path

import torch

from evaluation.duplex_weight_research import predict
from models.duplex_lm import file_sha256, load_checkpoint
from runtime.duplex_tokens import DuplexTokenizer
from training.train_duplex_text import write_json


def first_sentence(text):
    return text.split(".", 1)[0].strip().casefold()


@torch.inference_mode()
def audit(model, tokenizer, facts, phase, device):
    rows = [row for index, row in enumerate(facts["stations"])
            if index % 4 != 0 and row["batch"] <= min(phase, 3)]
    names = [row["station"] for row in rows]
    corrections = facts["corrections"] if phase >= 4 else {}
    cities = [corrections.get(row["station"], row["city"]) for row in rows]
    districts = [facts["districts"][city] for city in cities]
    known_cities = {name.casefold(): name for name in facts["districts"]}
    known_districts = {name.casefold() for name in facts["districts"].values()}

    def predictions(prompts):
        return predict(model, tokenizer, prompts, device, steps=12)

    city_outputs = predictions([f"Where is {name} Station?\nAnswer:" for name in names])
    seen_form = predictions([f"Which district serves {name} Station?\nAnswer:" for name in names])
    new_form = predictions([f"To file a report for {name} Station, send it to" for name in names])
    oracle_outputs = predictions([f"Which district includes {city}?\nAnswer:" for city in cities])
    valid_cities = [(index, known_cities[first_sentence(text)])
                    for index, text in enumerate(city_outputs) if first_sentence(text) in known_cities]
    staged_outputs = dict(zip(
        (index for index, _ in valid_cities),
        predictions([f"Which district includes {city}?\nAnswer:" for _, city in valid_cities]),
        strict=True,
    ))
    fields = ("city", "seen_form_district", "new_form_district", "oracle_city_district", "staged_district")
    scores = {name: 0 for name in fields}
    both_hops_correct = 0
    examples = []
    for index, (name, city, district) in enumerate(zip(names, cities, districts, strict=True)):
        outputs = dict(zip(fields, (city_outputs[index], seen_form[index], new_form[index],
                                   oracle_outputs[index], staged_outputs.get(index, "")), strict=True))
        correct = {field: first_sentence(output) == (city if field == "city" else district).casefold()
                   for field, output in outputs.items()}
        for field, matched in correct.items():
            scores[field] += int(matched)
        both_hops_correct += int(correct["city"] and correct["staged_district"])
        examples.append({"station": name, "city": city, "district": district, "outputs": outputs, "correct": correct})
    unknown = facts["unknown"]
    unknown_city = predictions([f"Where is {name} Station?\nAnswer:" for name in unknown])
    unknown_district = predictions([f"Which district serves {name} Station?\nAnswer:" for name in unknown])
    return {
        "count": len(rows), "scores": scores, "staged_parseable_city": len(valid_cities),
        "staged_both_hops_correct": both_hops_correct, "examples": examples,
        "unknown": {
            "count": len(unknown),
            "named_known_city": sum(first_sentence(text) in known_cities for text in unknown_city),
            "named_known_district": sum(first_sentence(text) in known_districts for text in unknown_district),
            "examples": [{"station": name, "city_output": city, "district_output": district}
                         for name, city, district in zip(unknown, unknown_city, unknown_district, strict=True)],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, args.tokenizer)
    phase = checkpoint["progress"]["phase"]
    facts = json.loads(args.facts.read_text(encoding="utf-8"))
    model.to(device).eval()
    report = audit(model, DuplexTokenizer.load(args.tokenizer), facts, phase, device)
    write_json(args.output, {"phase": phase, "checkpoint_sha256": file_sha256(args.checkpoint),
                            "facts_sha256": file_sha256(args.facts), "results": report})


if __name__ == "__main__":
    main()
