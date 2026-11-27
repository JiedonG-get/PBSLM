"""Audit matched slot routing on the scoped continual-learning holdout."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from evaluation.online_learning_compare import load_fixture
from runtime.online_learning import active_feedback


MATCHED_ARMS = ("routed_state", "scoped_lora")


def route_references(fixture):
    references = {}
    for stream in fixture["streams"]:
        actions = []
        for event in stream["events"]:
            if event["operation"] != "query":
                actions.append(event)
                continue
            candidates = tuple(
                record.event_id for record in sorted(active_feedback(actions), key=lambda record: record.slot)
            )
            expected = event["route_expected"]
            if expected is not None and expected not in candidates:
                raise ValueError(f"noncausal route reference for {stream['id']}:{event['event_id']}")
            references[stream["id"], event["event_id"]] = expected, candidates, event["case"]
    return references


def score_routes(fixture, predictions):
    references = route_references(fixture)
    routes_by_arm = {}
    cases = {}
    rows = []
    for arm in MATCHED_ARMS:
        relevant = [row for row in predictions if row["arm"] == arm]
        indexed = {(row["stream_id"], row["event_id"]): row for row in relevant}
        if len(indexed) != len(relevant) or indexed.keys() != references.keys():
            raise ValueError(f"missing or duplicate predictions for {arm}")
        counts = Counter()
        routes_by_arm[arm] = {}
        for key, (expected, candidates, kind) in references.items():
            row = indexed[key]
            route = row["feedback_route"]
            selected = route["selected_event_id"]
            if tuple(route["candidate_ids"]) != candidates:
                raise ValueError(f"candidate visibility mismatch for {key}")
            if selected is not None and selected not in candidates:
                raise ValueError(f"selection outside the active candidates for {key}")
            if arm == "scoped_lora" and row["evidence_ids"]:
                raise ValueError(f"LoRA answer received explicit evidence for {key}")
            if arm == "routed_state" and row["evidence_ids"] != ([selected] if selected else []):
                raise ValueError(f"explicit evidence differs from selected candidate for {key}")
            outcome = "correct_slot" if selected == expected and expected is not None else (
                "correct_fallback" if selected == expected else
                "false_selection" if expected is None else "missed_slot" if selected is None else "wrong_slot"
            )
            counts[outcome] += 1
            routes_by_arm[arm][key] = (selected, route.get("margins"), route.get("raw_label"))
            rows.append({"arm": arm, "stream_id": key[0], "event_id": key[1], "case": kind,
                         "reference": expected, "selected": selected, "outcome": outcome})
        cases[arm] = dict(sorted(counts.items()))
    left, right = (routes_by_arm[arm] for arm in MATCHED_ARMS)
    return {"queries": len(references), "by_arm": cases,
            "matched_routes": sum(left[key] == right[key] for key in references), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    fixture_bytes = args.fixtures.read_bytes()
    prediction_bytes = args.predictions.read_bytes()
    predictions = json.loads(prediction_bytes)
    if predictions["fixture_sha256"] != hashlib.sha256(fixture_bytes).hexdigest():
        parser.error("prediction manifest does not match fixture bytes")
    result = score_routes(load_fixture(fixture_bytes), predictions["predictions"])
    result["prediction_sha256"] = hashlib.sha256(prediction_bytes).hexdigest()
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
