"""Audit playback blocks against new inputs and model revisions."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median


def audit_trial(trial):
    arrivals = [event["input"] for event in trial["input"]]
    playback = trial["playback"]
    spans = [event for event in playback if event["kind"] == "audio_finished"]
    blocks = sorted(
        (start, end, event["epoch"])
        for event in spans for start, end in event["blocks"]
    )
    if any(start >= end or end - start > .021 for start, end, _ in blocks):
        raise ValueError(f"invalid audio block length in {trial['id']}")
    if any(left[1] > right[0] + 1e-5 for left, right in zip(blocks, blocks[1:])):
        raise ValueError(f"audio blocks overlap inside a single output stream in {trial['id']}")
    received = sorted(item["received_at"] for item in arrivals)
    if received != [item["received_at"] for item in arrivals]:
        raise ValueError(f"input arrival clocks are out of order in {trial['id']}")

    def speaking(at):
        return any(start <= at < end for start, end, _ in blocks)

    mixed = [item for item in arrivals if {"frame", "voice"} <= set(item["channels"])]
    stop_requests = [item for item in trial["input"] if item["expected_action"] == "interrupt"]
    stop_hits = [item["input"] for item in stop_requests if item["input"]["action"] == "interrupt"]
    cut_during_audio = 0
    stale = 0
    latency = []
    for stop in stop_hits:
        at = stop["received_at"]
        stale += sum(start >= at and epoch < stop["speech_epoch"] for start, _, epoch in blocks)
        if speaking(at):
            cut_during_audio += 1
            tail = max((end for start, end, epoch in blocks if start <= at < end and epoch < stop["speech_epoch"]),
                       default=at)
            latency.append(tail - at)
    misses_during_audio = sum(
        speaking(row["input"]["received_at"]) and row["input"]["action"] != "interrupt" for row in stop_requests
    )
    false_stops = sum(
        row["expected_action"] != "interrupt" and row["input"]["action"] == "interrupt" for row in trial["input"]
    )
    revised = [row for row in trial["input"] if row["expected_action"] == "revise"]
    revision_hits = sum(row["input"]["action"] == "revise" for row in revised)
    revision_content = 0
    audible_revisions = 0
    known_facts = 0
    for index, row in enumerate(trial["input"]):
        if row["expected_action"] != "revise":
            continue
        answer = row["input"]
        expected = row["expected_fact"]
        for following in trial["input"][index + 1:]:
            if expected or following["expected_action"] != "listen":
                break
            expected = following["expected_fact"]
        known_facts += bool(expected)
        if answer["action"] != "revise" or not expected:
            continue
        epoch = answer["speech_epoch"]
        text = "".join(event["text"] for event in trial["model_events"]
                       if event["kind"] == "output_committed" and event["speech_epoch"] == epoch)
        facts = expected.casefold().split("|")
        revision_content += all(fact in text.casefold() for fact in facts)
        spoken = " ".join(span["phrase"] for span in spans if span["epoch"] == epoch and not span["interrupted"])
        audible_revisions += all(fact in spoken.casefold() for fact in facts)

    counts = {
        "visual_and_voice_arrivals": len(mixed),
        "arrivals_during_pcm": sum(speaking(item["received_at"]) for item in mixed),
        "expected_stops": len(stop_requests),
        "matched_stops": len(stop_hits),
        "matched_stop_during_decode": sum(item["during_speech"] for item in stop_hits),
        "stale_pcm_blocks_after_ingress": stale,
        "expected_revisions": len(revised),
        "matched_revisions": revision_hits,
        "pcm_bytes": sum(item["emitted_bytes"] for item in spans),
    }
    for field, count in counts.items():
        if trial[field] != count:
            raise ValueError(f"{trial['id']} has an inconsistent {field}")
    return {
        **counts,
        "matched_stops_during_pcm": cut_during_audio,
        "missed_stops_during_pcm": misses_during_audio,
        "false_stop_actions": false_stops,
        "revisions_with_fact_labels": known_facts,
        "matched_revisions_with_correct_fact": revision_content,
        "matched_audible_revisions_with_correct_fact": audible_revisions,
    }, latency


def audit(report):
    if report["format"] != "pbslm.duplex_live_timing.v1":
        raise ValueError("expected a native playback timing report")
    if report["scenes"] != len(report["trials"]):
        raise ValueError("scene count differs from the recorded trials")
    counts = Counter()
    latencies = []
    for trial in report["trials"]:
        scored, latency = audit_trial(trial)
        counts.update(scored)
        latencies.extend(latency)
    for key in counts.keys() & report["counts"].keys():
        if counts[key] != report["counts"][key]:
            raise ValueError(f"aggregate {key} differs from the recorded trials")
    return {
        "trials": len(report["trials"]), "counts": dict(counts),
        "median_playback_tail_ms": 1000 * median(latencies) if latencies else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="+")
    args = parser.parse_args()
    results = []
    for path in args.report:
        data = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        results.append({"report": path.name, **audit(json.loads(data))})
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
