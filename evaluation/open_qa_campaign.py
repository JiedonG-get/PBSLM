"""Run frozen full real-QA acceptance after the reader and independent knowledge finish."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

from models.duplex_lm import file_sha256
from training.train_duplex_text import write_json


def alive(pid):
    process = Path("/proc", str(pid), "stat")
    return process.exists() and not process.read_text().rsplit(") ", 1)[-1].startswith("Z ")


def wait_file(path, pid, description):
    while not path.exists():
        if not alive(pid):
            raise RuntimeError(f"{description} stopped before the required evidence was written")
        sleep(30)
    data = json.loads(path.read_bytes())
    if data["phase"] != "finished":
        raise RuntimeError(f"{description} has not reached its declared finish")
    return data


def invoke(module, *args):
    subprocess.run([sys.executable, "-B", "-u", "-m", module, *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--knowledge-pid", type=int, required=True)
    parser.add_argument("--reader-pid", type=int, required=True)
    parser.add_argument("--adapted-reader-pid", type=int, required=True)
    parser.add_argument("--partition-pid", type=int, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    status = args.output / "status.json"
    report = {"format": "pbslm.open_qa.campaign.v1"}
    try:
        write_json(status, {**report, "phase": "waiting_for_independent_knowledge"})
        knowledge = args.root / "knowledge-ranked"
        wait_file(knowledge / "trivia-report.json", args.knowledge_pid, "independent training-only knowledge preparation")
        write_json(status, {**report, "phase": "waiting_for_native_reader"})
        native = args.root / "native-reader"
        wait_file(native / "report.json", args.reader_pid, "native question-evidence training")
        write_json(status, {**report, "phase": "waiting_for_qa_partitions"})
        partition_dir = args.root / "adaptation-disjoint"
        partition = wait_file(partition_dir / "partitions.json", args.partition_pid, "disjoint QA partitions")
        adapted = args.root / "native-adapted"
        squad_train = args.root / "squad_v2" / "train.parquet"
        knowledge_file = knowledge / "knowledge.sqlite3"
        report["knowledge_sha256"] = file_sha256(knowledge_file)
        report["knowledge_bytes"] = knowledge_file.stat().st_size
        reports = {}
        readers = (("external", "external", args.root / "reader"),
                   ("native", "native", native / "best.pt"),
                   ("native-adapted", "native", adapted / "best.pt"))
        for name, kind, reader in readers:
            if name == "native-adapted":
                write_json(status, {**report, "phase": "waiting_for_open_qa_adaptation", "results": reports})
                adapted_record = wait_file(adapted / "report.json", args.adapted_reader_pid,
                                           "disjoint open-QA domain adaptation")
                fitting = wait_file(partition_dir / "report.json", args.partition_pid, "audited adaptation data")
                for split, setting in (("train", "training_sha256"), ("validation", "validation_sha256")):
                    if fitting["artifacts"][split]["sha256"] != adapted_record["settings"][setting]:
                        raise RuntimeError("adapted weights used a different fitting partition")
                if any(fitting["partition_audit"]["overlap_counts"].values()):
                    raise RuntimeError("adaptation fitting partition overlaps protected questions")
            for dataset in ("nq_open", "trivia_qa"):
                run = args.output / f"{name}-{dataset}"
                write_json(status, {**report, "phase": f"{name}-{dataset}", "results": reports})
                calibration_file = partition_dir / f"calibration-{dataset}.parquet"
                calibration_hash = file_sha256(calibration_file)
                if calibration_hash != partition["artifacts"]["calibration"][dataset]["sha256"]:
                    raise RuntimeError("preselected calibration changed after partition preparation")
                exclusion_args = ("--test-exclusions", squad_train)
                if not (run / "report.json").exists():
                    invoke("evaluation.eval_open_qa", "--dataset", dataset, "--questions",
                           args.root / dataset / "validation-00000-of-00001.parquet",
                           "--reserved-calibration-questions", calibration_file, *exclusion_args,
                           "--knowledge", knowledge_file, "--reader", reader, "--reader-kind", kind,
                           "--tokenizer", args.tokenizer, "--output", run, "--top-k", 10, "--resume",
                           "--retrieval-cache", args.output / f"retrieval-{dataset}.sqlite3", "--retrieval-workers", 4)
                record = json.loads((run / "report.json").read_bytes())
                if (record["stage"] != "held_out" or record["knowledge_sha256"] != report["knowledge_sha256"]
                        or record["calibration_question_sha256"] != calibration_hash):
                    raise RuntimeError("formal QA evidence has a different task or knowledge file")
                audit_path = run / "independent-audit.json"
                if not audit_path.exists():
                    invoke("evaluation.audit_open_qa", "--run", run, "--output", audit_path,
                           "--reserved-calibration-questions", calibration_file, *exclusion_args)
                audit = json.loads(audit_path.read_bytes())
                if (not audit.get("verified") or audit.get("report_sha256") != file_sha256(run / "report.json")
                        or audit.get("reader_neural_parameters") != record["neural_parameters"]
                        or not audit.get("parameter_budget_passes")):
                    raise RuntimeError("independent audit did not verify the formal QA report")
                reports[f"{name}-{dataset}"] = {"report_sha256": file_sha256(run / "report.json"),
                        "neural_parameters": record["neural_parameters"], "test": record["test"],
                        "test_unseen_fit": record["test_unseen_fit"],
                        "test_fit_overlap_questions": record["test_fit_overlap_questions"],
                        "selective_test": record["selective_test"], "passes_exact_match": record["passes_exact_match"],
                        "selective_test_error_upper_95": record["selective_test_error_upper_95"],
                        "selective_test_unseen_fit": record["selective_test_unseen_fit"],
                        "selective_test_unseen_fit_error_upper_95": record["selective_test_unseen_fit_error_upper_95"],
                        "passes_selective": record["passes_selective"],
                        "independent_audit_verified": audit["verified"],
                        "independent_prediction_sha256": audit["prediction_sha256"]}
                write_json(status, {**report, "phase": "evaluating", "results": reports})
        if file_sha256(knowledge_file) != report["knowledge_sha256"]:
            raise RuntimeError("knowledge changed during formal evaluation")
        write_json(status, {**report, "phase": "finished", "results": reports,
                           "acceptance": {"minimum_EM": .30, "minimum_selective_coverage": .20,
                                          "maximum_selective_error": .01,
                                          "maximum_selective_error_upper_95": .01,
                                          "maximum_parameters_exclusive": 100000000,
                                          "independent_audit_required": True}})
    except BaseException as error:
        write_json(status, {**report, "phase": "failed", "error": f"{type(error).__name__}: {error}"})
        raise


if __name__ == "__main__":
    main()
