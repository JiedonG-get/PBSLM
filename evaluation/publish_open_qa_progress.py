"""Publish license-conscious aggregates from the open-QA research runs."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time


METRIC_FIELDS = (
    "questions", "answered", "correct", "exact_match", "coverage", "errors",
    "answered_error_rate", "token_f1_all_predictions", "risk_upper",
)
REPORT_FIELDS = (
    "phase", "dataset", "stage", "neural_parameters", "reader_parameters",
    "reader_kind", "seconds", "test_retrieval_recall", "peak_process_rss_bytes",
    "peak_cuda_bytes", "knowledge_bytes", "passes_exact_match", "passes_selective",
    "selective_test_error_upper_95", "retrieval_seconds", "retrieval_cache_hits",
)
FORMAL_FIELDS = (*REPORT_FIELDS, "selective_test_unseen_fit_error_upper_95", "test_fit_overlap_questions",
                 "independent_audit_verified", "independent_prediction_sha256")
FORMAL_METRICS = ("test", "test_unseen_fit", "selective_test", "selective_test_unseen_fit")
TRAINING_FIELDS = (
    "phase", "step", "steps", "seconds", "effective_seconds", "parameters",
    "training_examples", "positive_examples", "negative_examples", "peak_cuda_bytes",
    "best_file_bytes", "database_bytes", "documents", "passages", "source_rows",
    "reserved_calibration_questions", "adaptation_questions",
)


def read_json(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError):
        return None


def project_fields(value, fields):
    if not isinstance(value, dict):
        return {}
    return {key: value[key] for key in fields if key in value}


def metric_summary(value):
    summary = project_fields(value, METRIC_FIELDS)
    if isinstance(value, dict):
        for key in ("threshold", "minimum_agreement", "maximum_risk", "delta"):
            if key in value:
                summary[key] = value[key]
    return summary


def summarize_report(path):
    report = read_json(path)
    if report is None:
        return None
    result = project_fields(report, REPORT_FIELDS)
    for name in ("calibration", "test", "selective_test"):
        if name in report:
            result[name] = metric_summary(report[name])
    return result


def collect_verified_run(run, dataset, knowledge_hash):
    report_path = run / "report.json"
    audit = read_json(run / "independent-audit.json")
    if not audit or not audit.get("verified") or not audit.get("partition_integrity") or not report_path.is_file():
        return {}
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    if (sha256(report_bytes).hexdigest() != audit.get("report_sha256") or report.get("stage") != "held_out"
            or report.get("dataset") != dataset or report.get("knowledge_sha256") != knowledge_hash):
        return {}
    return {
        **project_fields(report, FORMAL_FIELDS),
        **{key: metric_summary(report[key]) for key in FORMAL_METRICS if key in report},
        "independent_audit_verified": True,
        "independent_prediction_sha256": audit["prediction_sha256"],
    }


def summarize_tree(root, followup=None):
    root = Path(root)
    summary = {"generated_utc": datetime.now(timezone.utc).isoformat(),
               "acceptance": {"minimum_em": 0.30, "minimum_selective_coverage": 0.20,
                              "maximum_selective_error": 0.01,
                              "maximum_neural_parameters_exclusive": 100000000},
               "knowledge": {}, "readers": {}, "development_runs": {}, "formal_campaign": {}}

    for name in ("knowledge-ranked", "trivia-report.json"):
        status_path = root / name / "status.json" if name == "knowledge-ranked" else root / "knowledge-ranked" / name
        value = read_json(status_path)
        if value is not None:
            summary["knowledge"][name] = project_fields(value, TRAINING_FIELDS)

    for name in ("native-reader", "native-query-aware", "native-adapted", "adaptation-disjoint",
                 "native-balanced", "native-dpr-span", "native-dpr-reverse",
                 "native-dpr-distilled", "public-dpr-control", "public-candidate-verifier"):
        directory = root / name
        status = read_json(directory / "status.json")
        report = read_json(directory / "report.json")
        record = {"status": project_fields(status, TRAINING_FIELDS)}
        if report is not None:
            if name == "native-reader":
                record["report"] = {"phase": report.get("phase"), "seconds": report.get("seconds"),
                                    "best_file_bytes": report.get("best_file_bytes"),
                                    "parameters": report.get("settings", {}).get("parameters")}
            else:
                record["report"] = project_fields(report, TRAINING_FIELDS)
                record["report"].update(project_fields(report.get("settings"), TRAINING_FIELDS))
                if isinstance(report.get("datasets"), dict):
                    record["datasets"] = {
                        dataset: project_fields(values, TRAINING_FIELDS)
                        for dataset, values in report["datasets"].items()
                    }
        summary["readers"][name] = record

    for directory in sorted(root.glob("*/")):
        if not (directory / "report.json").is_file():
            continue
        name = directory.name
        if name.startswith(("development-", "ranked-development-", "retrieval-study-")):
            result = summarize_report(directory / "report.json")
            if result is not None:
                summary["development_runs"][name] = result

    formal = read_json(root / "formal" / "status.json")
    if formal is not None:
        summary["formal_campaign"] = project_fields(formal, ("format", "phase", "knowledge_sha256",
                                                                  "knowledge_bytes", "acceptance"))
        if isinstance(formal.get("results"), dict):
            summary["formal_campaign"]["results"] = {
                name: {
                    **project_fields(result, FORMAL_FIELDS),
                    **{key: metric_summary(result[key]) for key in FORMAL_METRICS if key in result},
                }
                for name, result in formal["results"].items() if isinstance(result, dict)
            }
    active_runs = {}
    completed = summary["formal_campaign"].setdefault("results", {})
    for name in ("external", "native", "native-adapted"):
        for dataset in ("nq_open", "trivia_qa"):
            identity = f"{name}-{dataset}"
            run = root / "formal" / identity
            status = read_json(run / "status.json")
            if status is None:
                status = read_json(root / "formal-nq-native-side" / identity / "status.json")
            if status is not None:
                active_runs[identity] = project_fields(status, ("phase", "completed", "questions", "seconds"))
            result = collect_verified_run(run, dataset, summary["formal_campaign"].get("knowledge_sha256"))
            if result:
                completed[identity] = result
    if active_runs:
        summary["formal_campaign"]["run_progress"] = active_runs
    if followup is not None:
        summary["followup"] = {}
        for dataset in ("nq_open", "trivia_qa"):
            identity = f"public-dpr-title-fusion-{dataset}"
            run = followup / identity
            status = read_json(run / "status.json")
            summary["followup"][identity] = {
                **project_fields(status, ("phase", "completed", "questions", "seconds")),
                **collect_verified_run(run, dataset, summary["formal_campaign"].get("knowledge_sha256")),
            }
    return summary


def render_readme(summary):
    lines = ["# Natural Questions 与 TriviaQA 开放问答进度", "",
             f"快照时间为 {summary['generated_utc']}。验收使用小于 100M 神经参数的系统，",
             "每个数据集需达到至少 30% 精确匹配率。风险校准的留出问答需达到至少 20% 覆盖率，",
             "且已回答错误率的独立单侧 95% 上界不超过 1%。", "",
             "校准题、开发题和官方验证题按冻结的 ID 哈希分区。文件仅包含实验元数据和聚合值。",
             "数据集原文、问答内容、答案别名、检索段落和逐题预测不随快照上传。", "",
             "## 独立训练知识库", ""]
    for name, value in summary["knowledge"].items():
        phase = value.get("phase", "unknown")
        details = ", ".join(f"{field} {value[field]:,}" for field in ("documents", "passages", "database_bytes") if isinstance(value.get(field), int))
        lines.append(f"- {name}: {phase}" + (f", {details}." if details else "."))
    lines.extend(("", "## 阅读器训练", ""))
    for name, record in summary["readers"].items():
        detail = record.get("report", {})
        status = record.get("status", {})
        phase = detail.get("phase", status.get("phase", "unknown"))
        fields = {**status, **detail}
        params = fields.get("parameters")
        step = fields.get("step")
        lines.append(f"- {name}: {phase}" + (f", {params:,} 参数" if isinstance(params, int) else "")
                     + (f", 第 {step:,} 步" if isinstance(step, int) else "") + ".")
    lines.extend(("", "## 开发集观察", ""))
    for name, report in summary["development_runs"].items():
        test = report.get("test", {})
        if not test:
            continue
        lines.append(f"- {name}: {test.get('questions', 0):,} 题，EM {test.get('exact_match', 0):.2%}，"
                     f"覆盖率 {test.get('coverage', 0):.2%}，参数 {report.get('neural_parameters', 0):,}。")
    campaign = summary["formal_campaign"]
    lines.extend(("", "## 完整留出评测", "",
                  f"当前阶段为 {campaign.get('phase', 'not_started')}。", ""))
    for name, status in campaign.get("run_progress", {}).items():
        lines.append(f"- {name} 进度为 {status.get('completed', 0):,} / {status.get('questions', 0):,} 题。")
    for name, result in campaign.get("results", {}).items():
        test = result.get("test", {})
        if result.get("independent_audit_verified") and test:
            selective = result.get("selective_test", {})
            lines.append(f"- {name} 已独立复核，答对 {test['correct']:,} / {test['questions']:,}，"
                         f"精确匹配率 {test['exact_match']:.2%}，选择性覆盖率 {selective.get('coverage', 0):.2%}。")
    if summary.get("followup"):
        lines.extend(("", "## 来源合并的后续留出", ""))
        for name, result in summary["followup"].items():
            if result.get("independent_audit_verified"):
                test = result["test"]
                lines.append(f"- {name} 已独立复核，答对 {test['correct']:,} / {test['questions']:,}，"
                             f"精确匹配率 {test['exact_match']:.2%}。")
            else:
                lines.append(f"- {name} 当前已处理 {result.get('completed', 0):,} 道题。")
    lines.extend(("", "机器可读数据见 [progress.json](progress.json)。", ""))
    return "\n".join(lines)


def git(*args, cwd):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def publish(args):
    summary = summarize_tree(args.root, args.followup)
    document = render_readme(summary)
    for attempt in range(4):
        remote = f"refs/remotes/origin/{args.branch}"
        git("fetch", "origin", f"refs/heads/{args.branch}:{remote}", cwd=args.repo)
        base = git("rev-parse", remote, cwd=args.repo)
        with tempfile.TemporaryDirectory(prefix="open-qa-publish-", dir=args.staging_directory or args.repo.parent) as directory:
            tree = Path(directory) / "checkout"
            git("worktree", "add", "--detach", str(tree), base, cwd=args.repo)
            try:
                target = tree / "experiments/coded_memory/open_qa_progress"
                target.mkdir(parents=True, exist_ok=True)
                (target / "progress.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                (target / "README.md").write_text(document, encoding="utf-8")
                git("add", "--", "experiments/coded_memory/open_qa_progress", cwd=tree)
                if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=tree).returncode == 0:
                    return summary
                git("diff", "--cached", "--check", cwd=tree)
                git("commit", "-m", f"Publish open QA research progress {summary['generated_utc']}", cwd=tree)
                try:
                    git("push", "origin", f"HEAD:refs/heads/{args.branch}", cwd=tree)
                except subprocess.CalledProcessError:
                    if attempt == 3:
                        raise
                    continue
                print(json.dumps({"published_utc": summary["generated_utc"],
                                  "campaign_phase": summary["formal_campaign"].get("phase")}), flush=True)
                return summary
            finally:
                git("worktree", "remove", "--force", str(tree), cwd=args.repo)
    raise RuntimeError("open-QA progress publication retries exhausted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--branch", default="research/coded-memory")
    parser.add_argument("--followup", type=Path)
    parser.add_argument("--followup-pid", type=int)
    parser.add_argument("--staging-directory", type=Path)
    parser.add_argument("--interval", type=float, default=900.)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.interval < 60:
        parser.error("publication interval must be at least 60 seconds")
    if (args.followup is None) != (args.followup_pid is None):
        parser.error("the follow-up directory and process ID must be provided together")
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    while True:
        try:
            summary = publish(args)
        except (OSError, subprocess.CalledProcessError) as error:
            print(f"publication failed, will retry: {error}", flush=True)
            if args.once:
                raise
        else:
            if args.once:
                return
            if summary["formal_campaign"].get("phase") in ("finished", "failed"):
                if args.followup_pid is None:
                    return
                cmdline = Path("/proc", str(args.followup_pid), "cmdline")
                if not cmdline.is_file() or not cmdline.read_bytes():
                    return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
