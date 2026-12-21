"""Command line of the evaluation: `python -m ragqa.evaluation <command>`.

Typical order: `validate-golden`, `calibrate` (once per judge and rubric), then per configuration
`run`, `judge`, `metrics`, and `compare` against the baseline run, optionally `mlflow`.
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI
from pydantic import ValidationError

from ragqa.evaluation.calibrate import calibrate, calibration_ok, load_items
from ragqa.evaluation.golden import GoldenSnapshot, load_golden
from ragqa.evaluation.judge import RUBRIC_VERSION, judge_jobs, run_jobs
from ragqa.evaluation.metrics import state_of
from ragqa.evaluation.mlflow_log import log_run
from ragqa.evaluation.records import METRIC_CODE_VERSION, RunDir, RunMeta, append_jsonl, load_run
from ragqa.evaluation.report import build_metrics, dump, render_comparison, render_report
from ragqa.evaluation.runner import create_run
from ragqa.llm.client import ProxyLLMClient

DEFAULT_SEED = 7

# Examples shown in `--help`. Raw text, so the indented command lines stay as written.
OVERVIEW_EXAMPLES = """\
Examples:
  The protocol order (ADR-0019): validate the golden set, calibrate the judge once, then per
  configuration run, judge, metrics, compare, and archive the run in MLflow.

  python -m ragqa.evaluation validate-golden eval/golden --corpus ~/data/corpora/kubernetes/corpus
  python -m ragqa.evaluation calibrate
  python -m ragqa.evaluation run --config eval/configs/e0_baseline.yaml \\
      --manifest eval/corpus/ingest-base.json
  python -m ragqa.evaluation judge --run eval/reports/e0_baseline-20261127T193000-9f2c1a0b
  python -m ragqa.evaluation metrics --run eval/reports/e0_baseline-20261127T193000-9f2c1a0b
  python -m ragqa.evaluation compare \\
      --base eval/reports/e0_baseline-20261127T193000-9f2c1a0b \\
      --other eval/reports/e6_self_query-20261127T200000-3c1f9b2a --out compare-e0-e6.md
  python -m ragqa.evaluation mlflow --run eval/reports/e0_baseline-20261127T193000-9f2c1a0b
"""

VALIDATE_EXAMPLES = """\
Examples:
  python -m ragqa.evaluation validate-golden eval/golden --corpus ~/data/corpora/kubernetes/corpus
  python -m ragqa.evaluation validate-golden eval/golden/questions.yaml
"""

RUN_EXAMPLES = """\
Examples:
  python -m ragqa.evaluation run --config eval/configs/e0_baseline.yaml \\
      --manifest eval/corpus/ingest-base.json --corpus ~/data/corpora/kubernetes/corpus
  python -m ragqa.evaluation run --config eval/configs/e6_self_query.yaml \\
      --manifest eval/corpus/ingest-base.json --split all --repetitions 3
"""

JUDGE_EXAMPLES = """\
Examples:
  python -m ragqa.evaluation judge --run eval/reports/e0_baseline-20261127T193000-9f2c1a0b
  python -m ragqa.evaluation judge --run eval/reports/e0_baseline-20261127T193000-9f2c1a0b \\
      --uncalibrated   # smoke test only, such scores are not usable (ADR-0019)
"""

METRICS_EXAMPLES = """\
Examples:
  python -m ragqa.evaluation metrics --run eval/reports/e0_baseline-20261127T193000-9f2c1a0b
"""

COMPARE_EXAMPLES = """\
Examples:
  python -m ragqa.evaluation compare \\
      --base eval/reports/e0_baseline-20261127T193000-9f2c1a0b \\
      --other eval/reports/e6_self_query-20261127T200000-3c1f9b2a --out compare-e0-e6.md
"""

CALIBRATE_EXAMPLES = """\
Examples:
  python -m ragqa.evaluation calibrate
  python -m ragqa.evaluation calibrate --items eval/golden/calibration.yaml \\
      --out eval/reports/calibration.json
"""

MLFLOW_EXAMPLES = """\
Examples:
  python -m ragqa.evaluation mlflow --run eval/reports/e0_baseline-20261127T193000-9f2c1a0b
  python -m ragqa.evaluation mlflow --run eval/reports/e0_baseline-20261127T193000-9f2c1a0b \\
      --tracking-uri http://localhost:5000 --experiment ragqa-eval
"""


def llm_client(url: str) -> ProxyLLMClient:
    # The key is read from the environment and never printed.
    key = os.environ.get("RAGQA_LITELLM_API_KEY", "unset")
    return ProxyLLMClient(AsyncOpenAI(base_url=url.rstrip("/") + "/v1", api_key=key, timeout=120.0))


def snapshot_of(path: Path, corpus: Path | None) -> tuple[Any, GoldenSnapshot]:
    from ragqa.evaluation.text_sources import corpus_text

    golden = load_golden(path)
    if corpus is not None:
        if not corpus.is_dir():
            raise ValueError(f"--corpus is not a directory: {corpus}")
        os.environ["RAGQA_CORPUS_DIR"] = str(corpus)
    if "RAGQA_CORPUS_DIR" not in os.environ:
        raise ValueError("no corpus given: pass --corpus or set RAGQA_CORPUS_DIR")
    return golden, golden.snapshot(corpus_text)


def cmd_validate_golden(args: argparse.Namespace) -> int:
    golden = load_golden(args.golden)
    issues = golden.check_composition()
    try:
        snapshot_of(args.golden, args.corpus)
    except ValueError as exc:
        issues.append(str(exc))
    for issue in issues:
        print(issue)
    print(f"{len(golden.questions)} questions, golden set {golden.hash[:12]}, {len(issues)} issues")
    return 1 if issues else 0


def manifest_hint(manifest: Path, exc: ValidationError) -> str | None:
    """A pointer to the right file when the manifest path holds some other JSON."""
    if exc.title != "IngestManifest":
        return None
    return (
        f"{manifest} is not an ingest manifest: no index, corpus_releases or versions. "
        "It is probably a corpus preparation report (branch, counts, dropped_shortcodes).\n"
        "Ingest manifests are written when the corpus is uploaded:\n"
        "  python -m ragqa.evaluation.load_corpus --corpus <corpus-dir> --index <index> \\\n"
        "      --releases <release ...> --out <manifest.json>"
    )


async def cmd_run(args: argparse.Namespace) -> int:
    golden, snapshot = snapshot_of(args.golden, args.corpus)
    done = 0

    def progress(record: Any) -> None:
        nonlocal done
        done += 1
        status = "error" if record.error else "ok"
        print(f"  {done}: {record.question_id} rep {record.repetition} {status}", file=sys.stderr)

    try:
        path = await create_run(
            api_url=args.api,
            golden=golden,
            snapshot=snapshot,
            config_path=args.config,
            manifest_path=args.manifest,
            out=args.out,
            split=args.split,
            repetitions=args.repetitions,
            concurrency=args.concurrency,
            progress=progress,
        )
    except ValidationError as exc:
        hint = manifest_hint(args.manifest, exc)
        if hint is None:
            raise
        print(hint, file=sys.stderr)
        return 1
    print(path)
    return 0


async def cmd_judge(args: argparse.Namespace) -> int:
    ok, reason = calibration_ok(args.calibration, model=args.model)
    if not ok and not args.uncalibrated:
        print(f"refusing to judge: {reason} (ADR-0019). Use --uncalibrated to override.")
        return 1
    run_data, run = load_run(args.run), RunDir(args.run)
    questions = run_data.golden.by_id()
    done = {(j.question_id, j.repetition, j.metric) for j in run_data.judge}
    jobs = []
    for record in run_data.records:
        state = state_of(record)
        if state is None or state.answer is None:
            continue
        q = questions[record.question_id].question
        for metric, messages, schema, score_of in judge_jobs(
            record, state, q.question, q.reference_answer
        ):
            if (record.question_id, record.repetition, metric) not in done:
                jobs.append(
                    ((record.question_id, record.repetition), metric, messages, schema, score_of)
                )
    records = await run_jobs(
        llm_client(args.llm_url),
        jobs,
        model=args.model,
        seed=args.seed,
        concurrency=args.concurrency,
    )
    for judged in records:
        append_jsonl(run.judge, judged)
    meta = {
        "judge_model": args.model,
        "rubric_version": RUBRIC_VERSION,
        "calibrated": ok,
        "reason": reason,
    }
    (args.run / "judge.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    failed = sum(r.error is not None for r in records)
    print(f"{len(records)} judgments written, {failed} failed")
    return 0


def cmd_metrics(args: argparse.Namespace) -> int:
    run_data, run = load_run(args.run), RunDir(args.run)
    metrics = build_metrics(run_data)
    protocol, code = metrics["protocol_version"], METRIC_CODE_VERSION
    report = render_report(metrics)
    judge_meta = args.run / "judge.meta.json"
    if judge_meta.exists() and not json.loads(judge_meta.read_text())["calibrated"]:
        report = (
            "> The judge was not calibrated (ADR-0019): judged scores are not usable.\n\n" + report
        )
    run.write_once(run.metrics(protocol, code), dump(metrics))
    run.write_once(run.report(protocol, code), report)
    print(run.report(protocol, code))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    def load(run_dir: Path) -> dict[str, Any]:
        files = sorted(run_dir.glob("metrics.p*.m*.json"))
        if not files:
            raise SystemExit(f"{run_dir}: run `metrics` first")
        data: dict[str, Any] = json.loads(files[-1].read_text(encoding="utf-8"))
        return data

    try:
        text = render_comparison(load(args.base), load(args.other))
    except ValueError as exc:
        print(f"not comparable: {exc}")
        return 1
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


async def cmd_calibrate(args: argparse.Namespace) -> int:
    if args.out.exists():
        print(f"{args.out} exists; a calibration result is a record, choose another file")
        return 1
    result = await calibrate(
        llm_client(args.llm_url), load_items(args.items), model=args.model, seed=args.seed
    )
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    for n, p in enumerate(result["passes"], start=1):
        wrong = p["wrong_judged_correct"]
        print(f"pass {n}: agreement {p['agreement']:.2f}, wrong judged correct {wrong}")
    print(f"self agreement {result['self_agreement']}, gate passed: {result['gate_passed']}")
    for note in result["notes"]:
        print(f"note: {note}")
    return 0 if result["gate_passed"] else 1


def cmd_mlflow(args: argparse.Namespace) -> int:
    run_data = load_run(args.run)
    files = sorted(args.run.glob("metrics.p*.m*.json"))
    if not files:
        print("run `metrics` first")
        return 1
    metrics = json.loads(files[-1].read_text(encoding="utf-8"))
    aggregates = {n: a["mean"] for n, a in metrics["overall"].items() if a["mean"] is not None}
    run_id = log_run(
        args.run,
        tracking_uri=args.tracking_uri,
        experiment=args.experiment,
        meta=RunMeta.model_validate(run_data.meta.model_dump()),
        aggregates=aggregates,
    )
    print(f"MLflow run {run_id}")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m ragqa.evaluation",
        description=__doc__,
        epilog=OVERVIEW_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, summary: str, description: str, example: str) -> argparse.ArgumentParser:
        return sub.add_parser(
            name,
            help=summary,
            description=description,
            epilog=example,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )

    v = add(
        "validate-golden",
        summary="check the golden set against ADR-0019 and the corpus",
        description=(
            "Check the golden set against the ADR-0019 composition rules and, with a corpus, "
            "every evidence quote against the prepared document text."
        ),
        example=VALIDATE_EXAMPLES,
    )
    v.add_argument(
        "golden",
        type=Path,
        help="golden set YAML file, or a directory of them, for example eval/golden",
    )
    v.add_argument(
        "--corpus",
        type=Path,
        metavar="DIR",
        help=(
            "corpus root holding one folder per release, for example "
            "~/data/corpora/kubernetes/corpus; sets RAGQA_CORPUS_DIR, which also works alone"
        ),
    )

    r = add(
        "run",
        summary="send the questions to the API and store a run",
        description=(
            "Send the questions of the selected split to the API and write a new run directory "
            "under --out. The API must run with RAGQA_ALLOW_QUERY_DEBUG so the pipeline state "
            "of every request is recorded (ADR-0019)."
        ),
        example=RUN_EXAMPLES,
    )
    r.add_argument(
        "--config",
        type=Path,
        metavar="FILE",
        required=True,
        help=(
            "evaluation config YAML from eval/configs: run name, index, pipeline settings and "
            "the pinned model revisions"
        ),
    )
    r.add_argument(
        "--golden",
        type=Path,
        metavar="FILE",
        default=Path("eval/golden"),
        help="golden set YAML file, or a directory of them (default: eval/golden)",
    )
    r.add_argument(
        "--manifest",
        type=Path,
        metavar="FILE",
        required=True,
        help=(
            "ingest manifest JSON written by load_corpus, mapping every (document, release) of "
            "the questions to the registry version ids"
        ),
    )
    r.add_argument(
        "--corpus",
        type=Path,
        metavar="DIR",
        help=(
            "corpus root holding one folder per release, used for the evidence snapshot; "
            "falls back to RAGQA_CORPUS_DIR"
        ),
    )
    r.add_argument(
        "--api",
        metavar="URL",
        default="http://localhost:8000",
        help="base URL of the ragqa API (default: http://localhost:8000)",
    )
    r.add_argument(
        "--split",
        choices=["dev", "test", "all"],
        default="dev",
        help="which questions to send: dev, test, or all (default: dev)",
    )
    r.add_argument(
        "--repetitions",
        type=int,
        metavar="N",
        default=2,
        help="times each question is sent (default: 2)",
    )
    r.add_argument(
        "--concurrency",
        type=int,
        metavar="N",
        default=2,
        help="questions sent in parallel (default: 2)",
    )
    r.add_argument(
        "--out",
        type=Path,
        metavar="DIR",
        default=Path("eval/reports"),
        help=(
            "directory for the runs, one subdirectory per run named "
            "<config>-<timestamp>-<hash> (default: eval/reports)"
        ),
    )

    j = add(
        "judge",
        summary="grade the answers of a run with the LLM judge",
        description=(
            "Grade the answers of a run with the LLM judge and append judge.jsonl plus "
            "judge.meta.json to the run directory. Refuses to start when the calibration gate "
            "failed, unless --uncalibrated is given (ADR-0019)."
        ),
        example=JUDGE_EXAMPLES,
    )
    j.add_argument(
        "--run",
        type=Path,
        metavar="DIR",
        required=True,
        help=(
            "run directory created by run, for example "
            "eval/reports/e0_baseline-20261127T193000-9f2c1a0b"
        ),
    )
    j.add_argument(
        "--model",
        default="gpt-6-luna",
        help="judge model alias on the LiteLLM proxy (default: gpt-6-luna)",
    )
    j.add_argument(
        "--llm-url",
        metavar="URL",
        default="http://localhost:4000",
        help="OpenAI-compatible base URL of the LiteLLM proxy (default: http://localhost:4000)",
    )
    j.add_argument(
        "--seed",
        type=int,
        metavar="N",
        default=DEFAULT_SEED,
        help="sampling seed of the judge calls (default: 7)",
    )
    j.add_argument(
        "--concurrency",
        type=int,
        metavar="N",
        default=4,
        help="judgments in flight (default: 4)",
    )
    j.add_argument(
        "--calibration",
        type=Path,
        metavar="FILE",
        default=Path("eval/reports/calibration.json"),
        help=(
            "calibration record from calibrate; judging refuses to start when its gate failed "
            "for this model (default: eval/reports/calibration.json)"
        ),
    )
    j.add_argument(
        "--uncalibrated",
        action="store_true",
        help=(
            "judge although the calibration gate failed; the report then marks the judged "
            "scores as unusable"
        ),
    )

    m = add(
        "metrics",
        summary="compute metrics and the report of a run, offline",
        description=(
            "Compute the metrics of a run and write the metrics JSON and the Markdown report "
            "into the run directory. Reads only the stored files, no API access."
        ),
        example=METRICS_EXAMPLES,
    )
    m.add_argument(
        "--run",
        type=Path,
        metavar="DIR",
        required=True,
        help="run directory to evaluate; judged metrics need judge.jsonl from `judge`",
    )

    c = add(
        "compare",
        summary="paired comparison of two runs",
        description=(
            "Paired comparison of two runs of the same golden set, from their metrics files; "
            "both runs must have run `metrics` first."
        ),
        example=COMPARE_EXAMPLES,
    )
    c.add_argument(
        "--base",
        type=Path,
        metavar="DIR",
        required=True,
        help="baseline run directory",
    )
    c.add_argument(
        "--other",
        type=Path,
        metavar="DIR",
        required=True,
        help="run directory compared against the baseline",
    )
    c.add_argument(
        "--out",
        type=Path,
        metavar="FILE",
        help="also write the comparison to this Markdown file",
    )

    k = add(
        "calibrate",
        summary="the judge calibration gate",
        description=(
            "Run the judge calibration gate over the hand-labeled items and write the "
            "calibration record; the gate must pass before judged scores are usable (ADR-0019)."
        ),
        example=CALIBRATE_EXAMPLES,
    )
    k.add_argument(
        "--items",
        type=Path,
        metavar="FILE",
        default=Path("eval/golden/calibration.yaml"),
        help="hand-labeled answers, 30 items (default: eval/golden/calibration.yaml)",
    )
    k.add_argument(
        "--model",
        default="gpt-6-luna",
        help="judge model alias on the LiteLLM proxy (default: gpt-6-luna)",
    )
    k.add_argument(
        "--llm-url",
        metavar="URL",
        default="http://localhost:4000",
        help="OpenAI-compatible base URL of the LiteLLM proxy (default: http://localhost:4000)",
    )
    k.add_argument(
        "--seed",
        type=int,
        metavar="N",
        default=DEFAULT_SEED,
        help="sampling seed (default: 7)",
    )
    k.add_argument(
        "--out",
        type=Path,
        metavar="FILE",
        default=Path("eval/reports/calibration.json"),
        help=(
            "calibration record to write; an existing file is never overwritten "
            "(default: eval/reports/calibration.json)"
        ),
    )

    f = add(
        "mlflow",
        summary="store a run directory in MLflow",
        description=(
            "Store the metadata, the metric aggregates and the artifacts of a run in MLflow; "
            "run `metrics` first."
        ),
        example=MLFLOW_EXAMPLES,
    )
    f.add_argument(
        "--run",
        type=Path,
        metavar="DIR",
        required=True,
        help="run directory with computed metrics",
    )
    f.add_argument(
        "--tracking-uri",
        metavar="URL",
        default="http://localhost:5000",
        help="MLflow tracking server (default: http://localhost:5000)",
    )
    f.add_argument(
        "--experiment",
        default="ragqa-eval",
        help="experiment to log the run into (default: ragqa-eval)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    sync = {
        "validate-golden": cmd_validate_golden,
        "metrics": cmd_metrics,
        "compare": cmd_compare,
        "mlflow": cmd_mlflow,
    }
    asynchronous = {"run": cmd_run, "judge": cmd_judge, "calibrate": cmd_calibrate}
    if args.command in sync:
        return sync[args.command](args)
    return asyncio.run(asynchronous[args.command](args))


if __name__ == "__main__":
    sys.exit(main())
