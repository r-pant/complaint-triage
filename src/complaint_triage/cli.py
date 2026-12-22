"""Command line entry point."""

import argparse
import json
from itertools import chain
from pathlib import Path

import joblib
import numpy as np

from . import archive, dataset, demo
from .compare import compare
from .evaluate import evaluate, predictions, report
from .model import Costs, LinearModel, TriageModel
from .queue import review, route_file

DATA = Path("data")
ARTIFACTS = Path("artifacts")
MODEL = ARTIFACTS / "model.joblib"
FINETUNED = ARTIFACTS / "finetuned"


def _train_and_report(
    model: TriageModel,
    complaints: list[dataset.Complaint],
    windows: dataset.Windows,
    costs: Costs,
    folder: Path,
    title: str,
) -> TriageModel:
    parts = windows.split(complaints)
    model.fit(parts["train"], parts["calibrate"])
    # The uncorrected version is measured first so that the final model is the corrected one.
    model.calibrate(parts["calibrate"], correct_mix=False)
    model.set_threshold(parts["threshold"], costs)
    uncorrected = evaluate(model, parts["train"], parts["test"], costs)
    model.calibrate(parts["calibrate"])
    model.set_threshold(parts["threshold"], costs)
    result = evaluate(model, parts["train"], parts["test"], costs)
    result["without_mix_correction"] = uncorrected
    result["split_sizes"] = {name: len(part) for name, part in parts.items()}
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "model.joblib")
    actual, predicted, confidence = predictions(model, parts["test"])
    np.savez(
        folder / "outcomes.npz",
        ids=np.array([c.id for c in parts["test"]]),
        actual=actual,
        correct=predicted == actual,
        routed=confidence >= model.threshold,
    )
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    text = report(result, title)
    (folder / "report.md").write_text(text)
    print(text)
    return model


def _demo(args: argparse.Namespace) -> None:
    months = [f"2025-{m:02d}" for m in range(7, 13)] + [f"2026-{m:02d}" for m in range(1, 6)]
    complaints, _ = dataset.prepare(demo.rows(months), per_month=1000)
    model = _train_and_report(
        LinearModel(min_df=2),
        complaints,
        dataset.Windows(),
        Costs(),
        Path("demo-output"),
        "Demo on invented complaints (not a real result)",
    )
    for text in (
        "My mortgage servicer lost my escrow payment and now says I am late.",
        "They took money and refuse to explain the charge to me.",
    ):
        d = model.decide(text)
        print(f"{text}\n  -> {d.routed_to or 'a person decides'}: {d.reason}; {d.suggestions}")
        print(f"     words behind it: {', '.join(d.evidence)}\n")


def _download(args: argparse.Namespace) -> None:
    archive.download(DATA / "archive")


def _prepare(args: argparse.Namespace) -> None:
    paths = [DATA / "archive" / name for name in archive.FILES]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing {', '.join(missing)}; run: complaint-triage download")
    rows = chain.from_iterable(dataset.read_zip(p) for p in paths)
    complaints, summary = dataset.prepare(rows, args.per_month, args.seed)
    dataset.save(complaints, DATA / "complaints.jsonl")
    (DATA / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def _train(args: argparse.Namespace) -> None:
    _train_and_report(
        LinearModel(),
        dataset.load(DATA / "complaints.jsonl"),
        dataset.Windows(),
        Costs(args.wrong_cost, args.review_cost),
        ARTIFACTS,
        "Results: TF-IDF and logistic regression",
    )


def _finetune(args: argparse.Namespace) -> None:
    try:
        from .finetune import LanguageModel
    except ImportError as error:
        raise SystemExit(f"{error}; install with: uv sync --extra finetune") from error
    _train_and_report(
        LanguageModel(args.base, checkpoint=FINETUNED / "checkpoint.pt"),
        dataset.load(DATA / "complaints.jsonl"),
        dataset.Windows(),
        Costs(args.wrong_cost, args.review_cost),
        FINETUNED,
        f"Results: fine-tuned {args.base}",
    )


def _compare(args: argparse.Namespace) -> None:
    text = compare({"Baseline": ARTIFACTS, "Fine-tuned": FINETUNED})
    (ARTIFACTS / "comparison.md").write_text(text)
    print(text)


def _route(args: argparse.Namespace) -> None:
    routed, waiting = route_file(joblib.load(args.model), args.csv, args.out)
    print(f"{routed} routed, {waiting} waiting for a person in {args.out / 'review.jsonl'}")


def _review(args: argparse.Namespace) -> None:
    decided = review(args.queue / "review.jsonl", args.queue / "decisions.jsonl")
    print(f"{decided} decided, saved in {args.queue / 'decisions.jsonl'}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="complaint-triage", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def add(name, run, text):
        command = commands.add_parser(name, help=text)
        command.set_defaults(run=run)
        return command

    add("demo", _demo, "run every step on invented complaints; no download")
    add("download", _download, "fetch the public archive into data/")
    p = add("prepare", _prepare, "clean, deduplicate and sample the archive")
    p.add_argument("--per-month", type=int, default=6000)
    p.add_argument("--seed", type=int, default=0)
    train = add("train", _train, "train, set the threshold and evaluate on later months")
    finetune = add("finetune", _finetune, "the same with a small language model")
    finetune.add_argument("--base", default="google/bert_uncased_L-4_H-512_A-8")
    for p in (train, finetune):
        p.add_argument("--wrong-cost", type=float, default=Costs.wrong)
        p.add_argument("--review-cost", type=float, default=Costs.review)
    add("compare", _compare, "compare the two models on the same test complaints")
    p = add("route", _route, "route a CSV with id and text columns")
    p.add_argument("csv", type=Path)
    p.add_argument("--model", type=Path, default=MODEL, help="only load a model you trained")
    p.add_argument("--out", type=Path, default=ARTIFACTS / "queue")
    p = add("review", _review, "decide the complaints waiting for a person")
    p.add_argument("--queue", type=Path, default=ARTIFACTS / "queue")

    args = parser.parse_args(argv)
    args.run(args)
