"""Measure the model and the routing policy on complaints received later."""

from collections import Counter

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .dataset import Complaint
from .model import Costs, TriageModel


def calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    """Average gap between stated confidence and actual accuracy, weighted by bin size."""
    which = np.minimum((confidence * bins).astype(int), bins - 1)
    gap = 0.0
    for b in np.unique(which):
        inside = which == b
        gap += inside.mean() * abs(confidence[inside].mean() - correct[inside].mean())
    return float(gap)


def _policy(correct: np.ndarray, routed: np.ndarray, costs: Costs) -> dict:
    wrong = int((routed & ~correct).sum())
    reviewed = int((~routed).sum())
    total = wrong * costs.wrong + reviewed * costs.review
    return {
        "routed_share": float(routed.mean()),
        "accuracy_when_routed": float(correct[routed].mean()) if routed.any() else None,
        "wrong_routes": wrong,
        "reviews": reviewed,
        "cost_per_1000": 1000 * total / len(correct),
    }


def predictions(
    model: TriageModel, complaints: list[Complaint]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The actual topic, the predicted topic and the confidence for each complaint."""
    probabilities = model.probabilities([c.text for c in complaints])
    return (
        np.array([c.topic for c in complaints]),
        model.topics[probabilities.argmax(axis=1)],
        probabilities.max(axis=1),
    )


def evaluate(
    model: TriageModel, train: list[Complaint], test: list[Complaint], costs: Costs
) -> dict:
    actual, predicted, confidence = predictions(model, test)
    months = np.array([c.month for c in test])
    correct = predicted == actual
    routed = confidence >= model.threshold

    labels = sorted(set(actual) | set(model.topics))
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=labels, average=None, zero_division=0
    )
    present = support > 0
    largest = Counter(c.topic for c in train).most_common(1)[0][0]
    matrix = confusion_matrix(actual, predicted, labels=labels)
    np.fill_diagonal(matrix, 0)
    worst = np.argsort(-matrix, axis=None)[:5]
    pairs = [np.unravel_index(i, matrix.shape) for i in worst]

    return {
        "test_complaints": len(test),
        "test_months": [min(months), max(months)],
        "threshold": model.threshold,
        "costs": {"wrong": costs.wrong, "review": costs.review},
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1[present].mean()),
        "always_largest_topic_accuracy": float((actual == largest).mean()),
        "calibration_error": calibration_error(confidence, correct),
        "policies": {
            "route_everything": _policy(correct, np.ones_like(correct), costs),
            "review_everything": _policy(correct, np.zeros_like(correct), costs),
            "threshold": _policy(correct, routed, costs),
        },
        "by_topic": {
            label: {
                "complaints": int(support[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                **{
                    k: v
                    for k, v in _policy(
                        correct[actual == label], routed[actual == label], costs
                    ).items()
                    if k in ("routed_share", "accuracy_when_routed")
                },
            }
            for i, label in enumerate(labels)
            if present[i]
        },
        "by_month": {
            str(m): {
                "complaints": int((months == m).sum()),
                "accuracy": float(correct[months == m].mean()),
                **_policy(correct[months == m], routed[months == m], costs),
            }
            for m in np.unique(months)
        },
        "most_common_mistakes": [
            {"actual": labels[a], "predicted": labels[p], "count": int(matrix[a, p])}
            for a, p in pairs
            if matrix[a, p]
        ],
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _mix_section(result: dict) -> list[str]:
    before = result.get("without_mix_correction")
    if before is None:
        return []
    lines = [
        "## Effect of correcting for the topic mix",
        "",
        "The same classifier, with and without the correction. "
        "Each has its own threshold, chosen on the same month.",
        "",
        "| | Without | With |",
        "| --- | --- | --- |",
    ]
    for label, get in {
        "Accuracy, no threshold": lambda r: _pct(r["accuracy"]),
        "Macro F1": lambda r: f"{r['macro_f1']:.3f}",
        "Routed alone": lambda r: _pct(r["policies"]["threshold"]["routed_share"]),
        "Accuracy when routed": lambda r: _pct(r["policies"]["threshold"]["accuracy_when_routed"]),
        "Cost per 1,000": lambda r: f"{r['policies']['threshold']['cost_per_1000']:,.0f}",
    }.items():
        lines.append(f"| {label} | {get(before)} | {get(result)} |")
    return [*lines, ""]


def report(result: dict, title: str) -> str:
    """The evaluation as Markdown. Every figure in the README comes from here."""
    first, last = result["test_months"]
    costs = result["costs"]
    lines = [
        f"# {title}",
        "",
        f"{result['test_complaints']:,} complaints received {first} to {last}, "
        "all later than the training data.",
        "",
        "| Measure | Result |",
        "| --- | --- |",
        f"| Accuracy, no threshold | {_pct(result['accuracy'])} |",
        f"| Macro F1 | {result['macro_f1']:.3f} |",
        f"| Accuracy of always picking the most common training topic | "
        f"{_pct(result['always_largest_topic_accuracy'])} |",
        f"| Calibration error | {_pct(result['calibration_error'])} |",
        f"| Confidence threshold | {result['threshold']:.3f} |",
        "",
        *_mix_section(result),
        "## Cost of each policy",
        "",
        f"Assumes a wrong route costs {costs['wrong']:g} and a review costs {costs['review']:g}, "
        "and that the reviewer is right.",
        "",
        "| Policy | Routed alone | Accuracy when routed | Cost per 1,000 |",
        "| --- | --- | --- | --- |",
    ]
    for name, p in result["policies"].items():
        lines.append(
            f"| {name.replace('_', ' ').capitalize()} | {_pct(p['routed_share'])} | "
            f"{_pct(p['accuracy_when_routed'])} | {p['cost_per_1000']:,.0f} |"
        )
    lines += [
        "",
        "## By topic",
        "",
        "| Topic | Complaints | Precision | Recall | Routed alone | Accuracy when routed |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, t in result["by_topic"].items():
        lines.append(
            f"| {name} | {t['complaints']:,} | {_pct(t['precision'])} | {_pct(t['recall'])} | "
            f"{_pct(t['routed_share'])} | {_pct(t['accuracy_when_routed'])} |"
        )
    lines += [
        "",
        "## By month",
        "",
        "| Month | Complaints | Accuracy | Routed alone | Accuracy when routed |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, m in result["by_month"].items():
        lines.append(
            f"| {name} | {m['complaints']:,} | {_pct(m['accuracy'])} | "
            f"{_pct(m['routed_share'])} | {_pct(m['accuracy_when_routed'])} |"
        )
    lines += ["", "## Most common mistakes", ""]
    for pair in result["most_common_mistakes"]:
        lines.append(f"- {pair['actual']} predicted as {pair['predicted']}: {pair['count']:,}")
    return "\n".join(lines) + "\n"
