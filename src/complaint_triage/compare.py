"""Compare two trained models on the same test complaints."""

import json
from pathlib import Path

import numpy as np

from .topics import TOPICS

RESAMPLES = 2000


def paired_interval(difference: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval for the mean of a per-complaint difference."""
    rng = np.random.default_rng(seed)
    n = len(difference)
    means = [difference[rng.integers(0, n, n)].mean() for _ in range(RESAMPLES)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def compare(folders: dict[str, Path]) -> str:
    """Markdown for exactly two models. The difference is second minus first."""
    (first, second) = folders
    metrics = {k: json.loads((f / "metrics.json").read_text()) for k, f in folders.items()}
    outcomes = {k: np.load(f / "outcomes.npz") for k, f in folders.items()}
    a, b = outcomes[first], outcomes[second]
    if not np.array_equal(a["ids"], b["ids"]):
        raise ValueError("the two models were tested on different complaints")
    if metrics[first]["costs"] != metrics[second]["costs"]:
        raise ValueError("the two models were evaluated with different costs")
    costs = metrics[first]["costs"]

    def cost(o) -> np.ndarray:
        return 1000 * np.where(o["routed"], ~o["correct"] * costs["wrong"], costs["review"])

    accuracy = b["correct"].astype(float) - a["correct"]
    low, high = paired_interval(accuracy)
    cost_change = cost(b) - cost(a)
    cost_low, cost_high = paired_interval(cost_change)

    rows = [
        ("Accuracy, no threshold", lambda m: f"{m['accuracy']:.1%}"),
        ("Macro F1", lambda m: f"{m['macro_f1']:.3f}"),
        ("Calibration error", lambda m: f"{m['calibration_error']:.1%}"),
        ("Routed alone", lambda m: f"{m['policies']['threshold']['routed_share']:.1%}"),
        (
            "Accuracy when routed",
            lambda m: f"{m['policies']['threshold']['accuracy_when_routed']:.1%}",
        ),
        ("Cost per 1,000", lambda m: f"{m['policies']['threshold']['cost_per_1000']:,.0f}"),
    ]
    lines = [
        f"# {first} and {second.lower()} on the same {len(a['ids']):,} complaints",
        "",
        f"| Measure | {first} | {second} |",
        "| --- | --- | --- |",
        *(f"| {name} | {get(metrics[first])} | {get(metrics[second])} |" for name, get in rows),
        "",
        f"{second} minus {first.lower()}, with 95% intervals from resampling the test "
        "complaints. They do not cover the luck of a single training run.",
        "",
        f"- Accuracy: {100 * accuracy.mean():+.1f} points ({100 * low:+.1f} to {100 * high:+.1f})",
        f"- Cost per 1,000: {cost_change.mean():+,.0f} ({cost_low:+,.0f} to {cost_high:+,.0f})",
        "",
        "## Recall by topic",
        "",
        f"| Topic | Complaints | {first} | {second} |",
        "| --- | --- | --- | --- |",
    ]
    for topic in TOPICS:
        rows_ = [metrics[k]["by_topic"].get(topic) for k in folders]
        if all(rows_):
            x, y = rows_
            lines.append(
                f"| {topic} | {x['complaints']:,} | {x['recall']:.1%} | {y['recall']:.1%} |"
            )
    return "\n".join(lines) + "\n"
