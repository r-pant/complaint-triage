"""Route a batch of complaints, and record what a person decides about the rest."""

import csv
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from .model import TriageModel
from .topics import TOPICS


def route_file(model: TriageModel, source: Path, folder: Path) -> tuple[int, int]:
    """Split a CSV with `id` and `text` columns into routed.jsonl and review.jsonl."""
    folder.mkdir(parents=True, exist_ok=True)
    counts = [0, 0]
    with (
        source.open(newline="", encoding="utf-8-sig") as lines,
        (folder / "routed.jsonl").open("w", encoding="utf-8") as routed,
        (folder / "review.jsonl").open("w", encoding="utf-8") as review,
    ):
        reader = csv.DictReader(lines)
        if not {"id", "text"} <= set(reader.fieldnames or []):
            raise ValueError(f"{source} needs the columns id and text")
        for row in reader:
            decision = model.decide(row["text"] or "")
            to_person = decision.routed_to is None
            record = {"id": row["id"], "text": row["text"], **asdict(decision)}
            (review if to_person else routed).write(json.dumps(record) + "\n")
            counts[to_person] += 1
    return counts[0], counts[1]


def review(
    queue: Path,
    decisions: Path,
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> int:
    """Show each waiting complaint and save the person's topic. Returns how many were decided.

    Decisions are saved one at a time, so stopping early loses nothing.
    """
    done = set()
    if decisions.exists():
        with decisions.open(encoding="utf-8") as lines:
            done = {json.loads(line)["id"] for line in lines}
    decided = 0
    with queue.open(encoding="utf-8") as lines:
        waiting = [r for r in map(json.loads, lines) if r["id"] not in done]
    for position, record in enumerate(waiting, 1):
        suggested = [topic for topic, _ in record["suggestions"]]
        choices = suggested + [t for t in TOPICS if t not in suggested]
        show(f"\n[{position} of {len(waiting)}] {record['text']}\n")
        if record["evidence"]:
            show(f"Words behind the first suggestion: {', '.join(record['evidence'])}")
        confidence = dict(record["suggestions"])
        for number, topic in enumerate(choices, 1):
            note = f"  ({confidence[topic]:.0%})" if topic in confidence else ""
            show(f"  {number:>2}. {topic}{note}")
        while True:
            answer = ask("Topic number, s to skip, q to stop: ").strip().lower()
            if answer in ("s", "q") or (answer.isdecimal() and 1 <= int(answer) <= len(choices)):
                break
            show("Please enter one of the numbers shown, s or q.")
        if answer == "q":
            break
        if answer == "s":
            continue
        topic = choices[int(answer) - 1]
        with decisions.open("a", encoding="utf-8") as out:
            out.write(
                json.dumps(
                    {
                        "id": record["id"],
                        "topic": topic,
                        "agreed_with_model": bool(suggested) and topic == suggested[0],
                    }
                )
                + "\n"
            )
        decided += 1
    return decided
