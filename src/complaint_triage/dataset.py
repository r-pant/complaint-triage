"""Turn the archive ZIPs into a small, deduplicated sample."""

import csv
import io
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import date, datetime
from functools import cache
from pathlib import Path

from .text import clean, fingerprint, too_short
from .topics import FIRST_DAY, TOPIC_BY_PRODUCT

csv.field_size_limit(10_000_000)

_COLUMNS = {
    "id": {"complaintid"},
    "received": {"datereceived"},
    "product": {"product"},
    "text": {"consumercomplaintnarrative", "complaintwhathappened"},
}


@dataclass(frozen=True)
class Complaint:
    id: str
    received: str  # ISO date
    topic: str
    text: str  # already cleaned

    @property
    def month(self) -> str:
        return self.received[:7]


def _find_columns(header: list[str]) -> dict[str, int]:
    names = [re.sub(r"[^a-z]", "", h.lower()) for h in header]
    found = {}
    for field, accepted in _COLUMNS.items():
        matches = [i for i, name in enumerate(names) if name in accepted]
        if not matches:
            raise ValueError(f"no {field} column in {header}")
        found[field] = matches[0]
    return found


@cache
def _parse_date(value: str) -> date:
    value = value.strip()
    for pattern in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y"):
        try:
            return datetime.strptime(value.split("T")[0].split(" ")[0], pattern).date()
        except ValueError:
            continue
    raise ValueError(f"unknown date format: {value!r}")


def read_zip(path: Path) -> Iterator[dict[str, str]]:
    """Yield id, received, product and text for each row of every CSV in the ZIP."""
    with zipfile.ZipFile(path) as archive:
        members = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if not members:
            raise ValueError(f"no CSV file in {path}")
        for member in sorted(members):
            with archive.open(member) as raw:
                rows = csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace"))
                columns = _find_columns(next(rows))
                for row in rows:
                    if row:
                        yield {field: row[i] for field, i in columns.items()}


def prepare(
    rows: Iterable[dict[str, str]], per_month: int, seed: int = 0
) -> tuple[list[Complaint], dict]:
    """Clean, drop repeated letters, and sample up to `per_month` complaints a month.

    When a letter repeats, the copy received first is kept, whatever order rows arrive in.
    """
    skipped: Counter[str] = Counter()
    unknown: Counter[str] = Counter()
    kept: dict[bytes, tuple[str, str, str]] = {}
    texts: dict[bytes, str] = {}
    for row in rows:
        if not row["text"].strip():  # most rows: the consumer did not agree to publication
            skipped["no_text"] += 1
            continue
        received = _parse_date(row["received"])
        if received < FIRST_DAY:
            skipped["before_first_day"] += 1
            continue
        topic = TOPIC_BY_PRODUCT.get(row["product"].strip())
        if topic is None:
            unknown[row["product"]] += 1
            continue
        text = clean(row["text"])
        if too_short(text):
            skipped["short_text"] += 1
            continue
        key = fingerprint(text)
        candidate = (received.isoformat(), row["id"], topic)
        if key in kept:
            skipped["repeated_letter"] += 1
            kept[key] = min(kept[key], candidate)
        else:
            kept[key] = candidate
            texts[key] = text

    by_month: dict[str, list[Complaint]] = defaultdict(list)
    for key, (received_on, id_, topic) in kept.items():
        by_month[received_on[:7]].append(Complaint(id_, received_on, topic, texts[key]))

    sample: list[Complaint] = []
    for month in sorted(by_month):
        group = sorted(by_month[month], key=lambda c: c.id)
        if len(group) > per_month:
            group = random.Random(f"{seed}-{month}").sample(group, per_month)
        sample += sorted(group, key=lambda c: (c.received, c.id))
    summary = {
        "unique_complaints": len(kept),
        "sampled": len(sample),
        "skipped": dict(skipped),
        "unknown_products": dict(unknown),
        "unique_by_month": {m: len(by_month[m]) for m in sorted(by_month)},
    }
    return sample, summary


def save(complaints: Iterable[Complaint], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for complaint in complaints:
            out.write(json.dumps(asdict(complaint)) + "\n")


def load(path: Path) -> list[Complaint]:
    with path.open(encoding="utf-8") as lines:
        return [Complaint(**json.loads(line)) for line in lines]


@dataclass(frozen=True)
class Windows:
    """First month of each period after training. Months are YYYY-MM strings."""

    calibrate: str = "2026-01"
    threshold: str = "2026-03"
    test: str = "2026-04"
    end: str = "2026-08"  # not included; see docs/design.md

    def split(self, complaints: Iterable[Complaint]) -> dict[str, list[Complaint]]:
        parts: dict[str, list[Complaint]] = {
            "train": [],
            "calibrate": [],
            "threshold": [],
            "test": [],
        }
        for c in complaints:
            if c.month < self.calibrate:
                parts["train"].append(c)
            elif c.month < self.threshold:
                parts["calibrate"].append(c)
            elif c.month < self.test:
                parts["threshold"].append(c)
            elif c.month < self.end:
                parts["test"].append(c)
        empty = [name for name, part in parts.items() if not part]
        if empty:
            raise ValueError(f"no complaints in: {', '.join(empty)}")
        return parts
