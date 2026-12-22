"""Download the regulator's archive of complaint narratives."""

import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ARCHIVE_PAGE = (
    "https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/"
    "cfpb-consumer-complaint-database-narratives-archive/"
)
_BASE = "https://files.consumerfinance.gov/f/documents/"

# Only files with complaints received from September 2023; see docs/design.md.
FILES = [
    "CCDB_Export_5_September_2023_through_March_2024.zip",
    "CCDB_Export_6_April_2024_through_July_2024.zip",
    "CCDB_Export_7_August_2024_through_October_2024.zip",
    "CCDB_Export_8_November_2024_through_December_2024.zip",
    "CCDB_Export_9_January_2025_through_February_2025.zip",
    "CCDB_Export_10_March_2025_through_April_2025.zip",
    "CCDB_Export_11_May_2025_through_June_2025.zip",
    "CCDB_Export_12_July_2025_through_August_2025.zip",
    "CCDB_Export_13_September_2025_through_October_2025.zip",
    "CCDB_Export_14_November_2025_through_December_2025.zip",
    "CCDB_Export_15_January_2026_through_February_2026.zip",
    "CCDB_Export_16_March_2026.zip",
    "CCDB_Export_17_April_2026.zip",
    "CCDB_Export_18_May_2026.zip",
    "CCDB_Export_19_June_2026.zip",
    "CCDB_Export_20_July_2026.zip",
    "CCDB_Export_21_August_2026.zip",
]


def download(folder: Path, base_url: str = _BASE, files: list[str] | None = None) -> list[Path]:
    """Fetch missing files. A file appears under its final name only once complete."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in FILES if files is None else files:
        target = folder / name
        if not target.exists():
            print(f"downloading {name}", file=sys.stderr)
            partial = target.with_suffix(".part")
            with (
                urllib.request.urlopen(base_url + name, timeout=120) as response,
                partial.open("wb") as out,
            ):
                shutil.copyfileobj(response, out, 1 << 20)
            if not zipfile.is_zipfile(partial):
                partial.unlink()
                raise ValueError(f"{name} did not download as a ZIP file; see {ARCHIVE_PAGE}")
            partial.rename(target)
        paths.append(target)
    return paths
