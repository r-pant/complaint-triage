import csv
import io
import zipfile

import pytest

from complaint_triage import archive, dataset
from complaint_triage.text import clean


def row(id, received, text, product="Mortgage"):
    return {"id": id, "received": received, "product": product, "text": text}


LETTER = "On XX/XX/2024 the lender XXXX charged me {$120.00} without any reason."


def test_clean_removes_redactions_and_amounts():
    assert clean(LETTER) == "on the lender charged me without any reason"
    assert clean("I didn't pay") == "i didnt pay"


def test_repeated_letter_keeps_the_first_received_in_any_order():
    late = row("2", "2026-05-02", LETTER.replace("120", "950"))
    early = row("1", "2024-01-02", LETTER)
    for rows in ([late, early], [early, late]):
        kept, summary = dataset.prepare(rows, per_month=10)
        assert [c.id for c in kept] == ["1"]
        assert summary["skipped"]["repeated_letter"] == 1


def test_unknown_products_are_reported_not_hidden():
    kept, summary = dataset.prepare(
        [row("1", "2024-01-02", LETTER, product="Something new")], per_month=10
    )
    assert kept == []
    assert summary["unknown_products"] == {"Something new": 1}


def test_old_and_empty_complaints_are_skipped():
    _, summary = dataset.prepare(
        [row("1", "2023-08-31", LETTER), row("2", "2024-01-01", "")], per_month=10
    )
    assert summary["skipped"] == {"before_first_day": 1, "no_text": 1}


def test_sampling_is_capped_and_repeatable():
    words = "alpha bravo charlie delta echo foxtrot golf hotel".split()
    rows = [row(str(i), "2024-01-02", f"the lender lost my form {w}") for i, w in enumerate(words)]
    first, _ = dataset.prepare(rows, per_month=3)
    second, _ = dataset.prepare(reversed(rows), per_month=3)
    assert len(first) == 3
    assert first == second


def make_zip(path, header, rows):
    text = io.StringIO()
    csv.writer(text).writerows([header, *rows])
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("export.csv", "\ufeff" + text.getvalue())


def test_read_zip_finds_columns_in_any_position(tmp_path):
    path = tmp_path / "a.zip"
    make_zip(
        path,
        ["Date received", "Product", "Consumer complaint narrative", "Complaint ID"],
        [["01/02/24", "Mortgage", "two\nlines, with comma", "7"]],
    )
    assert list(dataset.read_zip(path)) == [row("7", "01/02/24", "two\nlines, with comma")]


def test_read_zip_rejects_a_missing_column(tmp_path):
    path = tmp_path / "a.zip"
    make_zip(path, ["Date received", "Product", "Complaint ID"], [])
    with pytest.raises(ValueError, match="text column"):
        list(dataset.read_zip(path))


@pytest.mark.parametrize("value", ["2024-01-02", "01/02/2024", "01/02/24", "2024-01-02T10:00:00"])
def test_date_formats(value):
    assert dataset._parse_date(value).isoformat() == "2024-01-02"


def test_split_is_by_time_and_rejects_an_empty_part():
    complaints = [
        dataset.Complaint(m, f"{m}-15", "mortgage", "x")
        for m in ("2025-12", "2026-01", "2026-03", "2026-04", "2026-08")
    ]
    parts = dataset.Windows().split(complaints)
    assert [len(part) for part in parts.values()] == [1, 1, 1, 1]
    assert {name: part[0].month for name, part in parts.items()} == {
        "train": "2025-12",
        "calibrate": "2026-01",
        "threshold": "2026-03",
        "test": "2026-04",
    }
    with pytest.raises(ValueError, match="test"):
        dataset.Windows().split(complaints[:3])


def test_download_leaves_no_file_when_the_reply_is_not_a_zip(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.zip").write_text("<html>blocked</html>")
    with pytest.raises(ValueError, match="ZIP"):
        archive.download(tmp_path / "out", base_url=source.as_uri() + "/", files=["a.zip"])
    assert list((tmp_path / "out").iterdir()) == []
