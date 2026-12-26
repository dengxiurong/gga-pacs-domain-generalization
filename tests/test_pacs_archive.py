"""CPU checks for historical artifact consistency and integrity helpers."""

import csv
from pathlib import Path

import pytest

from scripts import check_pacs, summarize_domains, summarize_pacs, summarize_search

ROOT = Path(__file__).resolve().parents[1] / "results/pacs"


def assert_rows_match(path: Path, rows: list[dict]) -> None:
    """Compare all regenerated cells with the versioned CSV."""
    with path.open(encoding="utf-8", newline="") as handle:
        expected = list(csv.DictReader(handle))
    assert len(rows) == len(expected)
    for row, reference in zip(rows, expected, strict=True):
        assert row.keys() == reference.keys()
        for key, value in row.items():
            if isinstance(value, float):
                assert value == pytest.approx(
                    float(reference[key]), rel=1e-12, abs=1e-12
                ), key
            else:
                assert str(value) == reference[key], key


def test_accuracy_archive_recomputes() -> None:
    rows = [
        *summarize_pacs.summarize(ROOT / "checkpoint_accuracy.csv", "final"),
        *summarize_pacs.summarize(ROOT / "checkpoint_accuracy.csv", "source"),
    ]
    assert len(rows) == 24
    assert_rows_match(ROOT / "accuracy_summary.csv", rows)


def test_domain_archive_matches_macro() -> None:
    rows = [
        *summarize_domains.summarize(ROOT / "final_accuracy.csv", "final"),
        *summarize_domains.summarize(ROOT / "source_selected_accuracy.csv", "source"),
    ]
    assert_rows_match(ROOT / "domain_accuracy_summary.csv", rows)
    with (ROOT / "accuracy_summary.csv").open(encoding="utf-8", newline="") as handle:
        macro = {
            (r["method"], r["selection"]): float(r["test_target_all_mean_pct"])
            for r in csv.DictReader(handle)
        }
    for row in rows:
        assert row["macro_mean_pct"] == macro[row["method"], row["selection"]]


def test_search_archive_recomputes() -> None:
    rows = summarize_search.summarize(ROOT / "search_diagnostics.csv")
    assert sum(row["events"] for row in rows) == 9696
    assert_rows_match(ROOT / "search_summary.csv", rows)


def test_data_fingerprint_changes_with_content(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(check_pacs, "EXPECTED_COUNTS", {"photo": 1})
    monkeypatch.setattr(check_pacs, "EXPECTED_CLASSES", {"dog"})
    image = tmp_path / "photo" / "dog" / "example.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"example")
    first = check_pacs.inspect_dataset(tmp_path, True)
    assert first["total"] == 1
    image.write_bytes(b"changed")
    second = check_pacs.inspect_dataset(tmp_path, True)
    assert first["directory_sha256"] != second["directory_sha256"]
    (image.parent / "extra.jpg").write_bytes(b"extra")
    with pytest.raises(ValueError, match="expected 1, got 2"):
        check_pacs.inspect_dataset(tmp_path)
