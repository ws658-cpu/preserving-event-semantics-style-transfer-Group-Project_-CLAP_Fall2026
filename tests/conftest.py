"""Shared test fixtures: a small synthetic data set with the real design.

The synthetic set has the same shape as the real data (80 passages, 20 dev,
60 test, 10 challenge pairs, 101 gold events) so the validation rules can be
tested without downloading anything.
"""

import json

import pytest
from openpyxl import Workbook

from style_transfer.data import GOLD_COLUMNS, DataPaths

GOLD_HEADER = [
    "Sentence Batch",
    *GOLD_COLUMNS,
    "Event ID",
    "Original sentence",
    "Split",
    "Source family",
    "Resolution provenance",
]


def synthetic_sources() -> list[dict]:
    """Build 80 input records: 60 CoEdIT (C21-C40 dev, the rest test) and 10 test challenge pairs.

    As in the real data, the pilot passage C38 is a development passage.
    """
    rows = []
    for i in range(1, 61):
        rows.append(
            {
                "source_id": f"C{i:02d}",
                "source_type": "coedit",
                "input_text": f"Sentence number {i} was written by Ana.",
                "proposed_split": "development" if 21 <= i <= 40 else "test",
                "source_family": f"coedit-{i}",
            }
        )
    for pair in range(1, 11):
        for variant in "AB":
            rows.append(
                {
                    "source_id": f"P{pair:02d}{variant}",
                    "source_type": "original_challenge",
                    "input_text": f"Pair {pair} variant {variant} did not arrive.",
                    "proposed_split": "test",
                    "source_family": f"P{pair:02d}",
                    "contrast_type": "negation",
                }
            )
    return rows


def write_sources(path, rows) -> None:
    """Write input records as JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def gold_rows(sources: list[dict]) -> list[list]:
    """Build 101 gold rows: one event per sentence plus a second event for 21 sentences."""
    rows = []
    for n, s in enumerate(sources):
        for e in range(1, 3 if n < 21 else 2):
            fields = {name: "null" for name in GOLD_COLUMNS}
            fields["Action"] = "write" if e == 1 else "arrive"
            fields["Actor"] = "Ana"
            rows.append(
                [
                    s["source_id"],
                    *fields.values(),
                    f"{s['source_id']}_E{e:02d}",
                    s["input_text"],
                    s["proposed_split"],
                    s["source_family"],
                    "group resolution",
                ]
            )
    return rows


def write_gold(path, rows, sheet="Final gold") -> None:
    """Write gold rows to an Excel workbook."""
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet_ = workbook.active
    sheet_.title = sheet
    sheet_.append(GOLD_HEADER)
    for row in rows:
        sheet_.append(row)
    workbook.save(path)


@pytest.fixture
def source_rows():
    """The 80 synthetic input records."""
    return synthetic_sources()


@pytest.fixture
def data_paths(tmp_path, source_rows):
    """A data folder with valid synthetic inputs and gold."""
    paths = DataPaths(tmp_path / "data")
    write_sources(paths.sources, source_rows)
    write_gold(paths.gold_xlsx, gold_rows(source_rows))
    return paths
