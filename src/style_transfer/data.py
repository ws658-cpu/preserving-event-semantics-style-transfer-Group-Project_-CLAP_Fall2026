"""Load and validate the source passages and the gold event annotations.

Data layout (created by ``style-transfer download-data`` and
``style-transfer prepare-data``)::

    data/raw/inputs_80.jsonl                          80 source passages
    data/raw/Final_Gold_Annotations_2026-11-22.xlsx   gold annotations
    data/processed/final_gold_annotations.csv         gold, one row per event
    data/processed/final_gold_annotations.jsonl       same, as JSON Lines

The gold annotations are used for evaluation only. They are never part of a
prompt, a model-generated plan, or a retry.
"""

import csv
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

N_SOURCES = 80
N_DEV = 20
N_TEST = 60
N_CHALLENGE = 20
EXPECTED_GOLD_EVENTS = 101

GOLD_SHEET = "Final gold"
SPLITS = {"development": "dev", "dev": "dev", "test": "test"}

# spreadsheet column -> field name used in the code
GOLD_COLUMNS = {
    "Action": "action",
    "Actor": "actor",
    "Affected Entity": "affected_entity",
    "Recipient": "recipient",
    "Negation": "negation",
    "Modality": "modality",
    "Time": "time",
    "Quantity": "quantity",
    "Extra notations in sentence": "notes",
}
GOLD_FIELDS = list(GOLD_COLUMNS.values())
GOLD_EXPORT_COLUMNS = [
    "event_id",
    "sentence_id",
    "event_no",
    "n_events_in_sentence",
    "split",
    "source_family",
    "source_text",
    *GOLD_FIELDS,
    "provenance",
]


@dataclass(frozen=True)
class DataPaths:
    """Locations of the raw and processed data files.

    Attributes:
        root: The data folder; every other path is inside it.
    """

    root: Path = Path("data")

    @property
    def raw_dir(self) -> Path:
        """Folder of the files downloaded from Google Drive."""
        return self.root / "raw"

    @property
    def processed_dir(self) -> Path:
        """Folder of the files produced by ``prepare-data``."""
        return self.root / "processed"

    @property
    def sources(self) -> Path:
        """The 80 source passages."""
        return self.raw_dir / "inputs_80.jsonl"

    @property
    def gold_xlsx(self) -> Path:
        """The gold annotation workbook."""
        return self.raw_dir / "Final_Gold_Annotations_2026-11-22.xlsx"

    @property
    def gold_csv(self) -> Path:
        """The exported gold annotations as CSV."""
        return self.processed_dir / "final_gold_annotations.csv"

    @property
    def gold_jsonl(self) -> Path:
        """The exported gold annotations as JSON Lines."""
        return self.processed_dir / "final_gold_annotations.jsonl"


@dataclass(frozen=True)
class Source:
    """One source passage to be rewritten.

    Attributes:
        source_id: Identifier such as ``C01`` (CoEdIT) or ``P01A`` (challenge pair).
        text: The passage, exactly as supplied.
        split: ``dev`` or ``test``.
        source_type: ``coedit`` or ``original_challenge``.
        source_family: Group of related passages; the two members of a contrast
            pair share a family, and each CoEdIT passage is its own family.
        contrast_type: For challenge pairs, what the pair contrasts
            (participant roles, negation, or modality).
        extra: All other fields of the input record (provenance details).
    """

    source_id: str
    text: str
    split: str
    source_type: str
    source_family: str
    contrast_type: str | None = None
    extra: dict = field(default_factory=dict, compare=False, hash=False)


def load_sources(path: Path) -> list[Source]:
    """Load and validate the source passages.

    Args:
        path: The ``inputs_80.jsonl`` file.

    Returns:
        The passages in file order. Texts are not modified.

    Raises:
        FileNotFoundError: If the file is missing (run ``download-data`` first).
        ValueError: If a record has an unknown split or the set breaks the design.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `style-transfer download-data` first")
    sources = []
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            row = json.loads(line)
            split = SPLITS.get(row["proposed_split"])
            if split is None:
                raise ValueError(f"{row['source_id']}: unknown split {row['proposed_split']!r}")
            sources.append(
                Source(
                    source_id=row["source_id"],
                    text=row["input_text"],
                    split=split,
                    source_type=row["source_type"],
                    source_family=row["source_family"],
                    contrast_type=row.get("contrast_type"),
                    extra={
                        k: v for k, v in row.items() if k not in {"human_gold_events", "gold_record_status"}
                    },
                )
            )
    validate_sources(sources)
    logger.info("loaded %d source passages from %s", len(sources), path)
    return sources


def validate_sources(sources: list[Source]) -> None:
    """Check that the passages follow the agreed design.

    The design: 80 unique IDs; 20 development passages, all from CoEdIT; 60
    test passages; all 20 challenge passages in the test set; no family split
    across development and test; no empty text.

    Args:
        sources: The passages to check.

    Raises:
        ValueError: Listing every rule that is broken.
    """
    problems = []
    ids = [s.source_id for s in sources]
    if len(ids) != N_SOURCES or len(set(ids)) != N_SOURCES:
        problems.append(f"expected {N_SOURCES} unique source IDs, got {len(set(ids))} unique of {len(ids)}")
    dev = [s for s in sources if s.split == "dev"]
    test = [s for s in sources if s.split == "test"]
    if (len(dev), len(test)) != (N_DEV, N_TEST):
        problems.append(f"expected {N_DEV} dev / {N_TEST} test, got {len(dev)} / {len(test)}")
    if any(s.source_type != "coedit" for s in dev):
        problems.append("the development set must contain CoEdIT passages only")
    challenge = [s for s in sources if s.source_type == "original_challenge"]
    if len(challenge) != N_CHALLENGE or any(s.split != "test" for s in challenge):
        problems.append(f"all {N_CHALLENGE} challenge passages must be in the test set")
    families: dict[str, set[str]] = {}
    for s in sources:
        families.setdefault(s.source_family, set()).add(s.split)
    split_families = sorted(f for f, splits in families.items() if len(splits) > 1)
    if split_families:
        problems.append(f"families split across dev and test: {split_families}")
    if any(not s.text.strip() for s in sources):
        problems.append("empty source text")
    if problems:
        raise ValueError("source validation failed: " + "; ".join(problems))


def sources_by_id(sources: list[Source]) -> dict[str, Source]:
    """Index passages by their ID.

    Args:
        sources: The passages.

    Returns:
        A mapping from source ID to passage.
    """
    return {s.source_id: s for s in sources}


def _clean(value: object) -> str | None:
    """Collapse whitespace in a spreadsheet cell; empty or ``null`` means unstated.

    Args:
        value: The raw cell value.

    Returns:
        The cleaned text, or ``None`` for an unstated field.
    """
    text = re.sub(r"\s+", " ", "" if value is None else str(value)).strip()
    return None if text.lower() in {"", "null"} else text


def read_gold(xlsx_path: Path, sources: list[Source]) -> list[dict]:
    """Read and validate the gold annotations from the "Final gold" sheet.

    Only that sheet is read; the workbook's other sheets are documentation.
    The checks: the same 80 sentence IDs as the inputs, 20 development and 60
    test sentences, the expected number of events, unique event IDs, an action
    for every event, and sentence text, split, and family identical to the
    inputs.

    Args:
        xlsx_path: The gold workbook.
        sources: The validated source passages.

    Returns:
        One dictionary per event, in sheet order.

    Raises:
        FileNotFoundError: If the workbook is missing.
        ValueError: If the sheet is missing or any check fails.
    """
    from openpyxl import load_workbook

    if not xlsx_path.exists():
        raise FileNotFoundError(f"{xlsx_path} not found; run `style-transfer download-data` first")
    workbook = load_workbook(xlsx_path, read_only=True, data_only=True)
    if GOLD_SHEET not in workbook.sheetnames:
        raise ValueError(f"{xlsx_path.name} has no sheet {GOLD_SHEET!r}")
    rows = list(workbook[GOLD_SHEET].iter_rows(values_only=True))
    header = [str(h).strip() if h is not None else "" for h in rows[0]]
    col = {name: i for i, name in enumerate(header) if name}

    events: list[dict] = []
    counts: dict[str, int] = {}
    for raw in rows[1:]:
        sentence_id = _clean(raw[col["Sentence Batch"]])
        if sentence_id is None:
            continue
        counts[sentence_id] = counts.get(sentence_id, 0) + 1
        event = {
            "event_id": _clean(raw[col["Event ID"]]),
            "sentence_id": sentence_id,
            "event_no": counts[sentence_id],
            "split": SPLITS.get(_clean(raw[col["Split"]]) or "", "?"),
            "source_family": _clean(raw[col["Source family"]]),
            "source_text": re.sub(r"\s+", " ", str(raw[col["Original sentence"]])).strip(),
            "provenance": _clean(raw[col["Resolution provenance"]]),
        }
        for column, name in GOLD_COLUMNS.items():
            event[name] = _clean(raw[col[column]])
        events.append(event)
    for event in events:
        event["n_events_in_sentence"] = counts[event["sentence_id"]]

    _validate_gold(events, sources)
    logger.info("read %d gold events for %d sentences from %s", len(events), len(counts), xlsx_path.name)
    return events


def _validate_gold(events: list[dict], sources: list[Source]) -> None:
    """Check the gold events against the design and the source passages.

    Args:
        events: Events as returned by ``read_gold``.
        sources: The validated source passages.

    Raises:
        ValueError: Listing every problem found.
    """
    problems = []
    by_id = sources_by_id(sources)
    gold_ids = {e["sentence_id"] for e in events}
    if gold_ids != set(by_id):
        problems.append(
            f"sentence IDs differ from the inputs: missing {sorted(set(by_id) - gold_ids)}, "
            f"extra {sorted(gold_ids - set(by_id))}"
        )
    first_events = {e["sentence_id"]: e for e in reversed(events)}
    n_dev = sum(e["split"] == "dev" for e in first_events.values())
    n_test = sum(e["split"] == "test" for e in first_events.values())
    if (n_dev, n_test) != (N_DEV, N_TEST):
        problems.append(f"expected {N_DEV} dev / {N_TEST} test sentences, got {n_dev} / {n_test}")
    if len(events) != EXPECTED_GOLD_EVENTS:
        problems.append(f"expected {EXPECTED_GOLD_EVENTS} events, got {len(events)}")
    if len({e["event_id"] for e in events}) != len(events):
        problems.append("event IDs are not unique")
    for e in events:
        source = by_id.get(e["sentence_id"])
        if source is None:
            continue
        if e["source_text"] != source.text:
            problems.append(f"{e['event_id']}: sentence text differs from the inputs")
        if e["split"] != source.split:
            problems.append(f"{e['event_id']}: split differs from the inputs")
        if e["source_family"] != source.source_family:
            problems.append(f"{e['event_id']}: source family differs from the inputs")
        if not e["action"]:
            problems.append(f"{e['event_id']}: no action")
    if problems:
        raise ValueError("gold validation failed:\n  " + "\n  ".join(problems))


def write_gold(events: list[dict], csv_path: Path, jsonl_path: Path) -> None:
    """Export the gold events as CSV and JSON Lines.

    In the CSV, an unstated field is written as ``null``; in the JSON Lines
    file it is a JSON null.

    Args:
        events: Validated gold events.
        csv_path: Output CSV file.
        jsonl_path: Output JSON Lines file.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=GOLD_EXPORT_COLUMNS)
        writer.writeheader()
        for e in events:
            writer.writerow(
                {k: "null" if e[k] is None and k in GOLD_FIELDS else e[k] for k in GOLD_EXPORT_COLUMNS}
            )
    with open(jsonl_path, "w", encoding="utf-8") as fp:
        for e in events:
            fp.write(json.dumps({k: e[k] for k in GOLD_EXPORT_COLUMNS}, ensure_ascii=False) + "\n")
    logger.info("wrote %s and %s", csv_path, jsonl_path)


def load_gold(csv_path: Path) -> dict[str, list[dict]]:
    """Load the exported gold annotations, grouped by sentence (evaluation only).

    Args:
        csv_path: The exported gold CSV.

    Returns:
        A mapping from sentence ID to its events, in order.

    Raises:
        FileNotFoundError: If the file is missing (run ``prepare-data`` first).
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found; run `style-transfer prepare-data` first")
    grouped: dict[str, list[dict]] = {}
    with open(csv_path, encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            for name in GOLD_FIELDS:
                if row[name] == "null":
                    row[name] = None
            grouped.setdefault(row["sentence_id"], []).append(row)
    return grouped


def prepare_data(paths: DataPaths) -> list[str]:
    """Validate the downloaded data and export the gold annotations.

    Args:
        paths: Where the data lives.

    Returns:
        Report lines describing what was checked and written.
    """
    sources = load_sources(paths.sources)
    events = read_gold(paths.gold_xlsx, sources)
    write_gold(events, paths.gold_csv, paths.gold_jsonl)
    n_dev = sum(s.split == "dev" for s in sources)
    n_challenge = sum(s.source_type == "original_challenge" for s in sources)
    multi = sorted({e["sentence_id"] for e in events if e["n_events_in_sentence"] > 1})
    return [
        f"sources: {len(sources)} passages ({n_dev} dev, {len(sources) - n_dev} test; "
        f"{len(sources) - n_challenge} CoEdIT, {n_challenge} challenge)",
        f"gold: {len(events)} events; {len(multi)} sentences have two events",
        "gold sentence texts, splits, and families match the inputs",
        f"written: {paths.gold_csv} and {paths.gold_jsonl}",
    ]
