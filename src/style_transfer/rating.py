"""Materials for the human ratings.

Each member rates the test outputs of their own model. The rating sheet hides
which strategy (A, B, or C) produced each rewrite: every output gets a blind
ID, the rows are shuffled, and the link from blind ID to strategy is kept in a
separate private mapping file that the rater does not open.

- ``build_rating_sheet``: the blind sheet (CSV and Excel with drop-down
  lists) and the private mapping for one model and phase.
- ``export_gold_reference``: the gold meaning records, readable, for raters.
- ``check_rating_sheet``: checks that a filled sheet is complete and valid.
- ``build_plan_review_sheet``: after rating, the plans of B and C outputs that
  failed, to tell a faulty plan from a rewrite that ignored a correct plan.
"""

import csv
import logging
import random
from pathlib import Path

from .data import GOLD_FIELDS

logger = logging.getLogger(__name__)

ERROR_FIELDS = [
    "participant_action_error",
    "negation_error",
    "modality_error",
    "time_quantity_error",
    "omitted_information",
    "unsupported_addition",
]
JUDGED_FIELDS = [*ERROR_FIELDS, "semantic_pass", "style_score", "fluency_score"]
RATING_FIELDS = [*JUDGED_FIELDS, "rater_notes", "rater_id"]
ALLOWED_VALUES = {
    **dict.fromkeys(ERROR_FIELDS, ("0", "1")),
    "semantic_pass": ("pass", "fail"),
    "style_score": ("1", "2", "3"),
    "fluency_score": ("1", "2", "3"),
}
SHEET_COLUMNS = ["blind_id", "sentence_id", "original_sentence", "requested_style", "rewrite", *RATING_FIELDS]
MAPPING_COLUMNS = [
    "blind_id",
    "output_id",
    "task_id",
    "model_key",
    "strategy",
    "phase",
    "sentence_id",
    "source_family",
    "target_style",
    "fallback_used",
    "model_label_visible",
    "prompt_version",
    "collection_status",
]
PLAN_REVIEW_FIELDS = [
    "plan_meaning_correct",
    "plan_error_fields",
    "rewrite_followed_plan",
    "error_source",
    "review_notes",
]
PLAN_REVIEW_VALUES = {
    "plan_meaning_correct": ("yes", "no"),
    "rewrite_followed_plan": ("yes", "no"),
    "error_source": ("plan", "rewrite ignored plan", "both", "unclear"),
}
INSTRUCTIONS = [
    "How to rate (full rubric: docs/RATING_RUBRIC.md; gold meaning: gold_reference.md)",
    "",
    "1. Read the original sentence, then the gold meaning record for that sentence ID, then the rewrite.",
    "2. Meaning errors: 1 if the error is present, 0 if not. Mark every type that applies.",
    "3. semantic_pass: pass only if all six error fields are 0; otherwise fail.",
    "4. style_score (1-3): how well the rewrite fits the requested style.",
    "5. fluency_score (1-3): how grammatical and natural the rewrite is.",
    "6. rater_notes: a short reason for every error, and any doubt.",
    "7. Do not change the blind_id, sentence, style, rewrite, or rater_id columns.",
    "8. The strategy is hidden on purpose. Do not open PRIVATE_blind_mapping.csv.",
    "",
    "When finished: style-transfer check-ratings --sheet <this file>",
]


def read_table(path: Path) -> list[dict]:
    """Read a CSV file or the first worksheet of an Excel file.

    Empty Excel cells become empty strings, and numbers become text, so a
    filled Excel sheet reads the same as a CSV.

    Args:
        path: The file.

    Returns:
        One dictionary per row.
    """
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        sheet = load_workbook(path, read_only=True, data_only=True).worksheets[0]
        rows = list(sheet.iter_rows(values_only=True))
        header = [str(h) for h in rows[0]]

        def text(value: object) -> str:
            """Turn one Excel cell into text: empty for blank, whole numbers without a decimal point."""
            if value is None:
                return ""
            if isinstance(value, float) and value.is_integer():
                return str(int(value))
            return str(value).strip()

        return [dict(zip(header, map(text, row), strict=False)) for row in rows[1:] if any(row)]
    with open(path, encoding="utf-8", newline="") as fp:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(fp)]


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    """Write rows to a CSV file.

    Args:
        path: The file; missing folders are created.
        rows: The rows.
        columns: The columns, in order.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_xlsx(
    path: Path,
    rows: list[dict],
    columns: list[str],
    allowed: dict[str, tuple[str, ...]],
    to_fill: list[str],
    instructions: list[str] | None = None,
) -> None:
    """Write rows to an Excel file with drop-down lists for the columns to fill.

    Args:
        path: The file.
        rows: The rows.
        columns: The columns, in order.
        allowed: Allowed values of columns that get a drop-down list.
        to_fill: Columns the rater fills (highlighted).
        instructions: Lines for a second worksheet named "instructions".
    """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    wide = {"original_sentence", "rewrite", "original_text", "plan_raw_response", "extracted_rewrite"}
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "ratings"
    sheet.append(columns)
    for row in rows:
        sheet.append([row.get(c, "") for c in columns])
    for i, column in enumerate(columns, 1):
        sheet.column_dimensions[get_column_letter(i)].width = (
            48 if column in wide else 36 if column.endswith("notes") else 13
        )
        header = sheet.cell(row=1, column=i)
        header.font = Font(bold=True)
        header.alignment = Alignment(wrap_text=True, vertical="top")
        if column in to_fill:
            header.fill = PatternFill("solid", fgColor="FFF2CC")
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    last = len(rows) + 1
    for column, values in allowed.items():
        if column in columns and rows:
            letter = get_column_letter(columns.index(column) + 1)
            validation = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True)
            validation.add(f"{letter}2:{letter}{last}")
            sheet.add_data_validation(validation)
    sheet.freeze_panes = "F2"
    if instructions:
        notes = workbook.create_sheet("instructions")
        for line in instructions:
            notes.append([line])
        notes.column_dimensions["A"].width = 110
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def build_rating_sheet(outputs_csv: Path, out_dir: Path, rater_id: str, seed: int = 5400) -> dict[str, Path]:
    """Build the blind rating sheet and the private mapping for one model and phase.

    Only complete outputs are rated; outputs that failed collection are
    listed in the mapping without a blind ID, so they are still accounted for.
    Blind IDs and row order come from the seed, the model, and the phase, so
    the same sheet is produced every time.

    Args:
        outputs_csv: The run's ``outputs.csv``.
        out_dir: Folder for the files.
        rater_id: Who rates (written into every row).
        seed: The experiment seed.

    Returns:
        Paths of the CSV sheet, the Excel sheet, and the private mapping.

    Raises:
        ValueError: If the run has no outputs or more than one model or phase.
    """
    rows = read_table(outputs_csv)
    if not rows:
        raise ValueError(f"{outputs_csv} has no outputs")
    models, phases = {r["model_key"] for r in rows}, {r["phase"] for r in rows}
    if len(models) != 1 or len(phases) != 1:
        raise ValueError("a rating sheet covers exactly one model and one phase")
    model_key, phase = models.pop(), phases.pop()
    complete = sorted((r for r in rows if r["collection_status"] == "complete"), key=lambda r: r["output_id"])
    incomplete = [r for r in rows if r["collection_status"] != "complete"]

    numbers = random.Random(f"{seed}-{model_key}-{phase}-blind-ids").sample(
        range(10000, 100000), len(complete)
    )
    mapping = [
        {**{c: r.get(c, "") for c in MAPPING_COLUMNS}, "blind_id": f"R{n}"}
        for r, n in zip(complete, numbers, strict=True)
    ]
    mapping += [{**{c: r.get(c, "") for c in MAPPING_COLUMNS}, "blind_id": ""} for r in incomplete]

    sheet = [
        {
            "blind_id": m["blind_id"],
            "sentence_id": r["sentence_id"],
            "original_sentence": r["original_text"],
            "requested_style": r["target_style"],
            "rewrite": r["extracted_rewrite"],
            **dict.fromkeys(RATING_FIELDS, ""),
            "rater_id": rater_id,
        }
        for r, m in zip(complete, mapping[: len(complete)], strict=True)
    ]
    sheet.sort(key=lambda r: r["blind_id"])
    random.Random(f"{seed}-{model_key}-{phase}-order").shuffle(sheet)

    stem = f"rating_sheet_{model_key}_{phase}"
    paths = {
        "csv": out_dir / f"{stem}.csv",
        "xlsx": out_dir / f"{stem}.xlsx",
        "mapping": out_dir / "PRIVATE_blind_mapping.csv",
    }
    write_csv(paths["mapping"], mapping, MAPPING_COLUMNS)
    write_csv(paths["csv"], sheet, SHEET_COLUMNS)
    write_xlsx(paths["xlsx"], sheet, SHEET_COLUMNS, ALLOWED_VALUES, RATING_FIELDS[:-1], INSTRUCTIONS)
    logger.info(
        "%d outputs to rate for %s %s; %d outputs not collected (listed in the mapping only)",
        len(sheet),
        model_key,
        phase,
        len(incomplete),
    )
    return paths


def export_gold_reference(gold: dict[str, list[dict]], out_dir: Path, sentence_ids: set[str]) -> Path:
    """Write the gold meaning records of some passages for raters.

    Args:
        gold: Gold events grouped by sentence (from ``load_gold``).
        out_dir: Folder for the files.
        sentence_ids: The passages to include.

    Returns:
        The path of the readable Markdown file (a CSV with the same events is
        written next to it).
    """
    lines = [
        "# Gold meaning records for raters",
        "",
        "For evaluation only: never paste these into a model.",
        "",
        "The notes carry meaning the fields cannot hold (conditions, linked events, scope, ambiguity). "
        "Judge the complete meaning, not whether each field is matched word for word, and do not "
        "penalize a rewrite for keeping an ambiguity the source has.",
        "",
    ]
    rows = []
    for sentence_id in sorted(sentence_ids):
        events = gold[sentence_id]
        lines += [f"## {sentence_id}", "", f"> {events[0]['source_text']}", ""]
        for event in events:
            fields = "; ".join(f"{f}: {event[f]}" for f in GOLD_FIELDS if event[f] not in (None, ""))
            lines.append(f"- {event['event_id']}: {fields}")
            rows.append(
                {
                    "event_id": event["event_id"],
                    "sentence_id": sentence_id,
                    **{f: event[f] for f in GOLD_FIELDS},
                }
            )
        lines.append("")
    path = out_dir / "gold_reference.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    write_csv(out_dir / "gold_reference.csv", rows, ["event_id", "sentence_id", *GOLD_FIELDS])
    return path


def check_rating_sheet(sheet_path: Path, mapping_path: Path | None = None) -> list[str]:
    """Check that a filled rating sheet is complete and consistent.

    Args:
        sheet_path: The filled sheet (CSV or Excel).
        mapping_path: The private mapping; if given, the blind IDs must match it exactly.

    Returns:
        A list of problems; empty when the sheet is ready. Rows with no
        judgment at all are counted in one line instead of listed.
    """
    rows = read_table(sheet_path)
    problems = []
    missing_columns = [c for c in SHEET_COLUMNS if rows and c not in rows[0]]
    if missing_columns:
        return [f"missing columns: {missing_columns}"]
    unrated = [r for r in rows if not any(r[f] for f in JUDGED_FIELDS)]
    if unrated:
        problems.append(f"{len(unrated)} of {len(rows)} outputs are not rated yet")
    for row in rows:
        if row in unrated:
            continue
        label = row["blind_id"] or "(no blind_id)"
        for field, allowed in ALLOWED_VALUES.items():
            value = row[field]
            if value == "":
                problems.append(f"{label}: {field} is empty")
            elif value not in allowed:
                problems.append(f"{label}: {field} is {value!r}; use one of {', '.join(allowed)}")
        errors = [f for f in ERROR_FIELDS if row[f] == "1"]
        if row["semantic_pass"] == "pass" and errors:
            problems.append(f"{label}: semantic_pass is pass but errors are marked ({', '.join(errors)})")
        if row["semantic_pass"] == "fail" and not errors and not row["rater_notes"]:
            problems.append(f"{label}: semantic_pass is fail with no error marked; explain in rater_notes")
        if errors and not row["rater_notes"]:
            problems.append(f"{label}: errors are marked; add a short reason in rater_notes")
    ids = [r["blind_id"] for r in rows]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        problems.append(f"duplicate blind IDs: {duplicates}")
    if mapping_path is not None:
        expected = {r["blind_id"] for r in read_table(mapping_path) if r["blind_id"]}
        if set(ids) != expected:
            problems.append(
                f"blind IDs differ from the mapping: missing {sorted(expected - set(ids))[:10]}, "
                f"unknown {sorted(set(ids) - expected)[:10]}"
            )
    return problems


def build_plan_review_sheet(sheet_path: Path, mapping_path: Path, outputs_csv: Path, out_path: Path) -> int:
    """List the failed B and C outputs with their plans, for the plan review.

    The review asks, for each rewrite that failed on meaning, whether the
    model's plan was already wrong or the rewrite ignored a correct plan. It
    is filled after the ratings, because the plans reveal the strategy.

    Args:
        sheet_path: The filled rating sheet.
        mapping_path: The private mapping.
        outputs_csv: The run's ``outputs.csv`` (for the plans).
        out_path: The CSV file to write (an Excel copy is written next to it).

    Returns:
        The number of outputs to review.
    """
    ratings = {r["blind_id"]: r for r in read_table(sheet_path)}
    mapping = {r["blind_id"]: r for r in read_table(mapping_path) if r["blind_id"]}
    outputs = {r["output_id"]: r for r in read_table(outputs_csv)}
    rows = []
    for blind_id, rating in sorted(ratings.items()):
        link = mapping[blind_id]
        if link["strategy"] not in ("B", "C") or rating["semantic_pass"] != "fail":
            continue
        output = outputs[link["output_id"]]
        rows.append(
            {
                "blind_id": blind_id,
                "strategy": link["strategy"],
                "sentence_id": output["sentence_id"],
                "original_text": output["original_text"],
                "plan_raw_response": output["plan_raw_response"],
                "fallback_used": output["fallback_used"],
                "extracted_rewrite": output["extracted_rewrite"],
                "errors_marked": ", ".join(f for f in ERROR_FIELDS if rating[f] == "1"),
                **dict.fromkeys(PLAN_REVIEW_FIELDS, ""),
            }
        )
    columns = [
        "blind_id",
        "strategy",
        "sentence_id",
        "original_text",
        "plan_raw_response",
        "fallback_used",
        "extracted_rewrite",
        "errors_marked",
        *PLAN_REVIEW_FIELDS,
    ]
    write_csv(out_path, rows, columns)
    write_xlsx(out_path.with_suffix(".xlsx"), rows, columns, PLAN_REVIEW_VALUES, PLAN_REVIEW_FIELDS)
    logger.info("%d failed B/C outputs to review in %s", len(rows), out_path)
    return len(rows)


def check_plan_review(review_path: Path) -> list[str]:
    """Check that a filled plan-review sheet is complete and consistent.

    Args:
        review_path: The filled plan review (CSV or Excel).

    Returns:
        A list of problems; empty when the review is ready.
    """
    problems = []
    for row in read_table(review_path):
        label = row.get("blind_id") or "(no blind_id)"
        for field, allowed in PLAN_REVIEW_VALUES.items():
            if row.get(field, "") not in allowed:
                problems.append(
                    f"{label}: {field} is {row.get(field, '')!r}; use one of {', '.join(allowed)}"
                )
        if row.get("plan_meaning_correct") == "no" and not row.get("plan_error_fields"):
            problems.append(f"{label}: the plan is marked wrong; say what was wrong in plan_error_fields")
        if row.get("plan_meaning_correct") == "yes" and row.get("error_source") in ("plan", "both"):
            problems.append(f"{label}: the plan is marked correct but error_source blames the plan")
        if row.get("plan_meaning_correct") == "no" and row.get("error_source") == "rewrite ignored plan":
            problems.append(f"{label}: the plan is marked wrong but error_source says the rewrite ignored it")
    return problems
