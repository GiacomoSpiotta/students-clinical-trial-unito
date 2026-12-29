"""Rebuild the consolidated dataset from the raw spreadsheets and check it.

Question: is ``data/dataset_exams.csv``, the source of every analysis in Section 4
and Annexes A.5-A.8, exactly what the raw files give?

Input: ``data/raw/dataset_exams.xlsx`` (sheet ``dataset_exams``) and the two
per-item files of the delayed exam.
Output: only a message, by default. The dataset is rebuilt in memory and compared
with the existing CSV; the number of different cells is reported, never their
content. A file is written only with ``--output PATH``.

Method: one correction is applied. The closed-item score recorded for the delayed
exam left out item D.26 for all 73 students, so it covered 24 items instead of
25. The item is added back:

    closed score (24 March) = recorded closed score + D.26
    total score (24 March)  = closed score (24 March) + open question

After this, both exams have 25 closed items and a total from 0 to 30, and no
rescaling is needed to compare them. The immediate exam is not changed: its
closed score is already the sum of items D.1-D.25 (lots_item_subsets.py checks
both sums).

There are no random numbers in this script.
"""

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

import openpyxl

from exam_data import (
    CLOSED_COLUMNS,
    CLOSED_ITEM_COUNT,
    DELAYED,
    OPEN_COLUMNS,
    STUDENT_ID_COLUMN,
    TOTAL_COLUMNS,
    dataset_path,
    load_item_scores,
    parse_number,
    raw_directory,
)

SOURCE_FILE = "dataset_exams.xlsx"
SOURCE_SHEET = "dataset_exams"
OMITTED_ITEM = 26

Table = list[list[str]]


def format_cell(value: object) -> str:
    """Return the text of a cell: whole numbers without decimals, None as empty."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def restore_omitted_item(row: list[object], header: Sequence[str], item: float) -> None:
    """Add item D.26 to the closed and total scores of one row, in place.

    Raises:
      ValueError: If a score is missing or the closed score would exceed 25.
    """
    closed_index = header.index(CLOSED_COLUMNS[DELAYED])
    recorded = parse_number(row[closed_index], where="the delayed closed score")
    open_question = parse_number(
        row[header.index(OPEN_COLUMNS[DELAYED])], where="the delayed open question"
    )
    if recorded is None or open_question is None:
        raise ValueError("Missing score of the delayed exam in the source sheet")
    closed = int(recorded) + int(item)
    if closed > CLOSED_ITEM_COUNT:
        raise ValueError(f"A student would have {closed} of {CLOSED_ITEM_COUNT} items")
    row[closed_index] = closed
    row[header.index(TOTAL_COLUMNS[DELAYED])] = closed + int(open_question)


def rebuild_dataset() -> Table:
    """Build the consolidated dataset from the raw files.

    Returns:
      The header followed by one row per student, all cells as text.

    Raises:
      ValueError: If item D.26 is missing for a student of the sample.
    """
    items = load_item_scores(DELAYED)
    workbook = openpyxl.load_workbook(raw_directory() / SOURCE_FILE, data_only=True)
    source_rows = list(workbook[SOURCE_SHEET].iter_rows(values_only=True))
    header = [str(name).strip() for name in source_rows[0]]
    id_index = header.index(STUDENT_ID_COLUMN)
    table = [header]
    for row_number, source_row in enumerate(source_rows[1:], start=2):
        row = list(source_row)
        student_id = parse_number(row[id_index], where="the identifier column")
        if student_id is None:
            continue
        item = items.get(int(student_id), {}).get(OMITTED_ITEM)
        if item is None:
            # The row number identifies the problem without naming the student.
            raise ValueError(f"No D.{OMITTED_ITEM} score for sheet row {row_number}")
        restore_omitted_item(row, header, item)
        table.append([format_cell(value) for value in row])
    return table


def read_existing_dataset() -> Table:
    """Read the consolidated CSV as text."""
    with open(dataset_path(), encoding="utf-8", newline="") as file:
        return list(csv.reader(file))


def count_differences(rebuilt: Table, existing: Table) -> dict[str, int]:
    """Count different cells by column.

    Raises:
      ValueError: If the two tables do not have the same columns and rows, since
        cells cannot be paired then.
    """
    if rebuilt[0] != existing[0]:
        raise ValueError("The rebuilt dataset and the CSV have different columns")
    if len(rebuilt) != len(existing):
        raise ValueError(
            f"The rebuilt dataset has {len(rebuilt) - 1} students, "
            f"the CSV has {len(existing) - 1}"
        )
    counts = dict.fromkeys(rebuilt[0], 0)
    for rebuilt_row, existing_row in zip(rebuilt[1:], existing[1:], strict=True):
        cells = zip(rebuilt[0], rebuilt_row, existing_row, strict=True)
        for column, rebuilt_cell, existing_cell in cells:
            counts[column] += rebuilt_cell != existing_cell
    return {column: count for column, count in counts.items() if count}


def write_dataset(table: Table, path: Path) -> None:
    """Write the rebuilt dataset as a comma-separated UTF-8 file."""
    with open(path, "w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows(table)
    print(f"Written: {path.name} ({len(table) - 1} students)")


def main() -> int:
    """Rebuild the dataset, then compare it with the CSV or write it.

    Returns:
      0 if the dataset was written or is identical to the CSV, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        help="write the rebuilt dataset to this file instead of comparing it",
    )
    arguments = parser.parse_args()
    rebuilt = rebuild_dataset()
    print(f"Rebuilt: {len(rebuilt) - 1} students, {len(rebuilt[0])} columns")
    if arguments.output is not None:
        write_dataset(rebuilt, arguments.output)
        return 0
    differences = count_differences(rebuilt, read_existing_dataset())
    if not differences:
        print("data/dataset_exams.csv is identical to the dataset built from raw data")
        return 0
    print(f"DIFFERENT: {sum(differences.values())} cells do not match")
    for column, count in differences.items():
        print(f"  {column}: {count}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
