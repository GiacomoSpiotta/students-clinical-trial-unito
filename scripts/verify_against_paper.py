"""Check every recomputed number against the value printed in the manuscript.

Question answered: do the results produced by this folder match the paper?

``paper_values.csv`` holds the numbers copied from the manuscript (tables, text
and Figure 5), not from the output of these scripts, so the comparison can fail.
A number matches when the recomputed value, at full precision, lies within half
a unit of the last decimal that the paper prints: 0.78 covers 0.775 to 0.785.

Input:  ``paper_values.csv`` and ``results/<analysis>.csv``.
Output: a summary on screen; exit code 1 if a value differs or is missing.
"""

import csv
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

FOLDER = Path(__file__).resolve().parents[1]
PAPER_VALUES = FOLDER / "paper_values.csv"
RESULTS_DIR = FOLDER / "results"
KEY_COLUMNS = ("outcome", "exam", "comparison", "statistic")

# Absorbs floating-point noise when a value sits exactly on a rounding boundary.
FLOAT_TOLERANCE = 1e-9


class Mismatch(NamedTuple):
    """One manuscript value that the recomputed results do not reproduce.

    Attributes:
      location: Table, figure or section of the paper that prints the value.
      key: Analysis, outcome, exam, comparison and statistic, joined by slashes.
      reported: The value as printed in the paper.
      computed: The recomputed value, or None when no result has this key.
    """

    location: str
    key: str
    reported: str
    computed: float | None


def read_rows(path: Path) -> list[dict[str, str]]:
    """Return the rows of a CSV file as dictionaries keyed by column name."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_results(analyses: Iterable[str]) -> dict[tuple[str, ...], float]:
    """Read the result files of the given analyses.

    Args:
      analyses: Script names, which are also the names of the result files.

    Returns:
      The recomputed values, keyed by analysis, outcome, exam, comparison and
      statistic.

    Raises:
      FileNotFoundError: If an analysis has not been run yet.
      ValueError: If a file holds two values for the same key.
    """
    results: dict[tuple[str, ...], float] = {}
    for analysis in analyses:
        for row in read_rows(RESULTS_DIR / f"{analysis}.csv"):
            key = (analysis, *(row[column] for column in KEY_COLUMNS))
            if key in results:
                raise ValueError(f"Duplicate result {'/'.join(key)!r}")
            results[key] = float(row["value"])
    return results


def matches(reported: str, computed: float) -> bool:
    """Tell whether a value agrees with the paper at the precision it prints.

    Args:
      reported: The value as printed, for example ``".020"`` or ``"-0.17"``.
      computed: The recomputed value at full precision.
    """
    decimals = len(reported.partition(".")[2])
    half_unit = 0.5 * 10**-decimals
    return abs(computed - float(reported)) <= half_unit + FLOAT_TOLERANCE


def find_mismatches(
    paper_rows: Iterable[dict[str, str]], results: dict[tuple[str, ...], float]
) -> list[Mismatch]:
    """Return the manuscript values that are missing or different."""
    mismatches = []
    for row in paper_rows:
        key = (row["analysis"], *(row[column] for column in KEY_COLUMNS))
        computed = results.get(key)
        if computed is None or not matches(row["reported"], computed):
            mismatches.append(
                Mismatch(row["location"], "/".join(key), row["reported"], computed)
            )
    return mismatches


def main() -> int:
    """Compare all values, print the outcome and return the exit code."""
    paper_rows = read_rows(PAPER_VALUES)
    results = load_results(sorted({row["analysis"] for row in paper_rows}))
    mismatches = find_mismatches(paper_rows, results)

    checked = Counter(row["location"] for row in paper_rows)
    failed = Counter(mismatch.location for mismatch in mismatches)
    print(f"{'Where in the paper':32s} {'checked':>8s} {'matching':>9s}")
    for location, count in checked.items():
        print(f"{location:32s} {count:8d} {count - failed[location]:9d}")
    print(f"{'Total':32s} {len(paper_rows):8d} {len(paper_rows) - len(mismatches):9d}")

    for item in mismatches:
        print(
            f"DIFFERENT  {item.location}: {item.key}  "
            f"paper {item.reported}, recomputed {item.computed}"
        )
    if mismatches:
        return 1
    print("All values reported in the paper are reproduced.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
