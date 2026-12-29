"""Collect results and write them as long-format CSV files.

Every analysis script writes ``results/<script name>.csv`` with one number per
row and the columns ``outcome, exam, comparison, statistic, value``. Values have
full precision: rounding is left to the reader and to the printed tables.
"""

import csv
import math
from collections.abc import Mapping

from exam_data import ANALYSIS_ROOT

RESULTS_DIR = ANALYSIS_ROOT / "results"
HEADER = ("outcome", "exam", "comparison", "statistic", "value")


class ResultTable:
    """The numeric results of one analysis script.

    Attributes:
      name: Name of the script, used as the file name.
    """

    def __init__(self, name: str) -> None:
        """Create an empty table for the script with the given name."""
        self.name = name
        self._values: dict[tuple[str, str, str, str], float] = {}

    def add(
        self,
        *,
        outcome: str,
        exam: str,
        comparison: str,
        statistics: Mapping[str, float],
    ) -> None:
        """Add the statistics of one comparison.

        Args:
          outcome: Outcome analysed, for example ``lots``.
          exam: ``immediate``, ``delayed``, ``change`` or ``pooled``.
          comparison: Group or contrast the numbers refer to.
          statistics: Value of each statistic, by name.

        Raises:
          ValueError: If a result is repeated or is not a finite number.
        """
        for statistic, value in statistics.items():
            key = (outcome, exam, comparison, statistic)
            if key in self._values:
                raise ValueError(f"Result written twice: {key}")
            if not math.isfinite(value):
                raise ValueError(f"Result is not a finite number: {key}")
            # Conversion from numpy types, whose text form differs by version.
            self._values[key] = value if isinstance(value, int) else float(value)

    def write(self) -> None:
        """Write the table to the results folder and print where it is."""
        RESULTS_DIR.mkdir(exist_ok=True)
        path = RESULTS_DIR / f"{self.name}.csv"
        with open(path, "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows((*key, value) for key, value in self._values.items())
        print(f"\nWritten: results/{path.name}")
