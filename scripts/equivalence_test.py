"""Test whether Teacher and AI-exposed students are equivalent on HOTS.

Question: the two groups do not differ significantly on the open question. Is the
evidence strong enough to say that they are equivalent?

Supports: the equivalence paragraphs of Section 4, Annex A.7 and Figure 5 (drawn
by make_figures.py with the estimates of this module).

Input: data/dataset_exams.csv (n = 73).
Output: printed table and results/equivalence_test.csv.

Method: two one-sided tests (TOST) in their confidence-interval form. The groups
are declared equivalent if the whole 90% interval of Hedges' g is inside the
margin. The level is 90%, not 95%, because each of the two one-sided tests is run
at the 5% level. The interval is a percentile bootstrap (10,000 resamples, seed 1).
The main margin is +-0.5 SD; +-0.2, +-0.3 and +-0.4 show how the conclusion depends
on this choice, which was not part of the original plan of the study.

There are three specifications: immediate exam, delayed exam, and the two pooled.
The pooled score is the mean of the two z-scores of each student, because the two
open questions were not equated and their raw points are not comparable.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from exam_data import (
    DELAYED,
    EXAMS,
    IMMEDIATE,
    Student,
    load_students,
    split_by_exposure,
)
from result_tables import ResultTable
from statistics_tools import bootstrap_ci, hedges_g, standardize

POOLED = "pooled"
CI_LEVEL = 0.90
MAIN_MARGIN = 0.5
MARGINS = (0.2, 0.3, 0.4, 0.5)


@dataclass(frozen=True)
class EquivalenceEstimate:
    """Effect size on HOTS for one specification, with its 90% interval.

    Attributes:
      specification: ``immediate``, ``delayed`` or ``pooled``.
      hedges_g: Effect size; positive values favour Teacher.
      ci_low: Lower limit of the 90% bootstrap interval.
      ci_high: Upper limit of the 90% bootstrap interval.
    """

    specification: str
    hedges_g: float
    ci_low: float
    ci_high: float

    def is_within(self, margin: float) -> bool:
        """Whether the whole interval lies between -margin and +margin."""
        return self.ci_low > -margin and self.ci_high < margin


def hots_scores(students: Sequence[Student]) -> dict[str, list[float]]:
    """Return the HOTS score of every student for each specification."""
    scores = {
        exam: [student.scores[exam].outcome("hots") for student in students]
        for exam in EXAMS
    }
    immediate = standardize(scores[IMMEDIATE])
    delayed = standardize(scores[DELAYED])
    scores[POOLED] = [
        (first + second) / 2 for first, second in zip(immediate, delayed, strict=True)
    ]
    return scores


def estimate_equivalence(students: Sequence[Student]) -> list[EquivalenceEstimate]:
    """Estimate the effect on HOTS and its 90% interval for each specification."""
    estimates = []
    for specification, scores in hots_scores(students).items():
        teacher, ai_exposed = split_by_exposure(students, scores)
        low, high = bootstrap_ci(teacher, ai_exposed, level=CI_LEVEL)
        estimates.append(
            EquivalenceEstimate(specification, hedges_g(teacher, ai_exposed), low, high)
        )
    return estimates


def main() -> None:
    """Run the equivalence tests and write their results."""
    table = ResultTable("equivalence_test")
    print("EQUIVALENCE OF TEACHER AND AI-EXPOSED ON HOTS (OPEN QUESTION)")
    margins = "  ".join(f"+-{margin}" for margin in MARGINS)
    print(f"{'Specification':14s} {'g':>6s} {'90% CI':>16s}   Equivalent at {margins}")
    for row in estimate_equivalence(load_students()):
        decisions = {margin: row.is_within(margin) for margin in MARGINS}
        answers = "  ".join("yes " if yes else "no  " for yes in decisions.values())
        print(
            f"{row.specification:14s} {row.hedges_g:+6.2f} "
            f"[{row.ci_low:+5.2f}, {row.ci_high:+5.2f}]{'':17s}{answers.rstrip()}"
        )
        statistics = {
            "hedges_g": row.hedges_g,
            "ci90_low": row.ci_low,
            "ci90_high": row.ci_high,
        }
        statistics |= {f"equivalent_{m}": int(yes) for m, yes in decisions.items()}
        table.add(
            outcome="hots",
            exam=row.specification,
            comparison="teacher_vs_ai_exposed",
            statistics=statistics,
        )
    print("\nA 'no' means that equivalence is not shown, not that a difference exists.")
    table.write()


if __name__ == "__main__":
    main()
