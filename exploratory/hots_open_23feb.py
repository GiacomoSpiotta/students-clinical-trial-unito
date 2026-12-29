"""Compare Teacher and AI-only on the open question of the immediate exam.

Question: if a teacher adds value to higher-order reasoning, is the Teacher
advantage larger on the open question (HOTS) than on the closed items (LOTS)?

Status: exploratory, not in the paper. The paper asks the same question for Teacher
versus AI-exposed (scripts/two_group_comparison.py, interaction contrast).

Input: data/dataset_exams.csv (n = 73).
Output: printed only.
Method:
  - Means by arm of the open question (0-5), the closed items (points, 0-25) and
    the total.
  - Teacher versus AI-only: Cohen's d and Monte Carlo permutation test (20,000
    relabellings, seed 1).
  - Difference in differences: (HOTS - LOTS) in Teacher minus the same in AI-only,
    on z-scores because the two scales differ. The z-scores use all 73 students;
    permutation test with seed 3.
  - Share of students with 0 points on the open question, that is without a scorable
    argument.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

# The shared modules are in the neighbouring folder, which is not a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from exam_data import AI_ONLY, ARMS, IMMEDIATE, TEACHER, Student, load_students
from statistics_tools import (
    cohens_d,
    describe,
    gap_difference,
    mean,
    mean_difference,
    permutation_test,
    standardize,
)

COMPARISON_SEED = 1
GAP_SEED = 3


def scores_of_arm(students: Sequence[Student], arm: str, outcome: str) -> list[float]:
    """Return one outcome of the immediate exam for one arm."""
    return [s.scores[IMMEDIATE].outcome(outcome) for s in students if s.arm == arm]


def print_means(students: Sequence[Student]) -> None:
    """Print means and standard deviations by arm."""
    print("Arm        n    Open (HOTS)   Closed (LOTS)   Total")
    for arm in ARMS:
        n, open_mean, open_sd = describe(scores_of_arm(students, arm, "hots"))
        _, closed_mean, closed_sd = describe(
            scores_of_arm(students, arm, "lots_points")
        )
        total = mean(scores_of_arm(students, arm, "total"))
        print(
            f"{arm:8s} {n:3d} {open_mean:7.2f} ({open_sd:4.2f}) "
            f"{closed_mean:8.2f} ({closed_sd:4.2f}) {total:7.2f}"
        )


def print_comparison(students: Sequence[Student]) -> None:
    """Print Teacher versus AI-only on each part of the exam."""
    print("\nTeacher versus AI-only")
    for label, outcome in (("Open (HOTS)", "hots"), ("Closed (LOTS)", "lots_points")):
        teacher = scores_of_arm(students, TEACHER, outcome)
        ai_only = scores_of_arm(students, AI_ONLY, outcome)
        p = permutation_test(teacher, ai_only, seed=COMPARISON_SEED).p
        print(
            f"  {label:13s} difference = {mean_difference(teacher, ai_only):+.3f}   "
            f"Cohen's d = {cohens_d(teacher, ai_only):+.2f}   p = {p:.4f}"
        )


def print_gap_test(students: Sequence[Student]) -> None:
    """Print the difference in differences between HOTS and LOTS."""
    hots = standardize([s.scores[IMMEDIATE].open_question for s in students])
    lots = standardize([s.scores[IMMEDIATE].closed for s in students])
    rows = list(zip(students, zip(hots, lots, strict=True), strict=True))
    teacher = [pair for student, pair in rows if student.arm == TEACHER]
    ai_only = [pair for student, pair in rows if student.arm == AI_ONLY]
    result = permutation_test(teacher, ai_only, statistic=gap_difference, seed=GAP_SEED)
    print("\nDifference in differences on z-scores, (HOTS - LOTS), Teacher - AI-only")
    print(f"  {result.observed:+.3f} SD   permutation p = {result.p:.4f}")
    print("  A positive value would mean a Teacher advantage specific to HOTS.")


def print_zero_scores(students: Sequence[Student]) -> None:
    """Print how many students got no points on the open question."""
    print("\nStudents with 0 points on the open question")
    for arm in ARMS:
        scores = scores_of_arm(students, arm, "hots")
        zeros = scores.count(0)
        print(f"  {arm:8s} {zeros}/{len(scores)} = {zeros / len(scores):.0%}")


def main() -> None:
    """Run the analysis of the open question."""
    students = load_students()
    print("OPEN QUESTION AS MEASURE OF HOTS, IMMEDIATE EXAM\n")
    print_means(students)
    print_comparison(students)
    print_gap_test(students)
    print_zero_scores(students)


if __name__ == "__main__":
    main()
