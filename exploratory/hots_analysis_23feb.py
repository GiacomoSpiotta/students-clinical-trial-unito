"""Compare item-level HOTS and LOTS on the immediate exam, all students who sat it.

Question: is the Teacher advantage specific to the closed items that require
higher-order reasoning, as one would expect if a teacher mainly adds value there?

Status: exploratory, not in the paper, and NOT comparable with the main results:
  - The sample is everybody in the February per-item files (90 students, 88 with a
    group), including those who later missed the delayed exam and are not in the
    final sample of 73.
  - The group is the one written in the per-item files, not the final one in
    data/dataset_exams.csv. The two do not agree for every student.

Input: the two February per-item files.
Output: printed only.
Method: LOTS = 20 items; HOTS = the 3 scenario items (D.13-D.15); the two items that
ask to apply a concept (D.6, D.19) belong to neither set. Teacher versus AI-only:
Welch's t, Monte Carlo permutation p (20,000, seed 42) and difference in differences
between HOTS and LOTS (20,000 permutations, seed 7).
"""

import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

# The shared modules are in the neighbouring folder, which is not a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from exam_data import (
    AI_ONLY,
    ARMS,
    COURSES,
    IMMEDIATE,
    ITEM_FILES,
    TEACHER,
    ItemScores,
    read_item_file,
)
from exploratory_helpers import arm_from_recorded_label, item_sets, mean_of_answered
from statistics_tools import (
    describe,
    gap_difference,
    mean,
    mean_difference,
    permutation_test,
    welch_t_test,
)

COMPARISON_SEED = 42
GAP_SEED = 7
ITEM_CONTENT = {
    13: "main claim of a text (analyse)",
    14: "problem with the evidence (analyse)",
    15: "diagnostic question (evaluate)",
}


@dataclass(frozen=True)
class ItemResult:
    """Item-level result of one student.

    Attributes:
      arm: Arm recorded in the per-item file, or None if not recorded.
      course: Course of the file.
      items: Score of each closed item.
      lots: Proportion correct in the 20 LOTS items.
      hots: Proportion correct in the 3 scenario items.
    """

    arm: str | None
    course: str
    items: ItemScores
    lots: float
    hots: float


def load_results() -> list[ItemResult]:
    """Load all students who sat the immediate exam."""
    sets = item_sets(IMMEDIATE)
    # The files are listed in the order of COURSES.
    return [
        ItemResult(
            arm=arm_from_recorded_label(record.recorded_group),
            course=course,
            items=record.scores,
            lots=mean_of_answered(record.scores, sets["LOTS"]),
            hots=mean_of_answered(record.scores, sets["HOTS-narrow"]),
        )
        for course, file_name in zip(COURSES, ITEM_FILES[IMMEDIATE], strict=True)
        for record in read_item_file(file_name, IMMEDIATE)
    ]


def print_sample(results: Sequence[ItemResult]) -> None:
    """Print the number of students by group and course."""
    print("Students by group recorded in the files")
    for arm in (*ARMS, None):
        courses = Counter(result.course for result in results if result.arm == arm)
        print(f"  {arm or 'no group':8s} n = {courses.total():2d}   {dict(courses)}")
    print(f"  Total: {len(results)}")


def print_means(results: Sequence[ItemResult]) -> None:
    """Print LOTS, HOTS and their difference by arm."""
    print("\nProportion correct, M (SD)")
    for arm in ARMS:
        members = [result for result in results if result.arm == arm]
        n, lots, lots_sd = describe([result.lots for result in members])
        _, hots, hots_sd = describe([result.hots for result in members])
        gap = mean([result.hots - result.lots for result in members])
        print(
            f"  {arm:8s} n = {n}   LOTS {lots:.3f} ({lots_sd:.3f})   "
            f"HOTS {hots:.3f} ({hots_sd:.3f})   HOTS - LOTS {gap:+.3f}"
        )


def print_tests(teacher: Sequence[ItemResult], ai_only: Sequence[ItemResult]) -> None:
    """Print the comparison of Teacher with AI-only."""
    print("\nTeacher versus AI-only")
    scores = {
        "LOTS": ([r.lots for r in teacher], [r.lots for r in ai_only]),
        "HOTS": ([r.hots for r in teacher], [r.hots for r in ai_only]),
    }
    for name, groups in scores.items():
        welch = welch_t_test(*groups)
        p = permutation_test(*groups, seed=COMPARISON_SEED).p
        print(
            f"  {name}: difference = {mean_difference(*groups):+.3f}   Welch "
            f"t({welch.df:.1f}) = {welch.t:+.2f}   permutation p = {p:.4f}"
        )
    result = permutation_test(
        [(r.hots, r.lots) for r in teacher],
        [(r.hots, r.lots) for r in ai_only],
        statistic=gap_difference,
        seed=GAP_SEED,
    )
    print(
        f"  Difference in differences (HOTS - LOTS) = {result.observed:+.3f}   "
        f"permutation p = {result.p:.4f}"
    )
    print("  A positive value would mean a Teacher advantage specific to HOTS.")


def print_items(results: Sequence[ItemResult]) -> None:
    """Print the proportion correct in each scenario item by arm."""
    print("\nProportion correct in each scenario item")
    for item, content in ITEM_CONTENT.items():
        cells = []
        for arm in ARMS:
            answers = [r.items[item] for r in results if r.arm == arm]
            answered = [answer for answer in answers if answer is not None]
            cells.append(f"{arm} {mean(answered):.3f}")
        print(f"  D.{item} {content:36s} {'   '.join(cells)}")


def main() -> None:
    """Run the item-level analysis of the immediate exam."""
    results = load_results()
    print("ITEM-LEVEL HOTS AND LOTS, IMMEDIATE EXAM, ALL STUDENTS IN THE FILES\n")
    print_sample(results)
    print_means(results)
    print_tests(
        [result for result in results if result.arm == TEACHER],
        [result for result in results if result.arm == AI_ONLY],
    )
    print_items(results)


if __name__ == "__main__":
    main()
