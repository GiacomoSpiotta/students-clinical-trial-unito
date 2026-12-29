"""Compare item-level HOTS and LOTS on the delayed exam.

Question: four weeks later, does the Teacher group differ from the AI groups on the
closed items that require higher-order reasoning, or on the open question?

Status: exploratory, not in the paper. The reference results for LOTS and for the
open question are in scripts/two_group_comparison.py.

Input: the March per-item files and data/dataset_exams.csv (group and open question).
Sample: 73 students. The files contain 83 students who sat the exam; the 10 outside
the final sample are left out.
Output: printed only.
Method: item sets LOTS = 20 items, HOTS-narrow = 3 scenario items, HOTS-broad = these
plus the 2 items that ask to apply a concept. Teacher is compared with AI-only and
with AI-exposed:
  - Hedges' g with 95% bootstrap interval (10,000 resamples, seed 1) and permutation
    test (20,000 relabellings, seed 0).
  - Difference in differences between each HOTS set and LOTS (20,000, seed 2).
Question n of this exam is in column D.(n + 1), because D.1 is an unscored
placeholder.
"""

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

# The shared modules are in the neighbouring folder, which is not a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from exam_data import (
    AI_ONLY,
    ARMS,
    DELAYED,
    HYBRID,
    TEACHER,
    ItemScores,
    load_item_scores,
    load_students,
)
from exploratory_helpers import contrast_text, item_sets, mean_of_answered
from statistics_tools import gap_difference, mean, permutation_test

GAP_SEED = 2
ITEM_CONTENT = {
    9: "question to avoid (apply)",
    14: "logical error in a text",
    15: "missing information in a text",
    16: "how a board should proceed",
    18: "dramatic example (apply)",
}


@dataclass(frozen=True)
class DelayedResult:
    """Result of one student on the delayed exam.

    Attributes:
      items: Score of each closed item.
      sets: Proportion correct by item set.
      open_question: Points on the open question (0-5).
    """

    items: ItemScores
    sets: dict[str, float]
    open_question: float


def load_results() -> tuple[dict[str, list[DelayedResult]], int]:
    """Load the final sample by arm.

    Returns:
      The results by arm, in the order of the per-item files, and the number of
      students in those files who are outside the final sample.
    """
    students = {student.student_id: student for student in load_students()}
    sets = item_sets(DELAYED)
    results: dict[str, list[DelayedResult]] = {arm: [] for arm in ARMS}
    outside = 0
    for student_id, scores in load_item_scores(DELAYED).items():
        if student_id not in students:
            outside += 1
            continue
        student = students[student_id]
        results[student.arm].append(
            DelayedResult(
                items=scores,
                sets={name: mean_of_answered(scores, q) for name, q in sets.items()},
                open_question=student.scores[DELAYED].outcome("hots"),
            )
        )
    return results, outside


def print_means(results: Mapping[str, Sequence[DelayedResult]]) -> None:
    """Print the mean of each item set and of the open question by arm."""
    print("\nMeans by arm (item sets: proportion correct; open question: 0-5)")
    for arm, members in results.items():
        cells = [
            f"{name} {mean([r.sets[name] for r in members]):.3f}"
            for name in members[0].sets
        ]
        cells.append(f"open question {mean([r.open_question for r in members]):.3f}")
        print(f"  {arm:8s} n = {len(members)}   {'   '.join(cells)}")


def print_contrast(
    name: str, teacher: Sequence[DelayedResult], other: Sequence[DelayedResult]
) -> None:
    """Print all comparisons of the Teacher arm with another group."""
    print(f"\nTeacher versus {name}")
    for item_set in teacher[0].sets:
        text = contrast_text(
            [r.sets[item_set] for r in teacher], [r.sets[item_set] for r in other]
        )
        print(f"  {item_set:13s} {text}")
    text = contrast_text(
        [r.open_question for r in teacher], [r.open_question for r in other]
    )
    print(f"  {'Open question':13s} {text}")
    for hots_set in ("HOTS-narrow", "HOTS-broad"):
        result = permutation_test(
            [(r.sets[hots_set], r.sets["LOTS"]) for r in teacher],
            [(r.sets[hots_set], r.sets["LOTS"]) for r in other],
            statistic=gap_difference,
            seed=GAP_SEED,
        )
        print(
            f"  Difference in differences ({hots_set} - LOTS) = "
            f"{result.observed:+.3f}   p = {result.p:.4f}"
        )


def print_items(
    teacher: Sequence[DelayedResult], ai_exposed: Sequence[DelayedResult]
) -> None:
    """Print the proportion correct in each item of the broad HOTS set."""
    print("\nProportion correct in each HOTS-broad item, Teacher / AI-exposed")
    for item, content in ITEM_CONTENT.items():
        first, second = (
            mean([r.items[item] for r in group if r.items[item] is not None])
            for group in (teacher, ai_exposed)
        )
        print(
            f"  D.{item:<2d} {content:30s} {first:.3f} / {second:.3f}   "
            f"difference = {first - second:+.3f}"
        )


def main() -> None:
    """Run the item-level analysis of the delayed exam."""
    results, outside = load_results()
    analysed = sum(len(members) for members in results.values())
    print("ITEM-LEVEL HOTS AND LOTS, DELAYED EXAM")
    print(f"Students analysed: {analysed}   outside the final sample: {outside}")
    print_means(results)
    # The arms are joined in this order, on which the seeded resampling depends.
    ai_exposed = [*results[AI_ONLY], *results[HYBRID]]
    print_contrast("AI-only", results[TEACHER], results[AI_ONLY])
    print_contrast("AI-exposed", results[TEACHER], ai_exposed)
    print_items(results[TEACHER], ai_exposed)


if __name__ == "__main__":
    main()
