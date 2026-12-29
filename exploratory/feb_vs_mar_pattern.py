"""Compare how item-level LOTS and HOTS change between the two exams.

Question: from the immediate to the delayed exam, do recall items and higher-order
items change in the same way for Teacher and AI-exposed students?

Status: exploratory, not in the paper. The paper reports changes in the total, the
closed items and the open question (scripts/change_between_exams.py).

Input: per-item files of both exams and data/dataset_exams.csv (for the group).
Sample: the 71 students with item data in both exams.
Output: printed only.
Method:
  - Within each arm: mean change with a paired permutation test that flips the sign
    of each student's change at random (20,000, seed 0). The two exams used
    different questions, so this change also reflects a difference in difficulty and
    has no clear meaning alone.
  - Between groups: difference in change, Teacher minus AI-exposed, with a
    permutation test (20,000, seed 1). The difference in difficulty is common to all
    groups and cancels out, so this is the part that can be interpreted.
Item sets: LOTS = 20 items; HOTS-narrow = 3 scenario items; HOTS-broad = these plus
the 2 items that ask to apply a concept.
"""

import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

# The shared modules are in the neighbouring folder, which is not a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from exam_data import ARMS, DELAYED, IMMEDIATE, load_item_scores, load_students
from exploratory_helpers import item_sets, mean_of_answered
from statistics_tools import (
    PERMUTATIONS,
    TIE_TOLERANCE,
    mean,
    mean_difference,
    permutation_test,
)

SIGN_FLIP_SEED = 0
DIFFERENCE_SEED = 1


@dataclass(frozen=True)
class PairedScores:
    """Item scores of one student in both exams.

    Attributes:
      arm: Arm of the student.
      immediate: Proportion correct by item set, immediate exam.
      delayed: Proportion correct by item set, delayed exam.
    """

    arm: str
    immediate: dict[str, float]
    delayed: dict[str, float]

    def change(self, item_set: str) -> float:
        """Return delayed minus immediate for one item set."""
        return self.delayed[item_set] - self.immediate[item_set]


def load_paired_scores() -> list[PairedScores]:
    """Return the students of the final sample with item data in both exams."""
    arms = {student.student_id: student.arm for student in load_students()}
    immediate, delayed = load_item_scores(IMMEDIATE), load_item_scores(DELAYED)
    immediate_sets, delayed_sets = item_sets(IMMEDIATE), item_sets(DELAYED)
    return [
        PairedScores(
            arm=arms[student_id],
            immediate={
                name: mean_of_answered(scores, items)
                for name, items in immediate_sets.items()
            },
            delayed={
                name: mean_of_answered(delayed[student_id], items)
                for name, items in delayed_sets.items()
            },
        )
        for student_id, scores in immediate.items()
        if student_id in delayed and student_id in arms
    ]


def sign_flip_p(changes: Sequence[float]) -> float:
    """Return the two-sided p-value of a paired permutation test.

    If nothing changed between the exams, each student's change is as likely to be
    positive as negative, so its sign can be flipped at random.
    """
    observed = abs(mean(changes))
    generator = random.Random(SIGN_FLIP_SEED)
    extreme = 0
    for _ in range(PERMUTATIONS):
        flipped = sum(c if generator.random() < 0.5 else -c for c in changes)
        if abs(flipped / len(changes)) >= observed - TIE_TOLERANCE:
            extreme += 1
    return (extreme + 1) / (PERMUTATIONS + 1)


def print_change_within_arms(rows: Sequence[PairedScores]) -> None:
    """Print the change of each arm for each item set."""
    print("\nCHANGE WITHIN ARMS (also reflects the different difficulty of the exams)")
    for arm in ARMS:
        members = [row for row in rows if row.arm == arm]
        print(f"{arm} (n = {len(members)})")
        for name in members[0].immediate:
            changes = [row.change(name) for row in members]
            immediate = mean([row.immediate[name] for row in members])
            delayed = mean([row.delayed[name] for row in members])
            print(
                f"  {name:12s} {immediate:.3f} -> {delayed:.3f}   "
                f"change = {mean(changes):+.3f}   paired p = {sign_flip_p(changes):.4f}"
            )


def print_difference_in_change(rows: Sequence[PairedScores]) -> None:
    """Print whether the change differs between Teacher and AI-exposed."""
    print("\nDIFFERENCE IN CHANGE, TEACHER - AI-EXPOSED")
    for name in rows[0].immediate:
        teacher = [row.change(name) for row in rows if row.arm == ARMS[0]]
        ai_exposed = [row.change(name) for row in rows if row.arm != ARMS[0]]
        p = permutation_test(teacher, ai_exposed, seed=DIFFERENCE_SEED).p
        print(
            f"  {name:12s} Teacher {mean(teacher):+.3f}   AI-exposed "
            f"{mean(ai_exposed):+.3f}   difference = "
            f"{mean_difference(teacher, ai_exposed):+.3f}   p = {p:.4f}"
        )
    print("  A negative value means that AI-exposed students gained more.")


def main() -> None:
    """Run the analysis of change on the item sets."""
    rows = load_paired_scores()
    counts = {arm: sum(row.arm == arm for row in rows) for arm in ARMS}
    print("ITEM-LEVEL CHANGE FROM THE IMMEDIATE TO THE DELAYED EXAM")
    print(f"Students with item data in both exams: {len(rows)}   {counts}")
    print_change_within_arms(rows)
    print_difference_in_change(rows)


if __name__ == "__main__":
    main()
