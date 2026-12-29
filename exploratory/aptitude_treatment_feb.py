"""Explore the condition x school background interaction on four outcomes.

Question: does working with AI narrow or widen the distance from teacher-led
instruction depending on the type of secondary school (liceo or technical)?

Status: exploratory, not in the paper. Annex A.8 reports the test for LOTS from
scripts/moderation_ability.py. The first outcome here is the same comparison in
points and with another seed, so its p-value differs slightly by simulation error.

Input: data/dataset_exams.csv (n = 73) and the February per-item files (n = 71: two
students are absent from them and drop out of the two item-based outcomes).
Output: printed only.
Method, on the immediate exam, for closed items, open question, the three scenario
items and the 20 LOTS items:
  - Teacher versus AI-exposed within each school type: Hedges' g with 95% bootstrap
    interval (8,000 resamples, seed 1) and permutation test (20,000, seed 0).
  - Interaction: difference between the two effects; labels permuted within school
    type (20,000, seed 3), which keeps the school effect and the cell sizes fixed.
The cells have 12 to 29 students, so only very large interactions could be seen.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

# The shared modules are in the neighbouring folder, which is not a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from exam_data import IMMEDIATE, LICEO, TECHNICAL, load_item_scores, load_students
from exploratory_helpers import contrast_text, item_sets, mean_of_answered
from statistics_tools import mean, within_strata_interaction_test

BOOTSTRAP_RESAMPLES_HERE = 8_000
INTERACTION_SEED = 3

# School type, whether the student was in the Teacher arm, score.
Row = tuple[str, bool, float]


def outcome_rows() -> dict[str, list[Row]]:
    """Return the students with a score, for each of the four outcomes."""
    students = load_students()
    items = load_item_scores(IMMEDIATE)
    sets = item_sets(IMMEDIATE)
    with_items = [student for student in students if student.student_id in items]

    def exam_rows(outcome: str) -> list[Row]:
        return [
            (s.school_type, s.is_teacher, s.scores[IMMEDIATE].outcome(outcome))
            for s in students
        ]

    def item_rows(item_set: str) -> list[Row]:
        return [
            (
                s.school_type,
                s.is_teacher,
                mean_of_answered(items[s.student_id], sets[item_set]),
            )
            for s in with_items
        ]

    return {
        "Closed items (points, 0-25)": exam_rows("lots_points"),
        "Open question (points, 0-5)": exam_rows("hots"),
        "HOTS-narrow: 3 scenario items (proportion)": item_rows("HOTS-narrow"),
        "LOTS: 20 items (proportion)": item_rows("LOTS"),
    }


def scores_in_cell(rows: Sequence[Row], school: str, *, teacher: bool) -> list[float]:
    """Return the scores of one school type in one condition."""
    return [score for s, t, score in rows if s == school and t == teacher]


def print_outcome(label: str, rows: Sequence[Row]) -> None:
    """Print cell means, effects by school type and the interaction."""
    print(f"\n{label}")
    strata = []
    for school in (LICEO, TECHNICAL):
        teacher = scores_in_cell(rows, school, teacher=True)
        ai_exposed = scores_in_cell(rows, school, teacher=False)
        print(
            f"  {school:9s} Teacher n = {len(teacher):2d}, M = {mean(teacher):.3f}   "
            f"AI-exposed n = {len(ai_exposed):2d}, M = {mean(ai_exposed):.3f}"
        )
        text = contrast_text(teacher, ai_exposed, resamples=BOOTSTRAP_RESAMPLES_HERE)
        print(f"            {text}")
        members = [(t, score) for s, t, score in rows if s == school]
        strata.append(([t for t, _ in members], [score for _, score in members]))
    result = within_strata_interaction_test(
        (strata[0], strata[1]), seed=INTERACTION_SEED
    )
    print(
        f"  Interaction (effect in liceo - effect in technical) = "
        f"{result.observed:+.3f}   p = {result.p:.4f}"
    )


def main() -> None:
    """Run the interaction analysis on the four outcomes."""
    print("CONDITION X SCHOOL BACKGROUND, IMMEDIATE EXAM (TEACHER - AI-EXPOSED)")
    for label, rows in outcome_rows().items():
        print_outcome(label, rows)


if __name__ == "__main__":
    main()
