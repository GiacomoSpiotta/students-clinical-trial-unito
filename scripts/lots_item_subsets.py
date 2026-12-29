"""Repeat the two-group comparison on subsets of the closed items.

Question: does the Teacher advantage in recall survive when the closed items that
ask for more than recall are left out of LOTS?

Supports: the sentence of Section 4 on "the twenty-two pure recall items". The
other subsets are robustness checks that are not reported in the paper.

Input: data/raw/*.xlsx (answers to the single items) and data/dataset_exams.csv
(group of each student).
Output: printed tables and results/lots_item_subsets.csv.

Subsets (question numbers are D. numbers of the per-item files):
  - 22 items, used in the paper: without the three multiple-choice items based on a
    scenario (D.13-D.15 on 23 February, D.14-D.16 on 24 March). They ask students
    to analyse a short text, so counting them as recall could blur the contrast
    between LOTS and HOTS.
  - 20 items: also without the two items that ask to apply or classify a concept
    (D.6 and D.19; D.9 and D.18).
  - 3 items: only the scenario items, as an alternative measure of HOTS.

Sample: n = 71 for the immediate exam, because two students are absent from the
February per-item files (their exam scores are in the consolidated dataset), and
n = 73 for the delayed exam.

Method: same as for LOTS in two_group_comparison.py. Hedges' g with 95% bootstrap
interval (10,000 resamples, seed 1) and exact permutation test; the Monte Carlo
p-value (20,000 relabellings, seed 0) is printed as a check. Before the analysis
the script verifies that the 25 items of each student add up to the recorded score.
"""

from collections.abc import Mapping, Sequence

from exam_data import (
    CLOSED_ITEM_COUNT,
    DELAYED,
    EXAMS,
    IMMEDIATE,
    ITEM_NUMBERS,
    ItemScores,
    Student,
    load_item_scores,
    load_students,
)
from result_tables import ResultTable
from statistics_tools import (
    bootstrap_ci,
    exact_permutation_p,
    hedges_g,
    mean,
    permutation_test,
)

SCENARIO_ITEMS = {IMMEDIATE: (13, 14, 15), DELAYED: (14, 15, 16)}
APPLICATION_ITEMS = {IMMEDIATE: (6, 19), DELAYED: (9, 18)}


def item_subsets(exam: str) -> dict[str, list[int]]:
    """Return the item numbers of each subset for one exam."""
    scenario, application = SCENARIO_ITEMS[exam], APPLICATION_ITEMS[exam]
    without_scenario = [q for q in ITEM_NUMBERS[exam] if q not in scenario]
    return {
        "lots_22_items": without_scenario,
        "lots_20_items": [q for q in without_scenario if q not in application],
        "hots_mc_3_items": list(scenario),
    }


def items_correct(scores: ItemScores, items: Sequence[int]) -> int:
    """Count the correct answers in a set of items.

    One answer is missing in the March file for one student. It counts as 0, like a
    wrong answer: this is how the exam was scored, and the recorded total confirms
    it (see check_item_sums).
    """
    return int(sum(scores[item] or 0 for item in items))


def check_item_sums(
    students: Mapping[int, Student], items: Mapping[int, ItemScores], exam: str
) -> int:
    """Verify that the items of each student add up to the recorded score.

    Returns:
      The number of students checked.

    Raises:
      ValueError: If the sum differs from the recorded score for any student.
    """
    checked, different = 0, 0
    for student_id, scores in items.items():
        if student_id in students:
            recorded = students[student_id].scores[exam].closed
            different += items_correct(scores, ITEM_NUMBERS[exam]) != recorded
            checked += 1
    if different:
        raise ValueError(
            f"Item sums differ from the recorded {exam} score for {different} students"
        )
    return checked


def group_counts(
    students: Mapping[int, Student],
    item_scores: Mapping[int, ItemScores],
    items: Sequence[int],
) -> tuple[list[int], list[int]]:
    """Return items correct for Teacher and AI-exposed students.

    The order is that of the per-item files, which also contain students outside
    the final sample: those are skipped.
    """
    teacher, ai_exposed = [], []
    for student_id, scores in item_scores.items():
        if student_id in students:
            group = teacher if students[student_id].is_teacher else ai_exposed
            group.append(items_correct(scores, items))
    return teacher, ai_exposed


def report_subset(
    name: str,
    exam: str,
    counts: tuple[list[int], list[int]],
    n_items: int,
    table: ResultTable,
) -> None:
    """Estimate, print and record the group difference on one subset."""
    teacher, ai_exposed = ([count / n_items for count in group] for group in counts)
    g = hedges_g(teacher, ai_exposed)
    low, high = bootstrap_ci(teacher, ai_exposed)
    p = exact_permutation_p(*counts)
    monte_carlo_p = permutation_test(teacher, ai_exposed).p
    print(
        f"  {name:16s} {exam:9s} n = {len(teacher)} / {len(ai_exposed)}   "
        f"M = {mean(teacher):.3f} / {mean(ai_exposed):.3f}   "
        f"g = {g:+.2f} [{low:+.2f},{high:+.2f}]   exact p = {p:.4f} "
        f"(Monte Carlo {monte_carlo_p:.4f})"
    )
    table.add(
        outcome=name,
        exam=exam,
        comparison="teacher_vs_ai_exposed",
        statistics={
            "n_teacher": len(teacher),
            "n_ai_exposed": len(ai_exposed),
            "mean_teacher": mean(teacher),
            "mean_ai_exposed": mean(ai_exposed),
            "hedges_g": g,
            "ci95_low": low,
            "ci95_high": high,
            "p": p,
        },
    )


def main() -> None:
    """Check the per-item files, run the subset analyses and write the results."""
    students = {student.student_id: student for student in load_students()}
    items = {exam: load_item_scores(exam) for exam in EXAMS}
    print("CONSISTENCY OF THE PER-ITEM FILES WITH THE RECORDED SCORES")
    for exam in EXAMS:
        checked = check_item_sums(students, items[exam], exam)
        print(
            f"  {exam:9s}: the {CLOSED_ITEM_COUNT} items add up to the recorded "
            f"score for all {checked} students"
        )
    print("\nPROPORTION CORRECT BY SUBSET OF CLOSED ITEMS (Teacher / AI-exposed)")
    table = ResultTable("lots_item_subsets")
    for name in item_subsets(IMMEDIATE):
        for exam in EXAMS:
            subset = item_subsets(exam)[name]
            counts = group_counts(students, items[exam], subset)
            report_subset(name, exam, counts, len(subset), table)
    table.write()


if __name__ == "__main__":
    main()
