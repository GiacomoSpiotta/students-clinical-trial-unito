"""Estimate the internal consistency of the closed items (KR-20).

Question: how reliable is the LOTS score of each exam? An unreliable score makes
real differences between groups harder to detect.

Supports: the internal consistency reported in Section 3 (.53 for the immediate and
.75 for the delayed exam), and the caution in Section 4 and Annex A.7 that the
LOTS-HOTS contrast depends on the reliability of the two measures.

Input: data/raw/*.xlsx and data/dataset_exams.csv (to keep the final sample).
Output: printed tables and results/reliability_kr20.csv.

Method: KR-20 is Cronbach's alpha for items scored 0 or 1; alpha is printed as a
check because the two must coincide. The 95% interval is a percentile bootstrap
over students (10,000 resamples, numpy generator with seed 1). Item difficulty and
item-rest correlation show which items weaken the scale.

Sample: 71 students for the immediate exam (two are absent from the February
per-item files) and 73 for the delayed exam. One missing answer in March counts as
0, as in the recorded scores.
"""

from collections.abc import Mapping

import numpy as np

from exam_data import (
    COURSES,
    EXAMS,
    ITEM_NUMBERS,
    ItemScores,
    Student,
    load_item_scores,
    load_students,
)
from result_tables import ResultTable
from statistics_tools import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED


def kr20(answers: np.ndarray) -> float:
    """Return KR-20 of a students x items matrix of 0/1 answers.

    The variance of the total uses n, not n - 1, to match the item variances
    p(1 - p), which are also divided by n.
    """
    n_items = answers.shape[1]
    p_correct = answers.mean(0)
    item_variance = (p_correct * (1 - p_correct)).sum()
    return n_items / (n_items - 1) * (1 - item_variance / answers.sum(1).var())


def cronbach_alpha(answers: np.ndarray) -> float:
    """Return Cronbach's alpha of a students x items matrix."""
    n_items = answers.shape[1]
    item_variance = answers.var(0, ddof=1).sum()
    return n_items / (n_items - 1) * (1 - item_variance / answers.sum(1).var(ddof=1))


def bootstrap_interval(answers: np.ndarray) -> tuple[float, float]:
    """Return the 95% percentile bootstrap interval of KR-20."""
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    n_students = len(answers)
    estimates = [
        kr20(answers[generator.integers(0, n_students, n_students)])
        for _ in range(BOOTSTRAP_RESAMPLES)
    ]
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def item_rest_correlation(answers: np.ndarray, column: int) -> float:
    """Return the correlation of one item with the sum of the other items.

    Returns:
      The correlation, or NaN if all students gave the same answer.
    """
    item = answers[:, column]
    if not item.std():
        return float("nan")
    return float(np.corrcoef(item, answers.sum(1) - item)[0, 1])


def answer_matrix(
    students: Mapping[int, Student], items: Mapping[int, ItemScores], exam: str
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build the answer matrix of the final sample.

    Returns:
      The students x items matrix, the course of each student and the number of
      missing answers, which are set to 0.
    """
    sample = {i: scores for i, scores in items.items() if i in students}
    rows = [[scores[q] for q in ITEM_NUMBERS[exam]] for scores in sample.values()]
    missing = sum(answer is None for row in rows for answer in row)
    answers = np.array([[answer or 0 for answer in row] for row in rows])
    courses = np.array([students[i].course for i in sample])
    return answers, courses, missing


def print_item_statistics(answers: np.ndarray, exam: str) -> None:
    """Print difficulty and item-rest correlation of each item."""
    print("  Item   Proportion correct   Item-rest r")
    for column, item in enumerate(ITEM_NUMBERS[exam]):
        print(
            f"  D.{item:<4d} {answers[:, column].mean():12.2f} "
            f"{item_rest_correlation(answers, column):18.2f}"
        )


def report_exam(students: Mapping[int, Student], exam: str, table: ResultTable) -> None:
    """Estimate, print and record the reliability of one exam."""
    answers, courses, missing = answer_matrix(students, load_item_scores(exam), exam)
    totals = answers.sum(1)
    low, high = bootstrap_interval(answers)
    print(
        f"\n{exam.upper()} EXAM: {len(answers)} students, {answers.shape[1]} items, "
        f"{missing} missing answers"
    )
    print(
        f"  KR-20 = {kr20(answers):.4f}   95% CI [{low:.3f}, {high:.3f}]   "
        f"(Cronbach's alpha = {cronbach_alpha(answers):.4f})"
    )
    average, sd = totals.mean(), totals.std(ddof=1)
    print(f"  Closed items correct: M = {average:.2f}, SD = {sd:.2f}")
    for course in COURSES:
        members = answers[courses == course]
        print(f"  {course}: n = {len(members)}, KR-20 = {kr20(members):.3f}")
    print_item_statistics(answers, exam)
    table.add(
        outcome="lots",
        exam=exam,
        comparison="all_students",
        statistics={
            "n": len(answers),
            "kr20": kr20(answers),
            "ci95_low": low,
            "ci95_high": high,
        },
    )


def main() -> None:
    """Estimate the reliability of both exams and write the results."""
    students = {student.student_id: student for student in load_students()}
    table = ResultTable("reliability_kr20")
    print("RELIABILITY OF THE 25 CLOSED ITEMS")
    for exam in EXAMS:
        report_exam(students, exam, table)
    table.write()


if __name__ == "__main__":
    main()
