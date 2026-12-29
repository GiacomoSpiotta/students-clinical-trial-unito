"""Describe how scores change from the immediate to the delayed exam.

Question: when the Teacher advantage disappears after four weeks, is it because
Teacher students lose points or because AI-exposed students gain them?

Supports: the paragraph of Section 4 on the convergence of the two groups
("The convergence reflects a gain in the AI-exposed group ...").

Input: data/dataset_exams.csv (n = 73).
Output: printed tables and results/change_between_exams.csv.

Method: change = delayed minus immediate, for each student.
  - Within the Teacher and the AI-exposed group: mean change, 95% t interval and
    paired t-test, for the total score, the closed items (points, 0-25) and the
    open question (points, 0-5).
  - AI-only and Hybrid: mean change in the total score only. The two arms are
    shown to check that pooling them does not hide opposite changes; they are not
    tested separately.
  - Between groups, total score: difference in change (AI-exposed minus Teacher)
    with Welch's t-test and 95% interval. This is the test that matters for the
    comparison: one significant and one non-significant change do not by themselves
    show that the changes differ.
There are no random numbers in this script.

Caution: the two exams used different questions that were not equated. A change
in the mean can come from a difference in difficulty, so it is not a measure of
learning. Difficulty is the same for all groups, so the difference in change is
easier to interpret than the change of one group.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from scipy import stats

from exam_data import (
    AI_EXPOSED_KEY,
    AI_ONLY,
    ARM_KEYS,
    DELAYED,
    HYBRID,
    IMMEDIATE,
    TEACHER,
    Student,
    load_students,
    split_by_exposure,
)
from result_tables import ResultTable
from statistics_tools import format_p, mean, mean_difference, welch_t_test

EXAM_KEY = "change"
OUTCOME_LABELS = {
    "total": "Total score (0-30)",
    "lots_points": "Closed items (0-25 points)",
    "hots": "Open question (0-5 points)",
}


@dataclass(frozen=True)
class PairedChange:
    """Mean change within one group, with its paired t-test.

    Attributes:
      n: Number of students.
      mean: Mean change, delayed minus immediate.
      ci_low: Lower limit of the 95% t interval.
      ci_high: Upper limit of the 95% t interval.
      t: Paired t statistic.
      df: Degrees of freedom.
      p: Two-sided p-value.
    """

    n: int
    mean: float
    ci_low: float
    ci_high: float
    t: float
    df: float
    p: float


def score_change(student: Student, outcome: str) -> float:
    """Return the delayed minus the immediate score of one student."""
    delayed = student.scores[DELAYED].outcome(outcome)
    return delayed - student.scores[IMMEDIATE].outcome(outcome)


def paired_change(changes: Sequence[float]) -> PairedChange:
    """Test whether the mean change of one group is zero.

    A paired t-test is a one-sample test on the individual changes.
    """
    result = stats.ttest_1samp(changes, 0)
    interval = result.confidence_interval(0.95)
    return PairedChange(
        n=len(changes),
        mean=mean(changes),
        ci_low=float(interval.low),
        ci_high=float(interval.high),
        t=float(result.statistic),
        df=float(result.df),
        p=float(result.pvalue),
    )


def report_group_changes(students: Sequence[Student], table: ResultTable) -> None:
    """Print and record the change within the Teacher and AI-exposed groups."""
    print("CHANGE WITHIN GROUPS (DELAYED - IMMEDIATE)")
    print(f"{'Outcome':28s} {'Group':11s} {'n':>3s} {'Change [95% CI]':>23s}  Test")
    for outcome, label in OUTCOME_LABELS.items():
        groups = split_by_exposure(
            students, [score_change(student, outcome) for student in students]
        )
        for group, changes in zip(
            (ARM_KEYS[TEACHER], AI_EXPOSED_KEY), groups, strict=True
        ):
            result = paired_change(changes)
            print(
                f"{label:28s} {group:11s} {result.n:3d} {result.mean:+7.2f} "
                f"[{result.ci_low:+5.2f}, {result.ci_high:+5.2f}]  "
                f"paired t({result.df:.0f}) = {result.t:+.2f}, {format_p(result.p)}"
            )
            table.add(
                outcome=outcome,
                exam=EXAM_KEY,
                comparison=group,
                statistics={
                    "n": result.n,
                    "mean": result.mean,
                    "ci95_low": result.ci_low,
                    "ci95_high": result.ci_high,
                    "t": result.t,
                    "df": result.df,
                    "p": result.p,
                },
            )


def report_ai_arms(students: Sequence[Student], table: ResultTable) -> None:
    """Print and record the mean change in total score of the two AI arms."""
    print("\nMEAN CHANGE IN TOTAL SCORE, BY AI-SUPPORTED ARM")
    for arm in (AI_ONLY, HYBRID):
        changes = [score_change(s, "total") for s in students if s.arm == arm]
        print(f"  {arm:8s} n = {len(changes)}   {mean(changes):+.2f}")
        table.add(
            outcome="total",
            exam=EXAM_KEY,
            comparison=ARM_KEYS[arm],
            statistics={"n": len(changes), "mean": mean(changes)},
        )


def report_difference_in_change(
    students: Sequence[Student], table: ResultTable
) -> None:
    """Print and record whether the total score changed more in one group."""
    teacher, ai_exposed = split_by_exposure(
        students, [score_change(student, "total") for student in students]
    )
    # AI-exposed comes first here, unlike in the other scripts, so that the larger
    # gain reads as a positive number, as in the paper.
    welch = welch_t_test(ai_exposed, teacher)
    difference = mean_difference(ai_exposed, teacher)
    print("\nDIFFERENCE IN CHANGE, TOTAL SCORE (AI-EXPOSED - TEACHER)")
    print(
        f"  {difference:+.2f} [{welch.ci_low:.2f}, {welch.ci_high:.2f}]   "
        f"Welch t({welch.df:.1f}) = {welch.t:.2f}, {format_p(welch.p)}"
    )
    table.add(
        outcome="total",
        exam=EXAM_KEY,
        comparison="ai_exposed_minus_teacher",
        statistics={
            "mean": difference,
            "ci95_low": welch.ci_low,
            "ci95_high": welch.ci_high,
            "t": welch.t,
            "df": welch.df,
            "p": welch.p,
        },
    )


def main() -> None:
    """Run the analysis of change and write its results."""
    students = load_students()
    table = ResultTable("change_between_exams")
    report_group_changes(students, table)
    report_ai_arms(students, table)
    report_difference_in_change(students, table)
    table.write()


if __name__ == "__main__":
    main()
