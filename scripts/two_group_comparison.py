"""Compare Teacher with the pooled AI-exposed group on both exams.

Question: after the intervention, and four weeks later, do students taught by a
teacher score differently from students who worked with AI? Is the difference in
recall (LOTS, closed items) or in higher-order reasoning (HOTS, open question)?

Supports: the two-group results of Section 4 ("Recall, retention and higher-order
reasoning over four weeks"), the examination rows of Tables 5 and A9, Annex A.5,
A.6 and the interaction contrast of A.7, and the Benjamini-Hochberg values in the
analytic strategy of Section 4.

Input: data/dataset_exams.csv (n = 73: Teacher 30, AI-exposed 43).
Output: printed tables and results/two_group_comparison.csv.

Method:
  - Effect size: Hedges' g with a 95% percentile bootstrap interval (10,000
    resamples, seed 1).
  - Total score: Welch's t-test.
  - LOTS and HOTS: exact two-sided permutation test. The scores are bounded, take
    few different values and are not normal (many zeros in the open question), so
    a test that needs no distribution is preferred. The Monte Carlo version
    (20,000 relabellings, seed 0) is printed next to it as a check.
  - Interaction contrast: difference between standardized HOTS and standardized
    LOTS for each student, compared between groups with 20,000 permutations
    (seed 3). Negative values favour the AI-exposed group on HOTS relative to LOTS.
  - Benjamini-Hochberg adjustment over the six tests above (three outcomes, two
    exams). The paper reports unadjusted p-values and gives the adjusted ones as a
    sensitivity check.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from exam_data import (
    AI_EXPOSED_KEY,
    ARM_KEYS,
    EXAMS,
    OUTCOMES,
    TEACHER,
    Student,
    load_students,
    split_by_exposure,
    two_group_scores,
)
from result_tables import ResultTable
from statistics_tools import (
    Description,
    PermutationResult,
    WelchResult,
    benjamini_hochberg,
    bootstrap_ci,
    describe,
    exact_permutation_p,
    gap_difference,
    hedges_g,
    permutation_test,
    standardize,
    welch_t_test,
)

COMPARISON = "teacher_vs_ai_exposed"
INTERACTION_SEED = 3
OUTCOME_LABELS = {
    "total": "Total score (0-30)",
    "lots": "LOTS (proportion correct)",
    "hots": "HOTS (0-5)",
}


@dataclass(frozen=True)
class GroupComparison:
    """Teacher versus AI-exposed on one outcome of one exam.

    Attributes:
      outcome: ``total``, ``lots`` or ``hots``.
      exam: ``immediate`` or ``delayed``.
      teacher: Sample size, mean and SD of the Teacher group.
      ai_exposed: Sample size, mean and SD of the AI-exposed group.
      hedges_g: Effect size; positive values favour Teacher.
      ci: 95% bootstrap interval of the effect size.
      p: Unadjusted two-sided p-value (Welch for the total, exact permutation
        test for LOTS and HOTS).
      welch: Welch's test, only for the total score.
      monte_carlo_p: Approximate permutation p-value, only for LOTS and HOTS.
    """

    outcome: str
    exam: str
    teacher: Description
    ai_exposed: Description
    hedges_g: float
    ci: tuple[float, float]
    p: float
    welch: WelchResult | None = None
    monte_carlo_p: float | None = None


def compare_groups(
    students: Sequence[Student], *, exam: str, outcome: str
) -> GroupComparison:
    """Estimate and test the difference between the two groups on one outcome."""
    teacher, ai_exposed = two_group_scores(students, exam=exam, outcome=outcome)
    welch, monte_carlo_p = None, None
    if outcome == "total":
        welch = welch_t_test(teacher, ai_exposed)
        p = welch.p
    else:
        # The exact test counts whole numbers, so LOTS enters as items correct
        # instead of the proportion. The scale does not change the p-value.
        points = "lots_points" if outcome == "lots" else outcome
        p = exact_permutation_p(*two_group_scores(students, exam=exam, outcome=points))
        monte_carlo_p = permutation_test(teacher, ai_exposed).p
    return GroupComparison(
        outcome=outcome,
        exam=exam,
        teacher=describe(teacher),
        ai_exposed=describe(ai_exposed),
        hedges_g=hedges_g(teacher, ai_exposed),
        ci=bootstrap_ci(teacher, ai_exposed),
        p=p,
        welch=welch,
        monte_carlo_p=monte_carlo_p,
    )


def interaction_contrast(students: Sequence[Student], exam: str) -> PermutationResult:
    """Test whether the group difference is the same for LOTS and HOTS.

    The two outcomes have different scales. They are standardized on the whole
    sample, not within groups: within-group standardization would remove the very
    difference between groups that the contrast measures.
    """
    lots = standardize([student.scores[exam].closed for student in students])
    hots = standardize([student.scores[exam].open_question for student in students])
    pairs = list(zip(hots, lots, strict=True))
    teacher, ai_exposed = split_by_exposure(students, pairs)
    return permutation_test(
        teacher, ai_exposed, statistic=gap_difference, seed=INTERACTION_SEED
    )


def print_comparisons(comparisons: Sequence[GroupComparison]) -> None:
    """Print means, effect sizes and unadjusted tests."""
    print("TEACHER (n = 30) VERSUS AI-EXPOSED (n = 43)")
    print(
        f"{'Outcome':26s} {'Exam':9s} {'Teacher M (SD)':>15s} {'AI-exposed':>13s} "
        f"{'g [95% CI]':>22s} {'p':>7s}  Test"
    )
    for row in comparisons:
        if row.welch is not None:
            test = f"Welch t({row.welch.df:.1f}) = {row.welch.t:+.2f}"
        else:
            test = f"exact permutation (Monte Carlo p = {row.monte_carlo_p:.4f})"
        print(
            f"{OUTCOME_LABELS[row.outcome]:26s} {row.exam:9s} "
            f"{row.teacher.mean:8.2f} ({row.teacher.sd:4.2f}) "
            f"{row.ai_exposed.mean:6.2f} ({row.ai_exposed.sd:4.2f}) "
            f"{row.hedges_g:+7.2f} [{row.ci[0]:+5.2f},{row.ci[1]:+5.2f}] "
            f"{row.p:7.4f}  {test}"
        )


def print_adjusted(
    comparisons: Sequence[GroupComparison], adjusted: Sequence[float]
) -> None:
    """Print unadjusted and Benjamini-Hochberg p-values."""
    print("\nBENJAMINI-HOCHBERG ADJUSTMENT ACROSS THE SIX TESTS")
    for row, p_adjusted in zip(comparisons, adjusted, strict=True):
        print(
            f"{OUTCOME_LABELS[row.outcome]:26s} {row.exam:9s} "
            f"p = {row.p:.4f}   adjusted p = {p_adjusted:.4f}"
        )


def record_comparison(
    table: ResultTable, row: GroupComparison, p_adjusted: float
) -> None:
    """Add one comparison to the result table."""
    groups = {ARM_KEYS[TEACHER]: row.teacher, AI_EXPOSED_KEY: row.ai_exposed}
    for group, description in groups.items():
        table.add(
            outcome=row.outcome,
            exam=row.exam,
            comparison=group,
            statistics=description._asdict(),
        )
    statistics = {
        "hedges_g": row.hedges_g,
        "ci95_low": row.ci[0],
        "ci95_high": row.ci[1],
        "p": row.p,
        "p_bh": p_adjusted,
    }
    if row.welch is not None:
        statistics |= {"t": row.welch.t, "df": row.welch.df}
    table.add(
        outcome=row.outcome,
        exam=row.exam,
        comparison=COMPARISON,
        statistics=statistics,
    )


def report_interactions(students: Sequence[Student], table: ResultTable) -> None:
    """Estimate, print and record the interaction contrast of each exam."""
    print("\nINTERACTION CONTRAST: (HOTS - LOTS), TEACHER - AI-EXPOSED, IN SD UNITS")
    for exam in EXAMS:
        result = interaction_contrast(students, exam)
        favoured = "AI-exposed" if result.observed < 0 else "Teacher"
        print(
            f"  {exam:9s}: {result.observed:+.3f} SD   permutation p = "
            f"{result.p:.4f}   (HOTS relative to LOTS favours {favoured})"
        )
        table.add(
            outcome="interaction",
            exam=exam,
            comparison=COMPARISON,
            statistics={"contrast": result.observed, "p": result.p},
        )


def main() -> None:
    """Run the two-group comparison and write its results."""
    students = load_students()
    comparisons = [
        compare_groups(students, exam=exam, outcome=outcome)
        for outcome in OUTCOMES
        for exam in EXAMS
    ]
    adjusted = benjamini_hochberg([row.p for row in comparisons])
    print_comparisons(comparisons)
    print_adjusted(comparisons, adjusted)
    table = ResultTable("two_group_comparison")
    for row, p_adjusted in zip(comparisons, adjusted, strict=True):
        record_comparison(table, row, p_adjusted)
    report_interactions(students, table)
    table.write()


if __name__ == "__main__":
    main()
