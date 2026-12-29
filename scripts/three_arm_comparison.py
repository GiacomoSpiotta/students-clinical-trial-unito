"""Compare the three randomized arms on both exams.

Question: does the picture given by the pooled AI-exposed group also hold for the
three arms that were randomized (Teacher, AI-only, Hybrid)?

Supports: "Estimates for the three randomized conditions" in Section 4, Tables 6
and 7, Annex A.6 with Tables A10 and A11. The total score on the immediate exam is
also the examination part of Tables 2, 3, A4 and A5.

Input: data/dataset_exams.csv (n = 73: 30, 24 and 19).
Output: printed tables and results/three_arm_comparison.csv.

Method, for LOTS, HOTS and total score on each exam:
  - One-way ANOVA with omega squared. Omega squared can be negative when F < 1; a
    share of variance cannot, so negative estimates are reported as 0.
  - Pairwise comparisons with Tukey's HSD, which controls the error rate over the
    three pairs of one ANOVA (not over the six ANOVAs).
  - Hedges' g for each pair, standardized by the SD pooled over the three arms
    (the square root of the ANOVA mean squared error) instead of the two arms
    compared. In this way the three effect sizes of one outcome share the same unit
    and agree with the Tukey test, which uses the same error term.
  - 95% percentile bootstrap interval of g: 10,000 resamples within each arm, numpy
    generator with seed 1. The intervals are not adjusted for multiplicity, so an
    interval can exclude zero while the Tukey p-value is above .05.
"""

from collections.abc import Sequence
from itertools import combinations

import numpy as np
from scipy import stats

from exam_data import ARM_KEYS, ARMS, EXAMS, Student, load_students
from result_tables import ResultTable
from statistics_tools import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED

REPORTED_OUTCOMES = ("lots", "hots", "total")
PAIRS = tuple(combinations(range(len(ARMS)), 2))


def arm_scores(
    students: Sequence[Student], *, exam: str, outcome: str
) -> list[np.ndarray]:
    """Return one array of scores per arm, in the order of ``ARMS``."""
    return [
        np.array([s.scores[exam].outcome(outcome) for s in students if s.arm == arm])
        for arm in ARMS
    ]


def three_arm_hedges_g(
    arms: Sequence[np.ndarray], first: int, second: int
) -> np.ndarray:
    """Return Hedges' g of two arms on the SD pooled over all three.

    Args:
      arms: Scores per arm. Students are on the last axis; any axis before it
        (such as bootstrap resamples) is kept in the result.
      first: Index of the arm that enters with a positive sign.
      second: Index of the arm that is subtracted.
    """
    df = sum(arm.shape[-1] for arm in arms) - len(arms)
    squares = sum((arm.shape[-1] - 1) * arm.var(-1, ddof=1) for arm in arms)
    difference = arms[first].mean(-1) - arms[second].mean(-1)
    # Same small-sample correction as in the two-group analysis, written with the
    # degrees of freedom of the pooled SD (N - 3 here).
    return difference / np.sqrt(squares / df) * (1 - 3 / (4 * df - 1))


def resample_arms(arms: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Draw the bootstrap resamples of the three arms, one resample per row.

    The same resamples serve the three pairs of an outcome, because the pooled SD
    always involves all the arms.
    """
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    return [generator.choice(arm, (BOOTSTRAP_RESAMPLES, len(arm))) for arm in arms]


def omega_squared(f: float, n_students: int) -> float:
    """Return the share of variance explained by the arm, not below zero."""
    between = (len(ARMS) - 1) * (f - 1)
    return max(0.0, between / (between + n_students))


def report_anova(
    arms: Sequence[np.ndarray], outcome: str, exam: str, table: ResultTable
) -> None:
    """Print and record the descriptives and the one-way ANOVA."""
    for arm, scores in zip(ARMS, arms, strict=True):
        average, sd = scores.mean(), scores.std(ddof=1)
        print(f"  {arm:8s} n = {len(scores)}   M = {average:.4f}   SD = {sd:.4f}")
        table.add(
            outcome=outcome,
            exam=exam,
            comparison=ARM_KEYS[arm],
            statistics={"n": len(scores), "mean": average, "sd": sd},
        )
    n_students = sum(len(scores) for scores in arms)
    df1, df2 = len(arms) - 1, n_students - len(arms)
    f, p = stats.f_oneway(*arms)
    omega_sq = omega_squared(f, n_students)
    print(
        f"  ANOVA F({df1}, {df2}) = {f:.4f}, p = {p:.4f}, "
        f"omega squared = {omega_sq:.4f}"
    )
    table.add(
        outcome=outcome,
        exam=exam,
        comparison="all_arms",
        statistics={"f": f, "df1": df1, "df2": df2, "p": p, "omega_sq": omega_sq},
    )


def report_pairs(
    arms: Sequence[np.ndarray], outcome: str, exam: str, table: ResultTable
) -> None:
    """Print and record the three pairwise comparisons."""
    tukey = stats.tukey_hsd(*arms)
    resamples = resample_arms(arms)
    for first, second in PAIRS:
        g = float(three_arm_hedges_g(arms, first, second))
        low, high = np.percentile(
            three_arm_hedges_g(resamples, first, second), [2.5, 97.5]
        )
        difference = arms[first].mean() - arms[second].mean()
        p_tukey = tukey.pvalue[first, second]
        print(
            f"  {ARMS[first]:7s} - {ARMS[second]:7s}  difference = {difference:+.4f}   "
            f"Tukey p = {p_tukey:.4f}   g = {g:+.4f} [{low:+.4f}, {high:+.4f}]"
        )
        table.add(
            outcome=outcome,
            exam=exam,
            comparison=f"{ARM_KEYS[ARMS[first]]}_vs_{ARM_KEYS[ARMS[second]]}",
            statistics={
                "mean_diff": difference,
                "p_tukey": p_tukey,
                "hedges_g": g,
                "ci95_low": low,
                "ci95_high": high,
            },
        )


def print_closed_points(students: Sequence[Student]) -> None:
    """Print closed-item scores in points, the scale used for score changes."""
    print("\nCLOSED ITEMS IN POINTS (0-25), M (SD)")
    for exam in EXAMS:
        arms = arm_scores(students, exam=exam, outcome="lots_points")
        cells = "   ".join(
            f"{arm} {scores.mean():.2f} ({scores.std(ddof=1):.2f})"
            for arm, scores in zip(ARMS, arms, strict=True)
        )
        print(f"  {exam:9s}: {cells}")


def main() -> None:
    """Run the three-arm comparison and write its results."""
    students = load_students()
    table = ResultTable("three_arm_comparison")
    print("TEACHER, AI-ONLY AND HYBRID (LOTS as proportion of closed items correct)")
    for outcome in REPORTED_OUTCOMES:
        for exam in EXAMS:
            arms = arm_scores(students, exam=exam, outcome=outcome)
            print(f"\n{outcome.upper()}, {exam} exam")
            report_anova(arms, outcome, exam, table)
            report_pairs(arms, outcome, exam, table)
    print_closed_points(students)
    table.write()


if __name__ == "__main__":
    main()
