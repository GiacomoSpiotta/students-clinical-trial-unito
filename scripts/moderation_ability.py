"""Explore whether prior ability moderates the effect of the condition on LOTS.

Question: does the immediate Teacher advantage in recall depend on how able the
students were before the intervention (aptitude-by-treatment interaction)?

Supports: "Moderation by prior academic ability" in Section 4 and Annex A.8.

Input: data/dataset_exams.csv (n = 73).
Output: printed tables and results/moderation_ability.csv.

Outcome: LOTS on the immediate exam (proportion of closed items correct).

Method, with two proxies of ability:
  - GPA, standardized within course so that a difference in grading between the two
    courses does not count as a difference in ability. Interaction: coefficient of
    condition x GPA in a linear model of LOTS on condition, GPA and their product.
    P-value: the condition labels are permuted 20,000 times (seed 11).
  - Secondary school (liceo or technical/vocational). Interaction: difference
    between the Teacher effects in the two school types. P-value: labels permuted
    20,000 times within each school type (seed 13).
  - Subgroups: Hedges' g with a 95% bootstrap interval (10,000 resamples, seed 1)
    and Monte Carlo permutation p-value (20,000 relabellings, seed 0). They are
    descriptive only. The split at the median of the raw GPA is a sensitivity
    check: the subgroup with the larger effect changes with the split rule, which
    is why the paper draws no conclusion from the subgroups.

Limit of the permutation tests: exchanging the condition labels also removes the
main effect of the condition, so the null hypothesis tested is "no effect at any
level of ability", which is stricter than "same effect at every level".
"""

import random
from collections.abc import Sequence

import numpy as np

from exam_data import (
    COURSES,
    IMMEDIATE,
    LICEO,
    TECHNICAL,
    Student,
    load_students,
    split_by_exposure,
)
from result_tables import ResultTable
from statistics_tools import (
    PERMUTATIONS,
    TIE_TOLERANCE,
    PermutationResult,
    bootstrap_ci,
    hedges_g,
    mean,
    permutation_test,
    standardize,
    within_strata_interaction_test,
)

GPA_SEED = 11
SCHOOL_SEED = 13


def lots_scores(students: Sequence[Student]) -> list[float]:
    """Return LOTS on the immediate exam for each student."""
    return [student.scores[IMMEDIATE].outcome("lots") for student in students]


def gpa_within_course(students: Sequence[Student]) -> list[float]:
    """Return the GPA of each student standardized within the course."""
    standardized = [0.0] * len(students)
    for course in COURSES:
        positions = [i for i, s in enumerate(students) if s.course == course]
        z_scores = standardize([students[i].gpa for i in positions])
        for position, z_score in zip(positions, z_scores, strict=True):
            standardized[position] = z_score
    return standardized


def interaction_coefficient(
    is_teacher: Sequence[bool], ability: np.ndarray, lots: np.ndarray
) -> float:
    """Return the condition x ability coefficient of an ordinary linear model.

    The model is LOTS = b0 + b1 * teacher + b2 * ability + b3 * teacher * ability,
    and the function returns b3: how much the Teacher effect grows for one more SD
    of GPA.
    """
    teacher = np.asarray(is_teacher, dtype=float)
    design = np.column_stack(
        [np.ones_like(teacher), teacher, ability, teacher * ability]
    )
    coefficients = np.linalg.lstsq(design, lots, rcond=None)[0]
    return float(coefficients[3])


def gpa_interaction_test(students: Sequence[Student]) -> PermutationResult:
    """Test the condition x GPA interaction by permuting the condition labels."""
    ability = np.array(gpa_within_course(students))
    lots = np.array(lots_scores(students))
    labels = [student.is_teacher for student in students]
    observed = interaction_coefficient(labels, ability, lots)
    generator = random.Random(GPA_SEED)
    extreme = 0
    for _ in range(PERMUTATIONS):
        generator.shuffle(labels)
        permuted = interaction_coefficient(labels, ability, lots)
        if abs(permuted) >= abs(observed) - TIE_TOLERANCE:
            extreme += 1
    return PermutationResult(observed, (extreme + 1) / (PERMUTATIONS + 1))


def school_interaction_test(students: Sequence[Student]) -> PermutationResult:
    """Test whether the Teacher effect differs between the two school types."""

    def stratum(school_type: str) -> tuple[list[bool], list[float]]:
        members = [s for s in students if s.school_type == school_type]
        return [s.is_teacher for s in members], lots_scores(members)

    return within_strata_interaction_test(
        (stratum(LICEO), stratum(TECHNICAL)), seed=SCHOOL_SEED
    )


def median_split(
    students: Sequence[Student], ability: Sequence[float]
) -> tuple[list[Student], list[Student]]:
    """Split the students at the median; the median student goes to the high half."""
    median = sorted(ability)[len(ability) // 2]
    pairs = list(zip(students, ability, strict=True))
    low = [student for student, value in pairs if value < median]
    high = [student for student, value in pairs if value >= median]
    return low, high


def report_subgroup(
    name: str, members: Sequence[Student], table: ResultTable, *, with_ci: bool
) -> None:
    """Estimate, print and record the Teacher effect in one subgroup.

    Args:
      name: Key of the subgroup in the result file.
      members: Students of the subgroup.
      table: Table that receives the results.
      with_ci: Whether to add the bootstrap interval of the effect size.
    """
    teacher, ai_exposed = split_by_exposure(members, lots_scores(members))
    statistics = {
        "n_teacher": len(teacher),
        "n_ai_exposed": len(ai_exposed),
        "hedges_g": hedges_g(teacher, ai_exposed),
        "p": permutation_test(teacher, ai_exposed).p,
    }
    interval = ""
    if with_ci:
        low, high = bootstrap_ci(teacher, ai_exposed)
        statistics |= {"ci95_low": low, "ci95_high": high}
        interval = f"[{low:+.2f},{high:+.2f}]"
    print(
        f"  {name:16s} n = {len(teacher):2d} / {len(ai_exposed):2d}   "
        f"M = {mean(teacher):.3f} / {mean(ai_exposed):.3f}   "
        f"g = {statistics['hedges_g']:+.2f} {interval:13s}  p = {statistics['p']:.4f}"
    )
    table.add(outcome="lots", exam=IMMEDIATE, comparison=name, statistics=statistics)


def report_interaction(
    name: str, label: str, result: PermutationResult, table: ResultTable
) -> None:
    """Print and record one interaction test."""
    print(f"  {label}: {result.observed:+.4f}   permutation p = {result.p:.4f}")
    table.add(
        outcome="lots",
        exam=IMMEDIATE,
        comparison=name,
        statistics={"estimate": result.observed, "p": result.p},
    )


def main() -> None:
    """Run the moderation analyses and write their results."""
    students = load_students()
    table = ResultTable("moderation_ability")
    print("MODERATION BY PRIOR ABILITY, LOTS ON THE IMMEDIATE EXAM")
    print("\nInteraction tests")
    report_interaction(
        "gpa_interaction",
        "Condition x GPA (per SD within course)     ",
        gpa_interaction_test(students),
        table,
    )
    report_interaction(
        "school_interaction",
        "Teacher effect in liceo - technical schools",
        school_interaction_test(students),
        table,
    )
    print("\nSubgroups, descriptive only (Teacher / AI-exposed)")
    splits = {
        "gpa": gpa_within_course(students),
        "gpa_raw": [student.gpa for student in students],
    }
    for name, ability in splits.items():
        low, high = median_split(students, ability)
        report_subgroup(f"{name}_low", low, table, with_ci=True)
        report_subgroup(f"{name}_high", high, table, with_ci=True)
    for school_type in (LICEO, TECHNICAL):
        members = [s for s in students if s.school_type == school_type]
        report_subgroup(f"school_{school_type}", members, table, with_ci=False)
    print("  gpa: GPA standardized within course; gpa_raw: GPA as recorded.")
    print("  If the half with the larger effect changes with the split rule, the")
    print("  subgroups do not identify a moderation effect.")
    table.write()


if __name__ == "__main__":
    main()
