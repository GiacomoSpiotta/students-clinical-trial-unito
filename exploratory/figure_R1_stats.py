"""Describe the total scores shown in Figure R1.

Question: which means, standard deviations and effect sizes belong to the two-group
figure of the total score?

Status: exploratory, used to check a figure caption. The same comparison, with
intervals, is in scripts/two_group_comparison.py, which is the reference.

Input: data/dataset_exams.csv (n = 73).
Output: printed only.
Method: Welch's t-test, Cohen's d and Hedges' g for Teacher minus AI-exposed. No
random numbers.
"""

import sys
from pathlib import Path

# The shared modules are in the neighbouring folder, which is not a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from exam_data import EXAMS, load_students, two_group_scores
from statistics_tools import cohens_d, describe, hedges_g, welch_t_test


def main() -> None:
    """Print the statistics of the total score for both exams."""
    students = load_students()
    print("TOTAL SCORE (0-30), TEACHER VERSUS AI-EXPOSED")
    for exam in EXAMS:
        groups = two_group_scores(students, exam=exam, outcome="total")
        print(f"\n{exam.capitalize()} exam")
        for name, scores in zip(("Teacher", "AI-exposed"), groups, strict=True):
            n, average, sd = describe(scores)
            print(f"  {name:10s} n = {n}   M = {average:.2f}   SD = {sd:.2f}")
        welch = welch_t_test(*groups)
        print(
            f"  Welch t({welch.df:.1f}) = {welch.t:.2f}   p = {welch.p:.4f}   "
            f"Cohen's d = {cohens_d(*groups):.2f}   Hedges' g = {hedges_g(*groups):.2f}"
        )


if __name__ == "__main__":
    main()
