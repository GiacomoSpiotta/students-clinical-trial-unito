"""Statistical functions shared by the analysis scripts.

Conventions:
  - Differences are first group minus second group. The scripts pass Teacher first,
    so a positive value favours Teacher; the only exception, the difference in
    change in change_between_exams.py, says so.
  - Hedges' g is Cohen's d with the small-sample correction 1 - 3 / (4N - 9).
  - Confidence intervals of g are percentile bootstrap intervals.
  - Random numbers come from ``random.Random(seed)``. The draws are consumed in a
    fixed order (first group, then second group), so results are reproducible
    only if the students are passed in the order of the source file.
"""

import math
import random
from collections.abc import Callable, Sequence
from typing import NamedTuple, TypeVar

from scipy import stats

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 1
PERMUTATIONS = 20_000
PERMUTATION_SEED = 0

# Two permutations with the same difference can differ in the last decimal digits
# because of floating-point summation. Without this tolerance some ties with the
# observed difference would not be counted and p would be too small.
TIE_TOLERANCE = 1e-12

Row = TypeVar("Row")


class Description(NamedTuple):
    """Sample size, mean and sample standard deviation (n - 1) of a group."""

    n: int
    mean: float
    sd: float


class PermutationResult(NamedTuple):
    """Observed statistic and two-sided p-value of a permutation test."""

    observed: float
    p: float


class WelchResult(NamedTuple):
    """Result of Welch's t-test, with the 95% interval of the mean difference."""

    t: float
    df: float
    p: float
    ci_low: float
    ci_high: float


def mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean."""
    return sum(values) / len(values)


def describe(values: Sequence[float]) -> Description:
    """Return sample size, mean and sample standard deviation.

    Raises:
      ValueError: If there are fewer than two values.
    """
    n = len(values)
    if n < 2:
        raise ValueError(f"At least two values are needed, got {n}")
    average = sum(values) / n
    variance = sum((value - average) ** 2 for value in values) / (n - 1)
    return Description(n, average, math.sqrt(variance))


def standardize(values: Sequence[float]) -> list[float]:
    """Return z-scores based on the mean and SD of the values themselves.

    Raises:
      ValueError: If all values are equal.
    """
    _, average, sd = describe(values)
    if sd == 0:
        raise ValueError("Values without variation cannot be standardized")
    return [(value - average) / sd for value in values]


def cohens_d(first: Sequence[float], second: Sequence[float]) -> float:
    """Return the mean difference in units of the pooled two-group SD.

    Returns:
      Cohen's d, or NaN when neither group has any variation. This can happen in
      a bootstrap resample of a small group, never in the observed data.
    """
    n1, mean1, sd1 = describe(first)
    n2, mean2, sd2 = describe(second)
    pooled_sd = math.sqrt(((n1 - 1) * sd1**2 + (n2 - 1) * sd2**2) / (n1 + n2 - 2))
    return (mean1 - mean2) / pooled_sd if pooled_sd else math.nan


def hedges_g(first: Sequence[float], second: Sequence[float]) -> float:
    """Return Hedges' g of the first group minus the second.

    The correction matters here because the subgroups have as few as 12 students;
    without it Cohen's d overestimates the effect.
    """
    correction = 1 - 3 / (4 * (len(first) + len(second)) - 9)
    return cohens_d(first, second) * correction


def bootstrap_ci(
    *groups: Sequence[float],
    statistic: Callable[..., float] = hedges_g,
    level: float = 0.95,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Return a percentile bootstrap confidence interval.

    Students are resampled with replacement within each group, so every resample
    keeps the group sizes of the experiment.

    Args:
      *groups: Values of each group, in the order expected by the statistic.
      statistic: Function of the resampled groups.
      level: Confidence level.
      resamples: Number of bootstrap resamples.
      seed: Seed of the random generator.
    """
    generator = random.Random(seed)
    estimates = []
    for _ in range(resamples):
        drawn = [
            [group[generator.randrange(len(group))] for _ in group] for group in groups
        ]
        estimate = statistic(*drawn)
        # A resample without variation has no defined effect size.
        if not math.isnan(estimate):
            estimates.append(estimate)
    estimates.sort()
    # int() cuts the decimals. At the 90% level, floating point makes the lower
    # position 499.99..., so the limit is the 500th smallest value instead of the
    # 501st. The rule is kept because the published intervals were computed with it;
    # the effect is far below the two decimals reported.
    tail = (1 - level) / 2
    low = estimates[int(tail * len(estimates))]
    high = estimates[int((1 - tail) * len(estimates))]
    return low, high


def mean_difference(first: Sequence[float], second: Sequence[float]) -> float:
    """Return the mean of the first group minus the mean of the second."""
    return mean(first) - mean(second)


def gap_difference(
    first: Sequence[tuple[float, float]], second: Sequence[tuple[float, float]]
) -> float:
    """Return how much the gap between two scores differs between two groups.

    This is the interaction contrast of a 2 x 2 design with the group as
    between-subjects factor and the type of score as within-subjects factor.

    Args:
      first: Pairs (HOTS, LOTS) of the students of the first group.
      second: Pairs (HOTS, LOTS) of the students of the second group.

    Returns:
      Mean HOTS minus mean LOTS in the first group, minus the same gap in the
      second group.
    """

    def gap(group: Sequence[tuple[float, float]]) -> float:
        return mean([hots for hots, _ in group]) - mean([lots for _, lots in group])

    return gap(first) - gap(second)


def permutation_test(
    first: Sequence[Row],
    second: Sequence[Row],
    *,
    statistic: Callable[[Sequence[Row], Sequence[Row]], float] = mean_difference,
    permutations: int = PERMUTATIONS,
    seed: int = PERMUTATION_SEED,
) -> PermutationResult:
    """Run a two-sided Monte Carlo permutation test between two groups.

    Group labels are exchanged at random. The p-value includes the observed
    labelling, (count + 1) / (permutations + 1), so it can never be zero.

    Args:
      first: One entry per student of the first group. An entry can be a score or
        a tuple of scores, as long as the statistic can read it.
      second: Same for the second group.
      statistic: Function of the two relabelled groups.
      permutations: Number of random relabellings.
      seed: Seed of the random generator.
    """
    observed = statistic(first, second)
    pool = [*first, *second]
    size = len(first)
    generator = random.Random(seed)
    extreme = 0
    for _ in range(permutations):
        # Each shuffle starts from the previous one: the sequence of relabellings,
        # and so the p-value, is fixed by the seed and by the initial order.
        generator.shuffle(pool)
        if abs(statistic(pool[:size], pool[size:])) >= abs(observed) - TIE_TOLERANCE:
            extreme += 1
    return PermutationResult(observed, (extreme + 1) / (permutations + 1))


def _count_subset_sums(scores: Sequence[int], size: int) -> dict[int, int]:
    """Count how many groups of the given size have each possible sum."""
    # ways[k][s] is the number of groups of k students whose scores sum to s.
    ways: list[dict[int, int]] = [{} for _ in range(size + 1)]
    ways[0][0] = 1
    for score in scores:
        # Going from large to small groups uses every student at most once.
        for k in range(size - 1, -1, -1):
            for total, count in ways[k].items():
                key = total + score
                ways[k + 1][key] = ways[k + 1].get(key, 0) + count
    return ways[size]


def exact_permutation_p(first: Sequence[float], second: Sequence[float]) -> float:
    """Return the exact two-sided permutation p-value of a mean difference.

    All relabellings are counted (about 10^20 for 30 vs 43 students) instead of
    sampled. This is possible because the scores are whole numbers: many
    relabellings share the same sum, and dynamic programming counts them together.
    The result does not depend on a seed, and integer arithmetic makes ties exact.

    Args:
      first: Whole-number scores of the first group.
      second: Whole-number scores of the second group.

    Raises:
      ValueError: If a score is not a whole number.
    """
    if any(score != int(score) for score in (*first, *second)):
        raise ValueError("The exact test needs whole-number scores")
    scores = [int(score) for score in (*first, *second)]
    n1, n2, grand_total = len(first), len(second), sum(scores)

    def distance(first_sum: int) -> int:
        """Absolute mean difference, multiplied by n1 * n2 to stay an integer."""
        return abs(first_sum * n2 - (grand_total - first_sum) * n1)

    observed = distance(sum(scores[:n1]))
    counts = _count_subset_sums(scores, n1)
    extreme = sum(n for total, n in counts.items() if distance(total) >= observed)
    return extreme / math.comb(n1 + n2, n1)


def within_strata_interaction_test(
    strata: tuple[
        tuple[Sequence[bool], Sequence[float]], tuple[Sequence[bool], Sequence[float]]
    ],
    *,
    seed: int,
    permutations: int = PERMUTATIONS,
) -> PermutationResult:
    """Test whether the treatment effect differs between two strata.

    The statistic is the Teacher minus AI-exposed difference in the first stratum
    minus the same difference in the second. Labels are permuted inside each
    stratum, which keeps the stratum effect and all cell sizes fixed.

    Args:
      strata: For each stratum, whether each student is in the Teacher group, and
        the score of each student.
      seed: Seed of the random generator.
      permutations: Number of random relabellings.
    """

    def effect(is_teacher: Sequence[bool], scores: Sequence[float]) -> float:
        teacher = [s for t, s in zip(is_teacher, scores, strict=True) if t]
        ai_exposed = [s for t, s in zip(is_teacher, scores, strict=True) if not t]
        return mean_difference(teacher, ai_exposed)

    observed = effect(*strata[0]) - effect(*strata[1])
    generator = random.Random(seed)
    extreme = 0
    for _ in range(permutations):
        effects = []
        for is_teacher, scores in strata:
            shuffled = list(is_teacher)
            generator.shuffle(shuffled)
            effects.append(effect(shuffled, scores))
        if abs(effects[0] - effects[1]) >= abs(observed) - TIE_TOLERANCE:
            extreme += 1
    return PermutationResult(observed, (extreme + 1) / (permutations + 1))


def welch_t_test(first: Sequence[float], second: Sequence[float]) -> WelchResult:
    """Compare two means without assuming equal variances."""
    result = stats.ttest_ind(first, second, equal_var=False)
    interval = result.confidence_interval(0.95)
    return WelchResult(
        t=float(result.statistic),
        df=float(result.df),
        p=float(result.pvalue),
        ci_low=float(interval.low),
        ci_high=float(interval.high),
    )


def format_p(p: float) -> str:
    """Return a p-value for printed tables, never as a misleading 0.000."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Return p-values adjusted for the false discovery rate, in input order."""
    return [float(p) for p in stats.false_discovery_control(p_values, method="bh")]
