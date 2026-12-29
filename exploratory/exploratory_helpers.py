"""Functions shared by the exploratory scripts.

They cover what the main scripts do not need: the group labels written in the
February per-item files, item scores averaged over the answered items, and one
text format for the comparison of two groups.

The scripts that import this module first add the folder ``scripts/`` to the module
search path, because the data loading and the statistics are the same functions
that the main analyses use.
"""

from collections.abc import Sequence

from exam_data import AI_ONLY, HYBRID, TEACHER, ItemScores
from lots_item_subsets import APPLICATION_ITEMS, SCENARIO_ITEMS, item_subsets
from statistics_tools import (
    BOOTSTRAP_RESAMPLES,
    bootstrap_ci,
    hedges_g,
    mean_difference,
    permutation_test,
)


def arm_from_recorded_label(label: str | None) -> str | None:
    """Translate a group label of the February per-item files.

    Those files use Italian labels in several spellings, unlike the consolidated
    dataset.

    Args:
      label: Text of the group column, or None when the cell is empty.

    Returns:
      The arm, or None when the file records no group for the student.

    Raises:
      ValueError: If the label is not recognised. Returning None would drop the
        student from the analysis without a warning.
    """
    if not label:
        return None
    text = label.strip().lower()
    # Hybrid comes first because its labels also contain "docente" (teacher).
    if "ibrido" in text or ("ia" in text and "docente" in text):
        return HYBRID
    if text.startswith("docente"):
        return TEACHER
    if text.startswith("solo"):
        return AI_ONLY
    raise ValueError(f"Unknown group label {label!r} in a per-item file")


def item_sets(exam: str) -> dict[str, list[int]]:
    """Return the item numbers of the three sets used in the exploratory scripts.

    Args:
      exam: ``immediate`` or ``delayed``.

    Returns:
      ``LOTS`` (20 recall items), ``HOTS-narrow`` (3 scenario items) and
      ``HOTS-broad`` (these plus the 2 items that ask to apply a concept).
    """
    return {
        "LOTS": item_subsets(exam)["lots_20_items"],
        "HOTS-narrow": list(SCENARIO_ITEMS[exam]),
        "HOTS-broad": sorted((*SCENARIO_ITEMS[exam], *APPLICATION_ITEMS[exam])),
    }


def mean_of_answered(scores: ItemScores, items: Sequence[int]) -> float:
    """Return the proportion correct among the answered items.

    A missing answer is left out of the average here, while the main analyses count
    it as wrong. Only one answer of one student is missing in the final sample
    (delayed exam), so the group means differ at most in the third decimal.

    Raises:
      ValueError: If the student answered none of the items.
    """
    answered = [scores[item] for item in items if scores[item] is not None]
    if not answered:
        raise ValueError("A student has no answer in a set of items")
    return sum(answered) / len(answered)


def contrast_text(
    teacher: Sequence[float],
    other: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> str:
    """Describe the difference between Teacher and another group in one line.

    Args:
      teacher: Scores of the Teacher students.
      other: Scores of the comparison group.
      resamples: Number of bootstrap resamples for the interval of g.

    Returns:
      Mean difference, Hedges' g with 95% bootstrap interval (seed 1) and Monte
      Carlo permutation p-value (20,000 relabellings, seed 0).
    """
    low, high = bootstrap_ci(teacher, other, resamples=resamples)
    note = "  (CI excludes 0)" if low > 0 or high < 0 else ""
    return (
        f"difference = {mean_difference(teacher, other):+.3f}   "
        f"g = {hedges_g(teacher, other):+.2f} [{low:+.2f},{high:+.2f}]   "
        f"p = {permutation_test(teacher, other).p:.4f}{note}"
    )
