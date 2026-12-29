"""Draw Figures R1, R2 and R3 from the consolidated dataset.

Question: how large are the differences between Teacher and AI-exposed students,
seen beside the spread of the individual scores and the uncertainty of the estimates?

Figure R3 is Figure 5 of the paper: the equivalence test on HOTS. It shows Hedges'
g (Teacher minus AI-exposed) with 90% bootstrap intervals for the immediate exam,
the delayed exam and the two pooled, against the +-0.5 SD equivalence band.

Figures R1 and R2 are earlier versions that compare Teacher with the pooled
AI-exposed group. They are NOT in the current paper, which shows the three arms
separately; they are kept because they illustrate the two-group results:
  - R1: total score on each exam, one line per student plus the group mean.
  - R2: LOTS on each exam, one point per student, group mean with 95% bootstrap
    interval, Hedges' g and exact permutation p-value (unadjusted).

Input: data/dataset_exams.csv (n = 73).
Output: figures/Figure_R1, Figure_R2 and Figure_R3, as .png (300 dpi) and .pdf, and
a printed summary of the numbers drawn.

Method: the estimates come from the functions used for the tables (seed 1 for the
bootstrap), so figures and tables cannot disagree. The horizontal scatter of the
points in R2 is random only in appearance: seeds 100 and 101.

The font is Helvetica Neue. Where it is not installed, matplotlib prints a warning
and uses its default font; the numbers do not change.
"""

import random
from collections.abc import Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from equivalence_test import (
    MAIN_MARGIN,
    POOLED,
    EquivalenceEstimate,
    estimate_equivalence,
)
from exam_data import (
    ANALYSIS_ROOT,
    DELAYED,
    EXAMS,
    IMMEDIATE,
    Student,
    load_students,
    two_group_scores,
)
from statistics_tools import bootstrap_ci, exact_permutation_p, hedges_g, mean

FIGURES_DIR = ANALYSIS_ROOT / "figures"

# Two colours that remain distinct with the common forms of colour blindness.
TEACHER_COLOUR = "#2a78d6"
AI_COLOUR = "#eb6834"
INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED = "#8a8985"
GRID = "#e4e3df"
BAND_EDGE = "#cfcec9"
SURFACE = "#ffffff"
TRACE = "#b9b8b3"

STYLE = {
    "font.family": "Helvetica Neue",
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": GRID,
    "axes.labelcolor": SECONDARY_INK,
    "xtick.color": SECONDARY_INK,
    "ytick.color": SECONDARY_INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
}

GROUP_NAMES = ("Teacher", "AI")
GROUP_COLOURS = (TEACHER_COLOUR, AI_COLOUR)
JITTER_SEED = 100
JITTER_WIDTH = 0.30
SPECIFICATION_LABELS = {
    IMMEDIATE: "February\n(immediate)",
    DELAYED: "March\n(delayed)",
    POOLED: "Pooled\n(z, Feb + Mar)",
}


def with_minus_sign(text: str) -> str:
    """Replace hyphens with the typographic minus sign used in the figures."""
    return text.replace("-", "\N{MINUS SIGN}")


def save_figure(figure: Figure, name: str) -> None:
    """Save a figure as PNG and PDF and close it."""
    figure.savefig(FIGURES_DIR / f"{name}.png", dpi=300)
    # Without the creation date, two runs give identical PDF files.
    figure.savefig(FIGURES_DIR / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(figure)


def prepare_panel(axes: Axes) -> None:
    """Keep only a light horizontal grid behind the data."""
    axes.set_axisbelow(True)
    axes.yaxis.grid(True, color=GRID, linewidth=0.8)
    axes.xaxis.grid(False)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.tick_params(length=0)


def draw_total_panel(
    axes: Axes, name: str, colour: str, immediate: list[float], delayed: list[float]
) -> None:
    """Draw the total scores of one group: individual lines and group mean."""
    prepare_panel(axes)
    for pair in zip(immediate, delayed, strict=True):
        axes.plot(
            [0, 1],
            pair,
            color=TRACE,
            linewidth=0.7,
            alpha=0.55,
            zorder=1,
            solid_capstyle="round",
        )
    for position, scores in enumerate((immediate, delayed)):
        axes.scatter(
            [position] * len(scores),
            scores,
            s=14,
            facecolor=TRACE,
            edgecolor=SURFACE,
            linewidth=0.5,
            alpha=0.75,
            zorder=2,
        )
    draw_group_means(axes, colour, mean(immediate), mean(delayed))
    axes.set_title(
        f"{name}  (n = {len(immediate)})",
        fontsize=12,
        fontweight="bold",
        color=INK,
        pad=12,
    )
    axes.set_xticks([0, 1])
    axes.set_xticklabels(["February\n(immediate)", "March\n(delayed)"], fontsize=10)
    axes.set_xlim(-0.32, 1.32)


def draw_group_means(axes: Axes, colour: str, immediate: float, delayed: float) -> None:
    """Draw the line of the group means and write the two values beside it."""
    means = [immediate, delayed]
    axes.plot(
        [0, 1], means, color=colour, linewidth=2.4, zorder=4, solid_capstyle="round"
    )
    axes.scatter(
        [0, 1], means, s=95, facecolor=colour, edgecolor=SURFACE, linewidth=2, zorder=5
    )
    for position, offset, side in ((0, -12, "right"), (1, 12, "left")):
        axes.annotate(
            f"{means[position]:.2f}",
            (position, means[position]),
            textcoords="offset points",
            xytext=(offset, 0),
            ha=side,
            va="center",
            fontsize=11,
            fontweight="bold",
            color=colour,
        )


def draw_figure_r1(students: Sequence[Student]) -> None:
    """Draw the total score on the two exams for the two groups."""
    scores = {
        exam: two_group_scores(students, exam=exam, outcome="total") for exam in EXAMS
    }
    everyone = [
        score for groups in scores.values() for group in groups for score in group
    ]
    figure, panels = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    figure.subplots_adjust(
        left=0.085, right=0.985, top=0.905, bottom=0.13, wspace=0.075
    )
    print("Figure R1, mean total score (0-30):")
    for index, axes in enumerate(panels):
        immediate, delayed = scores[IMMEDIATE][index], scores[DELAYED][index]
        name = GROUP_NAMES[index]
        draw_total_panel(axes, name, GROUP_COLOURS[index], immediate, delayed)
        axes.set_ylim(min(everyone) - 1.5, max(everyone) + 1.5)
        print(
            f"  {name:8s} n = {len(immediate)}   immediate {mean(immediate):.2f}"
            f"   delayed {mean(delayed):.2f}"
        )
    panels[0].set_ylabel("Total exam score (closed + open, 0–30)", fontsize=10)
    save_figure(figure, "Figure_R1")


def draw_students(
    axes: Axes, position: int, colour: str, scores: Sequence[float]
) -> None:
    """Draw one point per student, spread sideways so that points do not overlap."""
    # A fixed seed keeps the points in the same place at every run.
    generator = random.Random(JITTER_SEED + position)
    x = [position + (generator.random() - 0.5) * JITTER_WIDTH for _ in scores]
    axes.scatter(
        x,
        scores,
        s=26,
        facecolor=colour,
        edgecolor=SURFACE,
        linewidth=0.6,
        alpha=0.38,
        zorder=2,
    )


def draw_mean_with_interval(
    axes: Axes, position: int, colour: str, scores: Sequence[float]
) -> None:
    """Draw the group mean, its 95% bootstrap interval and its value."""
    average = mean(scores)
    axes.plot(
        [position, position],
        bootstrap_ci(scores, statistic=mean),
        color=colour,
        linewidth=2.6,
        zorder=4,
        solid_capstyle="round",
    )
    axes.scatter(
        [position],
        [average],
        s=150,
        facecolor=colour,
        edgecolor=SURFACE,
        linewidth=2.4,
        zorder=5,
    )
    axes.annotate(
        f"{average:.2f}",
        (position, average),
        textcoords="offset points",
        xytext=(20, 0),
        ha="left",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=colour,
    )


def draw_mean_gap(axes: Axes, teacher_mean: float, ai_mean: float, label: str) -> None:
    """Draw the distance between the two means, with the effect written above it.

    The text has a fixed position above the higher mean. When the two means almost
    coincide the vertical segment disappears and nothing overlaps.
    """
    centre = 0.5
    for level in (teacher_mean, ai_mean):
        axes.plot(
            [centre - 0.085, centre + 0.085],
            [level, level],
            color=MUTED,
            linewidth=0.9,
            zorder=3,
        )
    axes.plot(
        [centre, centre],
        [ai_mean, teacher_mean],
        color=MUTED,
        linewidth=1.4,
        zorder=3,
        solid_capstyle="butt",
    )
    axes.annotate(
        with_minus_sign(label),
        (centre, max(teacher_mean, ai_mean) + 0.035),
        ha="center",
        va="bottom",
        fontsize=10,
        color=SECONDARY_INK,
        zorder=6,
    )


def draw_lots_panel(axes: Axes, students: Sequence[Student], exam: str) -> None:
    """Draw LOTS of the two groups on one exam and print the values."""
    prepare_panel(axes)
    groups = two_group_scores(students, exam=exam, outcome="lots")
    for position, scores in enumerate(groups):
        draw_students(axes, position, GROUP_COLOURS[position], scores)
        draw_mean_with_interval(axes, position, GROUP_COLOURS[position], scores)
    teacher_mean, ai_mean = (mean(scores) for scores in groups)
    g = hedges_g(*groups)
    # The exact test needs whole numbers: items correct, not the proportion.
    p = exact_permutation_p(
        *two_group_scores(students, exam=exam, outcome="lots_points")
    )
    # Three decimals, as in the paper: .0005 is the smallest value that rounds to .001.
    p_text = "p < .001" if p < 0.0005 else f"p = {p:.3f}".replace("0.", ".")
    draw_mean_gap(axes, teacher_mean, ai_mean, f"g = {g:+.2f}\n{p_text}")
    title = SPECIFICATION_LABELS[exam].replace("\n", "  ")
    axes.set_title(title, fontsize=12, fontweight="bold", color=INK, pad=12)
    axes.set_xticks([0, 1])
    axes.set_xticklabels(
        [
            f"{name}\n(n = {len(scores)})"
            for name, scores in zip(GROUP_NAMES, groups, strict=True)
        ],
        fontsize=10.5,
    )
    axes.set_xlim(-0.55, 1.62)
    axes.set_ylim(0.38, 1.045)
    print(
        f"  {exam:9s} Teacher {teacher_mean:.3f}   AI-exposed {ai_mean:.3f}   "
        f"g = {g:+.2f}   exact p = {p:.4f}"
    )


def draw_figure_r2(students: Sequence[Student]) -> None:
    """Draw LOTS on the two exams for the two groups."""
    figure, panels = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    figure.subplots_adjust(
        left=0.095, right=0.985, top=0.905, bottom=0.12, wspace=0.075
    )
    print("Figure R2, LOTS (proportion of closed items correct):")
    for axes, exam in zip(panels, EXAMS, strict=True):
        draw_lots_panel(axes, students, exam)
    panels[0].set_ylabel("LOTS: proportion of closed items correct", fontsize=10)
    save_figure(figure, "Figure_R2")


def draw_equivalence_band(axes: Axes, top: float) -> None:
    """Draw the equivalence region, the zero line and the direction labels."""
    axes.axvspan(
        -MAIN_MARGIN, MAIN_MARGIN, color=GRID, alpha=0.55, zorder=0, linewidth=0
    )
    axes.axvline(0, color=MUTED, linewidth=1, zorder=1)
    for edge in (-MAIN_MARGIN, MAIN_MARGIN):
        axes.axvline(
            edge, color=BAND_EDGE, linewidth=1, linestyle=(0, (4, 3)), zorder=1
        )
    note = {"va": "center", "fontsize": 9, "color": MUTED}
    axes.annotate("±0.5 SD equivalence band", (0, -0.5), ha="center", **note)
    # The direction labels are outside the band: inside it the difference counts as
    # negligible, so it favours nobody.
    axes.annotate(
        "favours AI", (-MAIN_MARGIN - 0.03, top), ha="right", style="italic", **note
    )
    axes.annotate(
        "favours Teacher", (MAIN_MARGIN + 0.03, top), ha="left", style="italic", **note
    )


def draw_estimate(axes: Axes, height: int, row: EquivalenceEstimate) -> None:
    """Draw one effect size with its interval and write the values on the right."""
    axes.plot(
        [row.ci_low, row.ci_high],
        [height, height],
        color=TEACHER_COLOUR,
        linewidth=2.4,
        zorder=3,
        solid_capstyle="round",
    )
    axes.scatter(
        [row.hedges_g],
        [height],
        s=110,
        facecolor=TEACHER_COLOUR,
        edgecolor=SURFACE,
        linewidth=2,
        zorder=4,
    )
    text = f"g = {row.hedges_g:+.2f}   [{row.ci_low:+.2f}, {row.ci_high:+.2f}]"
    # Placed at the edge of the axes, not beside the bar, so that the text can never
    # cover an interval.
    axes.annotate(
        with_minus_sign(text),
        (1.0, height),
        xycoords=("axes fraction", "data"),
        textcoords="offset points",
        xytext=(16, 0),
        ha="left",
        va="center",
        fontsize=9.5,
        color=SECONDARY_INK,
        annotation_clip=False,
    )


def draw_figure_r3(students: Sequence[Student]) -> None:
    """Draw the equivalence test on HOTS (Figure 5 of the paper)."""
    estimates = estimate_equivalence(students)
    heights = list(range(len(estimates)))[::-1]
    figure, axes = plt.subplots(figsize=(10, 3.4))
    figure.subplots_adjust(left=0.185, right=0.775, top=0.915, bottom=0.185)
    draw_equivalence_band(axes, top=len(estimates) - 0.5)
    print("Figure R3 (Figure 5 of the paper), HOTS, g [90% CI]:")
    for height, row in zip(heights, estimates, strict=True):
        draw_estimate(axes, height, row)
        answer = "yes" if row.is_within(MAIN_MARGIN) else "no"
        print(
            f"  {row.specification:9s} g = {row.hedges_g:+.2f}  "
            f"[{row.ci_low:+.2f}, {row.ci_high:+.2f}]   equivalent: {answer}"
        )
    axes.set_yticks(heights)
    axes.set_yticklabels(
        [SPECIFICATION_LABELS[row.specification] for row in estimates],
        fontsize=10.5,
        color=INK,
    )
    axes.set_ylim(-0.65, len(estimates) - 0.35)
    axes.set_xlim(-1.12, 1.12)
    axes.set_xticks([tick / 5 for tick in range(-5, 6)])
    axes.set_xlabel("Hedges’ g  (Teacher − AI), 90% CI", fontsize=10.5)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.tick_params(length=0)
    save_figure(figure, "Figure_R3")


def main() -> None:
    """Draw the three figures."""
    # Draws to files only, so the script also runs without a display.
    plt.switch_backend("Agg")
    plt.rcParams.update(STYLE)
    FIGURES_DIR.mkdir(exist_ok=True)
    students = load_students()
    draw_figure_r1(students)
    draw_figure_r2(students)
    draw_figure_r3(students)
    print("\nWritten: figures/Figure_R1, Figure_R2, Figure_R3 (.png and .pdf)")


if __name__ == "__main__":
    main()
