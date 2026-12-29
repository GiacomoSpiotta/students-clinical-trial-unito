"""Draw Figure 2 of the paper: the design of the experiment.

Question: none; the figure describes how the 73 students were allocated to the
three arms and what each arm did.

Supports: Figure 2 (Section 3).

Input: no data file. Texts and group sizes are the constants below; the sizes are
those that exam_data.py requires when it loads the dataset.
Output: figures/Figure_2.png (300 dpi) and figures/Figure_2.pdf.

Method: positions are in pixels of the final image (1980 x 960), with the origin in
the top left corner. White background, Arial, and one colour and marker per arm:
the same as in the three-arm figures of the paper, so that a reader can recognise
an arm across figures.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from exam_data import AI_ONLY, ANALYSIS_ROOT, EXPECTED_ARM_SIZES, HYBRID, TEACHER

FIGURES_DIR = ANALYSIS_ROOT / "figures"
DPI = 300
WIDTH, HEIGHT = 1980, 960

INK, TEXT_COLOUR, LINE_COLOUR = "#111111", "#55534e", "#8a8883"
TITLE_SIZE, TEXT_SIZE = 10, 9
STYLE = {"font.family": "Arial", "pdf.fonttype": 42}

ALLOCATION_TITLE = "Random allocation"
ALLOCATION_DETAIL = "Balanced on baseline CT, gender, GPA"
FOOTER = "Identical content, time and assessment across conditions"


@dataclass(frozen=True)
class ArmBox:
    """Content and style of the box of one arm.

    Attributes:
      arm: Name of the arm.
      lines: Description of the arm, one entry per line.
      centre: Horizontal centre of the box, in pixels.
      colour: Colour of border and marker.
      marker: Matplotlib marker shown beside the title.
      marker_size: Size that makes the three shapes look equally large.
    """

    arm: str
    lines: tuple[str, ...]
    centre: int
    colour: str
    marker: str
    marker_size: float


ARM_BOXES = (
    ArmBox(
        TEACHER,
        ("Face-to-face instruction", "Lectures, no AI tools"),
        340,
        "#2a78d6",
        "o",
        6.6,
    ),
    ArmBox(
        AI_ONLY,
        ("Individual study with", "GenAI tools, no teacher", "access during session"),
        990,
        "#eb6834",
        "s",
        6.2,
    ),
    ArmBox(
        HYBRID,
        ("AI study with human", "tutor available", "for Q&A"),
        1640,
        "#1baf7a",
        "D",
        5.6,
    ),
)
HALF_BOX = 300


def draw_box(
    axes: Axes, corners: tuple[int, int, int, int], colour: str, line_width: float
) -> None:
    """Draw a white box given its left, top, right and bottom edges."""
    left, top, right, bottom = corners
    axes.add_patch(
        Rectangle(
            (left, top),
            right - left,
            bottom - top,
            facecolor="white",
            edgecolor=colour,
            linewidth=line_width,
        )
    )


def draw_text(
    axes: Axes, x: float, y: float, text: str, *, size: float, colour: str
) -> Text:
    """Write a centred text and return it."""
    return axes.text(x, y, text, fontsize=size, color=colour, ha="center", va="center")


def draw_arrow(axes: Axes, x: float, top: float, bottom: float) -> None:
    """Draw a downward arrow."""
    axes.annotate(
        "",
        (x, bottom),
        (x, top),
        arrowprops={
            "arrowstyle": "-|>,head_width=0.16,head_length=0.32",
            "color": LINE_COLOUR,
            "linewidth": 1,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )


def draw_allocation(axes: Axes) -> None:
    """Draw the randomization box and the lines that lead to the three arms."""
    draw_box(axes, (590, 30, 1390, 190), LINE_COLOUR, 1)
    draw_text(axes, 990, 82, ALLOCATION_TITLE, size=TITLE_SIZE, colour=INK)
    draw_text(axes, 990, 140, ALLOCATION_DETAIL, size=TEXT_SIZE, colour=TEXT_COLOUR)
    first, last = ARM_BOXES[0].centre, ARM_BOXES[-1].centre
    for x, y in (([990, 990], [190, 250]), ([first, last], [250, 250])):
        axes.plot(x, y, color=LINE_COLOUR, linewidth=1, solid_capstyle="butt")


def draw_arm(figure: Figure, axes: Axes, box: ArmBox) -> None:
    """Draw the box of one arm, with its arrows, marker, title and description."""
    x = box.centre
    draw_arrow(axes, x, 250, 325)
    draw_box(axes, (x - HALF_BOX, 330, x + HALF_BOX, 690), box.colour, 1.5)
    title = f"{box.arm} (n = {EXPECTED_ARM_SIZES[box.arm]})"
    label = draw_text(axes, x + 28, 400, title, size=TITLE_SIZE, colour=INK)
    # The width of the title is known only after drawing it, and the marker must
    # stay at a fixed distance from its left edge.
    figure.canvas.draw()
    extent = label.get_window_extent().transformed(axes.transData.inverted())
    axes.plot(
        extent.x0 - 38,
        400,
        marker=box.marker,
        color=box.colour,
        markeredgecolor="none",
        markersize=box.marker_size,
    )
    for index, line in enumerate(box.lines):
        draw_text(axes, x, 485 + 58 * index, line, size=TEXT_SIZE, colour=TEXT_COLOUR)
    draw_arrow(axes, x, 700, 795)


def main() -> None:
    """Draw the figure and save it as PNG and PDF."""
    # Draws to files only, so the script also runs without a display.
    plt.switch_backend("Agg")
    plt.rcParams.update(STYLE)
    FIGURES_DIR.mkdir(exist_ok=True)
    figure = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI))
    axes = figure.add_axes([0, 0, 1, 1])
    axes.set_xlim(0, WIDTH)
    axes.set_ylim(HEIGHT, 0)
    axes.axis("off")
    draw_allocation(axes)
    for box in ARM_BOXES:
        draw_arm(figure, axes, box)
    left, right = ARM_BOXES[0].centre - HALF_BOX, ARM_BOXES[-1].centre + HALF_BOX
    draw_box(axes, (left, 800, right, 920), LINE_COLOUR, 1)
    draw_text(axes, 990, 860, FOOTER, size=TEXT_SIZE, colour=TEXT_COLOUR)
    figure.savefig(FIGURES_DIR / "Figure_2.png", dpi=DPI, facecolor="white")
    # Without the creation date, two runs give identical PDF files.
    figure.savefig(
        FIGURES_DIR / "Figure_2.pdf",
        dpi=DPI,
        facecolor="white",
        metadata={"CreationDate": None},
    )
    plt.close(figure)
    print("Written: figures/Figure_2 (.png and .pdf)")


if __name__ == "__main__":
    main()
