"""Load and validate the exam data that every analysis script uses.

Design of the experiment: three randomized arms (Teacher n = 30, AI-only n = 24,
Hybrid n = 19, 73 students in total). "AI-exposed" is AI-only plus Hybrid
(n = 43). All students sat two exams: 23 February ("immediate", the day after
the intervention) and 24 March ("delayed", four weeks later). Each exam has 25
closed items worth one point (LOTS) and one open question worth 0-5 points
(HOTS), so the total score goes from 0 to 30.

Sources, all in the data folder:
  - ``dataset_exams.csv``: one row per student, the source of all main analyses.
  - ``raw/*.xlsx``: the answers to the single closed items.

The data folder is ``data/``, next to ``scripts/``. Set the environment variable
``EXAM_DATA_DIR`` to read it from another place.

The data are personal. Registration numbers are used only to join the files:
they are kept out of printed output, results and error messages.
"""

import csv
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import openpyxl

ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR_VARIABLE = "EXAM_DATA_DIR"

TEACHER = "Teacher"
AI_ONLY = "AI-only"
HYBRID = "Hybrid"
ARMS = (TEACHER, AI_ONLY, HYBRID)
EXPECTED_ARM_SIZES = {TEACHER: 30, AI_ONLY: 24, HYBRID: 19}
COURSES = ("Economics", "Governance")

# Names of the arms and of the pooled group in the result files.
ARM_KEYS = {TEACHER: "teacher", AI_ONLY: "ai_only", HYBRID: "hybrid"}
AI_EXPOSED_KEY = "ai_exposed"

IMMEDIATE = "immediate"
DELAYED = "delayed"
EXAMS = (IMMEDIATE, DELAYED)
OUTCOMES = ("total", "lots", "hots")

CLOSED_ITEM_COUNT = 25
OPEN_QUESTION_MAXIMUM = 5

# Upper-secondary school types: "liceo" is the academic track, "technical"
# groups the technical and the vocational institutes.
LICEO = "liceo"
TECHNICAL = "technical"

STUDENT_ID_COLUMN = "registration_number"
# "close" and "closed" are both spelled as in the source file.
CLOSED_COLUMNS = {
    IMMEDIATE: "voto_close_question_23_feb",
    DELAYED: "voto_closed_question_24_mar",
}
OPEN_COLUMNS = {
    IMMEDIATE: "voto_open_question_23_feb",
    DELAYED: "voto_open_question_24_mar",
}
TOTAL_COLUMNS = {
    IMMEDIATE: "voto_finale_23_feb",
    DELAYED: "voto_finale_24_mar",
}

# The order of the files matters: it sets the order of the students, and the
# seeded resampling in the item-level analyses depends on that order.
ITEM_FILES = {
    IMMEDIATE: (
        "voti-economics-ricalcolato_23_feb.xlsx",
        "voti-governance-ricalcolato_23_feb.xlsx",
    ),
    DELAYED: (
        "Economics and business management  Esame-24 marzo 2026-valutazioni.xlsx",
        "GOVERNANCE E DISRUPTIVE TECHNOLOGIES  Esame -24 marzo 2026-valutazioni.xlsx",
    ),
}
# Columns "D. n" of the closed items. In March D.1 is an unscored placeholder, so
# question n of that exam is in column D.(n + 1).
ITEM_NUMBERS = {IMMEDIATE: range(1, 26), DELAYED: range(2, 27)}
ITEM_STUDENT_ID_COLUMN = "Matricola"
ITEM_GROUP_COLUMN = "Gruppo"

MISSING_MARKERS = ("", "-", "NA")

ItemScores = dict[int, float | None]
Value = TypeVar("Value")


@dataclass(frozen=True)
class ExamScore:
    """The result of one student in one exam.

    Attributes:
      closed: Number of closed items answered correctly (0-25).
      open_question: Points given to the open question (0-5).
    """

    closed: int
    open_question: int

    def outcome(self, name: str) -> float:
        """Return one outcome on the scale used in the paper.

        Args:
          name: ``total`` (0-30), ``lots`` (proportion of closed items correct,
            0-1), ``lots_points`` (closed items correct, 0-25) or ``hots`` (open
            question, 0-5).

        Raises:
          ValueError: If the outcome is unknown.
        """
        values = {
            "total": self.closed + self.open_question,
            "lots": self.closed / CLOSED_ITEM_COUNT,
            "lots_points": self.closed,
            "hots": self.open_question,
        }
        if name not in values:
            raise ValueError(f"Unknown outcome {name!r}")
        return values[name]


@dataclass(frozen=True)
class Student:
    """One student of the final sample.

    Attributes:
      student_id: Registration number, hidden from the representation so that it
        cannot end up in a printed object or in a traceback.
      arm: One of ``ARMS``.
      gpa: Grade point average before the intervention.
      school_type: ``LICEO`` or ``TECHNICAL``.
      course: One of ``COURSES``.
      scores: Result of each exam, by exam name.
    """

    student_id: int = field(repr=False)
    arm: str
    gpa: float
    school_type: str
    course: str
    scores: Mapping[str, ExamScore]

    @property
    def is_teacher(self) -> bool:
        """Whether the student was in the Teacher arm (otherwise AI-exposed)."""
        return self.arm == TEACHER


@dataclass(frozen=True)
class ItemRecord:
    """The closed-item answers of one student, as stored in a per-item file.

    Attributes:
      student_id: Registration number, hidden from the representation.
      recorded_group: Group label written in the per-item file, or None when the
        file has no label for the student.
      scores: 1 (correct), 0 (wrong) or None (no recorded answer), by item number.
    """

    student_id: int = field(repr=False)
    recorded_group: str | None
    scores: ItemScores


def data_directory() -> Path:
    """Return the data folder, from ``EXAM_DATA_DIR`` or the default."""
    override = os.environ.get(DATA_DIR_VARIABLE)
    return Path(override).expanduser() if override else ANALYSIS_ROOT / "data"


def dataset_path() -> Path:
    """Return the path of the consolidated dataset."""
    return data_directory() / "dataset_exams.csv"


def raw_directory() -> Path:
    """Return the folder of the raw spreadsheets."""
    return data_directory() / "raw"


def parse_number(value: object, *, where: str) -> float | None:
    """Convert a cell to a number, accepting the Italian decimal comma.

    Args:
      value: Cell content.
      where: Description of the cell for the error message. The content itself is
        not reported, because it could be personal data.

    Returns:
      The number, or None for an empty cell or a missing-value marker.

    Raises:
      ValueError: If the cell contains text that is not a number.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text in MISSING_MARKERS:
        return None
    try:
        return float(text.replace(",", "."))
    except ValueError:
        raise ValueError(f"Cell that is not a number in {where}") from None


def required_integer(row: Mapping[str, str], column: str, *, maximum: int) -> int:
    """Read a score that must be a whole number from 0 to a maximum.

    Raises:
      ValueError: If the score is missing, not whole or out of range.
    """
    number = parse_number(row[column], where=f"column {column!r}")
    if number is None:
        raise ValueError(f"Missing value in column {column!r}")
    if not number.is_integer() or not 0 <= number <= maximum:
        raise ValueError(f"Impossible value {number} in column {column!r}")
    return int(number)


def classify_school(description: str) -> str:
    """Return the school type for the free-text name of the secondary school.

    Raises:
      ValueError: If the text matches neither type.
    """
    text = description.strip().lower()
    if "liceo" in text:
        return LICEO
    if "tecnic" in text or "professional" in text:
        return TECHNICAL
    raise ValueError("Unknown type of secondary school in column 'high_school'")


def _read_exam_score(row: Mapping[str, str], exam: str) -> ExamScore:
    """Read one exam and check that the recorded total is the sum of its parts."""
    score = ExamScore(
        closed=required_integer(row, CLOSED_COLUMNS[exam], maximum=CLOSED_ITEM_COUNT),
        open_question=required_integer(
            row, OPEN_COLUMNS[exam], maximum=OPEN_QUESTION_MAXIMUM
        ),
    )
    recorded_total = required_integer(
        row,
        TOTAL_COLUMNS[exam],
        maximum=CLOSED_ITEM_COUNT + OPEN_QUESTION_MAXIMUM,
    )
    if score.outcome("total") != recorded_total:
        raise ValueError(f"Recorded total of the {exam} exam is not closed + open")
    return score


def _read_student(row: Mapping[str, str]) -> Student:
    """Build one validated student from a row of the consolidated dataset."""
    student_id = parse_number(row[STUDENT_ID_COLUMN], where="the identifier column")
    gpa = parse_number(row["GPA"], where="column 'GPA'")
    if student_id is None or gpa is None:
        raise ValueError("Missing identifier or GPA in the consolidated dataset")
    arm, course = row["group"].strip(), row["course"].strip()
    if arm not in ARMS:
        raise ValueError(f"Unknown group label {arm!r}; expected one of {ARMS}")
    if course not in COURSES:
        raise ValueError(f"Unknown course {course!r}; expected one of {COURSES}")
    return Student(
        student_id=int(student_id),
        arm=arm,
        gpa=gpa,
        school_type=classify_school(row["high_school"]),
        course=course,
        scores={exam: _read_exam_score(row, exam) for exam in EXAMS},
    )


def load_students() -> list[Student]:
    """Load the final sample from the consolidated dataset.

    Returns:
      The 73 students in the order of the file. Keep this order: the seeded
      bootstrap and permutation tests depend on it.

    Raises:
      ValueError: If a value is missing or impossible, a label is unknown, a
        student is repeated or the arms do not have 30, 24 and 19 students.
    """
    with open(dataset_path(), encoding="utf-8-sig", newline="") as file:
        students = [_read_student(row) for row in csv.DictReader(file)]
    if len({student.student_id for student in students}) != len(students):
        raise ValueError("The consolidated dataset contains a repeated student")
    arm_sizes = dict(Counter(student.arm for student in students))
    if arm_sizes != EXPECTED_ARM_SIZES:
        raise ValueError(f"Arm sizes {arm_sizes}, expected {EXPECTED_ARM_SIZES}")
    return students


def split_by_exposure(
    students: Sequence[Student], values: Sequence[Value]
) -> tuple[list[Value], list[Value]]:
    """Split one value per student into the Teacher and the AI-exposed group.

    Args:
      students: Students the values belong to.
      values: One value per student, in the same order as the students.

    Returns:
      Teacher values and AI-exposed values, both in the original order.
    """
    pairs = list(zip(students, values, strict=True))
    teacher = [value for student, value in pairs if student.is_teacher]
    ai_exposed = [value for student, value in pairs if not student.is_teacher]
    return teacher, ai_exposed


def two_group_scores(
    students: Sequence[Student], *, exam: str, outcome: str
) -> tuple[list[float], list[float]]:
    """Return one outcome of one exam for Teacher and AI-exposed students."""
    return split_by_exposure(
        students, [student.scores[exam].outcome(outcome) for student in students]
    )


def _item_columns(header: Sequence[str], exam: str) -> dict[int, int]:
    """Map each closed item to its column index in a per-item sheet."""
    columns = {}
    for index, name in enumerate(header):
        match = re.match(r"D\.\s*(\d+)", name)
        if match and int(match[1]) in ITEM_NUMBERS[exam]:
            columns[int(match[1])] = index
    if len(columns) != CLOSED_ITEM_COUNT:
        raise ValueError(
            f"Found {len(columns)} closed items in a file of the {exam} exam, "
            f"expected {CLOSED_ITEM_COUNT}"
        )
    return columns


def _read_item_row(
    row: Sequence[object], header: Sequence[str], columns: Mapping[int, int]
) -> ItemRecord | None:
    """Read one row of a per-item sheet; None if it is not a student who sat."""
    student_id = parse_number(
        row[header.index(ITEM_STUDENT_ID_COLUMN)], where="the identifier column"
    )
    # The March exports end with a row of class averages, which has no identifier.
    if student_id is None:
        return None
    scores = {
        item: parse_number(row[index], where=f"item D.{item}")
        for item, index in columns.items()
    }
    if all(score is None for score in scores.values()):
        return None
    if not set(scores.values()) <= {0.0, 1.0, None}:
        raise ValueError("Closed item with a score other than 0 or 1")
    label = None
    if ITEM_GROUP_COLUMN in header:
        label = row[header.index(ITEM_GROUP_COLUMN)]
    return ItemRecord(
        student_id=int(student_id),
        recorded_group=None if label is None else str(label).strip(),
        scores=scores,
    )


def read_item_file(file_name: str, exam: str) -> list[ItemRecord]:
    """Read the closed items of one course from a per-item spreadsheet.

    The files also contain students outside the final sample, for example those
    who did not sit the delayed exam; the caller decides whom to keep.

    Args:
      file_name: Name of a file in the raw data folder.
      exam: Exam the file belongs to.

    Returns:
      One record per student who sat the exam, in the order of the file.

    Raises:
      ValueError: If items are missing from the file or a score is not 0 or 1.
    """
    workbook = openpyxl.load_workbook(raw_directory() / file_name, data_only=True)
    rows = list(workbook.worksheets[0].iter_rows(values_only=True))
    header = [str(name or "").strip() for name in rows[0]]
    columns = _item_columns(header, exam)
    records = (_read_item_row(row, header, columns) for row in rows[1:])
    return [record for record in records if record is not None]


def load_item_scores(exam: str) -> dict[int, ItemScores]:
    """Load the closed items of one exam for both courses.

    Returns:
      Item scores by registration number, Economics first and then Governance,
      each in the order of its file. Students outside the final sample are
      included.

    Raises:
      ValueError: If a student appears twice.
    """
    scores: dict[int, ItemScores] = {}
    for file_name in ITEM_FILES[exam]:
        for record in read_item_file(file_name, exam):
            if record.student_id in scores:
                raise ValueError(f"Repeated student in the files of the {exam} exam")
            scores[record.student_id] = record.scores
    return scores
