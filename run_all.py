"""Run every step of the exam analysis and save the printed output.

Usage, from any folder:

    python3 run_all.py                 main analyses, figures and verification
    python3 run_all.py --exploratory   the exploratory scripts as well

The steps do not depend on each other (each one reads the data folder and writes its
own files), so they run in parallel, at most four at a time. The text printed by
each script is saved in results/<script>.txt; numbers and figures are written by the
scripts themselves in results/<script>.csv and figures/.

When all steps have finished, scripts/verify_against_paper.py compares the results
with the values printed in the paper. It is skipped, with a message, if missing.

The exit code is 0 only if every step succeeded. If a step fails, its output is
shown and the verification does not run, because the results would be incomplete.
"""

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
MAX_WORKERS = 4

MAIN_STEPS = (
    "scripts/build_dataset.py",
    "scripts/two_group_comparison.py",
    "scripts/change_between_exams.py",
    "scripts/equivalence_test.py",
    "scripts/moderation_ability.py",
    "scripts/three_arm_comparison.py",
    "scripts/lots_item_subsets.py",
    "scripts/reliability_kr20.py",
    "scripts/make_figures.py",
    "scripts/make_figure_2.py",
)
EXPLORATORY_STEPS = (
    "exploratory/figure_R1_stats.py",
    "exploratory/hots_open_23feb.py",
    "exploratory/aptitude_treatment_feb.py",
    "exploratory/hots_analysis_23feb.py",
    "exploratory/hots_analysis_24mar.py",
    "exploratory/feb_vs_mar_pattern.py",
)
VERIFICATION_STEP = "scripts/verify_against_paper.py"


def run_step(step: str) -> bool:
    """Run one script and save what it prints.

    Args:
      step: Path of the script, relative to this folder.

    Returns:
      Whether the script finished with exit code 0.
    """
    environment = os.environ | {
        "PYTHONDONTWRITEBYTECODE": "1",
        # Same encoding of the saved text on every operating system.
        "PYTHONUTF8": "1",
    }
    process = subprocess.run(
        [sys.executable, str(ROOT / step)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
        check=False,
    )
    output_path = RESULTS_DIR / f"{Path(step).stem}.txt"
    output_path.write_text(process.stdout, encoding="utf-8")
    succeeded = process.returncode == 0
    message = f"{'ok    ' if succeeded else 'FAILED'}  {step}"
    # Warnings go to the screen and not to the saved results, which must be the same
    # on every computer.
    if process.stderr:
        message += f"\n{process.stderr.rstrip()}"
    if not succeeded:
        message += f"\nExit code {process.returncode}. Output:\n{process.stdout}"
    print(message, flush=True)
    return succeeded


def run_in_parallel(steps: Sequence[str]) -> list[str]:
    """Run independent steps in parallel.

    Returns:
      The steps that failed.
    """
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        succeeded = list(executor.map(run_step, steps))
    return [step for step, ok in zip(steps, succeeded, strict=True) if not ok]


def verify_results() -> bool:
    """Compare the results with the paper and show the report.

    Returns:
      False if the verification found a problem, True if it passed or is missing.
    """
    if not (ROOT / VERIFICATION_STEP).exists():
        print(f"skipped {VERIFICATION_STEP}: the file does not exist")
        return True
    succeeded = run_step(VERIFICATION_STEP)
    if succeeded:
        report = RESULTS_DIR / f"{Path(VERIFICATION_STEP).stem}.txt"
        print(report.read_text(encoding="utf-8").rstrip())
    return succeeded


def remove_metadata_files() -> None:
    """Delete the "._name" files that macOS adds beside the generated files.

    macOS creates them on disks without a Mac file system to store extended
    attributes. They contain no results.
    """
    for folder in (RESULTS_DIR, FIGURES_DIR):
        for path in folder.glob("._*"):
            path.unlink(missing_ok=True)


def main() -> int:
    """Run the steps chosen on the command line.

    Returns:
      0 if everything succeeded, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--exploratory",
        action="store_true",
        help="also run the exploratory scripts, which are not used in the paper",
    )
    arguments = parser.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)
    steps = MAIN_STEPS + (EXPLORATORY_STEPS if arguments.exploratory else ())
    failed = run_in_parallel(steps)
    if failed:
        print(f"\nStopped: {len(failed)} of {len(steps)} steps failed: {failed}")
        return 1
    verified = verify_results()
    remove_metadata_files()
    if not verified:
        print("\nThe results do not match the paper. See the report above.")
        return 1
    print(f"\nAll {len(steps)} steps completed. Output in results/ and figures/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
