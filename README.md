# Exam analysis code

Python code for the examination analyses of the paper *A three-arm randomized
field experiment on generative AI, human instruction, and critical thinking in
management education*.

It covers the examination results of Section 4, the KR-20 coefficients of
Section 3, Tables 5 (examination row), 6, 7, A9, A10 and A11, Annex A.6 to A.8, and
Figures 2 and 5. What it does not cover is listed [below](#not-covered-here).

## Quick start

Python 3.12 is required.

```bash
python3 -m pip install -r requirements.txt
python3 run_all.py
```

`run_all.py` runs every analysis, writes the output to `results/` and
`figures/`, and then compares the results with the numbers printed in the paper.
It stops with an error if any step fails or any number differs. Add
`--exploratory` to run the additional analyses that are not in the paper.

Each script can also be run alone, from any directory:

```bash
python3 scripts/two_group_comparison.py
```

The scripts read the data from the `data/` folder of this repository. To
use another location, set the environment variable `EXAM_DATA_DIR`.

## The study in brief

Students were randomly assigned to one of three ways of studying critical
thinking, and sat two examinations: one the day after the session (23 February
2026, "immediate") and one four weeks later (24 March 2026, "delayed").

| Condition | n | Instruction |
|---|---|---|
| Teacher | 30 | Face-to-face lecture, no AI tools |
| AI-only | 24 | Individual study with generative AI tools |
| Hybrid | 19 | Study with AI tools, human tutors available |
| *AI-exposed* | *43* | *AI-only and Hybrid pooled* |

All analyses use the 73 students who completed every phase of the study. The
three-arm comparison is the randomized one. The Teacher vs AI-exposed comparison
is exploratory, because the decision to pool the two AI conditions was taken
after observing how students behaved.

## Data

**The data are not published with the code.** The `data/` folder is empty in this
repository: `.gitignore` excludes its content. To run the analyses, put the files
listed below in it. The source files contain names, e-mail
addresses, registration numbers and free-text answers, so they must be anonymised
before they are shared.

| File in `data/` | Content |
|---|---|
| `dataset_exams.csv` | One row per student (n = 73): condition, course, GPA, high school, scores on both examinations |
| `raw/voti-*_23_feb.xlsx` | Immediate examination, score on each item |
| `raw/*24 marzo 2026-valutazioni.xlsx` | Delayed examination, score on each item |
| `raw/dataset_exams.xlsx` | Source sheet from which `dataset_exams.csv` is built |

Three outcomes are computed for each examination:

| Outcome | Definition | Range |
|---|---|---|
| LOTS (lower-order thinking skills) | Proportion of the 25 closed items answered correctly | 0–1 |
| HOTS (higher-order thinking skills) | Score on the open-ended case question: mean of three blinded raters, rounded to the nearest point | 0–5 |
| Total score | Closed items (one point each) plus open question | 0–30 |

Points to know about the data:

- **Item D.26 of the delayed examination** had been left out of the recorded
  score for all 73 students. `build_dataset.py` adds it back, so both
  examinations count 25 closed items.
- **Immediate examination.** The closed-item score is the exact sum of the 25
  items. An earlier version of the data added five points to 64 of the 73
  students; that adjustment was removed at source.
- **Two students have no item-level data for the immediate examination.** Their
  total scores are known, so they are included everywhere except in the
  item-level analyses, where n = 71.
- **One answer is missing** in the item-level file of the delayed examination. It
  counts as incorrect, which agrees with the recorded score.

## How the analyses were conducted

Effect sizes are Hedges' g. A positive value favours the first group named, so in
the two-group analyses a positive g favours the Teacher condition.

### 1. Dataset check: `build_dataset.py`

Rebuilds the dataset from the source files and compares it, cell by cell, with
`dataset_exams.csv`. It writes nothing unless `--output PATH` is given.

### 2. Teacher vs AI-exposed: `two_group_comparison.py`

*Section 4; Tables 5 and A9.* Compares the total score, LOTS and HOTS at each
examination.

- **Confidence intervals:** 95% percentile bootstrap of g, 10,000 resamples drawn
  separately within each group.
- **Total score:** Welch's t-test, which does not assume equal variances.
- **LOTS and HOTS:** exact two-sided permutation test on the difference in means.
  Scores are whole points, so all possible assignments of 30 students out of 73
  can be counted. The p-value therefore has no simulation error and does not
  depend on a random seed.
- **Multiple comparisons:** the p-values are reported unadjusted, as the analysis
  is exploratory. The Benjamini–Hochberg correction over the six tests (three
  outcomes, two examinations) is reported next to them.
- **LOTS/HOTS interaction:** tests whether the difference between groups is not
  the same for the two types of question. LOTS and HOTS are standardized over the
  73 students, the difference HOTS − LOTS is computed for each student, and the
  group means of this difference are compared with 20,000 random permutations. A
  negative contrast favours the AI-exposed group on HOTS relative to LOTS.

### 3. Change between examinations: `change_between_exams.py`

*Section 4.* For each student, change = delayed − immediate. The script reports
the mean change within each group (paired t-test) and compares the change in the
total score between groups (Welch's t-test). The two examinations used different
questions that were not equated, so a change within a group is not a measure of
learning or forgetting.

### 4. Equivalence on HOTS: `equivalence_test.py`

*Section 4; Annex A.7; Figure 5.* A non-significant difference does not show that
two groups are the same. Equivalence is claimed only if the whole 90% bootstrap
interval of g falls within ±0.5, which corresponds to two one-sided tests at the
5% level. Margins of ±0.2, ±0.3 and ±0.4 are also examined. The "pooled" row uses
the mean of each student's two standardized HOTS scores. The ±0.5 margin was not
part of the original analysis plan.

### 5. Three randomized conditions: `three_arm_comparison.py`

*Section 4; Tables 6, 7, A10 and A11.* One-way ANOVA with ω², followed by
Tukey-adjusted pairwise comparisons. Here g is standardized by the standard
deviation pooled over all three conditions, consistent with the ANOVA error term.
It can therefore differ slightly from a g computed on two groups only. Negative
estimates of ω² are reported as zero.

### 6. Moderation by prior ability: `moderation_ability.py`

*Section 4; Annex A.8.* Tests whether the immediate LOTS difference depends on
prior ability, using two proxies: GPA, standardized within course, and type of
high school (*liceo* or technical institute). Both interactions are tested with
20,000 permutations. Subgroup estimates are descriptive. The GPA subgroups change
order when the median split uses raw GPA instead of GPA standardized within course,
which is why the paper does not interpret them.

### 7. Item subsets: `lots_item_subsets.py`

*Section 4.* Repeats the LOTS comparison on the 22 pure recall items, leaving out
the three closed items that ask students to interpret a text. It also reports two
robustness checks that are not in the paper: a stricter set of 20 items, and the
three excluded items alone. Finally, it checks that the item scores add up to the
recorded score of every student.

### 8. Reliability: `reliability_kr20.py`

*Section 3.* KR-20 of the 25 closed items at each examination, with a 95%
bootstrap interval obtained by resampling students.

### 9. Figures: `make_figures.py`, `make_figure_2.py`

| File | In the paper |
|---|---|
| `figures/Figure_2` | Figure 2, experimental design |
| `figures/Figure_R3` | Figure 5, equivalence test |
| `figures/Figure_R1`, `figures/Figure_R2` | Not in the current version; earlier two-group figures |

## Main results

Mean (standard deviation) for each group.

| Outcome | Examination | Teacher | AI-exposed | g [95% CI] | p | p (BH) |
|---|---|---|---|---|---|---|
| Total score (0–30) | Immediate | 22.53 (2.87) | 20.88 (2.92) | 0.56 [0.10, 1.09] | .020 | .059 |
| Total score (0–30) | Delayed | 22.37 (4.26) | 22.58 (4.23) | −0.05 [−0.52, 0.41] | .832 | .832 |
| LOTS (0–1) | Immediate | 0.84 (0.09) | 0.76 (0.10) | 0.82 [0.36, 1.38] | .001 | .006 |
| LOTS (0–1) | Delayed | 0.79 (0.15) | 0.78 (0.15) | 0.08 [−0.38, 0.55] | .729 | .832 |
| HOTS (0–5) | Immediate | 1.50 (1.28) | 1.86 (1.36) | −0.27 [−0.75, 0.17] | .284 | .426 |
| HOTS (0–5) | Delayed | 2.57 (1.22) | 3.09 (1.21) | −0.43 [−0.91, 0.02] | .083 | .166 |

- The Teacher group scored higher on the immediate examination. The advantage
  came from LOTS and was no longer detectable four weeks later.
- HOTS showed no advantage for the Teacher group at either examination, but
  equivalence could not be established either.
- After the Benjamini–Hochberg correction, the immediate LOTS difference remains
  significant and the immediate total-score difference does not.

## Verification

`paper_values.csv` lists the numbers printed in the paper. They were copied from
the manuscript, not from the output of these scripts, so the comparison is a real
test. `verify_against_paper.py` checks each one at the precision used in the paper.

Outcome of the last run (29 December 2026, Python 3.12.13):

| Check | Outcome |
|---|---|
| Numbers in the paper reproduced | 415 of 415 |
| `dataset_exams.csv` against the source files | Identical |
| Item scores against recorded scores | Equal for all 71 and 73 students |
| Results against the original scripts | Same numbers, with two intended exceptions: the exact p-values described [below](#relation-to-the-original-scripts), with their corrected values, and negative ω² estimates, now reported as zero |
| Separate recomputation with NumPy and SciPy, without using this code | Same values for the means, effect sizes, t-tests, exact tests, ANOVA and Tukey tests |
| One score changed on purpose in a copy of the data | Detected: the run stops with an error |

The 415 numbers include some that the paper prints twice, for example in Table 7
and in Table A11.

To check a new version of the manuscript, update `paper_values.csv` and run
`run_all.py` again.

**Random numbers.** All seeds are fixed, so repeated runs give identical result
files. Exact values of the simulated quantities can depend on the version of
Python and NumPy; the versions used are in `requirements.txt`.

## Folder structure

```
students-clinical-trial/
├── README.md
├── data/                     empty here: the data are personal and not published
├── requirements.txt          package versions
├── run_all.py                runs everything, then checks the results
├── paper_values.csv          numbers printed in the paper
├── scripts/
│   ├── exam_data.py          file locations, loading and validation of the data
│   ├── statistics_tools.py   statistical functions shared by all scripts
│   ├── result_tables.py      writes the result files
│   ├── verify_against_paper.py
│   └── ...                   one script per analysis, as described above
├── exploratory/              additional analyses, not in the paper
├── results/                  generated: one .csv and one .txt per analysis
└── figures/                  generated: .png and .pdf
```

The `.csv` files in `results/` have one value per row, at full precision, with the
columns `outcome`, `exam`, `comparison`, `statistic` and `value`.

## Relation to the original scripts

This repository is a commented and reorganised version of the original project
scripts, which are not included here.

| This folder | Original |
|---|---|
| `build_dataset.py` | `build_dataset_exams_csv.py` |
| `two_group_comparison.py` | `recompute_section_4_5.py`, `adjust_bh.py` |
| `equivalence_test.py`, `moderation_ability.py` | `recompute_section_4_5.py` |
| `three_arm_comparison.py` | `recompute_three_arm.py` |
| `lots_item_subsets.py` | `recompute_lots_subsets.py` |
| `reliability_kr20.py` | `compute_kr20.py` |
| `make_figures.py`, `make_figure_2.py` | same names |
| `exploratory/` | `exploratory/` |
| `change_between_exams.py` | none, see below |

What changed:

- **Shared functions.** Each statistical function now exists once instead of being
  repeated in several scripts. Definitions and random seeds are the same.
- **Exact p-values.** The original analysis script approximated the LOTS and HOTS
  p-values with 20,000 random permutations. The paper reports exact tests, so the
  exact test is used here. The immediate LOTS p-value is .001 (exact), against
  .0005 in the old output.
- **Two analyses added.** The change between examinations and the 22-item subset
  are reported in the paper, but no script in the project computed them. They were
  written for this folder.
- **Dataset check.** `build_dataset.py` compares by default, while the original
  overwrites the dataset.

The code was reorganised, commented and tested with Claude (Anthropic).

## Not covered here

This folder contains only the examination analyses listed at the top. The other
parts of the paper are the responsibility of the co-authors.

The code that drew Figures 4, 6 and 7 is not in this project. The means, effect
sizes and p-values shown in Figures 6 and 7 are those of Tables 6 and 7, which are
reproduced here.

## Exploratory analyses

The scripts in `exploratory/` were written while the paper was being prepared.
**Their results are not reported in the paper** and should not be quoted as
findings. They cover item-level comparisons of LOTS and HOTS at each examination,
the change between examinations by item type, and the interaction with type of high
school. `hots_analysis_23feb.py` is not comparable with the other results. It uses 88
students, including some who are not in the final sample of 73, and it takes the
condition from the item-level files, which do not agree with `dataset_exams.csv`
for every student.
