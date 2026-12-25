# MLFP03 — End-of-Module Assessment: Supervised Machine Learning

Four practical coding tasks for one Singapore lender: prepare the model inputs,
choose a model, turn its scores into decisions, and review it for release.
There is no multiple choice. Each task states a goal, the data and the
acceptance criteria. How you get there is up to you.

**Duration**: 3 hours · **Total**: 100 marks · **Open book**: documentation is
allowed; AI assistants are **not** allowed.

**Data**: `data/mlfp02/sg_credit_scoring.parquet`, 100,000 loan applications.
Of these, 12.9% ended in default.

## Tasks

| Task                               | Marks | What you write                                         | Spec lessons       |
| ---------------------------------- | ----- | ------------------------------------------------------ | ------------------ |
| 1 — Application-time model inputs  | 20    | `build_model_inputs()`                                 | 3.1, 3.2           |
| 2 — Model selection you can defend | 20    | `select_and_fit()`                                     | 3.2, 3.3, 3.4, 3.7 |
| 3 — Decisions priced in dollars    | 30    | `build_decision_model()`                               | 3.2, 3.5, 3.7, 3.8 |
| 4 — The release review             | 30    | `explain()`, `fairness_report()` and `drift_alerts()` | 3.6, 3.8           |

Each task directory contains:

- `problem.md`: the scenario, the functions to write, the acceptance criteria
  and the rules;
- `starter.py`: data loading and the function signatures. You complete it and
  submit it.

## How grading works

A grader runs your functions on data that you have not seen, and compares the
results with its own. It does not trust any number that your code reports
about itself. Unfinished starters score 0. Hard-coded answers fail most checks.

`problem.md` lists the acceptance criteria and explains how the marks are given.

The solutions and graders are for instructors only. They are in the private
repository `terrene-foundation/mlfp-instructor`.

## How to work

1. Read `task_N/problem.md` in full.
2. Look at the data before you use it.
3. Write the functions in `task_N/starter.py`. Run the file to check your work:
   `uv run python modules/mlfp03/assessment/task_1/starter.py`
4. Submit your four completed `starter.py` files. Do not rename the functions
   or change what they take and return.
