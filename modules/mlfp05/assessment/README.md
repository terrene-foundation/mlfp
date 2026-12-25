# MLFP05 — End-of-Module Assessment: Deep Learning (Vision, Sequences & Deployment)

Four practical coding tasks covering the module's working skills: training a
CNN that beats a classical baseline, reading failing training runs with the
DLDiagnostics toolkit, training a recurrent forecaster that beats the naive
forecast, and shipping a trained model as an ONNX artefact. There is no
multiple choice.

The tasks state **goals, data, constraints and acceptance criteria**. They do
not give architectures or training recipes. Choosing them is part of every
task.

**Duration**: 3 hours · **Total**: 100 marks · **Open book**: documentation is
allowed; AI assistants are **not** allowed.

## Tasks

| Task | Marks | Data                                       | What it assesses                                                                                          | Spec lessons |
| ---- | ----- | ------------------------------------------ | --------------------------------------------------------------------------------------------------------- | ------------ |
| 1    | 25    | 8×8 digits (bundled with scikit-learn)     | Build and train a CNN from scratch that beats the grader's own classical baseline on grader-held mail     | 5.2          |
| 2    | 25    | none — the grader hands you live models    | Triage training runs with kailash-ml DLDiagnostics: dead neurons, gradient flow, loss trend               | 5.1–5.4      |
| 3    | 25    | synthetic load series (generator provided) | Train a recurrent forecaster that beats the naive "tomorrow = today" forecast on series you never see     | 5.3          |
| 4    | 25    | 8×8 digits (bundled)                       | Train a classifier and ship it as an ONNX artefact via OnnxBridge; parity + accuracy scored by the grader | 5.2, 5.7     |

Each task directory contains:

- `problem.md`: the scenario, the interface, the acceptance criteria and the
  rules;
- `starter.py`: data loading, the function signatures and a local runner. You
  complete it and submit it.

## No GPU required

Every task is **CPU-shaped**: tiny models, small or bundled data, few epochs,
fixed seeds. Each reference solution runs in well under a couple of minutes on
a laptop CPU, and each grader in about the same.

## How grading works

A grader runs your functions on data that you have not seen, and compares the
results with its own. It does not trust any number that your code reports
about itself. Hard-coded answers and unfinished starters score 0.

`problem.md` lists the acceptance criteria and explains how the marks are given.

The solutions and graders are for instructors only. They are in the private
repository `terrene-foundation/mlfp-instructor`.

## How to work

1. Read `task_N/problem.md` in full.
2. Implement `solve()` / `diagnose_model()` in `task_N/starter.py`. Run it —
   the runner trains your model and prints a summary on documented dev data.
3. Submit your completed `starter.py` files. Do not rename the functions or
   change their contracts.

## Rules

- Raw PyTorch (`torch.nn`) throughout — Module 5 is the deep-learning module.
- **No pretrained weights or downloads**; CPU only; fix your seeds.
- Task 2 diagnoses with the kailash-ml DLDiagnostics instruments
  (`kailash_ml.diagnostics.run_diagnostic_checkpoint`); Task 4 exports with
  the kailash-ml `OnnxBridge` (`framework="torch"`, a `sample_input` in the
  serving shape; `export` returns a result object — read `.success`).
- Graders replay: the same `--seed` reproduces the same grading run.
