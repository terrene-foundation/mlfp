# MLFP04 — End-of-Module Assessment: Unsupervised ML and the Bridge to Neural Networks

Five coding tasks covering all eight Module 4 lessons. There is no multiple
choice and no fill-in-the-blank. Each task states a business goal, the data,
the constraints and the acceptance criteria. How you get there is up to you:
choosing features and scaling, choosing K, choosing and combining detectors,
cleaning text and deciding what makes a topic good are part of the work.

**Duration**: 3 hours · **Total**: 100 marks · **Open book** (documentation allowed; AI assistants **not** allowed).

## Tasks

| Task                                             | Marks | Data                                                              | Learning outcomes assessed                                                                                                                                     | Kailash                                                       |
| ------------------------------------------------ | ----- | ----------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| 1 — Customer segments and mixture models         | 20    | loyalty CRM exports (simulated, planted personas)                 | 4.1 feature and scaling decisions, choosing K, recovering and profiling segments, naming the at-risk segment · 4.2 EM from scratch, local optima, convergence  | `ClusteringEngine`                                            |
| 2 — Reduction, embeddings and anomaly screening  | 20    | `mlfp02/sg_credit_scoring.parquet` (real) with anomalies added    | 4.3 PCA variance and loadings on a common scale, neighbour-preserving 2-D maps · 4.4 three anomaly kinds, combining detectors                                  | `DimReductionEngine`, `AnomalyDetectionEngine`                |
| 3 — Baskets and recommendations                  | 20    | till exports and rating histories (simulated, messy)              | 4.5 itemsets, support / confidence / lift, complete rule sets · 4.7 matrix factorisation vs bias baseline, personalised ranking, re-ratings, new users         | —                                                             |
| 4 — Topics from news text                        | 15    | `mlfp05/ag_news.parquet` (real, raw text)                         | 4.6 text cleaning, topic models, coherent  and distinct keywords that describe their documents                                                                 | `DimReductionEngine`                                          |
| 5 — From discovered segments to a neural network | 25    | subscription customers (simulated, planted segments)              | 4.8 forward / backward pass, stable cross-entropy, training a network · integration: unsupervised features feeding a supervised network (the module's project) | `ClusteringEngine` / `DimReductionEngine`, `SklearnTrainable` |

Each `task_N/` directory gives students:

- `problem.md` — scenario, function contracts, acceptance criteria, rules;
- `starter.py` — data loading and the function signatures to implement;
- a development data file where the task uses simulated data
  (`dev_customers.parquet`, `dev_baskets.parquet` + `dev_ratings.parquet`,
  `dev_churn.parquet`).

## How grading works

A grader runs your functions on data that you have not seen, and compares the
results with its own. It does not trust any number that your code reports
about itself. Unfinished starters score 0. Hard-coded answers fail most checks.

`problem.md` lists the acceptance criteria. Marks = task marks × checks passed ÷
all checks. Some checks count only when others pass; `problem.md` names them.

The solutions and graders are for instructors only. They are in the private
repository `terrene-foundation/mlfp-instructor`.

## Rules for students

- Polars for data handling (no pandas); numpy / scipy for the mathematics.
- Use the Kailash engine each task names; Task 1's EM and Task 5's
  backpropagation are your own numpy code.
- Load course data through `shared.MLFPDataLoader`.
- Your functions must compute everything from their arguments: the grader
  never passes the same data twice.
