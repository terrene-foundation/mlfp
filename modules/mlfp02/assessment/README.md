# MLFP02 — End-of-Module Assessment: Statistics for Machine Learning

Five coding tasks on the module's real datasets: the four-arm e-commerce
experiment log, HDB resale transactions, the Singapore credit-scoring book,
and simulated policy panels. There is no multiple choice and no
fill-in-the-blank. Each task states a business goal, the data, the
constraints and the acceptance criteria. How you get there is up to you.

**Duration**: 3 hours · **Total**: 100 marks · **Open book** (documentation allowed; AI assistants **not** allowed).

## Tasks

| Task                                          | Marks | Data                                              | Learning outcomes assessed                                                                                                                                                                         | Kailash                                         |
| --------------------------------------------- | ----- | ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| 1 — Bayesian updating & likelihood estimation | 20    | `experiment_data.parquet`, order values           | 2.1 Bayes, Beta-Binomial posterior, P(B > A); choosing a distribution by AIC · 2.2 MLE (Gamma, LogNormal), MAP with stated priors                                                                  | —                                               |
| 2 — Experiment read-out                       | 25    | `experiment_data.parquet`                         | 2.3 bootstrap CI, permutation test, Bonferroni vs BH · 2.4 SRM against the **designed** 40/35/15/10 split, power / sample size, ship decision gated by SRM · 2.7 CUPED with a pre-period covariate | `ExperimentTracker`                             |
| 3 — Regression, ANOVA & logistic inference    | 25    | `hdb_resale.parquet`, `sg_credit_scoring.parquet` | 2.5 OLS with dummy coding, t/F inference, interaction test, out-of-time prediction, data validation · 2.6 one-way ANOVA + Tukey HSD, logistic MLE, odds ratios per SD, Wald comparison of effects  | —                                               |
| 4 — Difference-in-differences                 | 15    | simulated policy panels                           | 2.7 ATT, robust SE, parallel-trends test, placebo test, credibility verdict                                                                                                                        | —                                               |
| 5 — Point-in-time features                    | 15    | `hdb_resale.parquet`                              | 2.8 trailing-window features, no look-ahead, FeatureStore materialise / as-of retrieval / serving                                                                                                  | `FeatureStore`, `FeatureSchema`, `FeatureGroup` |

Each `task_N/` directory gives students:

- `problem.md` — scenario, function contracts, acceptance criteria, rules;
- `starter.py` — data loading and the function signatures to implement.

## How grading works

A grader runs your functions on data that you have not seen, and compares the
results with its own. It does not trust any number that your code reports
about itself. Unfinished starters score 0. Hard-coded answers fail most checks.

`problem.md` lists the acceptance criteria. Marks = task marks × checks passed ÷
all checks.

The solutions and graders are for instructors only. They are in the private
repository `terrene-foundation/mlfp-instructor`.

## Rules for students

- Polars for data handling (no pandas); numpy / scipy for the mathematics.
  Task 3 bans `statsmodels` / scikit-learn models — you implement the fits.
- Load data through `shared.MLFPDataLoader` (works locally and on Colab).
- Your functions must compute everything from their arguments: the grader
  never passes the same data twice.
