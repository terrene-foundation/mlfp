# MLFP Module 3 — Supervised Machine Learning

**From Feature Engineering to Production Deployment**

A textbook for self-study. This module builds the complete supervised ML pipeline — from raw data to a monitored, calibrated, explainable model in production. It assumes you have completed Module 1 (Python foundations and polars) and Module 2 (statistics, probability, and linear regression).

---

## Prerequisites and Notation

This textbook assumes you have completed MLFP Modules 1 and 2. Specifically:

- **From Module 1**: Python basics, polars dataframes, numpy arrays, reading CSV and parquet files, and environment setup with `load_dotenv`.
- **From Module 2**: Descriptive statistics (mean, variance, standard deviation), probability distributions (Gaussian, Bernoulli, Poisson), Bayesian thinking (prior, likelihood, posterior), linear regression including OLS and gradient descent, and hypothesis testing basics.

**Notation** used throughout:

- `x` is an input vector (features), `x_i` is the i-th observation, `x_j` is the j-th feature.
- `y` is a target scalar, `y_hat` is a model prediction.
- `X` is an input matrix `(n, p)` where `n` is samples and `p` is features.
- `beta` is a coefficient vector for linear models.
- `f(x)` is the true (unknown) function; `y_hat(x)` is the model's approximation.
- `E[.]` denotes expectation, `Var(.)` variance.
- `log` without a base means natural log unless noted; `log_2` is explicit base 2.
- Lowercase `p` is a predicted probability; `p_t` is the probability of the true class.
- Greek letters for parameters: `alpha`, `beta`, `gamma`, `lambda`, `theta`.

Code blocks use Python 3.13 syntax and the versions the course environment installs (`uv sync`): polars 1.4x, scikit-learn 1.9, LightGBM 4.6, XGBoost 3.x, CatBoost 1.2, shap 0.52, kailash 2.44 and kailash-ml 2.2. Run them from the repository root so `from shared import MLFPDataLoader` resolves.

**About the data.** Every dataset in this module — the credit-scoring table, the ICU tables, the e-commerce churn table and the HDB resale table — is **synthetic**: a program made it up to look like Singapore data. Numbers you compute describe that synthetic data, not real Singapore markets or hospitals. Stories that open a lesson are illustrative composites unless a source is cited; their figures are there to make a point, not to report a real event.

## How to Read This Textbook

Each lesson follows the same rhythm:

1. **Why This Matters** — an ML deployment story (an illustrative composite) that motivates the lesson.
2. **Core Concepts** — intuition first, then definitions, then worked examples.
3. **Mathematical Foundations** — the derivations that matter. Skip on first read if you want the operational story; return for mastery.
4. **Kailash Engine** — which Kailash engine implements the concept and how to call it.
5. **Worked Example** — a full code walkthrough on the same dataset the lesson's exercise uses (ICU admissions, synthetic sine data, e-commerce churn, or Singapore credit scoring).
6. **Try It Yourself** — three exercises of increasing difficulty.
7. **Cross-References** — pointers back to earlier modules and forward to later ones.
8. **Reflection** — four questions to test your understanding.

You will find that Module 3 is long because the pipeline is long. Every lesson is a node in a graph that ends with a deployed model. Do not skip nodes.

---

## What You Will Build

By the end of Module 3, you will have built a complete, production-ready ML system for (synthetic) Singapore credit default prediction. Along the way you will:

- Engineer point-in-time features from multi-table ICU records, and screen the credit data for a planted leak column (`future_default_indicator`) that a careless pipeline would happily train on.
- Train, tune, and calibrate a gradient-boosted model. On the leak-free credit data expect an ROC-AUC of roughly 0.78–0.80 and an average precision of roughly 0.37–0.38 on a 12.9% default rate — about three times what a random ranking achieves. (With the leak column left in, the same model reports an AUC above 0.99: a number that should make you suspicious, not proud.)
- Compare five model families (linear, SVM, KNN, Naive Bayes, trees) and three boosting libraries (XGBoost, LightGBM, CatBoost) against one another with a consistent evaluation protocol.
- Explain individual and global predictions using SHAP with the four-axiom Shapley foundation.
- Measure fairness across protected attributes using disparate impact, equalized odds, and calibration parity, and document trade-offs via the impossibility theorem.
- Orchestrate the entire pipeline as a reproducible Kailash workflow with Bayesian hyperparameter search and model registry lifecycle.
- Persist evaluation results and predictions to a database via DataFlow.
- Monitor deployed models for input and prediction drift using PSI and KS tests.
- Generate a 9-section Mitchell et al. model card.
- Produce conformal prediction sets with a 90% coverage guarantee — a marginal guarantee (averaged over applicants) that holds only while new data stay exchangeable with the calibration data.

This is the complete production ML stack. You will not just read about it — you will build it.

## Table of Contents

- [Lesson 3.1 — Feature Engineering, ML Pipeline, and Feature Selection](#lesson-31)
- [Lesson 3.2 — Bias-Variance, Regularisation, and Cross-Validation](#lesson-32)
- [Lesson 3.3 — The Complete Supervised Model Zoo](#lesson-33)
- [Lesson 3.4 — Gradient Boosting Deep Dive](#lesson-34)
- [Lesson 3.5 — Model Evaluation, Imbalance, and Calibration](#lesson-35)
- [Lesson 3.6 — Interpretability and Fairness](#lesson-36)
- [Lesson 3.7 — Workflow Orchestration, Model Registry, and Hyperparameter Search](#lesson-37)
- [Lesson 3.8 — Production Pipeline — DataFlow, Drift, and Deployment](#lesson-38)

---

<a id="lesson-31"></a>

# Lesson 3.1 — Feature Engineering, ML Pipeline, and Feature Selection

## Why This Matters

Consider a composite story (the details are illustrative, but every ML team that has shipped a credit model has a version of it). A team at a Singapore bank deployed a credit default model that used 212 features. The model achieved an AUC of 0.91 on the validation set. It went live on a Monday. By Friday, the risk team noticed something strange: the model was predicting default risk almost perfectly for loans that were already in collections, but performed no better than a coin flip on fresh applications.

The investigation revealed a single feature: `days_since_last_payment_reminder`. It was computed from the collections system, which only contained entries for customers who had already defaulted. The feature was a near-perfect predictor of the target, but it was only available _after_ the outcome was known. The model had learned a tautology: "customers who have received collection reminders are likely to default." That feature was a **leak**.

The bank rebuilt the model with 87 features, none of which referenced post-application events. Validation AUC dropped to 0.78. Live AUC held at 0.76 — far below the leaked version's validation score, but a model that actually worked on the applications it was built for. The credit losses it prevented came not from a better algorithm but from better features.

You will meet the same trap in this module's own data: the synthetic credit table carries a column, `future_default_indicator`, that was recorded after the loan outcome was known. Leave it in and a gradient-boosted model scores an AUC above 0.99; take it out and the honest AUC is about 0.78–0.80.

This lesson is about feature engineering — the activity that more than any other distinguishes an ML project that works in production from one that looks impressive on a slide deck. You will learn:

- Why domain knowledge beats model complexity.
- How to engineer features from raw data without creating leaks.
- How to select which features to keep using filter, wrapper, and embedded methods.
- How to use Kailash's `FeatureEngineer` and `FeatureStore` to make this reproducible.

Remember the ordering: **Data > Models > Hyperparameter Tuning**. Time spent on the right features usually returns far more than time spent on hyperparameters.

## Core Concepts

### The ML Pipeline

Every supervised ML project passes through the same seven stages. Memorise them — they will appear in every exercise in this module.

1. **Ingest** — pull raw data from databases, APIs, or files.
2. **Clean** — handle missing values, fix types, deal with outliers.
3. **Engineer** — derive new columns that carry domain-meaningful signal.
4. **Select** — reduce the feature set to those that actually help.
5. **Train** — choose a model family, fit it, and tune its hyperparameters on training and validation data.
6. **Evaluate** — measure the chosen model once on held-out test data.
7. **Deploy and monitor** — serve predictions and detect drift.

One rule cuts across stages 2–5: **hold out the test rows first**. Anything fitted from data — imputation values, scaling statistics, category encodings, selected features, tuned hyperparameters — must be fitted on training rows only, or test-set information leaks into the model.

The bulk of a successful ML engineer's time is spent on stages 2 through 4. Stage 5 is increasingly automated. Stage 7 is where the most recent wave of tooling (MLOps) lives. This lesson covers stages 3 and 4 in depth.

### Statistics vs Machine Learning

There is a deep philosophical difference between statistics and ML that matters for how you approach feature engineering.

- **Statistics** asks: _why did this happen?_ The goal is to explain the past. The model is a lens on the data-generating process. Features are chosen because they have interpretable coefficients.
- **Machine learning** asks: _what will happen next?_ The goal is to predict the future. The model is a function that maps inputs to outputs. Features are chosen because they improve out-of-sample accuracy.

A statistician studying HDB prices might include the floor area because it has a causal relationship with value per square metre. An ML engineer might include floor area, but also include the _ratio_ of floor area to the median floor area in the same block, because that ratio is a stronger predictor even though it has no clean causal interpretation. Both approaches are valid. They answer different questions.

Module 2 taught you statistics. Module 3 teaches you ML. Hold both ways of thinking in your head.

### Feature Engineering from Domain Knowledge

A feature is any derived column you compute from the raw data. Good features have three properties:

1. **Domain relevance** — a domain expert would nod when you describe the feature.
2. **Predictive power** — the feature meaningfully reduces uncertainty about the target.
3. **Availability at prediction time** — the feature can be computed when you need to score a new observation, not just in hindsight.

Let us look at a concrete example. Suppose you are predicting HDB resale prices with the course's `hdb_resale.parquet` table (Module 1). The raw data includes:

- `block` and `street_name` — together an address such as "456" + "ANG MO KIO AVE 10".
- `town`, `flat_type`, `storey_range`, `flat_model` — categorical descriptions of the flat.
- `floor_area_sqm` — floor area in square metres.
- `lease_commence_date` — the year the lease started.
- `month` — the month of the sale, as a `"YYYY-MM"` string.

From these columns, a domain-aware feature engineer might derive:

- `lat`, `lon` — geocoded from `block` + `street_name` via the OneMap API (external data). Location is the single most important HDB feature.
- `distance_to_mrt_m` — distance from (lat, lon) to the nearest MRT station (needs a station list).
- `distance_to_cbd_km` — distance to Raffles Place.
- `remaining_lease_years` — `(lease_commence_date + 99) - sale_year`. HDB flats are 99-year leasehold; remaining lease is a strong price driver.
- `town_flat_type_median_psm_12m` — the median price per square metre of the same flat type in the same town over the **previous** 12 months. A leading indicator of local market momentum — and, as you will see below, an easy place to leak the future.
- `sale_year`, `sale_month`, `sale_quarter` — extracted from `month` to capture trends and seasonality.

Notice what each feature encodes: location, accessibility, asset age, local market context, and time. None of these columns existed in the raw data. All of them require you to know something about Singapore housing.

The same thinking applies to this lesson's worked example, an ICU cohort. Raw vital-sign readings arrive as irregular time series; a clinician would summarise the first 24 hours as means, minima, trends and counts, and would add the **shock index** (heart rate ÷ systolic blood pressure, a sepsis warning sign above 1). No algorithm discovers "heart rate divided by blood pressure" on its own — domain knowledge supplies it.

### Temporal Features

Time is special. When your target depends on when an event happens, you almost always want to decompose time into multiple features.

- **Lag features**: the target's value at a previous time step. For forecasting, `sales_t-1`, `sales_t-7`, `sales_t-30` are standard.
- **Rolling features**: statistics over a window. `rolling_mean_7d`, `rolling_std_14d`, `rolling_max_30d`.
- **Calendar features**: `day_of_week`, `day_of_month`, `month`, `quarter`, `is_weekend`, `is_holiday`.
- **Elapsed time**: `days_since_signup`, `days_until_payment_due`, `age_in_years`.
- **Cyclical encoding**: `sin(2*pi*day_of_year/365.25)` and `cos(2*pi*day_of_year/365.25)` to preserve the fact that December 31 and January 1 are adjacent.

A word of warning: **lag and rolling features are the most common source of leakage**. If you compute a rolling statistic over a window that includes the prediction time — or anything after it — you are using the future to predict the present. The window must end strictly before the prediction timestamp.

**A point-in-time rolling feature, done right.** Here is the HDB "local market momentum" feature from above: for each sale, the median price per square metre of the same flat type in the same town over the 12 months _before_ the sale month.

```python
import polars as pl
from shared import MLFPDataLoader

loader = MLFPDataLoader()
hdb = loader.load("mlfp01", "hdb_resale.parquet")

hdb = hdb.with_columns(
    pl.col("month").str.to_date("%Y-%m").alias("sale_date"),
    (pl.col("resale_price") / pl.col("floor_area_sqm")).alias("price_per_sqm"),
).with_columns(
    pl.col("price_per_sqm")
    .rolling_median_by("sale_date", window_size="12mo", closed="left")
    .over("town", "flat_type")
    .alias("town_flat_type_median_psm_12m")
)
```

For a sale dated `t`, `rolling_median_by(..., window_size="12mo", closed="left")` uses the window `[t − 12 months, t)`: it includes sales from the previous twelve months and **excludes** every sale in month `t` itself — including the row's own price. `.over("town", "flat_type")` computes it separately within each town and flat type. Rows with no earlier sale in their group get a null, which is the honest answer ("no history yet").

A tempting alternative is wrong. `group_by_dynamic("sale_date", every="1mo", period="12mo", closed="left")` labels each window by its **start**, so the window labelled January 2020 covers January 2020 to December 2020. Join that back on `sale_date` and every row receives a median computed from its own price and the next eleven months — the future, leaked into the present. You can see it on a six-row toy series:

```python
toy = pl.DataFrame({
    "d": pl.date_range(pl.date(2020, 1, 1), pl.date(2020, 6, 1), "1mo", eager=True),
    "v": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
})
# Window labelled 2020-01-01 contains [1.0, ..., 6.0]: it looks FORWARD
print(toy.group_by_dynamic("d", every="1mo", period="12mo", closed="left").agg(pl.col("v")).head(1))
# Point-in-time version: 2020-03-01 sees only Jan and Feb -> median 1.5
print(toy.with_columns(pl.col("v").rolling_median_by("d", window_size="12mo", closed="left").alias("past_median")))
```

Always test a temporal feature this way: build a tiny series where you know the right answer, and check it.

### Interaction Terms and Polynomials

Sometimes two features carry more information together than apart. In the ICU data, a fast heart rate is worrying, and low blood pressure is worrying, but a fast heart rate _with_ low blood pressure is the classic picture of shock. A ratio or product encodes that combination directly:

```python
from shared.mlfp03.ex_1 import load_icu_tables, build_vital_features

tables = load_icu_tables()
vitals = build_vital_features(tables["vitals"], tables["admissions"])  # first 24 h only

vitals = vitals.with_columns(
    (pl.col("heart_rate_mean") / pl.col("systolic_bp_mean").clip(lower_bound=1))
        .alias("shock_index"),
    (pl.col("temperature_mean") * pl.col("heart_rate_mean")).alias("fever_tachycardia"),
    (pl.col("heart_rate_mean") ** 2).alias("heart_rate_mean_sq"),
)
```

Polynomial features (`x`, `x^2`, `x^3`) let a linear model capture curvature. Tree-based models discover interactions automatically (one split on heart rate, then one on blood pressure), so you need interaction terms less often for trees. For linear models, they are essential.

Be careful not to generate thousands of polynomial features on a small dataset. A full degree-3 polynomial expansion of 50 features has `C(50+3, 3) = 23,426` terms (every monomial of degree 0 to 3, including the constant). That is the recipe for overfitting.

### Leakage: The Silent Killer

A **feature leak** is any feature that would not be available at the moment you needed to make a prediction. The bank story that opened this lesson is a textbook example: `days_since_last_payment_reminder` was not known at application time.

Common leakage patterns:

- **Target leakage**: the feature is computed using the target itself. If you one-hot encode `customer_segment` where `segment` was assigned based on whether the customer churned, you have target leakage.
- **Temporal leakage**: the feature is computed using data from after the prediction time. Rolling means that include the prediction day. Normalisation statistics computed over train + test combined.
- **Multi-tenancy leakage**: the feature depends on other customers' outcomes. `mean_default_rate_by_zip` computed including the target customer.
- **Identifier leakage**: the feature is a proxy for the row's identity. `customer_id` in a one-hot encoding. An index column that happens to correlate with the target because the data was sorted.

The cure is disciplined, point-in-time correct feature construction. For every feature, ask: _could I compute this feature at prediction time using only data that existed before the prediction timestamp?_ If the answer is no, drop the feature.

**A leak screen you can run in EDA.** Leaks are often visible before you train anything: a legitimate credit feature on its own rarely ranks defaulters with an AUC much above 0.75, so a column that separates them almost perfectly by itself is almost always the outcome in disguise. The course credit table contains exactly such a planted column:

```python
import polars as pl
from sklearn.metrics import roc_auc_score
from shared import MLFPDataLoader

credit = MLFPDataLoader().load("mlfp02", "sg_credit_scoring.parquet")
y = credit["default"].to_numpy()

rows = []
for col, dtype in credit.schema.items():
    if col == "default" or not dtype.is_numeric():
        continue
    x = credit[col].fill_null(credit[col].median()).to_numpy()
    auc = roc_auc_score(y, x)
    rows.append({"feature": col, "single_feature_auc": max(auc, 1 - auc)})

screen = pl.DataFrame(rows).sort("single_feature_auc", descending=True)
print(screen.head(3))
```

`future_default_indicator` tops the list with a single-feature AUC of about 0.99; the best legitimate column, `employment_years`, manages about 0.73. Its name gives the game away: it was recorded after the loan outcome was known. Every credit example in this module therefore drops two columns before anything else happens: `future_default_indicator` (the leak) and `customer_id` (an identifier — identifier leakage, above). Exercise 4 packages this screen as `screen_single_feature_leakage()` in `shared/mlfp03/ex_4.py`.

### Feature Selection Taxonomy

You engineered 400 features. Which ones should you actually use? Feature selection methods fall into three families.

**Filter methods** rank features by a univariate score and keep the top N. They are fast and model-agnostic.

- **Pearson correlation** with the target (regression).
- **Mutual information**: `I(X; Y) = H(Y) - H(Y|X)`. Captures non-linear relationships.
- **Chi-squared**: for categorical (or non-negative count) features and categorical targets.
- **Variance threshold**: drop features with near-zero variance.
- **Correlation threshold**: when two features are almost duplicates (say |r| > 0.95), keep one of them.

Filter methods are fast but miss interactions. A feature that is useless alone but powerful in combination with another will be discarded.

**Wrapper methods** evaluate subsets of features by actually training a model. They are slow but capture interactions.

- **Forward selection**: start empty, add the feature that improves validation score most, repeat.
- **Backward elimination**: start with all features, remove the one whose removal hurts least, repeat.
- **Recursive Feature Elimination (RFE)**: train a model, drop the feature with the smallest coefficient or importance, repeat.

Wrapper methods are the gold standard for interaction-sensitive selection but cost `O(k * n_features)` model trainings.

**Embedded methods** let the model itself choose features as part of training.

- **L1 regularisation (Lasso)**: drives coefficients of unhelpful features to exactly zero.
- **Tree importance**: decision trees, random forests, and gradient boosting machines all produce feature importance scores.
- **Elastic Net**: L1 + L2 combination, picks grouped features.

Embedded methods are usually the best trade-off: faster than wrappers, smarter than filters.

In practice, a good workflow is: variance threshold → mutual information filter to 2x the target feature count → L1 or tree-based embedded method for the final cut.

## Mathematical Foundations

### Mutual Information

Given two random variables `X` and `Y`, the mutual information between them is:

```
I(X; Y) = Sum_{x,y} p(x, y) * log(p(x, y) / (p(x) * p(y)))
```

Equivalently, `I(X; Y) = H(Y) - H(Y | X)`, where `H` is entropy. Mutual information measures how much knowing `X` reduces your uncertainty about `Y`.

- If `X` and `Y` are independent, `p(x, y) = p(x) * p(y)`, so the log term is zero, so `I = 0`.
- If `X` perfectly determines `Y`, `H(Y | X) = 0`, so `I = H(Y)`, the maximum.

Mutual information is symmetric, non-negative, and captures non-linear dependencies. Unlike Pearson correlation, it does not assume linearity. It is the most principled univariate filter for feature selection.

### Chi-Squared Test of Independence

For a categorical feature `X` with `c` categories and a categorical target `Y` with `k` classes, construct a contingency table of observed counts `O_{ij}`. Under the null hypothesis that `X` and `Y` are independent, the expected count in cell `(i, j)` is:

```
E_{ij} = (row_i_total * col_j_total) / grand_total
```

The chi-squared statistic is:

```
chi^2 = Sum_{i,j} (O_{ij} - E_{ij})^2 / E_{ij}
```

It has `(c - 1)(k - 1)` degrees of freedom. A high chi-squared rejects independence, meaning `X` is informative about `Y`. Scikit-learn's `SelectKBest(chi2)` uses this statistic directly.

### Recursive Feature Elimination

Given a model `M` that produces per-feature importance scores `w_i`, RFE proceeds:

1. Train `M` on all `p` features.
2. Rank features by `|w_i|`.
3. Remove the feature with the smallest `|w_i|`.
4. Retrain `M` on the remaining `p - 1` features.
5. Repeat until only `k` features remain.

RFE is a greedy approximation to the optimal subset problem, which is NP-hard. It often produces good subsets because important features tend to have stable rankings across re-training.

## Kailash Engine: FeatureSchema, FeatureEngineer and FeatureStore

Kailash's `kailash_ml` package gives you three pieces for this stage:

- **`FeatureSchema`** (in `kailash_ml.types`) declares the feature contract: a name, a list of `FeatureField(name, dtype, nullable=...)` entries, and the `entity_id_column` that identifies a row (here, `admission_id`).
- **`FeatureEngineer(max_features=...)`** has two verbs. `generate(data, schema, strategies=[...])` proposes candidate columns from the schema's features (for example `"interactions"` — pairwise products); `select(candidates.data, candidates, target=..., method=...)` ranks the original and generated columns and keeps the top `max_features`. Ratios such as the shock index are not generated for you — write those in polars, as above.
- **`FeatureStore`** registers a schema and its computed values with a version, so several models can pull the same feature set instead of each re-deriving `remaining_lease_years` slightly differently. No Module 3 exercise needs it; you will see it again when features are shared across models.

Two rules make these engines safe. First, `select` looks at the target, so call it on **training rows only** — selecting on all rows lets the test set vote on which features survive. Second, the schema is a contract: if a later data extract renames or retypes a column, checking the frame against the schema fails loudly instead of feeding the model the wrong thing. The worked example below calls both engines.

## Worked Example: Feature Selection for ICU Long Stays

This walkthrough follows Exercise 1. The cohort is the (synthetic) ICU dataset from Module 2: 5,000 patients, 8,000 admissions, five tables (patients, admissions, vitals, medications, labs). The target is `long_stay` — 1 if the admission's length of stay is above the cohort median — and the model scores each admission **24 hours after ICU admission**. Every feature may therefore use only records with `admit_time <= event_time <= admit_time + 24h`; `los_days` and `discharge_time` define the label and are never features.

The shared helpers in `shared/mlfp03/ex_1.py` load the tables, parse the timestamps, and build one row per admission from first-24-hour aggregates. Start by asking how much data the prediction window actually contains:

```python
import asyncio

import numpy as np
import polars as pl
from sklearn.model_selection import GroupShuffleSplit

from shared.mlfp03.ex_1 import (
    build_full_feature_frame,
    load_icu_tables,
    prediction_window_report,
    prepare_selection_inputs,
)

tables = load_icu_tables()
print(prediction_window_report(tables))

features = build_full_feature_frame(tables)
feature_cols, X, y = prepare_selection_inputs(features)  # raises if a leaky column slips in
print(f"{features.height:,} admissions, {len(feature_cols)} candidate features, "
      f"long-stay rate {y.mean():.3f}")
```

The report is the most important output of the lesson. Of roughly 416,000 vital-sign readings, fewer than 200 fall inside anyone's first 24 hours, and they belong to a handful of admissions; medications and labs are just as sparse. In this extract almost every event was recorded after hour 24. The point-in-time rule is doing its job — the later readings would be leaks — but it leaves most first-24-hour features at their zero fill. The builder produces 67 candidate features for 7,818 admissions (the long-stay rate is 0.499, as a median split should give).

Profile the matrix before selecting anything. `DataExplorer.profile` is a coroutine, so run it with `asyncio.run`:

```python
from kailash_ml import DataExplorer

profile = asyncio.run(DataExplorer().profile(features.select(feature_cols)))
print(f"{profile.n_rows:,} rows, {profile.duplicate_count:,} exact duplicate rows")
for alert in profile.alerts[:5]:
    print(" ", alert)
```

The profiler confirms what the window report implied: thousands of exact duplicate rows (admissions whose 24-hour features are all zero) and columns such as `diastolic_bp_mean` that are zero in more than 99% of rows. A model cannot learn from information that is not there.

**Hold out the test rows first — by patient.** Some patients have several admissions. If one admission lands in training and another in test, the model can recognise the patient rather than learn the pattern. `GroupShuffleSplit` keeps every admission of a patient on one side:

```python
groups = features["patient_id"].to_numpy()
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups))
X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
```

**Let `FeatureEngineer` propose interactions** from a small clinical schema — on the training rows only:

```python
from kailash_ml import FeatureEngineer
from kailash_ml.types import FeatureField, FeatureSchema

schema = FeatureSchema(
    name="icu_first24h_v1",
    features=[
        FeatureField("heart_rate_mean", "float64", nullable=False),
        FeatureField("systolic_bp_mean", "float64", nullable=False),
        FeatureField("spo2_min", "float64", nullable=False),
        FeatureField("age", "int64", nullable=False),
    ],
    entity_id_column="admission_id",
)
train_frame = features[train_idx].with_columns(pl.Series("long_stay", y_train))

engineer = FeatureEngineer(max_features=8)
candidates = engineer.generate(train_frame, schema, strategies=["interactions"])
picked = engineer.select(candidates.data, candidates, target="long_stay", method="mutual_info")
print(f"{candidates.total_candidates} candidates -> kept {picked.selected_columns}")
```

Now apply one method from each selection family to the full candidate set.

**Filter: mutual information, against a noise floor.** Mutual information is never negative and its estimator is noisy, so even a useless feature gets a small positive score. Compare the scores with what a _shuffled_ target produces:

```python
from sklearn.feature_selection import mutual_info_classif

mi = mutual_info_classif(X_train, y_train, random_state=42)
top_mi = [feature_cols[i] for i in np.argsort(-mi)[:15]]

rng = np.random.default_rng(42)
noise_floor = np.mean([
    mutual_info_classif(X_train, rng.permutation(y_train), random_state=42).max()
    for _ in range(3)
])
print(f"Best MI {mi.max():.4f} ({top_mi[0]}) vs shuffled-target noise floor {noise_floor:.4f}")
```

**Wrapper: Recursive Feature Elimination** with a shallow random forest, dropping five features per round:

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

rfe = RFE(
    RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
    n_features_to_select=15,
    step=5,
).fit(X_train, y_train)
top_rfe = [c for c, keep in zip(feature_cols, rfe.support_) if keep]
```

**Embedded: L1-regularised logistic regression.** The target is binary, so the embedded L1 method is a logistic regression with an L1 penalty (`l1_ratio=1.0`; scikit-learn 1.9 replaces the old `penalty="l1"`). Scaling sits inside the pipeline, so its statistics come from the training rows:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

l1 = make_pipeline(
    StandardScaler(),
    LogisticRegression(l1_ratio=1.0, C=0.1, solver="saga", max_iter=5000, random_state=42),
).fit(X_train, y_train)
coefs = l1[-1].coef_[0]
top_l1 = [feature_cols[i] for i in np.argsort(-np.abs(coefs)) if abs(coefs[i]) > 1e-6]

core = sorted(set(top_mi) & set(top_rfe) & set(top_l1))
print(f"L1 kept {len(top_l1)} of {len(feature_cols)}; all three agree on: {core}")
```

**Check the selection on the held-out admissions** — the only honest test of whether the selected features carry signal:

```python
from sklearn.metrics import roc_auc_score

for name, cols in [("all features", feature_cols), ("L1 subset", top_l1)]:
    idx = [feature_cols.index(c) for c in cols]
    rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_train[:, idx], y_train)
    auc = roc_auc_score(y_test, rf.predict_proba(X_test[:, idx])[:, 1])
    print(f"{name:13s} ({len(cols):2d} features): test AUC = {auc:.3f}")
```

Read the results together. The best mutual-information score (about 0.020) barely clears the shuffled-target floor (about 0.017). The three methods disagree — they share only two features (`n_lab_results` and `n_medication_doses`). And a random forest on either feature set scores a test AUC of about 0.50, no better than a coin. **Every selection method always returns _some_ features, even when there is no signal to select.** The intersection of three methods is a robust core only when the methods are ranking real signal; here they are ranking noise, because the 24-hour window contains almost no events. The right conclusion is a data finding — "first-24-hour features from this extract cannot predict long stays; we need earlier event capture or a later prediction time" — not a model tweak. Catching that before modelling is exactly what the window report and the noise floor are for.

## Try It Yourself

**Exercise A (easy).** Using the HDB table, engineer `price_per_sqm` (resale price ÷ floor area), `lease_age_years` (sale year − `lease_commence_date`) and `log_price` (natural log of `resale_price`), and compute each one's correlation with `resale_price`. Which transformation produces the most symmetric distribution? Why? (Look at the minimum and maximum `resale_price` first — the synthetic table contains some implausible values you should decide how to handle.)

**Exercise B (medium).** Write a function `detect_temporal_leak(df, value_col, time_col, feature_col, group_cols)` that recomputes `feature_col` for a sample of rows by brute force — the median of `value_col` over rows in the same group whose `time_col` lies in `[t − 12 months, t)` — and returns `True` if any recomputed value differs from the stored one. Test it on `town_flat_type_median_psm_12m`, then on a deliberately leaky version built with `closed="both"`.

**Exercise C (hard).** Move the ICU prediction time from 24 hours to 72 hours after admission (change `PREDICTION_HOURS` in a copy of the helper). Re-run the window report and the three selection methods. Does more history create real signal — features above the noise floor and a test AUC above 0.5? What new leakage risk does a later prediction time introduce for short stays?

## Cross-References

- **Module 1, Lessons 1.2 and 1.5** introduced polars date filtering and window functions — the tools behind `rolling_median_by`.
- **Module 1, Lesson 1.7** introduced `DataExplorer` profiling.
- **Module 2, Lesson 2.5** covered linear regression, the model behind Lasso; **Lesson 2.6** covered logistic regression, used here with an L1 penalty.
- **Module 2, Lesson 2.1** covered Bayesian priors, which return in Lesson 3.2 as the Bayesian interpretation of L2.
- **Forward link:** Lesson 3.2 treats the L1 penalty properly and shows when regularisation helps.
- **Forward link:** Lesson 3.7 shows how to encode a pipeline step like this one as a Kailash `WorkflowBuilder` node.

## Deeper Dive: The ExperimentTracker Pattern

Every feature engineering decision should leave a trail. Exercise 1 logs every selection run with `ExperimentTracker` — which method ran, with which settings, and which features it kept. The tracker is created with an async factory and records each run inside an `async with` block:

```python
from kailash_ml import ExperimentTracker


async def log_selection(selected: list[str], n_total: int) -> str:
    tracker = await ExperimentTracker.create(store_url="sqlite:///mlfp03_experiments.db")
    try:
        async with tracker.track(experiment="mlfp03_icu_features", run_name="l1_selection_v1") as run:
            await run.log_params({
                "method": "l1_logistic",
                "C": "0.1",
                "split": "GroupShuffleSplit by patient_id, 20% test",
                "n_features_total": str(n_total),
                "selected": ",".join(selected),
            })
            await run.log_metrics({"n_selected": float(len(selected))})
            await run.add_tag("domain", "clinical")
            run_id = run.run_id
        print(await tracker.list_runs(experiment="mlfp03_icu_features"))
    finally:
        await tracker.close()
    return run_id


run_id = asyncio.run(log_selection(top_l1, len(feature_cols)))
```

Three months later, when your manager asks "which features did we use in version 1, and how did we split the data?", you query the tracker and see exactly the answer. No guessing.

## The Feature Lifecycle

Features have their own lifecycle, separate from models:

1. **Proposed**: a domain expert or engineer suggests a feature. Document the rationale.
2. **Generated**: compute the feature on historical data. Verify it exists, is not all nulls, and has reasonable distribution.
3. **Validated**: ensure no leakage, no correlation-to-target that looks suspicious, and acceptable missing rate.
4. **Stored**: register in the `FeatureStore` with a version and schema.
5. **Consumed**: used by one or more downstream models.
6. **Deprecated**: when a better feature replaces it, mark as deprecated but keep computing for models still using it.
7. **Retired**: no models use it; stop computing.

The `FeatureStore` is what makes this lifecycle manageable. Without it, features become implicit — buried in training code, rediscovered by every new team member, silently diverging when multiple people re-implement the same concept.

## Filter Method Details: The Scoring Functions

Each filter method scores features individually. Here are the formulas and when to prefer each:

**Pearson correlation** — linear relationships, continuous-continuous:

```
rho(X, Y) = Cov(X, Y) / (sigma_X * sigma_Y)
```

Range `[-1, 1]`. Rank by `|rho|`. Misses non-linear relationships and won't find a quadratic signal.

**Spearman rank correlation** — monotonic relationships:

```
rho_S = Pearson correlation of ranks of X and Y
```

Captures any monotonic relationship, not just linear. Preferred when features have outliers or skewed distributions.

**Mutual information** — any relationship:

```
I(X; Y) = integral p(x, y) log(p(x, y) / (p(x) p(y))) dx dy
```

Catches non-linear and non-monotonic relationships. The best general-purpose filter.

**ANOVA F-statistic** — continuous feature, categorical target:

```
F = (between-group variance) / (within-group variance)
```

Good for classification when features are continuous. `SelectKBest(f_classif)` in scikit-learn.

**Chi-squared** — categorical feature, categorical target:

```
chi^2 = Sum (O_ij - E_ij)^2 / E_ij
```

Requires non-negative features and is strictly for categorical-categorical.

### Practical Selection Rule-of-Thumb

- Too many features (thousands)? Start with variance threshold to drop constants, then mutual information to rank, then take top 100–200.
- Moderate features (50–500)? Jump straight to L1 (Lasso) for linear problems or tree-based importance for non-linear.
- Few features (< 50)? Probably do not need selection at all. Train all features and let regularisation manage complexity.

## Reflection Questions

1. The bank that opened this lesson saw validation AUC fall from 0.91 to 0.78 when they removed the leaked feature. Was that a loss or a gain for the business?
2. When would you prefer a filter method over an embedded method?
3. In `rolling_median_by("sale_date", window_size="12mo", closed="left")`, which sales does the window for a sale in month `t` include? What leaks if you use `closed="both"`? And why is `group_by_dynamic(..., period="12mo")` joined back on the sale date a leak even with `closed="left"`?
4. A junior colleague argues that `customer_id` should be included as a feature because one-hot encoding it gives 99% validation accuracy. Explain, in two sentences, what is wrong with this argument.
5. List three features you could engineer for HDB prices that would require external data. For each, describe the data source.
6. You compute mutual information on a 10-million-row dataset and it takes 3 hours. Your colleague suggests subsampling to 100,000 rows. Is the MI estimate on the subsample trustworthy?

---

<a id="lesson-32"></a>

# Lesson 3.2 — Bias-Variance, Regularisation, and Cross-Validation

## Why This Matters

Picture a fintech team (an illustrative composite) that trained a revenue forecasting model using 180 features and a 12-degree polynomial expansion. On the training set, the R-squared was 0.998. On the validation set, it was 0.41. The CTO asked why.

The model had memorised the training data. Every wiggle, every outlier, every noise blip had been fit perfectly. When new data arrived, the model had no idea what to do. The technical term for this is **overfitting**. The underlying concept is called the **bias-variance tradeoff**, and it is the single most important theoretical idea in supervised learning.

Understanding bias-variance is not optional. Every practical choice in ML — regularisation strength, tree depth, number of features, size of training set, type of cross-validation — is a choice about bias and variance. If you know where you are on the bias-variance curve, you know what to do next.

This lesson covers:

- The formal bias-variance decomposition for squared loss.
- Regularisation as a bias-variance knob — L1, L2, and elastic net.
- The Bayesian interpretation: regularisation as a prior.
- Cross-validation strategies for different data structures.
- Nested cross-validation for unbiased model selection.

## Core Concepts

### The Target Analogy

Picture a dartboard. You throw darts at the bullseye. Two things can go wrong:

- Your darts cluster tightly, but all off to one side. You are **biased**: something about your aim is systematically wrong.
- Your darts are centred on the bullseye on average, but scattered widely. You have high **variance**: your throw is unreliable.

These two failure modes are different. A biased archer needs to adjust aim. A high-variance archer needs to steady their hand. Fixing bias is a different operation from fixing variance.

In ML, bias and variance correspond to two ways a model can fail:

- **High bias = underfitting.** The model is too simple to capture the structure of the data. A constant function (predict the mean for everyone) is the maximum-bias, zero-variance model.
- **High variance = overfitting.** The model is so flexible that it fits noise in the training set. A lookup table that memorises every training point is the minimum-bias, maximum-variance model.

The bias-variance tradeoff says: _you cannot minimise both at the same time_. Reducing bias usually increases variance, and vice versa. The art of ML is finding the sweet spot.

### Mathematical Foundations: The Bias-Variance Decomposition

Suppose the true data-generating process is `y = f(x) + epsilon`, where `epsilon` is zero-mean noise with variance `sigma^2`. The noise is irreducible — no model can fit it. You train a model `y_hat(x)` on a training set `D`. The model depends on `D`, so think of `y_hat` as a random variable over training sets.

At a fixed test point `x_0`, the expected squared error, taken over the randomness of the training set and the noise, is:

```
E[(y - y_hat(x_0))^2]
```

where the expectation is over both the noise `epsilon` and the training set `D`. Let us decompose this.

**Step 1.** Expand the square:

```
E[(y - y_hat)^2] = E[((y - E[y_hat]) - (y_hat - E[y_hat]))^2]
```

where I have added and subtracted `E[y_hat]`.

**Step 2.** Expand again:

```
= E[(y - E[y_hat])^2] - 2 E[(y - E[y_hat])(y_hat - E[y_hat])] + E[(y_hat - E[y_hat])^2]
```

**Step 3.** The cross term vanishes. Because `y = f(x_0) + epsilon` where `epsilon` is independent of the training set:

```
E[(y - E[y_hat])(y_hat - E[y_hat])]
  = E[(f(x_0) + epsilon - E[y_hat])(y_hat - E[y_hat])]
  = (f(x_0) - E[y_hat]) * E[y_hat - E[y_hat]] + E[epsilon] * E[y_hat - E[y_hat]]
  = 0 + 0
  = 0
```

The first zero is because `E[y_hat - E[y_hat]] = 0` by definition of expectation. The second is because `E[epsilon] = 0`.

**Step 4.** We are left with:

```
E[(y - y_hat)^2] = E[(y - E[y_hat])^2] + E[(y_hat - E[y_hat])^2]
```

**Step 5.** Expand the first term:

```
E[(y - E[y_hat])^2] = E[(f(x_0) + epsilon - E[y_hat])^2]
                    = E[(f(x_0) - E[y_hat])^2] + 2 E[epsilon (f(x_0) - E[y_hat])] + E[epsilon^2]
                    = (f(x_0) - E[y_hat])^2 + 0 + sigma^2
```

The cross term vanishes because `epsilon` is independent of the model and has mean zero. The last term is `Var(epsilon) = sigma^2` since `E[epsilon] = 0`.

**Step 6.** Identify the pieces:

- `(f(x_0) - E[y_hat])^2` is `Bias^2(y_hat)`: the squared difference between the true function and the average model.
- `E[(y_hat - E[y_hat])^2]` is `Var(y_hat)`: the variance of the model predictions across training sets.
- `sigma^2` is the irreducible noise floor.

**Final decomposition:**

```
E[(y - y_hat(x_0))^2] = Bias^2(y_hat(x_0)) + Var(y_hat(x_0)) + sigma^2
```

Read this formula carefully. It says: the expected test error of your model is the sum of three terms — how systematically wrong it is on average (bias squared), how much it jitters with different training sets (variance), and the fundamental unpredictability of the world (noise).

You cannot reduce `sigma^2`. You trade bias against variance. That is the whole game.

### What Drives Bias and Variance?

- **Model complexity.** Simple models (linear regression with 3 features) have high bias and low variance. Complex models (a 12-degree polynomial, a deep tree, a large neural net) have low bias and high variance. This is the primary knob.
- **Training set size.** Variance decreases with more data. Bias is unaffected by data quantity for a fixed model family. If you are overfitting, "get more data" almost always helps.
- **Feature quality.** Better features reduce bias without increasing variance — this is why feature engineering is such a good investment.
- **Regularisation.** Adding a penalty to the loss function increases bias and decreases variance. Its strength is the tuning knob.

### Learning Curves: Reading Bias and Variance From Data

You cannot compute bias and variance directly on real data — you only have one training set. A **learning curve** is the practical diagnostic: train on growing subsets of the training data (100 rows, 200, 400, …), and at each size record the training score and the cross-validated validation score.

Read the curve at its right-hand end, where the model has seen the most data:

| What you see                                             | Diagnosis                       | What helps                                                          |
| -------------------------------------------------------- | ------------------------------- | ------------------------------------------------------------------- |
| Large gap: training score well above validation score    | **High variance** (overfitting) | More data, stronger regularisation, a simpler model, fewer features |
| Validation still rising as rows are added                | Variance not yet exhausted      | More data will keep helping                                         |
| Curves have met (small gap) but both sit at a poor score | **High bias** (underfitting)    | A richer model or better features — more data will **not** help     |
| Curves have met at a good score                          | Good fit                        | Ship it (after the test set agrees)                                 |

The gap between the two curves is the variance symptom; the level where they meet is the bias symptom. A common mistake is to read a large gap as "high bias" and reach for a more complex model — that makes overfitting worse. The worked example below draws both kinds of curve on the credit data.

### Regularisation

Take a linear regression loss function:

```
L(beta) = Sum_i (y_i - x_i^T beta)^2
```

Add a penalty term:

```
L_ridge(beta) = Sum_i (y_i - x_i^T beta)^2 + lambda * Sum_j beta_j^2
L_lasso(beta) = Sum_i (y_i - x_i^T beta)^2 + lambda * Sum_j |beta_j|
L_enet(beta)  = Sum_i (y_i - x_i^T beta)^2 + lambda * (rho * Sum_j |beta_j| + (1 - rho) * Sum_j beta_j^2)
```

- `lambda` controls the overall strength of regularisation. Larger `lambda` = smaller coefficients = more bias, less variance.
- `rho` in elastic net blends L1 and L2. `rho = 1` is pure Lasso, `rho = 0` is pure Ridge.

**Mapping to scikit-learn.** scikit-learn names these knobs differently, and the clash trips everyone up once: `Ridge(alpha=...)`, `Lasso(alpha=...)` and `ElasticNet(alpha=...)` take the overall strength `lambda` as **`alpha`**, and `ElasticNet(l1_ratio=...)` is the mix `rho`. scikit-learn also scales the losses: `Lasso` and `ElasticNet` minimise `(1/(2n)) * Sum_i (y_i - x_i^T beta)^2 + alpha * (l1_ratio * ||beta||_1 + (1 - l1_ratio)/2 * ||beta||_2^2)`, while `Ridge` uses the unscaled sum of squares. So the same numerical `alpha` is a far stronger penalty in `Lasso` than in `Ridge` — tune each on its own grid.

The two penalties look similar but behave very differently.

### Geometric Interpretation: Diamond vs Circle

Consider minimising the unregularised loss subject to a constraint on the coefficients.

- **L2 constraint**: `Sum_j beta_j^2 <= t`. The feasible region is a ball (a circle in 2D).
- **L1 constraint**: `Sum_j |beta_j| <= t`. The feasible region is an octahedron (a diamond in 2D) with corners on the coordinate axes.

Now picture the level curves of the unregularised loss — concentric ellipses around the unconstrained optimum. As you shrink `t`, the loss ellipses eventually hit the constraint region. The optimum of the constrained problem is the point where they first touch.

- With an L2 ball, the ellipses can touch at any angle. The optimum is a generic point with all coefficients non-zero.
- With an L1 diamond, the ellipses are very likely to touch at a corner — which is on a coordinate axis — meaning one or more coefficients are exactly zero.

This is why Lasso produces sparse solutions: the diamond has corners, the circle does not. Sparsity is not magic; it is geometry.

### Bayesian Interpretation

Regularisation has a deep Bayesian interpretation. Recall from Module 2.1 that the posterior is proportional to the likelihood times the prior:

```
p(beta | D) proportional_to p(D | beta) * p(beta)
```

Taking logs:

```
log p(beta | D) = log p(D | beta) + log p(beta) + constant
```

Maximum a posteriori (MAP) estimation maximises this. If we put a **Gaussian prior** on each coefficient — `beta_j ~ N(0, tau^2)` — then:

```
log p(beta) = -Sum_j beta_j^2 / (2 tau^2) + constant
```

For linear regression with Gaussian noise, `y_i ~ N(x_i^T beta, sigma^2)`, the likelihood term is

```
-log p(D | beta) = Sum_i (y_i - x_i^T beta)^2 / (2 sigma^2) + constant
```

Negating to turn maximisation into minimisation, the MAP loss is:

```
Sum_i (y_i - x_i^T beta)^2 / (2 sigma^2) + Sum_j beta_j^2 / (2 tau^2)
```

Multiply through by `2 sigma^2` (which does not move the minimum):

```
Sum_i (y_i - x_i^T beta)^2 + (sigma^2 / tau^2) * Sum_j beta_j^2
```

This is exactly Ridge regression with `lambda = sigma^2 / tau^2`. **L2 regularisation is a Gaussian prior on the coefficients**, and the formula says something intuitive: a tighter prior (small `tau^2`) or noisier data (large `sigma^2`) means a bigger penalty.

Similarly, if we put a **Laplace prior** — `beta_j ~ Laplace(0, b)` — then:

```
log p(beta) = -Sum_j |beta_j| / b + constant
```

The same steps give Lasso regression with `lambda = 2 sigma^2 / b`. **L1 regularisation is a Laplace prior on the coefficients.**

Why does this matter? Because it tells you what regularisation is doing philosophically: it encodes a belief that the true coefficients are small before you see the data. Ridge says "I believe coefficients are Gaussian-small — all of them a little". Lasso's Laplace prior is sharply peaked at zero with heavier tails: "most coefficients are near zero, a few may be large" — and its MAP estimate sets many coefficients exactly to zero. These are different beliefs about the world, and the choice should be driven by your actual prior.

For a tall, thin dataset (few features, many observations), regularisation barely matters — the data dominates the prior. For a wide dataset (many features, few observations), the prior is load-bearing, and the choice of prior is a genuine design decision.

### Cross-Validation

How do you know if your model is generalising? You hold out data. The standard pattern is k-fold cross-validation:

1. Shuffle the data (carefully — see below for exceptions).
2. Split into `k` equal folds.
3. For `i = 1, 2, ..., k`: train on the `k-1` folds excluding fold `i`, evaluate on fold `i`.
4. Average the `k` evaluation scores.

This gives you `k` estimates of test error from `k` different train-test splits. The average is more reliable than a single split.

**Why k-fold is unbiased.** Assuming the data are i.i.d., each fold is a random sample from the true distribution. The model trained on `k-1` folds is trained on `(k-1)/k` of the data. For `k = 5`, that is 80%. The error estimate is slightly pessimistic because you are evaluating a model trained on less data than you would use at deployment, but as `k -> n` (leave-one-out), this bias vanishes.

**Bessel's correction analogue.** When estimating the variance of CV scores, you divide by `k - 1` rather than `k`. This is the sample-variance correction you met in Module 2.2 and it applies here for the same reason: you used the sample mean to compute deviations, losing one degree of freedom.

**Stratified k-fold.** For classification with imbalanced classes, pure random splits can produce folds with very different class proportions. Stratified k-fold preserves the class ratio in every fold. Always prefer stratified for classification.

**Time-series split.** If your data has a temporal dimension, random shuffling breaks causality — you end up training on future data to predict the past. Use **walk-forward validation** instead: train on `[t_0, t_i]`, evaluate on `[t_i + 1, t_{i+1}]`, roll forward.

**GroupKFold.** Sometimes observations belong to groups that should stay together. Same patient measured on multiple visits, same company with multiple quarterly filings, same HDB block. Leaking a single group across train and test will wildly overestimate performance. GroupKFold ensures all observations from one group go into the same fold.

**Nested cross-validation.** When you tune hyperparameters, you need two loops of CV:

- The inner loop searches hyperparameters on the training portion of the outer split.
- The outer loop evaluates the tuned model on held-out data.

Without nesting, the hyperparameter search sees the test data through the tuning process, leading to optimistic bias. Nested CV is expensive — `k_outer * (k_inner * n_configs + 1)` model fits, counting the refit of the winner in each outer fold (5 outer folds, 3 inner folds and 5 configurations is 5 × 16 = 80 fits) — but gives honest generalisation estimates.

## Kailash Engine: PreprocessingPipeline, Fitted on Training Rows Only

Kailash's `PreprocessingPipeline` wraps the common train-time operations — imputation, categorical encoding, scaling — behind one call, `setup()`, and replays exactly the same fitted transformations on new rows with `transform()`.

One property matters more than any other: **`setup()` fits its statistics on every row you pass it, and only then splits those rows into its own `train_data` / `test_data`.** If you pass the full dataset, the imputation medians, category codes and scaling means are computed with the test rows included — a leak. The leak-free pattern is to hold out your test rows first, give `setup()` only the development rows, and `transform()` the test rows afterwards:

```python
import polars as pl
from kailash_ml import PreprocessingPipeline
from kailash_ml.interop import to_sklearn_input
from shared import MLFPDataLoader

credit = (
    MLFPDataLoader().load("mlfp02", "sg_credit_scoring.parquet")
    # customer_id is an identifier, future_default_indicator a planted leak,
    # and default is an OUTCOME — none may predict savings_balance
    .drop("customer_id", "future_default_indicator", "default")
    .sample(fraction=1.0, shuffle=True, seed=42)
)
test_df = credit.head(5_000)        # 1. hold out the test rows FIRST
train_df = credit.slice(5_000, 300)  #    a deliberately small training set

pipe = PreprocessingPipeline()      # 2. fit imputation / encoding / scaling on train rows only
fitted = pipe.setup(
    train_df,
    target="savings_balance",
    train_size=0.8,
    seed=42,
    normalize=True,
    categorical_encoding="ordinal",
    imputation_strategy="median",
)
# setup() split our 300 rows 80/20 internally; both parts were transformed
# with statistics from those same 300 rows, so we can use all of them.
train = pl.concat([fitted.train_data, fitted.test_data])
test = pipe.transform(test_df)      # 3. replay the fitted transforms on test

feature_names = [c for c in train.columns if c != "savings_balance"]
X_train, y_train, _ = to_sklearn_input(train, feature_columns=feature_names, target_column="savings_balance")
X_test, y_test, _ = to_sklearn_input(test, feature_columns=feature_names, target_column="savings_balance")

# Standardise the target with TRAINING statistics, so MSE = 1 means "no better than the mean"
y_mean, y_std = y_train.mean(), y_train.std()
y_train, y_test = (y_train - y_mean) / y_std, (y_test - y_mean) / y_std
print(X_train.shape, X_test.shape)
```

Inside **cross-validation** the same rule applies at fold level: every fold's preprocessing must be fitted on that fold's training part. The simplest way is to put the transformations inside a scikit-learn `Pipeline`, which `cross_val_score` refits on every fold:

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

cv = KFold(n_splits=5, shuffle=True, random_state=42)   # regression target: plain KFold
scores = cross_val_score(make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
                         X_train, y_train, cv=cv, scoring="r2")
print(f"CV R^2: {scores.mean():.3f} +/- {scores.std(ddof=1):.3f}")
```

Two details in that snippet are deliberate. `StratifiedKFold` only works for class labels; for a continuous target use `KFold`. And the scaler sits *inside* the pipeline — scaling `X_train` once before `cross_val_score` would let each validation fold's statistics leak into its training folds.

## Worked Example: Bias-Variance on a Noisy Sine, Regularisation on Credit Data

This walkthrough follows Exercise 2, in two parts.

**Part 1 — the bias-variance curve on data where we know the truth.** On real data you never know `f(x)`, so the cleanest demonstration uses a synthetic problem: `y = sin(2 pi x) + epsilon` with noise standard deviation 0.2 (so the irreducible error is `sigma^2 = 0.04`), 40 training points and 1,000 test points. Fit polynomials of increasing degree:

```python
from sklearn.metrics import mean_squared_error
from shared.mlfp03.ex_2 import make_poly_pipeline, make_sine_dataset

x_tr, y_tr, x_te, y_te, noise_var = make_sine_dataset()   # n_train=40, sigma=0.2
for degree in [1, 2, 4, 6, 9, 12, 15, 20]:
    model = make_poly_pipeline(degree).fit(x_tr, y_tr)
    tr = mean_squared_error(y_tr, model.predict(x_tr))
    te = mean_squared_error(y_te, model.predict(x_te))
    print(f"degree {degree:>2}: train MSE {tr:.4f}  test MSE {te:.4f}")
```

The U-shape appears exactly as the theory predicts. Degrees 1–2 underfit: a line cannot bend into a sine, and test MSE sits near 0.25 (high bias). Degrees 4–15 sit just above the noise floor of 0.04 (the best, degree 6, scores about 0.044). By degree 20 test MSE has climbed back to about 0.060 while training MSE keeps falling — the extra flexibility is fitting noise (high variance). No model gets below 0.04: that is `sigma^2`, the irreducible term in the decomposition.

**Part 2 — regularisation on the credit data.** Use the leak-free `X_train` / `X_test` built in the Kailash Engine section above: 300 training rows, 5,000 test rows, 32 numeric features, and target `savings_balance` (standardised). Then build a much wider feature set — all degree-2 products of the 32 features, 560 columns for 300 rows — and compare plain least squares with the three penalties:

```python
import warnings

import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures

models = {
    "OLS (no penalty)":       LinearRegression(),
    "Ridge alpha=100":        Ridge(alpha=100.0),
    "Lasso alpha=0.05":       Lasso(alpha=0.05, max_iter=50_000),
    "ElasticNet a=0.05 r=.5": ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=50_000),
}

for degree in [1, 2]:
    print(f"--- degree {degree} features ---")
    for name, model in models.items():
        est = make_pipeline(PolynomialFeatures(degree, include_bias=False), StandardScaler(), model)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # OLS on 560 columns is ill-conditioned
            est.fit(X_train, y_train)
        coef = est[-1].coef_
        print(f"{name:24s} train R2 {r2_score(y_train, est.predict(X_train)):6.3f}  "
              f"test R2 {r2_score(y_test, est.predict(X_test)):6.3f}  "
              f"non-zero {np.sum(np.abs(coef) > 1e-6)}/{len(coef)}")
```

What the measured output shows:

- **Degree 1 (32 features, 300 rows).** OLS already overfits a little: train R² about 0.35, test R² about 0.23. `savings_balance` is only partly predictable from the other columns, so no model does dramatically better, but every penalty narrows the gap: Ridge reaches a test R² of about 0.26 and Lasso about 0.27 while keeping only 10 of the 32 coefficients non-zero. ElasticNet lands in between (18 non-zero).
- **Degree 2 (560 features, 300 rows).** OLS interpolates the training data (train R² 1.00) and collapses on test (R² about −4.7 — far worse than predicting the mean). Ridge with `alpha=100` pulls test R² back to about 0.0, and Lasso does best (about 0.21) by keeping 61 of 560 coefficients. With more features than rows, the penalty is not a refinement — it is what makes the model usable.

Notice `alpha=100` for Ridge but `0.05` for Lasso: the scikit-learn losses are scaled differently (see the mapping box above), so their `alpha` values are not comparable.

**Learning curves.** Draw the diagnostic curves for two very different models — a linear regression and an unpruned decision tree (Lesson 3.3) — on a larger training pool (4,000 rows, prepared the same leak-free way):

```python
from sklearn.model_selection import learning_curve
from sklearn.tree import DecisionTreeRegressor

pool_df = credit.slice(5_300, 4_000)
pool_pipe = PreprocessingPipeline()
pool_fit = pool_pipe.setup(pool_df, target="savings_balance", train_size=0.8, seed=42,
                           normalize=True, categorical_encoding="ordinal", imputation_strategy="median")
pool = pl.concat([pool_fit.train_data, pool_fit.test_data])
X_pool, y_pool, _ = to_sklearn_input(pool, feature_columns=feature_names, target_column="savings_balance")
y_pool = (y_pool - y_pool.mean()) / y_pool.std()

for name, model in [
    ("linear OLS", LinearRegression()),
    ("deep tree", DecisionTreeRegressor(min_samples_leaf=5, random_state=42)),
]:
    sizes, tr, va = learning_curve(model, X_pool, y_pool, train_sizes=[100, 200, 400, 800, 1600, 3200],
                                   cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
    for n, a, b in zip(sizes, tr.mean(axis=1), va.mean(axis=1)):
        print(f"{name:15s} n={n:5d}  train R2 {a:6.3f}  validation R2 {b:6.3f}  gap {a - b:6.3f}")
```

Read the right-hand ends. **Linear OLS** starts with a big gap (it overfits 100 rows), but by 3,200 rows training and validation R² have met at about 0.30 and 0.28: a small gap at a mediocre score is **high bias** — more rows will not help; richer features or a more flexible model might. **The deep tree** is the opposite: training R² stays near 0.77 while validation R² stays below zero at every size, a gap of about 0.95 that barely moves. That is **high variance** — the tree memorises its training rows. At this scale more data is not closing the gap, so the remedy is to constrain the model (a shallower tree, larger leaves, or averaging many trees in a random forest — Lesson 3.3).

### Nested Cross-Validation Example

Choosing `alpha` by cross-validation and then reporting that same cross-validation score is optimistic: the score was used to pick the winner. Nested CV puts the tuning loop inside an outer evaluation loop:

```python
from sklearn.model_selection import GridSearchCV

outer = KFold(n_splits=5, shuffle=True, random_state=42)
inner = KFold(n_splits=3, shuffle=True, random_state=42)
param_grid = {"ridge__alpha": [0.1, 1.0, 10.0, 100.0, 1000.0]}

outer_scores = []
for train_idx, test_idx in outer.split(X_train):
    search = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), param_grid,
                          cv=inner, scoring="neg_mean_squared_error")
    search.fit(X_train[train_idx], y_train[train_idx])
    mse = mean_squared_error(y_train[test_idx], search.predict(X_train[test_idx]))
    outer_scores.append(mse)
    print(f"  fold: best alpha = {search.best_params_['ridge__alpha']}, held-out MSE = {mse:.3f}")

print(f"Nested CV MSE: {np.mean(outer_scores):.3f} +/- {np.std(outer_scores, ddof=1):.3f}")
```

The nested score is your honest estimate of how the *whole procedure* — "tune alpha by 3-fold CV, then fit" — will perform on new data. It is usually somewhat worse than the best inner-CV score, and the gap grows with the number of configurations you try. Notice also that different outer folds may pick different alphas: that spread is itself information about how stable your tuning is.

## Try It Yourself

**Exercise A (easy).** Plot `train_mse` and `test_mse` versus polynomial degree for the sine data. Mark the sweet spot and the noise floor `sigma^2 = 0.04`. Explain in one sentence what each region of the plot represents.

**Exercise B (medium).** For the degree-1 Lasso on the credit data, print the names of the features with non-zero coefficients, sorted by absolute coefficient value. Then sweep `alpha` over `[0.001, 0.003, 0.01, 0.03, 0.1, 0.3]` and plot the number of non-zero coefficients against `alpha`.

**Exercise C (hard).** Implement a bootstrap bias-variance estimator on the sine problem, where you know the truth: draw 200 fresh training sets of 40 points with `sample_sine_training_set` (in `shared/mlfp03/ex_2.py`), fit a degree-1, degree-6 and degree-20 polynomial to each, and at 100 fixed test points compute bias² (squared gap between the average prediction and `sin(2 pi x)`) and variance (spread of the 200 predictions). Check that bias² + variance + 0.04 approximately equals the measured test MSE.

## Cross-References

- **Module 2, Lesson 2.1** Bayesian priors and posteriors — directly connects to the Bayesian interpretation of regularisation.
- **Module 2, Lesson 2.5** Linear regression — the base model we are regularising.
- **Module 2, Lesson 2.2** Bessel's correction — appears again in CV variance estimates (`ddof=1`).
- **Forward link:** Lessons 3.3 and 3.4 rely on CV for model comparison.
- **Forward link:** Lesson 3.7 uses Bayesian optimisation to search the hyperparameter space.

## Deeper Dive: Regularisation Path and the Lasso Solution Path

Lasso and Ridge have a beautiful property: as you sweep `lambda` from infinity down to zero, the coefficients trace a piecewise-linear path for Lasso (piecewise-linear because the L1 penalty is piecewise-linear) and a smooth curve for Ridge. This path reveals which features enter the model first.

```python
from sklearn.linear_model import lars_path
import matplotlib.pyplot as plt

alphas, _, coefs = lars_path(X_train, y_train, method="lasso")
for i, feat in enumerate(feature_names):
    plt.plot(-np.log10(alphas + 1e-6), coefs[i], label=feat)
plt.xlabel("-log10(alpha)")
plt.ylabel("Coefficient")
plt.legend()
```

Features that enter early (at high `lambda`) are the ones most correlated with what the model has not yet explained — Lasso picks them first. Features that enter last add little once the early ones are in. Treat the order as a rough ranking, not a verdict: among strongly correlated features, Lasso tends to pick one and leave its twins out.

## Deeper Dive: Why L2 Has a Closed-Form Solution and L1 Does Not

The Ridge loss is smooth everywhere. Setting its gradient to zero gives a closed-form solution:

```
beta_ridge = (X^T X + lambda * I)^(-1) X^T y
```

This always exists because `X^T X + lambda * I` is positive definite for `lambda > 0`. No iterative optimisation needed.

The Lasso loss has kinks at `beta_j = 0` because `|beta_j|` is not differentiable there. No closed form exists. Instead, Lasso requires iterative algorithms:

- **Coordinate descent**: update one coefficient at a time, holding others fixed. Each update is a soft-threshold operation. Scikit-learn's default.
- **LARS (Least Angle Regression)**: traces the entire regularisation path efficiently by following the kinks.
- **ISTA/FISTA**: proximal gradient methods.

The absence of a closed form makes Lasso slightly slower, but the benefit — sparse solutions — is often worth it.

## The CV-Standard-Deviation Rule (One-Standard-Error Rule)

Suppose 5-fold CV gives MSE of (3.2, 3.4, 3.1, 3.5, 3.3) for `alpha = 1` and (3.0, 3.1, 3.2, 3.3, 3.1) for `alpha = 10`. The mean for `alpha = 10` is lower, so you pick it. But look at the standard deviations — they overlap. Is the difference statistically meaningful?

The **one-standard-error rule** (Breiman et al., 1984, from the CART book) says: pick the simplest model whose CV score is within one standard error of the best. "Simplest" usually means the most regularised. The rule's logic: all models within one SE are statistically indistinguishable, so pick the one with the best generalisation properties, which is typically the most regularised.

```python
rows = []
for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0]:
    mse = -cross_val_score(make_pipeline(StandardScaler(), Ridge(alpha=alpha)),
                           X_train, y_train, cv=cv, scoring="neg_mean_squared_error")
    se = mse.std(ddof=1) / np.sqrt(len(mse))
    rows.append((alpha, mse.mean(), se))
    print(f"alpha={alpha:>7}: CV MSE = {mse.mean():.3f} +/- {se:.3f}")

best_alpha, best_mean, best_se = min(rows, key=lambda r: r[1])
chosen = max(alpha for alpha, mean, _ in rows if mean <= best_mean + best_se)
print(f"lowest CV MSE at alpha={best_alpha}; one-SE rule picks alpha={chosen}")
```

The rule picks the largest `alpha` whose mean CV error is within one standard error of the best. This protects you from overfitting your hyperparameter search.

## Reflection Questions

1. If you have 10 observations and 100 features, should you use Ridge or Lasso? Why?
2. A colleague reports 5-fold CV accuracy of 0.91 for their tuned XGBoost. You report 0.87 from nested 5x3 CV on the same data. Whose number is the honest generalisation estimate? Why are they different?
3. You are predicting quarterly earnings for 100 public companies. You have 40 quarters of history. Which CV strategy do you use? Why?
4. Write the Bayesian interpretation of Elastic Net. What is the corresponding prior?
5. Derive the closed-form Ridge solution by differentiating the Ridge loss with respect to `beta` and setting the gradient to zero.
6. A regularised model with `lambda = 0` is just unregularised. A model with `lambda -> infinity` predicts the mean. Intuitively, where is "enough regularisation"? How do you find it?

---

<a id="lesson-33"></a>

# Lesson 3.3 — The Complete Supervised Model Zoo

## Why This Matters

Consider an e-commerce team building a customer churn model (an illustrative composite). The ML team's first attempt used logistic regression. It worked reasonably well — 0.74 AUC. The head of data science insisted they try "something more modern". They tried a deep neural network. It reached 0.76 AUC after two weeks of tuning. They tried XGBoost. It reached 0.83 AUC in an afternoon. They tried a random forest. It reached 0.82 AUC in twenty minutes.

What the team had re-learned is one of the more stable empirical findings in ML: **on medium-sized tabular data, tree-based ensembles usually match or beat neural networks** with far less tuning (see, for example, Grinsztajn, Oyallon and Varoquaux, 2022, "Why do tree-based models still outperform deep learning on typical tabular data?"). It is a strong default, not a law — and as this lesson's own leaderboard shows, sometimes a simpler family wins.

But the story has another layer. When the team shipped the random forest, the legal team asked: "Can you explain why the model rejected this specific customer?" The random forest could not give a simple answer. They ended up adding a decision tree as a fallback model for the "explainability path" — slightly worse accuracy, but every prediction came with a rule.

This lesson is about the complete supervised model zoo: Support Vector Machines, K-Nearest Neighbours, Naive Bayes, Decision Trees, and Random Forests. Each has a mathematical soul, a best-case scenario, and a failure mode. You need all five in your vocabulary.

## Core Concepts

### Support Vector Machines

Imagine two clouds of points in 2D — one labelled positive, one negative. A linear classifier is a line that separates them. If the points are linearly separable, there are infinitely many such lines. Which one should you choose?

SVM picks the line that has the **widest margin** — the largest possible gap between the line and the nearest points from each class. The points that sit on the margin edges are called **support vectors**; they are the only points that matter for the classifier. Move any other point slightly, and the decision boundary does not change.

Why the widest margin? Because wider margins generalise better. A narrow margin means the boundary is sensitive to perturbations; a wide margin gives the boundary room to be wrong without flipping predictions.

**The hard-margin SVM.** For linearly separable data, the optimisation problem is:

```
minimise   (1/2) ||w||^2
subject to y_i (w^T x_i + b) >= 1  for all i
```

The decision function is `f(x) = sign(w^T x + b)`. The margin width is `2 / ||w||`, so minimising `||w||^2` maximises the margin.

**The soft-margin SVM.** Real data is usually not linearly separable. We allow some points to violate the margin by introducing slack variables `xi_i >= 0`:

```
minimise   (1/2) ||w||^2 + C * Sum_i xi_i
subject to y_i (w^T x_i + b) >= 1 - xi_i,  xi_i >= 0
```

The parameter `C` controls the trade-off: small `C` tolerates many margin violations (smoother boundary, higher bias), large `C` punishes violations (tighter boundary, higher variance). `C` is a regularisation knob.

### SVM Dual Formulation and the Kernel Trick

The primal problem is convex quadratic in `w` and `b`. Its Lagrangian dual is:

```
maximise   Sum_i alpha_i - (1/2) Sum_{i,j} alpha_i alpha_j y_i y_j (x_i^T x_j)
subject to Sum_i alpha_i y_i = 0,  0 <= alpha_i <= C
```

The solution gives `w = Sum_i alpha_i y_i x_i`, and only the points with `alpha_i > 0` contribute — the support vectors. The prediction for a new point `x` is:

```
f(x) = sign(Sum_i alpha_i y_i (x_i^T x) + b)
```

Notice the inner products `x_i^T x`. Everything the dual cares about is this inner product. Now comes the trick: **replace `x_i^T x_j` with any symmetric positive semi-definite function `K(x_i, x_j)`**. This implicitly maps the data into a higher-dimensional space and does the linear SVM there, without ever computing the coordinates in that space.

Common kernels:

- **Linear**: `K(x, y) = x^T y`. Same as no kernel.
- **Polynomial**: `K(x, y) = (gamma x^T y + r)^d`. Captures polynomial interactions up to degree `d`.
- **RBF (Gaussian)**: `K(x, y) = exp(-gamma ||x - y||^2)`. The default for non-linear SVM. `gamma` controls the width of the Gaussian.
- **Sigmoid**: `K(x, y) = tanh(gamma x^T y + r)`. Rarely used in practice.

**When to use SVM.** Small-to-medium datasets (up to ~50k observations), high-dimensional features, clear margin of separation. Text classification was a classic SVM win before transformers dominated. SVMs do not scale well to millions of rows (training is `O(n^2)` to `O(n^3)`) and their hyperparameters (`C`, `gamma`) require careful tuning.

### K-Nearest Neighbours

KNN is the simplest supervised learning algorithm imaginable. To predict the label of a new point `x`:

1. Compute the distance from `x` to every point in the training set.
2. Find the `k` nearest neighbours.
3. For classification, return the majority class among the `k` neighbours. For regression, return their average.

There is no "training" in the usual sense — you just memorise the training set. Everything happens at prediction time.

**Distance metrics.** The choice of distance matters.

- **Euclidean**: `d(x, y) = sqrt(Sum_j (x_j - y_j)^2)`. The default.
- **Manhattan**: `d(x, y) = Sum_j |x_j - y_j|`. Prefers axis-aligned differences.
- **Cosine**: `d(x, y) = 1 - (x^T y) / (||x|| ||y||)`. Useful when magnitudes do not matter (text, embeddings).

**Choosing k.** Small `k` = low bias, high variance. Large `k` = high bias, low variance. The standard procedure: cross-validate over `k in {1, 3, 5, 7, 11, 15, 21, 31}` and pick the best. Use odd values for binary classification to avoid ties.

**The curse of dimensionality.** KNN has a serious flaw in high dimensions. In a `d`-dimensional unit hypercube, the volume of a small ball around any point is `O(r^d)`, which vanishes as `d` grows. To capture any fraction of the data, the ball must grow so large that it is no longer "local". Equivalently: **all pairs of points become roughly equidistant** as `d -> infinity`.

More formally: let `x_1, x_2, ..., x_n` be independent uniform draws from `[0, 1]^d`. Let `r_min` be the distance from the origin to the nearest point and `r_max` the distance to the farthest. Then:

```
(r_max - r_min) / r_min -> 0  as d -> infinity
```

The "nearest" neighbour is no longer meaningfully nearer than the farthest. KNN breaks. In practice, KNN is useless beyond about 30–50 features unless you first reduce dimensionality.

**When to use KNN.** Small datasets, low dimensionality, smooth decision boundaries. Image similarity search in feature space. A quick baseline before anything fancy.

### Naive Bayes

Naive Bayes applies Bayes' theorem with a strong assumption:

```
P(y | x_1, x_2, ..., x_d) proportional_to P(y) * P(x_1, ..., x_d | y)
```

The naive assumption is that the features are conditionally independent given the class:

```
P(x_1, ..., x_d | y) = Prod_j P(x_j | y)
```

This is almost never true in practice. Features are correlated: income and education, age and experience. Naive Bayes ignores all that and multiplies independently.

Amazingly, it often works well anyway. The classifier does not need the probabilities to be calibrated — it just needs to rank classes correctly. Getting the ranking right is a much weaker requirement than getting the probabilities right, and the independence assumption often preserves rankings even when it corrupts calibration.

**Variants.**

- **GaussianNB**: assume each feature is Gaussian within each class. Works for continuous features.
- **MultinomialNB**: assume features are counts (e.g., word counts in a document). Classic for text.
- **BernoulliNB**: assume features are binary (word present / absent).

**When to use Naive Bayes.** Text classification (spam filters, sentiment analysis). A fast baseline to compare everything else against. Low-data regime where you cannot afford to overfit.

### Decision Trees

A decision tree is a flowchart. Each internal node asks a question ("`income > 50000`?"), each leaf predicts a label. To classify a new point, walk from the root to a leaf, following the branches whose conditions are satisfied.

**How trees are built.** Start with all training points in the root. For each feature and each candidate threshold, measure how much the split reduces impurity. Choose the feature-threshold pair that reduces impurity most. Split the node into two children. Recurse on each child. Stop when a stopping criterion is met (max depth, minimum samples per leaf, purity threshold).

**Impurity measures for classification.**

**Gini impurity:**

```
G = 1 - Sum_k p_k^2
```

where `p_k` is the fraction of samples in class `k` at a node. A pure node (all one class) has `G = 0`; a maximally mixed two-class node (50/50) has `G = 0.5`.

**Entropy:**

```
H = -Sum_k p_k log_2 p_k
```

A pure node has `H = 0`; a 50/50 split has `H = 1`.

**Information gain** is the entropy drop from a split:

```
IG = H(parent) - Sum_j (|child_j| / |parent|) * H(child_j)
```

Gini and entropy usually produce similar trees. Gini is cheaper to compute (no log), so it is the default in scikit-learn. Entropy has a cleaner information-theoretic interpretation. Prefer Gini unless you have a reason to use entropy.

**For regression**, the impurity measure is variance: a split is good if it reduces the within-node variance.

**Pre-pruning (stopping early).** Limit the tree before it overfits.

- `max_depth`: maximum number of levels.
- `min_samples_split`: don't split a node with fewer samples.
- `min_samples_leaf`: require at least this many samples in each leaf.
- `max_leaf_nodes`: cap the total number of leaves.

**Post-pruning.** Grow the tree to full depth, then prune back subtrees that do not improve validation accuracy. Cost-complexity pruning (Breiman et al.) is the standard algorithm: `R_alpha(T) = R(T) + alpha |T|`, balancing error against tree size.

**When to use decision trees.** Interpretability is the main reason. A single tree's predictions can be explained as an if-then-else chain. They handle mixed numeric and categorical data without preprocessing. They are weak alone but form the atoms of random forests and gradient boosting.

### Random Forests

A single decision tree has high variance — it changes a lot when you perturb the training data. Ensemble many trees and you get a model that is far more stable. Random Forests are bagged decision trees with two tweaks:

1. **Bootstrap aggregation (bagging)**: train each tree on a random bootstrap sample of the data (sample with replacement, same size as the original). Because bootstraps differ, the trees differ.
2. **Feature subsampling**: at each split, consider only a random subset of features. This decorrelates the trees, because different trees are forced to use different features.

At prediction time, the forest votes (for classification) or averages (for regression). The forest's variance is much lower than a single tree's, while bias is roughly the same. That is why random forests generalise better.

**Out-of-bag estimation.** Because each bootstrap sample is drawn with replacement from `n` observations, each observation has probability `(1 - 1/n)^n` of being excluded. As `n -> infinity`, this probability approaches `e^{-1} ≈ 0.368`. So about 36.8% of the observations are out-of-bag (OOB) for each tree. You can use the OOB samples as a free validation set: for each observation, average the predictions of only the trees that did not see it. This gives you a generalisation estimate without holding out data.

**Feature importance.** Random forests report feature importance by measuring how much each feature contributes to impurity reduction across all trees. This is a free side effect of training; no extra computation needed.

**When to use Random Forests.** Default tabular model when you want a strong baseline with minimal tuning. Robust to feature scaling, handles missing values gracefully, and rarely catastrophically wrong. Beats most specialised models on small-to-medium datasets.

### Model Selection Framework

When should you use each model family? Here is a rough decision guide.

- **Linear/logistic with regularisation**: when you want interpretability, speed, and a baseline. Start here.
- **SVM**: medium-sized data, high-dimensional features, when a clear margin exists. Text, bioinformatics.
- **KNN**: small data, low dimensions, smooth boundaries. Rarely a production choice.
- **Naive Bayes**: text, fast baseline, very small data. Good calibration is not a goal.
- **Decision Trees**: interpretability is the primary requirement.
- **Random Forests**: strong tabular default, minimal tuning, robust.
- **Gradient Boosting (Lesson 3.4)**: maximal tabular performance, accepts tuning cost.

## Kailash Engine: TrainingPipeline

Kailash's `TrainingPipeline` runs one train-evaluate-register cycle on a polars frame. You describe the job with three small objects, and the engine does the rest:

- a **`FeatureSchema`** (Lesson 3.1) naming the feature columns and the row-identifier column;
- a **`ModelSpec(model_class=..., hyperparameters=..., framework=...)`** naming the estimator by its import path (for example `"sklearn.ensemble.RandomForestClassifier"` or `"lightgbm.LGBMClassifier"`);
- an **`EvalSpec(metrics=[...], split_strategy="holdout", test_size=0.2)`** saying how to hold out evaluation rows and what to measure.

`await pipeline.train(data, schema, model_spec, eval_spec, experiment_name)` fits the model on the training part, scores the held-out part, and registers the fitted model in the `ModelRegistry` you gave the pipeline (new versions start in the `staging` stage — Lesson 3.7). It returns a `TrainingResult` with `.metrics` and `.model_version`.

Three behaviours of the installed version (kailash-ml 2.2) are worth knowing before you trust its numbers:

- The engine's `"f1"` is the **support-weighted** F1 across both classes (`average="weighted"`), not the F1 of the positive class — so it will not match `sklearn.metrics.f1_score(y, pred)`.
- `split_strategy="stratified_kfold"` is accepted, but the engine scores **only the first fold**. For a genuine k-fold comparison of model families, use scikit-learn's `cross_validate` as in the worked example, then train the chosen model through the pipeline.
- Metrics that need predicted probabilities beyond AUC (`average_precision`, `log_loss`, `brier_score_loss`) are skipped by the engine's evaluator; compute them yourself from the registered model's `predict_proba`.

The last block of the worked example trains the winning family through the engine.

## Worked Example: All Five Models on E-Commerce Churn

Following Exercise 3, we train SVM, KNN, Naive Bayes, a decision tree and a random forest on the same churn data, with the same folds, and compare them against a do-nothing baseline.

Four columns must go before anything else. `customer_id` is an identifier; `review_text` and `product_categories` are free text; and `days_since_last_order` **defines the label** — the dataset marks a customer as churned exactly when that column exceeds 180 days, so keeping it lets a one-split tree score 100% (target leakage, Lesson 3.1). SVM training scales roughly quadratically with rows, so we work with a 5,000-customer sample and hold out 1,000 of them first:

```python
import polars as pl
from kailash_ml import PreprocessingPipeline
from kailash_ml.interop import to_sklearn_input
from shared import MLFPDataLoader

churn = (
    MLFPDataLoader().load("mlfp03", "ecommerce_customers.parquet")
    .drop("customer_id", "review_text", "product_categories", "days_since_last_order")
    .sample(n=5_000, shuffle=True, seed=42)
)
test_df, dev_df = churn.head(1_000), churn.tail(4_000)   # hold out test rows first

pipe = PreprocessingPipeline()                            # encodings fitted on dev rows only
fitted = pipe.setup(dev_df, target="churned", train_size=0.8, seed=42, normalize=False,
                    categorical_encoding="ordinal", imputation_strategy="median")
dev = pl.concat([fitted.train_data, fitted.test_data])
test = pipe.transform(test_df)

feature_names = [c for c in dev.columns if c != "churned"]
X, y, _ = to_sklearn_input(dev, feature_columns=feature_names, target_column="churned")
X_test, y_test, _ = to_sklearn_input(test, feature_columns=feature_names, target_column="churned")
print(X.shape, f"churn rate {y.mean():.3f}")
```

Churners are the **majority** here (about 74.5%), which changes how you read every metric: a model that says "churn" to everyone already scores 74.5% accuracy. Put that model in the table.

```python
import time

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

models = {
    "Always churn":  DummyClassifier(strategy="constant", constant=1),
    "SVM (RBF)":     SVC(kernel="rbf", C=1.0, gamma="scale"),
    "KNN (k=25)":    KNeighborsClassifier(n_neighbors=25),
    "GaussianNB":    GaussianNB(),
    "Decision tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random forest": RandomForestClassifier(n_estimators=200, random_state=42),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    start = time.perf_counter()
    # the scaler is refitted inside every fold; SVM and KNN need it, trees ignore it
    res = cross_validate(make_pipeline(StandardScaler(), model), X, y, cv=cv,
                         scoring=["accuracy", "f1", "roc_auc"])
    print(f"{name:14s} acc {res['test_accuracy'].mean():.3f}  F1 {res['test_f1'].mean():.3f}  "
          f"AUC {res['test_roc_auc'].mean():.3f} +/- {res['test_roc_auc'].std(ddof=1):.3f}  "
          f"({time.perf_counter() - start:.1f}s)")
```

Measured on this sample (5-fold CV, 4,000 rows):

| Model         | Accuracy | F1 (churn) | ROC-AUC |
| ------------- | -------- | ---------- | ------- |
| Always churn  | 0.745    | 0.854      | 0.500   |
| SVM (RBF)     | 0.786    | 0.870      | 0.721   |
| KNN (k=25)    | 0.768    | 0.862      | 0.744   |
| GaussianNB    | 0.784    | 0.863      | 0.791   |
| Decision tree | 0.779    | 0.864      | 0.761   |
| Random forest | 0.777    | 0.863      | 0.775   |

Three lessons hide in this table. First, **F1 on the majority class barely separates anything** — "always churn" already scores 0.854 — so compare accuracy and AUC against the baseline row, not F1 alone. Second, every model beats the baseline, but only by a few accuracy points: with the label-defining column removed, the remaining features carry modest signal. Third, **no family wins everywhere**: the humble Gaussian Naive Bayes has the best AUC on this data, ahead of the forest, while the SVM has the best accuracy but the weakest ranking. Your numbers may differ slightly with a different sample; the AUC standard deviations (about ±0.02) tell you how much of the gap between neighbours is noise.

**Train the chosen family through `TrainingPipeline`.** Once a family is chosen, the engine trains it, scores a holdout and registers it. The registry needs a database; use an absolute SQLite path (relative `sqlite:///` paths are resolved from the filesystem root by some Kailash adapters):

```python
import asyncio
from pathlib import Path

from kailash.db import ConnectionManager
from kailash_ml import ModelRegistry, TrainingPipeline
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec
from kailash_ml.types import FeatureField, FeatureSchema

dev_rows = dev.with_columns(pl.int_range(0, dev.height, dtype=pl.Int64).alias("row_id"))
schema = FeatureSchema(
    name="churn_input",
    features=[FeatureField(f, "float64") for f in feature_names],
    entity_id_column="row_id",
)


async def train_forest():
    conn = ConnectionManager(f"sqlite:///{Path('mlfp03_models.db').resolve()}")
    await conn.initialize()
    try:
        pipeline = TrainingPipeline(feature_store=None, registry=ModelRegistry(conn))
        return await pipeline.train(
            data=dev_rows,
            schema=schema,
            model_spec=ModelSpec(
                model_class="sklearn.ensemble.RandomForestClassifier",
                hyperparameters={"n_estimators": 200, "random_state": 42},
            ),
            eval_spec=EvalSpec(metrics=["accuracy", "f1", "auc"], split_strategy="holdout", test_size=0.2),
            experiment_name="churn_random_forest",
        )
    finally:
        await conn.close()


result = asyncio.run(train_forest())
print(result.metrics, "registered as version", result.model_version.version, "in", result.model_version.stage)
```

The engine reports holdout accuracy about 0.78 and AUC about 0.77 — consistent with the cross-validation table — and an `f1` of about 0.76, lower than the table's 0.86 because it is the support-weighted F1, not the churn-class F1.

### Computing Gini Impurity by Hand

Suppose a node contains 100 customers: 70 churned, 30 retained. The Gini impurity is:

```
G = 1 - (70/100)^2 - (30/100)^2
  = 1 - 0.49 - 0.09
  = 0.42
```

Now split on `order_count > 15` (illustrative counts):

- Left child (15 orders or fewer): 60 customers, 60 churned, 0 retained. `G_L = 1 - 1 - 0 = 0`.
- Right child (more than 15 orders): 40 customers, 10 churned, 30 retained. `G_R = 1 - 0.0625 - 0.5625 = 0.375`.

Weighted child impurity:

```
G_children = (60/100) * 0 + (40/100) * 0.375 = 0.15
```

Gini drop (analogous to information gain):

```
Delta G = 0.42 - 0.15 = 0.27
```

A good split. The left child is pure — every customer reaching it is predicted to churn. The right child is still mixed (10 churned, 30 retained) and will be split again.

### OOB Computation Demonstration

```python
from sklearn.model_selection import cross_val_score

rf = RandomForestClassifier(n_estimators=500, oob_score=True, random_state=42).fit(X, y)
print(f"OOB accuracy: {rf.oob_score_:.3f}")

cv_acc = cross_val_score(RandomForestClassifier(n_estimators=500, random_state=42),
                         X, y, cv=cv, scoring="accuracy").mean()
print(f"5-fold CV accuracy: {cv_acc:.3f}")
```

On this sample both print about 0.779. OOB gives you a free CV-quality estimate from a single fit; for small datasets that is valuable because CV must split the data further.

## Try It Yourself

**Exercise A (easy).** Train KNN with `k = 1, 3, 5, 11, 21, 51` on the churn data (scaler inside the pipeline, same folds as the worked example). Plot cross-validated AUC vs `k`. What shape does the curve take? Where is the optimal `k`?

**Exercise B (medium).** Compute the curse of dimensionality empirically. Sample 1000 points uniformly from `[0, 1]^d` for `d in {2, 5, 10, 50, 200}`. For each `d`, compute the ratio `(r_max - r_min) / r_min` where `r_min` and `r_max` are the distances from the origin to the nearest and farthest points. Plot the ratio against `d`. How fast does it shrink?

**Exercise C (hard).** Write `manual_rf_predict(trees, X_new)` that takes a list of trained decision trees and a new observation, and returns the majority-vote prediction by calling each tree's `predict`. Then compute a confidence score as the fraction of trees that voted for the majority class. Test your function against scikit-learn's `RandomForestClassifier.predict_proba`.

## Cross-References

- **Module 2, Lesson 2.1** Bayesian thinking connects directly to Naive Bayes.
- **Lesson 3.2** Cross-validation and bias-variance — used to compare the five models here.
- **Forward link:** Lesson 3.4 takes the Random Forest intuition and replaces bagging with boosting.
- **Forward link:** Lesson 3.6 uses TreeSHAP to explain tree ensembles like the forest here (applied to the credit model).

## Deeper Dive: SVM Slack and the Hinge Loss

The soft-margin SVM can be re-expressed as minimising a loss function: **hinge loss** plus L2 regularisation.

Starting from the constrained form with slack variables `xi_i`:

```
minimise (1/2) ||w||^2 + C * Sum_i xi_i
subject to y_i (w^T x_i + b) >= 1 - xi_i, xi_i >= 0
```

At optimum, `xi_i = max(0, 1 - y_i (w^T x_i + b))`. Substituting back:

```
minimise (1/2) ||w||^2 + C * Sum_i max(0, 1 - y_i (w^T x_i + b))
```

Define the hinge loss `L_hinge(y, f(x)) = max(0, 1 - y f(x))`. The SVM objective becomes:

```
(1/2) ||w||^2 + C * Sum_i L_hinge(y_i, f(x_i))
```

This is just L2-regularised hinge loss. The hinge loss is zero when the prediction is correct and confidently beyond the margin (`y f(x) >= 1`), positive otherwise. This view unifies SVM with other linear classifiers — logistic regression is L2-regularised log loss, SVM is L2-regularised hinge loss. Only the loss function differs.

## Deeper Dive: KNN Distance Weighting

Standard KNN gives each of the `k` neighbours an equal vote. Distance-weighted KNN gives closer neighbours more weight:

```
prediction(x) = Sum_{i in N_k(x)} w_i y_i / Sum_{i in N_k(x)} w_i
```

with `w_i = 1 / d(x, x_i)^2` or `w_i = exp(-d(x, x_i)^2 / h^2)` (Gaussian kernel).

Distance weighting lets you use larger `k` without blurring the local estimate, because far-away neighbours barely contribute. Scikit-learn: `KNeighborsClassifier(weights="distance")`.

## Deeper Dive: Naive Bayes with Laplace Smoothing

MultinomialNB counts word occurrences per class. If a word never appears in class `C` during training but appears in a test document, the likelihood `P(word | C) = 0`, making the whole document probability zero (because the independence assumption multiplies).

**Laplace smoothing** (add-one smoothing) fixes this:

```
P(word_j | C) = (count(word_j, C) + alpha) / (Sum_j count(word_j, C) + alpha * V)
```

where `V` is the vocabulary size and `alpha` is the smoothing parameter (default 1.0 in scikit-learn). Every word gets a small non-zero probability even if unseen. This is the single most important detail in Naive Bayes implementations.

## Deeper Dive: Tree Pruning Mechanics

Cost-complexity pruning (ccp) is the canonical post-pruning algorithm. Define:

```
R_alpha(T) = R(T) + alpha * |T|
```

where `R(T)` is the tree's total leaf impurity and `|T|` is the number of leaves. Start from the fully grown tree `T_max`. Find the subtree that increases `R` least per leaf removed:

```
alpha_eff(subtree) = (R(pruned) - R(unpruned)) / (|pruned| - |unpruned|)
```

Prune the subtree with the smallest `alpha_eff`. Repeat. This produces a sequence of nested trees `T_max = T_0 > T_1 > ... > T_root`, each with a corresponding `alpha`. Use CV on `alpha` to pick the best tree in the sequence.

`DecisionTreeClassifier(ccp_alpha=...)` in scikit-learn exposes this.

## Reflection Questions

1. You have a dataset with 10 features, 100 observations, and a binary target. Which model do you try first, and why?
2. A colleague suggests using KNN with `k = 1` for their credit scoring model ("it's the most faithful to the data"). Why is this a bad idea?
3. Why does feature subsampling in random forests reduce tree correlation?
4. Derive the OOB probability `(1 - 1/n)^n -> 1/e` by taking the logarithm and using `log(1 - x) ≈ -x`.
5. Why does Naive Bayes often produce well-ranked but poorly-calibrated probabilities?
6. What is the difference between pre-pruning (`max_depth`) and post-pruning (`ccp_alpha`)? When would you prefer each?

---

<a id="lesson-34"></a>

# Lesson 3.4 — Gradient Boosting Deep Dive

## Why This Matters

From 2015 onwards XGBoost became the default winning tool for tabular competitions — its authors report that 17 of the 29 winning solutions published on Kaggle's blog in 2015 used it (Chen & Guestrin, 2016). When LightGBM appeared, it matched XGBoost on accuracy while training markedly faster on large data. When CatBoost appeared, it handled categorical features natively without the one-hot explosion that plagued the other two. Today, if you are building a tabular model and you are not trying at least one gradient boosting library, you are leaving accuracy on the table.

Gradient boosting is the dominant algorithm on tabular data. It deserves its own lesson not just because it is popular, but because understanding it unlocks a cluster of important ideas: second-order optimisation, regularised tree learning, histogram-based splitting, and the long-running debate between accuracy and speed.

This lesson covers:

- Why boosting reduces bias (whereas bagging reduces variance).
- The XGBoost second-order Taylor derivation, step by step.
- LightGBM's Gradient-based One-Side Sampling and histogram bins.
- CatBoost's ordered boosting and why it prevents target leakage.
- How to choose between the three libraries for a given problem.

## Core Concepts

### Boosting vs Bagging

Random Forests are a **bagging** method: build many high-variance models independently and average them. Averaging reduces variance because independent errors cancel. Bias is unchanged — the average of biased models is a biased model.

Boosting takes the opposite approach: build models **sequentially**, where each new model tries to correct the errors of the previous ones. The next model focuses on what the previous ones got wrong. This reduces bias, because each model adds capacity targeted at mistakes.

Formally, boosting builds an additive model:

```
F_M(x) = Sum_{m=1}^{M} gamma_m * h_m(x)
```

where each `h_m` is a weak learner (typically a shallow decision tree) and `gamma_m` is its contribution weight. Training is sequential: `h_{m+1}` is chosen to minimise the residual error of `F_m`.

### AdaBoost (Historical Warmup)

AdaBoost (Freund and Schapire, 1995) was the first practical boosting algorithm. It works by reweighting training examples: misclassified points get higher weights, correctly classified points get lower weights, and the next tree is trained on the reweighted data. After all trees are trained, the final classifier is a weighted vote of the individual trees, with better trees getting heavier votes.

AdaBoost was revolutionary when it appeared but has been largely superseded by gradient boosting. The key insight it taught the field was that combining many weak learners could outperform a single strong learner.

### Gradient Boosting: The General Framework

Gradient boosting (Friedman, 1999) frames boosting as **gradient descent in function space**. The idea: we want to minimise a loss `L(F)` over the space of functions `F`. At each step, compute the gradient of the loss with respect to the current model's predictions, and fit a weak learner to that gradient. Then update the model.

More concretely, suppose the current model is `F_{m-1}`. The loss is:

```
L = Sum_i l(y_i, F_{m-1}(x_i))
```

The "gradient" of the loss with respect to the predictions at point `i` is:

```
g_i = dl(y_i, F_{m-1}(x_i)) / dF_{m-1}(x_i)
```

For squared error loss, `l(y, F) = (1/2)(y - F)^2`, so `g_i = -(y_i - F_{m-1}(x_i))` — the negative residual. Gradient boosting on squared error reduces to fitting each new tree to the residuals of the current model. Elegantly simple.

The update rule is:

```
F_m(x) = F_{m-1}(x) + eta * h_m(x)
```

where `h_m` is a decision tree fit to the **negative** gradients `-g_i` (for squared error, the residuals `y_i - F_{m-1}(x_i)`), and `eta` is the learning rate. The tree already points downhill, so it is **added**: a step along the negative gradient is gradient descent in function space. Typical values of `eta` are 0.01 to 0.1. Small `eta` with many trees usually outperforms large `eta` with few trees, because it allows finer corrections.

## Mathematical Foundations: XGBoost's Second-Order Derivation

XGBoost (Chen and Guestrin, 2016) extends gradient boosting with a second-order Taylor expansion of the loss. This is the derivation that every ML engineer should have seen at least once.

### The Objective

XGBoost's regularised objective is:

```
Obj = Sum_i l(y_i, F_{m-1}(x_i) + f_m(x_i)) + Omega(f_m) + (regularisation on earlier trees)
```

where `f_m` is the new tree being added. The regularisation term on the new tree is:

```
Omega(f) = gamma * T + (1/2) * lambda * Sum_{j=1}^{T} w_j^2
```

Here `T` is the number of leaves in the tree, `gamma` is a penalty per leaf, `w_j` is the weight (prediction) in leaf `j`, and `lambda` is the L2 penalty on leaf weights. This regularisation is the reason XGBoost is sometimes described as "regularised gradient boosting".

### Second-Order Taylor Expansion

Taylor-expand the loss around the current prediction `F_{m-1}(x_i)`:

```
l(y_i, F_{m-1}(x_i) + f_m(x_i)) ≈ l(y_i, F_{m-1}(x_i))
                                 + g_i * f_m(x_i)
                                 + (1/2) * h_i * f_m(x_i)^2
```

where:

```
g_i = partial l(y_i, F_{m-1}(x_i)) / partial F_{m-1}(x_i)        [first derivative]
h_i = partial^2 l(y_i, F_{m-1}(x_i)) / partial F_{m-1}(x_i)^2    [second derivative]
```

Drop the constant term `l(y_i, F_{m-1}(x_i))` (it does not depend on `f_m`). The objective simplifies to:

```
Obj ≈ Sum_i [g_i * f_m(x_i) + (1/2) * h_i * f_m(x_i)^2] + Omega(f_m)
```

### Optimal Leaf Weights

A tree partitions the input space into `T` disjoint leaves. Let `I_j` be the set of samples that fall into leaf `j`. In leaf `j`, all samples get the same prediction `w_j`. So the objective becomes:

```
Obj ≈ Sum_{j=1}^{T} [ (Sum_{i in I_j} g_i) * w_j + (1/2) * (Sum_{i in I_j} h_i) * w_j^2 ] + gamma * T + (1/2) * lambda * Sum_j w_j^2
```

Define `G_j = Sum_{i in I_j} g_i` and `H_j = Sum_{i in I_j} h_i`. Then:

```
Obj ≈ Sum_{j=1}^{T} [ G_j * w_j + (1/2) * (H_j + lambda) * w_j^2 ] + gamma * T
```

This is a quadratic in each `w_j`, and the quadratics are independent across leaves. Differentiate with respect to `w_j`:

```
dObj/dw_j = G_j + (H_j + lambda) * w_j = 0
```

Solve:

```
w_j^* = -G_j / (H_j + lambda)
```

This is the optimal leaf weight. Substituting back into the objective:

```
Obj^* = -(1/2) * Sum_{j=1}^{T} G_j^2 / (H_j + lambda) + gamma * T
```

Memorise this formula — it is the score XGBoost uses to evaluate a candidate tree structure.

### The Split Gain Formula

Now consider splitting a leaf into a left child and a right child. Let `G_L`, `H_L` be the gradient/hessian sums of the left child, and `G_R`, `H_R` for the right child. Before the split, the parent had score:

```
-(1/2) * (G_L + G_R)^2 / (H_L + H_R + lambda)
```

After the split, the children have combined score:

```
-(1/2) * [G_L^2 / (H_L + lambda) + G_R^2 / (H_R + lambda)]
```

The gain from the split (reduction in objective, i.e. improvement) is:

```
Gain = (1/2) * [ G_L^2 / (H_L + lambda) + G_R^2 / (H_R + lambda) - (G_L + G_R)^2 / (H_L + H_R + lambda) ] - gamma
```

**This is the XGBoost split gain formula.** XGBoost scans all possible splits at every node and picks the one with the highest gain. If the best gain is negative, the split is rejected — this is how `gamma` prevents over-splitting. High `gamma` = fewer splits = smaller trees = more bias, less variance.

Notice the structure:

- `G_j^2 / (H_j + lambda)` measures how much "pull" each leaf has. Leaves with a large summed gradient (lots of error pointing the same way) contribute more. A small hessian means the loss is flat in that region — for log-loss `h = p(1 - p)`, which is smallest when the model is already **confident** (`p` near 0 or 1) and largest at `p = 0.5` — so a confident-but-wrong leaf gets a large weight `-G/(H + lambda)`; `lambda` keeps that weight from exploding.
- `lambda` in the denominator shrinks the gain; it is the L2 regularisation on leaf weights.
- `gamma` is a flat tax per split; it controls tree size directly.

These two regularisers (`lambda` and `gamma`) are what make XGBoost more robust than plain gradient boosting.

### Summary of XGBoost Hyperparameters

- `n_estimators`: number of boosting rounds (trees).
- `learning_rate` (eta): shrinkage per tree. Smaller means slower learning, usually better generalisation.
- `max_depth`: maximum tree depth. Controls complexity per tree.
- `min_child_weight`: minimum sum of hessians in a leaf. Prevents overfitting on noisy leaves.
- `reg_lambda`: L2 penalty on leaf weights (our `lambda`).
- `reg_alpha`: L1 penalty on leaf weights (Lasso-style sparsity in leaves).
- `gamma`: minimum loss reduction for a split (our `gamma`).
- `subsample`: fraction of rows used per tree (row subsampling).
- `colsample_bytree`: fraction of features used per tree.

## LightGBM: Histograms and GOSS

LightGBM (Ke et al., 2017) is XGBoost's faster cousin. It introduces two key innovations.

### Histogram-Based Split Finding

Exact greedy split finding — XGBoost's original `tree_method="exact"` — considers every unique feature value as a candidate split point (after sorting). Modern XGBoost defaults to a histogram method too, so the speed gap between the libraries is smaller than it once was. For a feature with `n` unique values, that is `n - 1` candidates. Across `d` features and `n` samples, the cost per tree is `O(n * d)`.

LightGBM discretises each feature into a fixed number of bins (default 255). Instead of considering every unique value, it considers only the bin boundaries. This reduces the cost to `O(bins * d)`, which is constant in `n`. Histogram construction itself is `O(n)`, but it is a much simpler scan.

The approximation is remarkably tight: binning to 255 quantiles usually sacrifices less than 0.01 AUC, often none at all, while running five to ten times faster.

### Gradient-Based One-Side Sampling (GOSS)

Boosting spends most of its time on samples the model has already learned well. Their gradients are small, so they barely contribute to split decisions, but they still cost computation. GOSS asks: why not skip them?

The GOSS recipe:

1. Sort samples by absolute gradient in descending order.
2. Keep the top `a%` (e.g., 20%) — these are the "important" samples with large gradients.
3. From the remaining `(1 - a) × N` samples, randomly draw `b × N` — note that `b` is a fraction of the **full** dataset (e.g. `b = 0.1` means 10% of all rows).
4. When computing split gains, upweight the small-gradient samples by a factor of `(1 - a) / b` to compensate for subsampling.

This preserves the expected value of the gradient sums while using only an `a + b` fraction of the data. Typical settings (a = 0.2, b = 0.1) cut the data used per split to 30% with minimal accuracy loss.

The upweighting factor `(1 - a) / b` is crucial. It ensures that the expected sum of gradients in the sampled set equals the sum in the full set, so the gradient statistics behind each split gain are unbiased (the gain itself, a ratio of squares, is approximately so).

### Leaf-Wise Tree Growth

Most tree learners grow depth-wise: expand all nodes at depth `d` before moving to depth `d + 1`. LightGBM grows leaf-wise: always expand the leaf whose split gives the largest gain. This produces deeper, more unbalanced trees with the same number of leaves, and usually better accuracy. It is also more prone to overfitting on small datasets, so set `num_leaves` conservatively (e.g., 31–127 for most tabular problems).

## CatBoost: Ordered Boosting and Native Categorical Handling

CatBoost (Prokhorenkova et al., 2018) focuses on two problems: target leakage in standard gradient boosting and the inefficiency of one-hot encoding for high-cardinality categoricals.

### Target Leakage in Standard Boosting

Consider computing gradients. For sample `i`, the gradient `g_i` depends on the current model's prediction for `i`, which depends on the trees trained so far, which were trained on samples including `i`. So `g_i` is not an unbiased estimate — the model has seen the target of sample `i` when computing it.

This leakage is subtle but causes real overfitting, especially when categorical encoding is involved. Target encoding (replacing a category with its mean target value) is a particularly bad offender: the target encoding of `zipcode = 048622` uses the labels of other `048622` samples, but those other samples are the same rows being used to compute gradients.

### Ordered Boosting

CatBoost's fix is elegant. Order the samples randomly. When computing the gradient for sample `i`, use only samples `1, ..., i-1` to train the auxiliary model that computes the gradient. This guarantees that sample `i`'s own target never influences its own gradient. Similarly, target encodings for sample `i` are computed from samples earlier in the ordering.

The cost is that you need multiple orderings to get stable gradients (CatBoost uses several "permutation trees"), but the result is a model that is provably resistant to target leakage.

### Native Categorical Handling

Rather than one-hot encoding a category with 10,000 levels into 10,000 columns, CatBoost stores the category directly and uses ordered target statistics as the feature value. Combined with ordered boosting, this avoids the leakage that normally plagues target encoding.

For high-cardinality categorical features (zip codes, SKUs, user IDs), CatBoost is often the best choice out of the box.

### When to Choose Which Library

- **XGBoost**: the standard. When you want maximum flexibility, the best documentation, and the library most likely to be supported everywhere. Slightly slower than LightGBM.
- **LightGBM**: when training speed matters. Large datasets. Iterative experimentation. Pair with careful `num_leaves` tuning.
- **CatBoost**: when you have high-cardinality categoricals and cannot afford manual encoding. When you want protection from target leakage.

On most benchmarks, the three are within 1 AUC point of each other when properly tuned. The choice is about engineering ergonomics, not accuracy.

## Kailash Engine: TrainingPipeline (and Where AutoMLEngine Fits)

`TrainingPipeline` (Lesson 3.3) trains any of the three boosters — the `ModelSpec` just names it, for example `ModelSpec(model_class="lightgbm.LGBMClassifier", framework="lightgbm", hyperparameters={...})`. Exercises 6–8 train their LightGBM credit model exactly this way, and Lesson 3.7 wraps the same call in a workflow node and a hyperparameter search.

For a head-to-head comparison of libraries with early stopping, however, you need control the engine does not expose (an `eval_set` per library, library-specific early-stopping arguments), so the worked example below calls XGBoost, LightGBM and CatBoost directly and keeps the evaluation protocol identical by hand.

`AutoMLEngine` sits one level higher: it runs a governed search over model families and hyperparameters, with cost tracking and an audit trail, given a search space and a trial function. It is built for automated, budgeted retraining rather than for a first comparison, and no Module 3 exercise uses it; learn the manual comparison first so you can judge what an automated search reports.

## Worked Example: Credit Scoring with Three Boosters

Following Exercise 4, we train XGBoost, LightGBM and CatBoost on the Singapore credit-scoring data and compare them. Three splits keep the comparison honest: **train** rows fit the trees, **validation** rows decide when to stop adding trees and which library wins, and **test** rows are used once at the end. Early stopping on the test set would quietly tune on it, and its score would no longer be honest.

```python
import polars as pl
from kailash_ml import PreprocessingPipeline
from kailash_ml.interop import to_sklearn_input
from shared import MLFPDataLoader

credit = (
    MLFPDataLoader().load("mlfp02", "sg_credit_scoring.parquet")
    .drop("customer_id", "future_default_indicator")   # identifier + planted leak (Lesson 3.1)
    .sample(fraction=1.0, shuffle=True, seed=42)
)
test_df, dev_df = credit.head(20_000), credit.tail(80_000)   # hold out test rows first

pipe = PreprocessingPipeline()                                 # imputation + ordinal codes fitted on dev rows
fitted = pipe.setup(dev_df, target="default", train_size=0.8, seed=42, normalize=False,
                    categorical_encoding="ordinal", imputation_strategy="median")
feature_names = [c for c in fitted.train_data.columns if c != "default"]


def to_xy(frame):
    X, y, _ = to_sklearn_input(frame, feature_columns=feature_names, target_column="default")
    return X, y.astype(int)


X_train, y_train = to_xy(fitted.train_data)       # 64,000 rows: fit
X_val, y_val = to_xy(fitted.test_data)           # 16,000 rows: early stopping and model choice
X_test, y_test = to_xy(pipe.transform(test_df))  # 20,000 rows: touched once, at the end
print(len(feature_names), "features;", f"default rate {y_train.mean():.3f}")
```

Thirty-three features remain, and 12.9% of applicants default. Tree models need no scaling (`normalize=False`); the categoricals are ordinal-encoded so all three libraries see identical inputs. Now train each booster with a generous tree budget and let early stopping on the validation rows choose the number of trees:

```python
import time

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

boosters = {
    "XGBoost": xgb.XGBClassifier(
        n_estimators=2000, learning_rate=0.05, max_depth=6, reg_lambda=1.0,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        early_stopping_rounds=50, random_state=42,
    ),
    "LightGBM": lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.05, num_leaves=31, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1,
    ),
    "CatBoost": CatBoostClassifier(
        iterations=2000, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
        early_stopping_rounds=50, random_seed=42, verbose=False,
    ),
}

fitted_models = {}
for name, model in boosters.items():
    start = time.perf_counter()
    if name == "LightGBM":
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    elif name == "XGBoost":
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    else:
        model.fit(X_train, y_train, eval_set=(X_val, y_val))
    p_val = model.predict_proba(X_val)[:, 1]
    fitted_models[name] = model
    print(f"{name:9s} val AUC {roc_auc_score(y_val, p_val):.3f}  val AP {average_precision_score(y_val, p_val):.3f}  "
          f"log loss {log_loss(y_val, p_val):.3f}  ({time.perf_counter() - start:.1f}s)")
```

Measured on validation, the three are practically tied: ROC-AUC about 0.795–0.797, average precision about 0.375–0.379, log loss about 0.314. Average precision of 0.38 against a base rate of 0.129 is roughly a threefold lift over random ranking. Early stopping halted every library after a few hundred trees or fewer — well short of the 2,000 allowed. Training time differs far more than accuracy: on a laptop XGBoost and LightGBM take seconds, CatBoost several times longer.

Only now touch the test set, once, with the library chosen on validation:

```python
best = max(fitted_models,
           key=lambda n: average_precision_score(y_val, fitted_models[n].predict_proba(X_val)[:, 1]))
p_test = fitted_models[best].predict_proba(X_test)[:, 1]
print(f"Chosen on validation: {best}. "
      f"Test AUC {roc_auc_score(y_test, p_test):.3f}, test AP {average_precision_score(y_test, p_test):.3f}")
```

The test numbers (AUC about 0.80, AP about 0.38) agree with validation, which is what you expect when no decision was made on the test rows. With differences this small, the honest conclusion is "the three libraries are equivalent on this data; choose on speed and engineering fit". Compare that with the leaky version: train the same LightGBM with `future_default_indicator` left in and test AUC jumps above 0.99 — a result that should send you looking for a leak, not reaching for a celebration.

### Computing Split Gain by Hand

Suppose a node has 10 samples with gradients:

```
g = [-0.8, -0.7, -0.6, -0.5, 0.1, 0.2, 0.4, 0.5, 0.6, 0.8]
h = [ 0.2,  0.2,  0.2,  0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]
```

With `lambda = 1.0`, `gamma = 0.1`.

Parent: `G = Sum(g) = 0.0`, `H = Sum(h) = 2.0`. Score component: `0.0^2 / (2.0 + 1.0) = 0`.

Consider splitting into left (first 5 samples) and right (last 5):

- Left: `G_L = -0.8 - 0.7 - 0.6 - 0.5 + 0.1 = -2.5`, `H_L = 1.0`. Term: `(-2.5)^2 / (1.0 + 1.0) = 6.25 / 2.0 = 3.125`.
- Right: `G_R = 0.2 + 0.4 + 0.5 + 0.6 + 0.8 = 2.5`, `H_R = 1.0`. Term: `(2.5)^2 / 2.0 = 3.125`.

```
Gain = (1/2) * [3.125 + 3.125 - 0] - 0.1
     = (1/2) * 6.25 - 0.1
     = 3.125 - 0.1
     = 3.025
```

Positive and large — the split is clearly worth taking. The optimal leaf weights are:

```
w_L^* = -G_L / (H_L + lambda) = 2.5 / 2.0 = 1.25
w_R^* = -G_R / (H_R + lambda) = -2.5 / 2.0 = -1.25
```

These are the raw score contributions each leaf adds to its samples. The actual tree output passes through a shrinkage of `eta` per round.

## Try It Yourself

**Exercise A (easy).** Train a LightGBM classifier with `num_leaves in {7, 15, 31, 63, 127, 255}` on the credit data. Plot validation AUC versus `num_leaves`. Which value overfits? Which underfits?

**Exercise B (medium).** Pick one feature from the credit dataset and build a partial dependence curve by hand: sweep the feature across 20 values, for each value set the feature in the entire validation set to that value and record the mean predicted probability. Plot. Interpret the shape.

**Exercise C (hard).** Implement a minimal gradient booster. Using scikit-learn's `DecisionTreeRegressor(max_depth=3)` as the base learner, write a loop that fits 100 trees sequentially, each on the negative gradient of squared error loss. Compare the resulting predictions with scikit-learn's `GradientBoostingRegressor` with the same settings (`learning_rate`, `max_depth=3`, `n_estimators=100`). They should agree closely; small differences come from its default `criterion="friedman_mse"` split score.

## Cross-References

- **Lesson 3.2** Regularisation — the `lambda` and `gamma` here are the same idea.
- **Lesson 3.3** Decision Trees and Random Forests — boosting uses trees as base learners.
- **Forward link:** Lesson 3.5 will calibrate these models' probabilities with Platt scaling.
- **Forward link:** Lesson 3.6 uses TreeSHAP to explain boosted tree predictions efficiently.
- **Forward link:** Lesson 3.7 will tune these models with Bayesian optimisation.

## Deeper Dive: Learning Rate and Shrinkage

Boosting updates `F_m = F_{m-1} + eta * f_m(x)`. The learning rate `eta` (typically 0.01 to 0.1) shrinks each tree's contribution. Why not just set `eta = 1`?

Small `eta` means each tree corrects only a fraction of the residual. The next tree still sees substantial error. More trees are needed, but the final model is more robust because no single tree dominates. Think of `eta` as a regulariser: it prevents the model from over-committing to any one direction too quickly.

Empirically, `eta = 0.05` with `n_estimators = 500` usually outperforms `eta = 0.5` with `n_estimators = 50`. The rule of thumb: halve `eta`, double `n_estimators`. Stop when validation loss no longer improves (early stopping).

## Deeper Dive: Early Stopping

Training with a fixed `n_estimators` is wasteful — usually the validation loss bottoms out long before the last tree is built. Early stopping monitors validation loss after each tree and stops when it has not improved for `k` consecutive rounds (typically 50).

```python
import lightgbm as lgb

model = lgb.LGBMClassifier(n_estimators=5000, learning_rate=0.02, random_state=42)
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    callbacks=[lgb.early_stopping(stopping_rounds=50)],
)
print(f"Best iteration: {model.best_iteration_}")
```

Early stopping is the single most important trick in gradient boosting production code. It prevents both under-training (too few trees) and over-training (memorisation).

## Deeper Dive: Understanding Gradients and Hessians by Loss

The XGBoost derivation used generic `g_i` and `h_i` — first and second derivatives of the loss. For common losses:

**Squared error** `L(y, F) = (1/2)(y - F)^2`:

- `g = F - y` (negative residual)
- `h = 1`

**Logistic loss** (binary classification with `F = logit`): `L = -y log(sigmoid(F)) - (1 - y) log(1 - sigmoid(F))`:

- `g = sigmoid(F) - y = p - y`
- `h = p(1 - p)`

**Multiclass log loss** (K classes): softmax and multiclass cross-entropy give per-class gradients and hessians.

**Huber loss** (robust regression): behaves like squared error for small errors and like absolute error for large errors, bounding the influence of outliers.

The beauty of XGBoost's formulation is that you can plug in any twice-differentiable loss function and the machinery works. Custom losses (focal loss, ranking loss) are implemented this way.

## Reflection Questions

1. Why does boosting reduce bias whereas bagging reduces variance?
2. In the split gain formula, what happens if `lambda -> infinity`? What about `gamma -> infinity`?
3. GOSS uses an upweighting factor `(1 - a) / b`. Derive why this specific factor preserves the expected sum of gradients.
4. You train XGBoost with `n_estimators = 10000` and no early stopping. Your validation AUC is worse than with `n_estimators = 500`. What is happening and how do you fix it?
5. Write the gradient and hessian for logistic loss, starting from `L = -y log p - (1 - y) log(1 - p)` with `p = sigmoid(F)`.
6. CatBoost's ordered boosting costs more memory and training time. When is the extra cost justified?

---

<a id="lesson-35"></a>

# Lesson 3.5 — Model Evaluation, Imbalance, and Calibration

## Why This Matters

Picture a bank's fraud team (an illustrative composite; the numbers are chosen to make the point). Their new fraud detection model was reported to have **99.6% accuracy**. Management was delighted. The model went live. A week later, the fraud team called: "We haven't caught a single fraudster."

The base rate of fraud in the dataset was 0.4%. A model that predicted "no fraud" for every transaction would achieve 99.6% accuracy — exactly what the model was doing. Accuracy is a catastrophic metric for imbalanced problems because the majority class dominates the score. The bank swapped to area under the precision-recall curve (AUC-PR). Their 99.6% accuracy model's AUC-PR was 0.09. A random ranking scores the base rate, 0.004, so 0.09 is better than random — but far too low to be useful: most of the transactions it ranked highest were legitimate.

The bank's second lesson was calibration. They asked the model for "high-risk" transactions (predicted probability > 0.8) and expected 80% of those to actually be fraud. In reality, only 34% were. The model ranked transactions correctly but its probabilities were meaningless. They learned about **Platt scaling** and recalibrated the model. After calibration, a transaction with `p = 0.8` was fraud about 78% of the time. The business could finally set thresholds based on probabilities.

This lesson covers:

- The complete metrics taxonomy for classification and regression.
- Why accuracy fails on imbalanced data, and what to use instead.
- Class imbalance solutions: SMOTE, cost-sensitive learning, focal loss.
- Probability calibration: Platt scaling, isotonic regression, Brier score.
- How to read a calibration plot.

## Core Concepts

### The Complete Metrics Taxonomy

**Classification metrics.**

Start from the confusion matrix. For binary classification:

```
                Predicted Positive  Predicted Negative
Actual Positive        TP                 FN
Actual Negative        FP                 TN
```

From these four numbers, derive:

- **Accuracy** = `(TP + TN) / (TP + FP + TN + FN)`. Fraction correct. Useless on imbalanced data.
- **Precision** = `TP / (TP + FP)`. Of the items predicted positive, what fraction actually are positive. Answer to: "when the model says yes, how often is it right?"
- **Recall** (sensitivity, true positive rate) = `TP / (TP + FN)`. Of the actual positives, what fraction did we catch. Answer to: "of all the positives, how many did we find?"
- **Specificity** (true negative rate) = `TN / (TN + FP)`. Of the actual negatives, what fraction did we correctly label negative.
- **F1 score** = `2 * (precision * recall) / (precision + recall)`. Harmonic mean of precision and recall.
- **False positive rate** (FPR) = `FP / (FP + TN)` = `1 - specificity`.

**Threshold-dependent vs threshold-independent metrics.** All of the above depend on a threshold (default 0.5). A single confusion matrix is a snapshot at one threshold. Threshold-independent metrics let you evaluate the classifier's ranking quality without committing to a threshold.

- **ROC-AUC**: area under the ROC curve (TPR vs FPR as threshold varies). Interpretation: the probability that a random positive has a higher predicted probability than a random negative. Range 0.5 (random) to 1.0 (perfect).
- **AUC-PR (average precision)**: area under the precision-recall curve. More informative than ROC-AUC on imbalanced data because it does not reward true negatives.
- **Log loss** (cross-entropy): `-1/N * Sum_i [y_i log(p_i) + (1 - y_i) log(1 - p_i)]`. Penalises confident wrong predictions heavily. The proper scoring rule for probabilistic classifiers.

**When to use which.**

| Situation                       | Metric                |
| ------------------------------- | --------------------- |
| Balanced classes                | Accuracy or F1        |
| Imbalanced classes              | AUC-PR, F1            |
| Ranking matters (any threshold) | ROC-AUC or AUC-PR     |
| Probabilistic output needed     | Log loss, Brier score |
| Business cost differs           | Custom cost matrix    |

**Regression metrics.**

- **R-squared**: fraction of variance explained. Range (−infinity, 1]. Beware: can be misleading when comparing across datasets.
- **Adjusted R-squared**: penalises extra features. `1 - (1 - R^2) * (n - 1) / (n - p - 1)`.
- **MAE** (mean absolute error): `1/N * Sum |y - y_hat|`. Robust to outliers.
- **MSE** (mean squared error): `1/N * Sum (y - y_hat)^2`. Penalises large errors more.
- **RMSE** (root mean squared error): `sqrt(MSE)`. Same units as the target.
- **MAPE** (mean absolute percentage error): `1/N * Sum |y - y_hat| / |y|`. Scale-free but undefined when `y = 0`.

### Why Accuracy Fails on Imbalanced Data

Suppose 99% of your transactions are legitimate and 1% are fraudulent. A constant-predictor that says "legit" to everything has 99% accuracy and zero business value. The problem is that accuracy weights every observation equally, so the majority class dominates.

Precision and recall fix this by focusing on the positive class:

- Precision asks: when I raise an alarm, am I usually right?
- Recall asks: when there is a fraud, do I catch it?

For fraud, you care deeply about recall — missing a fraud is expensive. You also care about precision — every alarm triggers a manual review that costs time. F1 balances both. AUC-PR summarises the precision-recall trade-off across all thresholds.

### Class Imbalance Solutions

**SMOTE (Synthetic Minority Over-sampling Technique).** For each minority-class point, find its `k` nearest minority-class neighbours. Generate a new synthetic point by interpolating between the point and a randomly chosen neighbour. Repeat until the classes are balanced.

SMOTE often helps when the minority class has enough samples to form clusters (say, 500+), and the problem is that there are too few relative to the majority. It often hurts when:

- The minority class is very small (under 100). Neighbours are unreliable.
- The data is high-dimensional. Interpolation in high-D produces unrealistic samples.
- The minority class has high variance or multimodal structure. Interpolation smears the modes.
- The boundary between classes is noisy. SMOTE amplifies noise near the boundary.

Treat SMOTE as one tool in the kit, not as a silver bullet.

**Cost-sensitive learning.** Instead of balancing the data, weight the loss function. Multiply the loss of each minority-class sample by a factor (typically `n_majority / n_minority`). Most scikit-learn models accept a `class_weight="balanced"` or `sample_weight` parameter that does this directly. Gradient boosting libraries have `scale_pos_weight` (XGBoost) or `is_unbalance` (LightGBM).

Cost-sensitive learning is often a better choice than SMOTE because it does not create synthetic samples — it just tells the model that mistakes on the minority class are expensive. The model adjusts its decision boundary accordingly.

**Business cost matrix.** Sometimes the cost of false positives and false negatives is known explicitly. For the credit-scoring case in Exercise 5, the (illustrative) cost matrix is:

| Actual \ Predicted | Predicted default (decline)       | Predicted good (approve)     |
| ------------------ | --------------------------------- | ---------------------------- |
| Actual default     | cost = 0 (loss avoided)           | S$10,000 (missed default, FN) |
| Actual good        | S$1,500 (good customer lost, FP)  | cost = 0                     |

The optimal threshold is then chosen to minimise expected cost, not to maximise F1 or accuracy. The math:

```
Expected cost(t) = FN_cost * P(y=1) * (1 - recall(t))
                 + FP_cost * P(y=0) * (1 - specificity(t))
```

Sweep the threshold `t`, compute expected cost, pick the `t` that minimises it. When a missed default costs more than six times a lost customer, the optimal threshold is well below 0.5 — you decline borderline applications because missing a real default costs far more than a false alarm. If the model's probabilities are calibrated, you do not even need the sweep: the optimum is `t* = c_FP / (c_FP + c_FN) = 1,500 / 11,500 ≈ 0.130` (derived in the Deeper Dive below).

### Focal Loss

Cross-entropy loss treats all errors equally. But for heavy imbalance, most training examples are easy negatives — the model is already 99% confident they are negative, and the loss contribution is tiny. The occasional hard example gets lost in the sea of easy ones. Focal loss down-weights the easy examples so the model focuses on hard ones.

Starting from binary cross-entropy with `p_t` the predicted probability of the true class:

```
CE(p_t) = -log(p_t)
```

Focal loss multiplies by a modulating factor `(1 - p_t)^gamma`:

```
FL(p_t) = -(1 - p_t)^gamma * log(p_t)
```

When `p_t` is close to 1 (easy example), `(1 - p_t)^gamma` is near zero, so the loss is down-weighted. When `p_t` is small (hard example), the factor is near 1 and the loss is preserved. The hyperparameter `gamma` controls the intensity; `gamma = 0` recovers cross-entropy, `gamma = 2` is the default suggested by Lin et al. (2017).

Often an additional class weight `alpha_t` is added to handle imbalance directly:

```
FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
```

This is the full form used in RetinaNet and many modern detection systems.

**Deriving the gradient.** Let `z` be the logit, `s = +1` if `y = 1` and `s = -1` if `y = 0`, so that `p_t = sigmoid(s * z)`. Differentiating `FL = -(1 - p_t)^gamma * log(p_t)` with the chain rule (`dp_t/dz = s * p_t * (1 - p_t)`) gives

```
dFL/dz = s * (1 - p_t)^gamma * (gamma * p_t * log(p_t) - (1 - p_t))
```

For `y = 1` this is `(1 - p)^gamma * (gamma * p * log(p) + p - 1)`; for `y = 0` it is `p^gamma * (p - gamma * (1 - p) * log(1 - p))`. With `gamma = 0` both collapse to cross-entropy's gradient `p - y`. The factor `(1 - p_t)^gamma` is what shrinks the gradient of easy examples (`p_t` near 1); hard examples (`p_t` small) keep most of theirs. Exercise 5 implements exactly this as a custom LightGBM objective.

### Probability Calibration

A classifier is **calibrated** if, among the instances it assigns probability `p`, the actual positive rate is approximately `p`. Formally:

```
P(y = 1 | p_hat = p) ≈ p  for all p in [0, 1]
```

Why does this matter? Because decisions depend on probabilities, not rankings. If you are deciding whether to offer a loan based on a 10% default threshold, you need the model's 10% to actually mean 10% — otherwise you are rejecting the wrong people.

Most models are not naturally calibrated:

- **Random forests** average many trees, and averaging rarely produces values near 0 or 1, so their probabilities tend to be pulled toward the middle — under-confident at the extremes.
- **SVMs** produce margin scores, not probabilities. Raw scores need to be mapped to probabilities.
- **Naive Bayes** multiplies feature likelihoods as if they were independent, which pushes probabilities toward 0 and 1 — over-confident.
- **Modern neural networks** also tend to be over-confident (Guo et al., 2017).
- **Gradient-boosted trees trained on log loss** are usually close to calibrated out of the box. What breaks them is what you do to them: class weights, `scale_pos_weight` and SMOTE all shift the predicted probabilities away from the true rates (the worked example measures this).

Classic boosting with exponential loss (AdaBoost) is different: Niculescu-Mizil and Caruana (2005) found it pushes predictions away from 0 and 1, producing the sigmoid-shaped reliability curve that Platt scaling corrects.

**Brier score** — a proper scoring rule that mixes calibration *and* discrimination:

```
BS = (1/N) * Sum_i (p_i - y_i)^2
```

A lower Brier score is better; 0 means every prediction was exactly right (a perfect predictor, not merely a calibrated one). The constant forecast "everyone has the base-rate probability `p`" is perfectly calibrated yet scores `p * (1 - p)` — about `0.129 × 0.871 ≈ 0.112` on the credit data. A calibrated model that also *discriminates* scores lower. Murphy (1973) split the score into three parts, `BS = reliability − resolution + uncertainty`: only the reliability term measures calibration, so a lower Brier score does not by itself prove better calibration. Read the reliability diagram (below) alongside it.

### Platt Scaling

Platt (1999) proposed the simplest calibration method: fit a sigmoid — a one-input logistic regression — to the model's output scores.

Let `s_i` be the model's raw score for observation `i`. Fit:

```
p_i = 1 / (1 + exp(A * s_i + B))
```

on a held-out calibration set, using the true labels. This is a one-dimensional logistic regression with two parameters `A` and `B`.

Platt scaling works well when the miscalibration follows a sigmoid shape — the classic case is SVM margins and AdaBoost-style boosting. It fails when the miscalibration has a different shape, for example the curved distortion a heavily class-weighted model produces; isotonic regression handles that.

### Isotonic Regression

Isotonic regression is a non-parametric alternative. It fits any monotonic function from scores to probabilities:

```
p_i = PAV(s_i)
```

where PAV is the pool-adjacent-violators algorithm (an `O(n)` algorithm for isotonic regression). It can capture any monotonic miscalibration but needs more data (500+ calibration samples) to avoid overfitting.

**Rule of thumb:**

- Small calibration set (< 1000): use Platt.
- Large calibration set and non-sigmoidal miscalibration: use isotonic.
- Always evaluate with Brier score on a separate held-out set.

### Reading a Calibration Plot

A calibration plot (reliability diagram) bins the predicted probabilities into deciles, then for each bin plots:

- X-axis: mean predicted probability in the bin.
- Y-axis: fraction of positives in the bin.

A perfectly calibrated model lies on the diagonal `y = x`. Deviations tell you how miscalibrated the model is:

- **Above the diagonal**: model under-predicts. It says 30% but 45% are actually positive.
- **Below the diagonal**: model over-predicts. It says 70% but only 50% are actually positive.

Two shapes are worth recognising:

- **Over-confident** (an inverted S): low bins sit *above* the diagonal and high bins *below* it. The model pushes probabilities too far toward 0 and 1 — when it says 5% the true rate is 15%, when it says 95% the true rate is 80%. Typical of Naive Bayes and modern neural networks.
- **Under-confident** (an S): low bins sit *below* the diagonal and high bins *above* it. The model squeezes probabilities toward the middle. Typical of random forests and AdaBoost-style boosting; Platt's sigmoid fit is designed for this shape.

A curve lying entirely below the diagonal is neither: it is **uniform over-prediction** — every probability is too high. That is exactly what class weighting does to a booster, as the worked example shows.

## Kailash Engine: Calibration with TrainingPipeline.calibrate

`TrainingPipeline.calibrate(model, X_val, y_val, method=...)` wraps an already-fitted classifier in a calibration map: `method="sigmoid"` is Platt scaling, `method="isotonic"` is isotonic regression. It is a coroutine (run it with `asyncio.run` or `await`), it needs no model registry (`TrainingPipeline(feature_store=None, registry=None)` is enough), and it expects the calibration rows as a polars `DataFrame` with the feature names plus a polars `Series` of labels. The worked example below shows the exact call.

The rule that makes calibration honest: **the calibration rows must be rows the model never trained on.** A model's predictions on its own training rows are over-confident, so a calibrator fitted there learns the wrong map. The worked example holds back 20% of the development rows for this (16,000 rows — plenty for isotonic regression), and the test rows stay untouched until the final report.

## Worked Example: Imbalanced Credit Scoring

Following Exercise 5. The split is the same as Lesson 3.4, except the second slice of the development rows is now the **calibration** set:

```python
import numpy as np
import polars as pl
from kailash_ml import PreprocessingPipeline
from kailash_ml.interop import to_sklearn_input
from shared import MLFPDataLoader

credit = (
    MLFPDataLoader().load("mlfp02", "sg_credit_scoring.parquet")
    .drop("customer_id", "future_default_indicator")   # identifier + planted leak (Lesson 3.1)
    .sample(fraction=1.0, shuffle=True, seed=42)
)
test_df, dev_df = credit.head(20_000), credit.tail(80_000)
pipe = PreprocessingPipeline()
fitted = pipe.setup(dev_df, target="default", train_size=0.8, seed=42, normalize=False,
                    categorical_encoding="ordinal", imputation_strategy="median")
feature_names = [c for c in fitted.train_data.columns if c != "default"]


def to_xy(frame):
    X, y, _ = to_sklearn_input(frame, feature_columns=feature_names, target_column="default")
    return X, y.astype(int)


X_train, y_train = to_xy(fitted.train_data)       # 64,000 rows: fit
X_cal, y_cal = to_xy(fitted.test_data)           # 16,000 rows: calibration and threshold checks
X_test, y_test = to_xy(pipe.transform(test_df))  # 20,000 rows: final report only
```

**Baseline (no imbalance handling):**

```python
import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, f1_score, roc_auc_score,
)

base = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
base.fit(X_train, y_train)
p_base = base.predict_proba(X_test)[:, 1]
pred_base = (p_base >= 0.5).astype(int)

print(f"Baseline AP {average_precision_score(y_test, p_base):.3f}  "
      f"ROC-AUC {roc_auc_score(y_test, p_base):.3f}  Brier {brier_score_loss(y_test, p_base):.4f}")
print(f"Accuracy at 0.5: {accuracy_score(y_test, pred_base):.3f} "
      f"(always 'repay' scores {1 - y_test.mean():.3f});  F1 at 0.5: {f1_score(y_test, pred_base):.3f}")
```

The ranking is decent — AP about 0.37 and ROC-AUC about 0.79 — and the Brier score (about 0.097) beats the base-rate forecast's 0.112. But look at the threshold-0.5 numbers: accuracy 0.873 against 0.869 for a model that approves everyone, and F1 of 0.18. At 0.5 the model flags almost nobody. Accuracy hides that; F1 exposes it; and as you will see, the right fix is the threshold, not the model.

**SMOTE:**

```python
from imblearn.over_sampling import SMOTE

X_sm, y_sm = SMOTE(random_state=42).fit_resample(X_train, y_train)
smote_model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=42, verbose=-1)
smote_model.fit(X_sm, y_sm)
p_smote = smote_model.predict_proba(X_test)[:, 1]
print(f"SMOTE AP {average_precision_score(y_test, p_smote):.3f}  Brier {brier_score_loss(y_test, p_smote):.4f}")

synthetic = X_sm[len(X_train):]
age = feature_names.index("age")
print(f"Synthetic rows with a non-integer age: {np.mean(synthetic[:, age] % 1 != 0):.1%}")
```

A surprise: SMOTE changes almost nothing here — AP and Brier match the baseline to three decimals. The second print explains why. SMOTE interpolates between real defaulters, so about 94% of its 47,000 synthetic applicants have a fractional age (and fractional counts of credit lines, dependents, late payments) — values no real applicant has. A booster learns that "fractional age" means "synthetic, therefore default", and on real applicants it falls back to what it learned from the real rows. SMOTE did not teach the model anything about real defaulters; it taught it to spot fabricated rows. Always inspect what SMOTE generates.

**Cost-sensitive learning:**

```python
pos_rate = y_train.mean()
weighted = lgb.LGBMClassifier(
    n_estimators=300, learning_rate=0.05, random_state=42, verbose=-1,
    scale_pos_weight=(1 - pos_rate) / pos_rate,   # n_negative / n_positive ≈ 6.75
)
weighted.fit(X_train, y_train)
p_w = weighted.predict_proba(X_test)[:, 1]
print(f"Weighted AP {average_precision_score(y_test, p_w):.3f}  Brier {brier_score_loss(y_test, p_w):.4f}  "
      f"mean p {p_w.mean():.3f} vs default rate {y_test.mean():.3f}")
```

`scale_pos_weight` multiplies the loss of every defaulter by `n_negative / n_positive` (about 6.75), so a missed default hurts the model about as much in total as all the negatives. The ranking barely moves (AP about 0.37), but the probabilities do: the average predicted default probability jumps to about 0.37 against a true rate of about 0.13, and the Brier score almost doubles (about 0.174). A weighted model's outputs are no longer probabilities.

**Calibrate on the held-out rows, then choose the threshold:**

```python
import asyncio
from sklearn.calibration import calibration_curve
from kailash_ml import TrainingPipeline

tp = TrainingPipeline(feature_store=None, registry=None)
calibrated = asyncio.run(tp.calibrate(
    weighted,
    pl.DataFrame(X_cal, schema=feature_names, orient="row"),
    pl.Series("default", y_cal),
    method="isotonic",
))
p_cal = calibrated.predict_proba(X_test)[:, 1]
print(f"Calibrated Brier {brier_score_loss(y_test, p_cal):.4f}  mean p {p_cal.mean():.3f}")

for label, p in [("weighted, raw", p_w), ("weighted, calibrated", p_cal)]:
    frac_pos, mean_pred = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
    print(f"{label:21s}", " ".join(f"{m:.2f}->{f:.2f}" for m, f in zip(mean_pred, frac_pos)))
```

The two reliability rows tell the story. The raw weighted model lies entirely below the diagonal — it says 0.81 where the observed default rate is 0.43, 0.38 where it is 0.10: uniform over-prediction. After isotonic calibration every bin is within about 0.02 of the diagonal, the mean prediction is back at 0.129, and the Brier score returns to about 0.098. (Isotonic regression maps ranges of scores to the same value, which costs a little AP — about 0.36 here.) Calibrating the weighted booster is not double counting: the weights changed how the trees were grown; the calibration map then restores the probabilities to the real default rate.

Now the threshold. With calibrated probabilities the cost-optimal threshold follows from the cost matrix alone, `t* = c_FP / (c_FP + c_FN)`. Check it on the calibration rows — never the test rows — and only then report the test cost:

```python
C_FN, C_FP = 10_000, 1_500             # illustrative costs in S$, as in Exercise 5
t_star = C_FP / (C_FP + C_FN)          # 0.130


def total_cost(y, p, t):
    pred = (p >= t).astype(int)
    return C_FN * np.sum((pred == 0) & (y == 1)) + C_FP * np.sum((pred == 1) & (y == 0))


grid = np.linspace(0.02, 0.60, 59)
p_cal_rows = calibrated.predict_proba(X_cal)[:, 1]
best_t = grid[np.argmin([total_cost(y_cal, p_cal_rows, t) for t in grid])]
print(f"t* from the formula {t_star:.3f}; best threshold on the calibration rows {best_t:.2f}")

for label, p, t in [
    ("calibrated, default 0.5", p_cal, 0.5),
    ("calibrated, t*", p_cal, t_star),
    ("RAW weighted, t* (wrong)", p_w, t_star),
]:
    print(f"{label:25s} test cost S${total_cost(y_test, p, t):>12,.0f}   flagged {np.mean(p >= t):.1%}")
```

The empirical search on the calibration rows lands on 0.13, exactly the formula's answer. On the 20,000 test applicants the illustrative costs come out at about S$24.0 million with the default 0.5 threshold (it flags 2% of applicants and misses most defaults), about S$14.9 million at `t*` on calibrated probabilities (it flags about 30%), and about S$20.4 million if you apply `t*` to the *uncalibrated* weighted probabilities — which flags 78% of applicants. The formula is only as good as the probabilities you feed it: weighting moves the boundary once, and a threshold derived for calibrated probabilities moves it again. Use **either** class weights followed by calibration, **or** an unweighted model — and then the Bayes threshold.

### Stacking and Blending

Two cheap ways to combine models you already have:

- **Blending** averages the base models' predicted probabilities (a soft vote), optionally weighted.
- **Stacking** trains a *meta-model* — usually a logistic regression — to combine the base models' predictions. The meta-model must learn from **out-of-fold** predictions; trained on in-sample predictions, it learns to trust whichever base model overfits most.

Kailash's `EnsembleEngine` does both. Each call refits clones of your base models on an internal 80% of the frame you pass and reports metrics on the remaining 20%. In kailash-ml 2.2 the base models must already be fitted when you pass them in (an engine quirk), and the frame you pass must contain only training rows:

```python
from kailash_ml import EnsembleEngine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

n = 10_000                                      # a training subsample keeps this quick
X_s, y_s = X_train[:n], y_train[:n]
train_frame = pl.DataFrame(X_s, schema=feature_names, orient="row").with_columns(pl.Series("default", y_s))

base_models = [
    lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=42, verbose=-1).fit(X_s, y_s),
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X_s, y_s),
    RandomForestClassifier(n_estimators=100, min_samples_leaf=20, random_state=42).fit(X_s, y_s),
]
engine = EnsembleEngine()
stacked = engine.stack(base_models, train_frame, target="default",
                       meta_model_class="sklearn.linear_model.LogisticRegression", fold=5)
blended = engine.blend(base_models, train_frame, target="default", method="soft")
print(f"stacked AUC {stacked.metrics['auc']:.3f}   blended AUC {blended.metrics['auc']:.3f}")
for model in base_models:
    print(f"  {type(model).__name__:22s} calibration-row AUC {roc_auc_score(y_cal, model.predict_proba(X_cal)[:, 1]):.3f}")
```

On this run the stacked and blended ensembles both score an AUC of about 0.77 on the engine's internal holdout, while the three base models score about 0.77 (LightGBM), 0.80 (logistic regression) and 0.79 (forest) on the calibration rows. (The two sets of numbers come from different rows and slightly different training sizes, so compare them loosely.) The honest reading: combining models bought nothing here. Ensembles help when the base models make *different* mistakes; on this data a plain logistic regression already ranks applicants as well as anything else, the three models largely agree, and there is little left to combine. Always compare an ensemble against its best single member on the same rows before paying for its complexity. Module 4 returns to `EnsembleEngine` for blending anomaly scores.

## Try It Yourself

**Exercise A (easy).** Plot the reliability diagram for both the uncalibrated and calibrated models on the credit dataset. Which one lies closer to the diagonal?

**Exercise B (medium).** Sweep `fp_cost` from S$10 to S$10,000 (keeping `fn_cost = S$10,000`). For each cost ratio, find the cost-minimising threshold on the calibration rows and compare it with `c_FP / (c_FP + c_FN)`. Plot the optimal threshold vs the cost ratio. What shape is the curve?

**Exercise C (hard).** Implement focal loss as a custom LightGBM objective function. Train with `gamma in {0, 0.5, 1, 2, 5}` and compare to cross-entropy. Does focal loss improve AP on this dataset?

## Cross-References

- **Module 2, Lesson 2.2** Sampling and the role of the sample mean — appears here as base-rate in the cost analysis.
- **Lesson 3.2** Cross-validation and held-out data — calibration and threshold choices are fitted on held-out rows for the same reason.
- **Lesson 3.4** Gradient boosting — the models we are calibrating.
- **Forward link:** Lesson 3.8 will use the Brier score as a production monitoring signal.

## Deeper Dive: ROC vs PR Curves on Imbalanced Data

ROC curves plot TPR (true positive rate) against FPR (false positive rate). Precision-Recall curves plot precision against recall. Both are threshold-sweeps over the classifier's scores.

For a rare-positive problem, ROC is misleading. FPR = FP / (FP + TN). The denominator is dominated by true negatives (the vast majority of samples). Adding even many false positives barely moves FPR. So the ROC curve can look great while precision is terrible.

PR curves do not have this problem. Precision = TP / (TP + FP). Adding false positives directly hurts precision. If your model is predicting lots of positives that are actually negatives, PR will show it immediately.

**Rule of thumb:** if the positive class is below about 20%, report AUC-PR (average precision) alongside — or instead of — ROC-AUC, and always quote the base rate next to it (a random ranking's AP equals the base rate). Above that, both are informative.

## Deeper Dive: Isotonic Regression by Pool-Adjacent-Violators

Isotonic regression fits a monotonically non-decreasing function to (score, label) pairs. The algorithm:

1. Sort samples by score ascending: `s_1 <= s_2 <= ... <= s_n`.
2. Initialise `p_i = y_i` for each.
3. Walk left to right. Whenever `p_i > p_{i+1}`, merge them into a block with `p = (p_i + p_{i+1}) / 2`. If merging causes a new violation with the block to the left, merge again.
4. Continue until no violations remain.

The result is a step function, non-decreasing, that minimises the squared error between calibrated probabilities and labels. PAV runs in `O(n)`.

Isotonic regression needs enough data per "plateau" to be reliable. With 500+ calibration samples, isotonic beats Platt. With fewer, the flexibility overfits and Platt wins.

## Deeper Dive: The Cost-Optimal Threshold, Derived

Given costs `c_FN` (false negative) and `c_FP` (false positive), and the classifier's predicted probability `p`, the optimal decision is to predict positive if the expected cost of predicting positive is lower than the expected cost of predicting negative:

```
c_FP * (1 - p) < c_FN * p
```

Solving:

```
p > c_FP / (c_FP + c_FN)
```

For Exercise 5's illustrative costs, `c_FP = S$1,500` and `c_FN = S$10,000`, the optimal threshold is `1,500 / 11,500 ≈ 0.130`. Any applicant with a calibrated default probability above 13% should be declined. This is a much lower threshold than the default 0.5, and it is the _principled_ answer given the cost matrix. (The derivation needs only calibrated probabilities and the two costs; class balance does not enter — with equal costs it gives 0.5 whatever the base rate.)

Of course, this assumes the classifier is calibrated. If the classifier is over-confident (probabilities too close to 0 or 1), the threshold derived from the cost matrix will be wrong. This is why calibration and thresholding are inseparable.

## Reflection Questions

1. Your model has ROC-AUC 0.95 but AP of 0.12 on a dataset with 0.5% positive rate. Is this model useful?
2. When is SMOTE helpful? When does it hurt? Give a specific example of each.
3. Why does Platt scaling use a logistic regression rather than a linear regression on model outputs?
4. Your stakeholder demands "90% accuracy or we can't ship". The base rate is 3%. What do you say?
5. Derive the optimal threshold formula `p > c_FP / (c_FP + c_FN)` from the expected cost minimisation.
6. You switch from cross-entropy to focal loss with `gamma = 2`. Validation AP improves by 0.02 but log loss gets worse. What is happening?

---

<a id="lesson-36"></a>

# Lesson 3.6 — Interpretability and Fairness

## Why This Matters

In November 2019, a major credit card company faced public outcry when users discovered that women were systematically given lower credit limits than men with equivalent financial profiles — including cases where married couples with shared finances received dramatically different limits. Customers reported that when they asked why, customer-service staff could not explain individual decisions beyond pointing to "the algorithm". Within days, the New York Department of Financial Services opened an investigation. Its 2021 report found no unlawful discrimination against women applicants — but it criticised how poorly the decisions had been explained to customers, and the reputational damage had already been done.

The problem was not just the disparity (though that was serious). It was the absence of an explanation. A model that cannot justify its decisions cannot be defended, corrected, or trusted. For consumer-facing ML — credit, hiring, healthcare, criminal justice — explainability is no longer optional. In Singapore, the Monetary Authority of Singapore's FEAT principles (Fairness, Ethics, Accountability and Transparency, 2018) ask financial institutions to make AI-driven decisions such as credit decisions fair and explainable, and the industry Veritas initiative publishes assessment methods for doing so. FEAT is guidance, not a statute — but a lender that cannot explain its model to a customer, an auditor or its own risk committee has a problem whatever the law says.

This lesson gives you two tools for explainability (SHAP and LIME) and one framework for fairness (the impossibility theorem). You will learn:

- How Shapley values allocate a prediction's total value to its input features.
- The four axioms that uniquely determine Shapley values.
- How TreeSHAP exploits tree structure for efficient computation.
- LIME as a model-agnostic alternative.
- The impossibility theorem: why you cannot simultaneously satisfy all fairness criteria.
- How to conduct a fairness audit.

## Core Concepts

### The Explanation Problem

For a random forest with 500 trees, how do you explain why it predicted a 73% default probability for one specific customer? You cannot read 500 trees. You need a summary that answers: "which features drove this prediction, and by how much?"

Two flavours of explanation:

1. **Global explanations**: what matters on average across the whole dataset. "Income is the most important feature overall."
2. **Local explanations**: what mattered for a single prediction. "For this customer, the model predicted 73% because of their $50k debt and only 2 years employment history."

Global explanations help you understand the model; local explanations help you defend individual decisions. SHAP gives you both.

### Shapley Values: The Intuition

Shapley values come from cooperative game theory (Shapley, 1953). Imagine three workers building a house together. They can produce 100 dollars of value. How do you split the 100 fairly among them?

The Shapley value for worker `i` is: average over all possible orderings of the workers, the marginal contribution of `i` when they join the coalition formed by those ordered before them. Concretely, if worker 1 alone produces 40, worker 2 alone produces 50, worker 3 alone produces 20, and all together produce 100:

- In the ordering (1, 2, 3): 1 contributes 40, 2 contributes (1+2)−(1) = let's say 70−40 = 30, 3 contributes 100−70 = 30.
- In each of the 6 possible orderings, compute each worker's marginal contribution.
- Average across orderings.

The resulting average is the Shapley value. It satisfies four properties that capture "fairness" in an axiomatic sense.

### The Four Shapley Axioms

1. **Efficiency** (additivity of contributions). The Shapley values sum to the total value: `Sum_i phi_i = v(all) - v(none)`. For an ML prediction, this means the SHAP values sum to the difference between the prediction and the average prediction (the "baseline").

2. **Symmetry**. If two features `i` and `j` contribute equally to every possible coalition (i.e., `v(S ∪ {i}) = v(S ∪ {j})` for all `S`), they get equal Shapley values.

3. **Dummy** (null player). If a feature contributes nothing to any coalition, its Shapley value is zero.

4. **Linearity** (additivity over games). If you have two prediction problems with values `v_1` and `v_2`, the Shapley value for the combined game is the sum: `phi_i(v_1 + v_2) = phi_i(v_1) + phi_i(v_2)`.

Shapley (1953) proved: **these four axioms uniquely determine the Shapley value**. Any other allocation method violates at least one. That is the foundation of SHAP's claim to be "principled".

### The Shapley Value Formula

Let `F` be the set of all features, `S` a subset of features (excluding `i`), and `f(S)` the model's prediction using only features in `S` (with the others marginalised out somehow). The Shapley value of feature `i` is:

```
phi_i = Sum_{S in F \ {i}} [|S|! * (|F| - |S| - 1)! / |F|!] * [f(S ∪ {i}) - f(S)]
```

The sum is over all subsets `S` not containing `i`. The weight is the combinatorial term that counts orderings: in how many orderings does feature `i` join after exactly the features in `S`? Dividing by `|F|!` gives the probability of that ordering.

The cost is exponential: `2^|F|` subsets. For a dataset with 50 features, that is 10^15 subsets. Unusable directly.

### Approximations: KernelSHAP and TreeSHAP

**KernelSHAP** (Lundberg & Lee, 2017) approximates Shapley values by sampling a manageable number of subsets and fitting a weighted linear regression. It is model-agnostic — works for any `f`. It is slow: computing one local explanation requires hundreds of model evaluations.

**TreeSHAP** (Lundberg et al., 2020) exploits the tree structure of decision trees, random forests, and gradient-boosted trees. By walking the tree and keeping track of how each feature affects each path, TreeSHAP computes exact Shapley values in polynomial time: `O(T * L * D^2)` where `T` is number of trees, `L` is max leaves, `D` is max depth. For a typical LightGBM model (500 trees, depth 8), TreeSHAP computes SHAP values for an entire dataset in seconds.

Always prefer TreeSHAP when the model is tree-based. It is exact, not an approximation, and orders of magnitude faster than KernelSHAP.

### SHAP Plots

**Summary plot**: one row per feature, sorted by mean absolute SHAP value. Each row is a scatter of points colored by feature value. A wide spread of SHAP values means the feature matters; color shows direction. This is the best single visualisation for model interpretation.

**Dependence plot**: SHAP value on the y-axis against feature value on the x-axis, one dot per sample. Reveals non-linear effects and interactions. Color by a second feature to see interactions visually.

**Waterfall plot**: for a single prediction, show how the features push the prediction from the baseline to the final value. The most intuitive local explanation — non-technical stakeholders understand it immediately.

**Force plot**: similar to waterfall but horizontal. Shows features pushing left (lower prediction) or right (higher prediction).

### LIME: Local Interpretable Model-Agnostic Explanations

LIME (Ribeiro et al., 2016) takes a different approach. To explain a prediction for a single point `x`:

1. Perturb `x` by sampling `N` points near it (with Gaussian noise or by randomly replacing feature values).
2. Predict labels for all `N` perturbed points using the original (complex) model.
3. Fit a simple interpretable model (usually sparse linear regression) to the `N` predictions, weighted by proximity to `x`.
4. The coefficients of the simple model are the explanation.

LIME's pros: works for any model, any data type (text, images, tabular). Visualisations are intuitive. Cons: explanations are local only (no global importance summary), sensitive to the perturbation strategy, and less theoretically grounded than SHAP.

**LIME vs SHAP in practice.** For tree-based tabular models, TreeSHAP is usually the better choice: exact, fast and axiomatically grounded (though, like every attribution method, its values describe the model, not causes, and are harder to read when features are strongly correlated). For image and text models where perturbations are the only option, both SHAP and LIME use sampling; SHAP has better theory but LIME's intuitive output is sometimes preferred for stakeholder communication.

### Fairness: The Impossibility Theorem

Suppose you have a credit scoring model and two groups `A` and `B` (say, by ethnicity). You want the model to be "fair". What does fair mean?

- **Demographic parity**: the fraction predicted positive should be equal across groups. `P(y_hat = 1 | G = A) = P(y_hat = 1 | G = B)`.
- **Equalized odds**: true positive rate and false positive rate should be equal across groups. `P(y_hat = 1 | y = 1, G = A) = P(y_hat = 1 | y = 1, G = B)` and similarly for `y = 0`.
- **Calibration parity**: predicted probabilities should be equally reliable across groups. `P(y = 1 | p_hat = p, G = A) = P(y = 1 | p_hat = p, G = B) = p`.

These all sound reasonable. The problem: **when the base rate of the positive outcome differs across groups, these criteria clash pairwise — in general no two of them can hold together**, the exceptions being degenerate models (a perfect predictor, or one that ignores the data). This is the impossibility theorem (Chouldechova, 2017; Kleinberg, Mullainathan and Raghavan, 2016). It is not "pick any two of three"; it is "pick one, and measure what you give up on the others".

**Sketch of the argument (calibration vs equalized odds).** For a yes/no decision in a group with base rate `p`, Chouldechova's identity links the error rates to the precision `PPV`:

```
FPR = p / (1 - p) * (1 - PPV) / PPV * TPR
```

Suppose two groups receive equally reliable decisions (equal `PPV`, the threshold-level version of calibration) and equal `TPR`. Then the identity forces their `FPR`s to differ whenever their base rates `p` differ — so equalized odds fails. Run the argument the other way and equal error rates force unequal `PPV`. Demographic parity clashes with both for a similar reason: if base rates differ, equal positive-prediction rates are only possible if the predictions are wrong at different rates in the two groups.

The theorem is a mathematical fact: you must choose. You must pick which fairness criterion matters most for your application, say why, and report how the others behave.

**Disparate impact ratio**. A common screening measure, computed on the favourable outcome (for credit, *approval*):

```
DIR_g = P(approved | G = g) / max_h P(approved | G = h)
```

The "four-fifths rule" (flag any group whose ratio is below 0.8) comes from the US EEOC Uniform Guidelines on Employee Selection Procedures (1978) — an employment-law screening heuristic that credit fairness audits widely borrow as a rule of thumb. Singapore has no equivalent numeric threshold. A ratio below 0.8 is a signal to investigate, then either justify the difference (for example, a genuine difference in repayment risk) or mitigate it — a decision for people with accountability, not for the engineer alone.

### Fairness as Engineering

Fairness is not a property you can assume — it must be measured, reported, and if necessary mitigated.

1. **Measure**: compute disparate impact, equalized odds, and calibration across protected groups before deployment.
2. **Report**: include fairness metrics in the model card (Lesson 3.8).
3. **Mitigate where possible**: reweight training data, apply threshold adjustments per group, or constrain the optimisation during training.
4. **Accept when impossible**: document which criteria you chose to prioritise and why.

Mitigation is not always appropriate. If the base rates are different because of genuine differences in risk (say, group A has a genuinely higher default rate for economic reasons), forcing demographic parity means denying loans to qualified members of group B. That may be a worse outcome than the original disparity. Fairness is a policy choice, not a technical one — engineers measure and report, stakeholders decide.

## Kailash Engine: TrainingPipeline for the Model, `shap` for the Explanations

Exercise 6 trains the credit model through `TrainingPipeline` (Lesson 3.3), loads the registered artefact back from the `ModelRegistry`, and explains *that* artefact — so the explanation is guaranteed to describe the model that would be deployed. The explanations themselves come from the open-source `shap` library (`shap.TreeExplainer`) and, for LIME, from `lime`.

`ModelVisualizer` draws the evaluation charts used across this module — `roc_curve`, `precision_recall_curve`, `calibration_curve`, `confusion_matrix` — and a `feature_importance` chart. Be careful with the last one: for a LightGBM model it plots the model's built-in importance (how often each feature is used to split), **not** SHAP values. Split counts and mean |SHAP| often rank features differently; label your charts with what they actually show.

## Worked Example: SHAP and Fairness Audit on Credit Scoring

Following Exercise 6. The split is the Lesson 3.4 split; the model is a LightGBM trained and registered through `TrainingPipeline`:

```python
import asyncio
import pickle
from pathlib import Path

import numpy as np
import polars as pl
from kailash.db import ConnectionManager
from kailash_ml import ModelRegistry, PreprocessingPipeline, TrainingPipeline
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec
from kailash_ml.interop import to_sklearn_input
from kailash_ml.types import FeatureField, FeatureSchema
from shared import MLFPDataLoader

credit = (
    MLFPDataLoader().load("mlfp02", "sg_credit_scoring.parquet")
    .drop("customer_id", "future_default_indicator")   # identifier + planted leak (Lesson 3.1)
    .sample(fraction=1.0, shuffle=True, seed=42)
)
test_df, dev_df = credit.head(20_000), credit.tail(80_000)
pipe = PreprocessingPipeline()
fitted = pipe.setup(dev_df, target="default", train_size=0.8, seed=42, normalize=False,
                    categorical_encoding="ordinal", imputation_strategy="median")
feature_names = [c for c in fitted.train_data.columns if c != "default"]

dev = pl.concat([fitted.train_data, fitted.test_data]).with_columns(
    pl.int_range(0, 80_000, dtype=pl.Int64).alias("application_id")
)
X_test, y_test, _ = to_sklearn_input(pipe.transform(test_df), feature_columns=feature_names,
                                     target_column="default")
y_test = y_test.astype(int)
schema = FeatureSchema(
    name="credit_input",
    features=[FeatureField(f, "float64") for f in feature_names],
    entity_id_column="application_id",
)


async def train_and_load():
    conn = ConnectionManager(f"sqlite:///{Path('mlfp03_models.db').resolve()}")
    await conn.initialize()
    try:
        registry = ModelRegistry(conn)
        result = await TrainingPipeline(feature_store=None, registry=registry).train(
            data=dev,
            schema=schema,
            model_spec=ModelSpec(
                model_class="lightgbm.LGBMClassifier",
                framework="lightgbm",
                hyperparameters={"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31,
                                 "random_state": 42, "verbose": -1},
            ),
            eval_spec=EvalSpec(metrics=["auc"], split_strategy="holdout", test_size=0.2),
            experiment_name="credit_default_explained",
        )
        # The registry stores a pickle. Unpickling runs code: load only artefacts you trained.
        artefact = await registry.load_artifact("credit_default_explained", result.model_version.version)
        return pickle.loads(artefact), result.metrics
    finally:
        await conn.close()


model, holdout_metrics = asyncio.run(train_and_load())
print("engine holdout:", holdout_metrics)
```

**Compute TreeSHAP values — in log-odds.** For a boosted classifier, TreeSHAP explains the model's raw output, the **log-odds** of default, not the probability. Calling the explainer returns an `Explanation` object holding the values, the base value and the data:

```python
import shap

explainer = shap.TreeExplainer(model)
sv = explainer(X_test)                     # Explanation: sv.values has shape (20000, 33)
sv.feature_names = feature_names

# Efficiency axiom: base value + contributions = the model's raw log-odds output
log_odds = model.predict(X_test, raw_score=True)
gap = np.abs(sv.base_values + sv.values.sum(axis=1) - log_odds).max()
print(f"largest additivity gap: {gap:.1e}")   # ~1e-14: exact, as TreeSHAP promises
```

The additivity check passes to machine precision **in log-odds**. Compare the sum with `predict_proba` instead and it fails — probabilities are a sigmoid of the log-odds, and a sigmoid of a sum is not a sum of sigmoids. Convert to a probability only at the very end of an explanation.

**Global importance ranking:**

```python
mean_abs = np.abs(sv.values).mean(axis=0)
for i in np.argsort(-mean_abs)[:6]:
    print(f"  {feature_names[i]:28s} mean |SHAP| = {mean_abs[i]:.3f} log-odds")
```

The top of the list is `months_employed`, `debt_to_income`, `credit_age_years`, `payment_history_score`, `credit_utilization` and `employment_years` — features a credit officer would recognise. (Had you kept `future_default_indicator`, it would dwarf all of them; a SHAP ranking topped by a single overwhelming feature is another leak alarm.) `shap.plots.beeswarm(sv)` draws the summary plot.

**Local explanation for one applicant:**

```python
i = 0
p_i = model.predict_proba(X_test[[i]])[0, 1]
print(f"base value {sv.base_values[i]:+.2f} log-odds -> f(x) {log_odds[i]:+.2f} log-odds "
      f"-> p(default) = {p_i:.3f}")
for j in np.argsort(-np.abs(sv.values[i]))[:5]:
    print(f"  {feature_names[j]:25s} value={X_test[i, j]:>10.2f}  phi={sv.values[i, j]:+.3f}")
# shap.plots.waterfall(sv[i]) draws the same story as a waterfall chart
```

For the first test applicant the contributions move the prediction from the base value (about −2.50 log-odds, the model's average) to about −2.97 log-odds, a default probability of about 0.05. Each `phi` is a push in log-odds; the waterfall chart stacks them.

**Fairness audit.** A credit model's favourable outcome is *approval*, so the audit compares approval rates. Decline when the probability exceeds the Lesson 3.5 threshold `t* = 0.130` (this unweighted booster's probabilities are close to calibrated), and audit the three protected attributes in the data — race, gender and age band — decoded from the pipeline's ordinal codes:

```python
T_STAR = 1_500 / (1_500 + 10_000)
p = model.predict_proba(X_test)[:, 1]
decline = (p >= T_STAR).astype(int)
codes = fitted.transformers["ordinal_mappings"]


def group_labels(attr):
    col = X_test[:, feature_names.index(attr)]
    if attr == "age":
        return np.select([col < 35, col < 50, col < 65], ["21-34", "35-49", "50-64"], default="65+")
    to_label = {code: label for label, code in codes[attr].items()}
    return np.array([to_label.get(int(c), "unknown") for c in col])


for attr in ["race", "gender", "age"]:
    g = group_labels(attr)
    approval = {k: 1 - decline[g == k].mean() for k in np.unique(g)}
    best = max(approval.values())
    print(f"--- {attr}")
    for k in np.unique(g):
        m = g == k
        print(f"  {k:8s} n={m.sum():6,d}  default rate {y_test[m].mean():.3f}  mean p {p[m].mean():.3f}  "
              f"approve {approval[k]:.3f}  DI {approval[k] / best:.2f}  "
              f"TPR {decline[m & (y_test == 1)].mean():.2f}  FPR {decline[m & (y_test == 0)].mean():.2f}")
```

Read the three blocks together:

- **Race and gender** pass the four-fifths screen comfortably (every disparate impact ratio is 0.97 or above), and error rates are similar across groups.
- **Age fails, badly.** Applicants aged 21–34 are approved about 26% of the time against about 99% for those 65 and over — a ratio of about 0.26. Their true default rate is also about ten times higher (about 0.25 vs 0.025), and the model's average prediction tracks each band's default rate closely (mean `p` 0.25 vs 0.02). So the model is **calibrated within every age band**, yet it fails demographic parity and has wildly unequal error rates (the youngest band's FPR is about 0.69, the oldest band's about 0.01).

That is the impossibility theorem in your own data: with base rates this different, calibration, equal error rates and equal approval rates cannot all hold, and no amount of tuning will make them. What to do — accept the age effect as genuine risk, use age-specific thresholds, remove age and its proxies, or change the product — is a policy decision. The engineer's job is to measure it, document it in the model card (Lesson 3.8), and route it to the people accountable for the decision, such as a risk committee. Exercise 6, which uses a class-weighted model with its own threshold, reaches the same verdict: race (0.94) and gender (0.96) pass, the youngest age band fails.

**Mean SHAP by group:**

```python
ages = group_labels("age")
for band in ["21-34", "65+"]:
    mean_phi = sv.values[ages == band].mean(axis=0)
    top = np.argsort(-np.abs(mean_phi))[:3]
    print(band, [(feature_names[j], round(float(mean_phi[j]), 3)) for j in top])
```

Group-level SHAP shows *how* the model reaches its age-band differences. Here the largest average contributions for both the youngest and the oldest band come from `months_employed`, `credit_age_years` and `employment_years` (pushing the young band up by about +0.58, +0.30 and +0.22 log-odds, the oldest band down) — not from `age` itself. A young applicant simply cannot have a long employment or credit history. That is the proxy problem: dropping the `age` column would barely change the outcome.

### ALE: Accumulated Local Effects

A **partial dependence plot (PDP)** answers "what does the model predict, on average, as feature `x_j` varies?" by setting `x_j` to each value for *every* row and averaging. When features are correlated this asks impossible questions: set `months_employed` to 400 months for a 22-year-old and you are averaging predictions for applicants who cannot exist.

**ALE** (Apley and Zhu, 2020) fixes this by only ever asking local questions. Split the range of `x_j` into intervals at its quantiles `z_0 < z_1 < ... < z_K`. For the rows whose `x_j` actually falls in interval `k`, measure how the prediction changes as `x_j` moves from the interval's lower edge to its upper edge, holding everything else at the row's real values:

```
delta_k = mean over rows in interval k of [ f(x with x_j = z_k) - f(x with x_j = z_{k-1}) ]
ALE_j(z_k) = Sum_{m <= k} delta_m          (then centred so its average over the data is 0)
```

Because each row is only nudged within its own interval, ALE never evaluates the model on unrealistic combinations. It is fast (one pass per interval) and, for a model of the form `f = g(x_j) + h(other features)`, it recovers `g` exactly up to a constant.

```python
def ale_1d(predict, X, j, n_bins=10):
    edges = np.unique(np.quantile(X[:, j], np.linspace(0, 1, n_bins + 1)))
    bins = np.clip(np.searchsorted(edges, X[:, j], side="left") - 1, 0, len(edges) - 2)
    deltas, counts = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for k in range(len(edges) - 1):
        rows = X[bins == k]
        if len(rows) == 0:
            continue
        lo, hi = rows.copy(), rows.copy()
        lo[:, j], hi[:, j] = edges[k], edges[k + 1]
        deltas[k], counts[k] = np.mean(predict(hi) - predict(lo)), len(rows)
    ale = np.concatenate([[0.0], np.cumsum(deltas)])
    centre = np.sum((ale[:-1] + ale[1:]) / 2 * counts) / counts.sum()
    return edges, ale - centre


j = feature_names.index("debt_to_income")
edges, ale = ale_1d(lambda A: model.predict(A, raw_score=True), X_test[:5_000], j)
for z, a in zip(edges, ale):
    print(f"  debt_to_income = {z:5.2f}   ALE = {a:+.3f} log-odds")
```

The curve rises steadily with `debt_to_income`, from about −0.70 log-odds at the bottom of the range to about +0.60 at the top: moving an applicant from the lowest to the highest debt-to-income levels adds roughly 1.3 to the log-odds of default, *with the applicant's other attributes held at realistic values*. Compare it with `sklearn.inspection.partial_dependence` on the same feature; where the two disagree, correlation between `debt_to_income` and other features is distorting the PDP.

**Drill.** Compute the ALE curve for `age`. Then compute the PDP for `age` with `sklearn.inspection.partial_dependence(model, X_test[:5_000], [feature_names.index("age")], kind="average")`. Which one shows the larger effect of age, and why?

*Solution sketch.* Age is strongly correlated with `months_employed`, `employment_years` and `credit_age_years`. The PDP sets a 22-year-old's age to 70 while keeping their short employment history, and sets a 70-year-old's age to 22 while keeping their long history — combinations that do not occur — so part of the effect it shows belongs to the employment features. ALE moves age only within narrow intervals among applicants who really have that age, so it isolates the model's response to age itself; expect the two curves to differ in size, and trust ALE's version when features are correlated.

## Try It Yourself

**Exercise A (easy).** Generate a SHAP summary plot for the credit model. Which feature has the highest mean absolute SHAP value? Is that feature intuitively important?

**Exercise B (medium).** Compare TreeSHAP and KernelSHAP for the same model on 20 test points. Are the SHAP values numerically close? How much longer does KernelSHAP take?

**Exercise C (hard).** Implement a simple LIME-style explanation: given a model, a point `x`, and the training data, sample 500 points by randomly perturbing `x`, predict with the original model, then fit a `Lasso(alpha=0.01)` weighted by distance. Return the non-zero coefficients as the explanation. Compare to SHAP for the same point.

## Cross-References

- **Lesson 3.4** Gradient boosting — TreeSHAP runs on these models.
- **Lesson 3.5** Calibration — calibration parity is one fairness criterion from the impossibility theorem.
- **Forward link:** Lesson 3.8 requires SHAP-based explanations in the model card.

## Deeper Dive: Why Shapley Values Sum to the Prediction

The efficiency axiom — Shapley values sum to the total contribution — has a concrete interpretation for ML:

```
Sum_j phi_j = f(x) - E[f(X)]
```

That is, the SHAP values for one observation sum to the difference between this observation's prediction and the average prediction over the dataset. The "base value" `E[f(X)]` is the model's prior; each SHAP value is a deviation from it.

This is why SHAP waterfall plots start at the base value and end at the prediction: each feature's contribution pushes the running total up or down, and all contributions together exactly bridge the gap. If SHAP values did not satisfy efficiency, the waterfall would not add up, and the story would be incoherent.

## Deeper Dive: Computing SHAP for a Single Tree

For a single decision tree, the SHAP value of feature `j` for observation `x` can be computed by this conceptual algorithm:

1. Walk from the root to a leaf using `x`. Record the prediction at the leaf.
2. At each internal node that tested feature `j`, consider the "counterfactual": what if we did not know `x_j`?
3. Replace the decision at that node with a weighted average of the two branches, weighted by the training-set proportions going each way.
4. The difference between the original prediction and the counterfactual is (part of) the SHAP value of `j`.

TreeSHAP (Lundberg et al., 2020) generalises this idea to an exact algorithm that handles the combinatorics correctly. The details involve tracking "hot" and "cold" feature subsets through the tree in a single pass, giving `O(T L D^2)` complexity per observation.

## Deeper Dive: Local Accuracy and Consistency

Beyond the original four axioms, SHAP satisfies two additional properties that are particularly important for ML interpretation:

- **Local accuracy**: the sum of SHAP values for a single prediction equals the difference between that prediction and the baseline. (This is the efficiency axiom restated.)
- **Consistency**: if a model changes so that a feature's marginal contribution increases (in every context), that feature's SHAP value should not decrease.

Consistency rules out certain naive attribution methods. For example, the "gain" metric in XGBoost's feature importance fails consistency: you can modify a model so that a feature contributes more to every split, but its gain can decrease because the structure of the tree changes. SHAP values never fail consistency. This is why SHAP is preferred over traditional tree importance metrics.

## Deeper Dive: Fairness Mitigation Techniques

When a fairness audit reveals disparate impact, you have several mitigation options:

**Pre-processing**: modify the training data before training. Reweigh samples to equalise group representation, or use fair representation learning to project features into a space that is "independent" of the protected attribute.

**In-processing**: modify the training objective. Add a fairness penalty to the loss, or use adversarial training where a second network tries to predict the protected attribute from the main model's predictions — if it succeeds, the main model is penalised.

**Post-processing**: adjust model outputs after training. Apply different thresholds per group to equalise TPR or FPR. Simple, easy to audit, but requires group membership at inference time (which may not be legal or desirable).

Each has trade-offs. Post-processing is the easiest to deploy but the least principled. Pre-processing is the easiest to audit but may lose important information. In-processing is the most thorough but hardest to reason about. The impossibility theorem means no mitigation fully solves the problem — you choose which criterion to prioritise.

## Reflection Questions

1. Why are the four Shapley axioms necessary? Drop one — what goes wrong?
2. TreeSHAP is exact for tree models but KernelSHAP is approximate. Why is the approximation often "good enough"?
3. Your credit model has disparate impact ratio 0.75 but equalized odds holds. Should you mitigate? What are the trade-offs?
4. State the impossibility theorem in your own words, in one sentence.
5. The consistency property rules out XGBoost's "gain" feature importance. What happens if you use gain instead of SHAP and then change the model slightly?
6. A stakeholder asks: "What's the single most important feature for this model?" Explain why that question is ambiguous and what three distinct answers you might give.

---

<a id="lesson-37"></a>

# Lesson 3.7 — Workflow Orchestration, Model Registry, and Hyperparameter Search

## Why This Matters

Picture an insurer's data science team (an illustrative composite) with a great model: a LightGBM fraud detector with 0.88 AUC. They trained it on a Monday. They deployed it on a Wednesday. On Thursday, the data science team found a bug in the feature engineering code. On Friday, when they tried to retrain with the fix, nobody could remember which exact combination of preprocessing steps, hyperparameters, and data splits produced the deployed model. They spent three weeks trying to reproduce the original training run. They never fully succeeded.

This is the reproducibility crisis in ML. It is not a problem that better algorithms solve — it is a problem that **workflows** solve. A workflow captures the entire pipeline from raw data to deployed model as a reproducible graph. Every training run is an execution of that graph. Every deployed model is linked back to the graph version that produced it. Every model has an immutable record: the data version, the code version, the hyperparameters, the metrics.

Kailash's `WorkflowBuilder` is this capture mechanism. Combined with the `ModelRegistry` for versioning and `HyperparameterSearch` for tuning, it turns one-off notebooks into production pipelines you can re-run a year later and reproduce.

This lesson covers:

- How to build ML workflows with `WorkflowBuilder`.
- Custom nodes (`@register_node`, `Node` subclasses), `PythonCodeNode` for glue logic, and `SwitchNode` for branching.
- An async/await primer for the database-backed engines.
- Bayesian optimisation for hyperparameter search.
- Model registry lifecycle: staging → shadow → production → archived, and rollback.
- `ModelSignature` and `MetricSpec`: recording a model's input/output contract and its measured metrics.

## Core Concepts

### The Workflow Abstraction

A Kailash workflow is a directed acyclic graph of nodes. Each node does one thing: load data, train, evaluate, decide. Edges carry named outputs of one node to named inputs of another. The runtime validates the graph, executes nodes in dependency order, and returns every node's outputs together with a `run_id` for the execution.

Three kinds of node build an ML workflow:

- **Custom nodes** — a class decorated with `@register_node()` that subclasses `Node` and implements `get_parameters()` and `run(**kwargs)`. Heavy work (polars, LightGBM, Kailash engines) goes here. Subclass `AsyncNode` and implement `async_run` instead when the work is a coroutine, such as `TrainingPipeline.train`.
- **`PythonCodeNode`** — a few lines of inline code for glue logic. Its inputs arrive as variables named after the connection targets, and whatever dict you assign to `result` becomes its output. The code runs in a **sandbox**: only a whitelist of modules may be imported (standard-library modules plus numpy, scipy and scikit-learn, among others) — `polars`, `lightgbm` and the course's `shared` package are refused. That is a feature: inline code stays small and auditable, and anything bigger belongs in a named, testable custom node.
- **Logic nodes** from `kailash.nodes.logic` — `SwitchNode` routes its `input_data` to `true_output` or `false_output` according to a condition, and `MergeNode` joins branches back together. (There is no `ConditionalNode`.)

Node outputs should be small and JSON-friendly. Heavy objects travel as **references** — a parquet path for data, a registry name and version for a model — exactly as a production pipeline passes artefact pointers, not objects.

### Custom Nodes

Two custom nodes for the credit problem — one that loads and cleans the data, one that trains and evaluates:

```python
from pathlib import Path
from typing import Any

import polars as pl
from kailash.nodes.base import Node, NodeParameter, register_node
from shared import MLFPDataLoader

DATA_PATH = Path("credit_clean.parquet").resolve()


@register_node()
class CreditLoadNode(Node):
    """Load the credit table, drop the identifier and the planted leak, write a parquet artefact."""

    def get_parameters(self) -> dict[str, NodeParameter]:
        return {}

    def run(self, **kwargs: Any) -> dict[str, Any]:
        credit = (
            MLFPDataLoader().load("mlfp02", "sg_credit_scoring.parquet")
            .drop("customer_id", "future_default_indicator")
        )
        credit.write_parquet(DATA_PATH)
        return {"path": str(DATA_PATH), "rows": credit.height,
                "default_rate": float(credit["default"].mean())}


@register_node()
class TrainEvalNode(Node):
    """Hold out 20,000 rows, fit LightGBM on the rest, return held-out AUC and AP."""

    def get_parameters(self) -> dict[str, NodeParameter]:
        return {
            "path": NodeParameter(name="path", type=str, required=True),
            "n_estimators": NodeParameter(name="n_estimators", type=int, required=False, default=200),
        }

    def run(self, **kwargs: Any) -> dict[str, Any]:
        import lightgbm as lgb
        from sklearn.metrics import average_precision_score, roc_auc_score

        df = pl.read_parquet(kwargs["path"]).sample(fraction=1.0, shuffle=True, seed=42)
        numeric = [c for c, t in df.schema.items() if t.is_numeric() and c != "default"]
        test, train = df.head(20_000), df.tail(df.height - 20_000)
        model = lgb.LGBMClassifier(n_estimators=kwargs.get("n_estimators", 200),
                                   random_state=42, verbose=-1)
        model.fit(train.select(numeric).to_numpy(), train["default"].to_numpy())
        p = model.predict_proba(test.select(numeric).to_numpy())[:, 1]
        y = test["default"].to_numpy()
        return {"auc": float(roc_auc_score(y, p)), "ap": float(average_precision_score(y, p))}
```

(`TrainEvalNode` keeps things short by using only the numeric columns; Exercise 7's nodes use the full leak-free preprocessing and `TrainingPipeline`.) Once registered, a node is available in any workflow by its class name.

### Logic Nodes: Branching on a Quality Gate

Production workflows branch on runtime results: "if the model clears the quality gate, promote it; otherwise hold it for human review." The gate itself is a `PythonCodeNode`; a `SwitchNode` does the routing:

```python
from kailash.runtime import LocalRuntime
from kailash.workflow.builder import WorkflowBuilder

GATE = """
result = {'auc': auc, 'ap': ap, 'min_ap': 2 * default_rate,
          'promote': auc >= 0.75 and ap >= 2 * default_rate}
"""

workflow = WorkflowBuilder()
workflow.add_node("CreditLoadNode", "load", {})
workflow.add_node("TrainEvalNode", "train_eval", {"n_estimators": 200})
workflow.add_node("PythonCodeNode", "gate_check", {"code": GATE})
workflow.add_node("SwitchNode", "gate", {"condition_field": "promote", "operator": "==", "value": True})
workflow.add_node("PythonCodeNode", "promote", {"code": "result = dict(payload, decision='promote to staging')"})
workflow.add_node("PythonCodeNode", "hold", {"code": "result = dict(payload, decision='hold for human review')"})

# add_connection(from_node, from_output, to_node, to_input)
workflow.add_connection("load", "path", "train_eval", "path")
workflow.add_connection("train_eval", "auc", "gate_check", "auc")
workflow.add_connection("train_eval", "ap", "gate_check", "ap")
workflow.add_connection("load", "default_rate", "gate_check", "default_rate")
workflow.add_connection("gate_check", "result", "gate", "input_data")
workflow.add_connection("gate", "true_output", "promote", "payload")
workflow.add_connection("gate", "false_output", "hold", "payload")

# skip_branches: nodes on the branch the SwitchNode did not take are skipped, not fed None
with LocalRuntime(conditional_execution="skip_branches") as runtime:
    results, run_id = runtime.execute(workflow.build())

print("run", run_id, "- nodes that ran:", sorted(results))
print(results["gate_check"]["result"])
DATA_PATH.unlink()   # the parquet artefact was only needed inside the run
```

The four-argument `add_connection` pattern is core to Kailash: `(source_node, source_output, target_node, target_input)`. A custom node's outputs are the keys of the dict its `run` returns (`"path"`, `"auc"`); a `PythonCodeNode`'s output is the single dict `"result"` (address one key inside it as `"result.<key>"`). In this run the model scores a held-out AUC of about 0.79 and AP of about 0.37, the gate needs AP of at least twice the 12.9% default rate (0.258), so `promote` runs and `hold` is skipped — it has no entry in `results`. If any node raises, `execute()` raises: there is no silent fallback. This is how you encode a "human-on-the-loop" gate: automated promotion for runs that clear the bar, human review for the rest.

### Async/Await: A Short Primer

The registry, `TrainingPipeline`, `HyperparameterSearch` and DataFlow (Lesson 3.8) all talk to a database, so their methods are **coroutines**: `async def` functions that can pause while waiting for I/O. Three rules cover everything in this module:

1. Inside an `async def` function, call a coroutine with `await`: `result = await pipeline.train(...)`.
2. From ordinary top-level script code, run one coroutine with `asyncio.run(main())`. Put all the awaiting inside `main()` and call `asyncio.run` once — not once per step.
3. Open connections inside `try:` and close them in `finally:` (`await conn.close()`), so a failure halfway does not leave the database file locked.

```python
import asyncio


async def main():
    await asyncio.sleep(0.1)       # stands in for a database call
    return "done"

print(asyncio.run(main()))
```

In a Jupyter notebook an event loop is already running, so there you write `await main()` directly instead of `asyncio.run(main())`.

### Hyperparameter Search

Hyperparameters are the knobs you set before training. Their values matter enormously and cannot be learned from the data directly. Search strategies:

- **Grid search**: try every combination in a predefined grid. Exhaustive but expensive. `O(prod(k_i))` where `k_i` is the number of values for parameter `i`.
- **Random search**: sample random combinations. Surprisingly effective; Bergstra and Bengio (2012) showed random beats grid when only a few hyperparameters matter.
- **Bayesian optimisation**: model the hyperparameter → score relationship with a probabilistic surrogate (Gaussian process, tree-based Parzen estimator) and choose the next point to try based on expected improvement.

### Bayesian Optimisation in Depth

The idea: treat the validation score as a black-box function of the hyperparameters, `f(theta)`. Build a probabilistic model of `f` from the points tried so far. Use the model to pick the next `theta` that is likely to improve the score.

**Gaussian process surrogate.** A Gaussian process defines a prior over functions. Given observed points `(theta_1, f(theta_1)), ..., (theta_n, f(theta_n))`, the posterior gives you a mean and variance at every unobserved point. Points with high mean are "likely good"; points with high variance are "uncertain".

**Acquisition function.** The acquisition function decides where to sample next, balancing exploration (high variance) and exploitation (high mean). Common choices:

- **Expected Improvement (EI)**: `EI(theta) = E[max(0, f(theta) - f_best)]`. Samples points likely to exceed the current best.
- **Upper Confidence Bound (UCB)**: `UCB(theta) = mu(theta) + beta * sigma(theta)`. Explicit exploration-exploitation trade-off via `beta`.
- **Probability of Improvement (PI)**: simpler but less exploratory.

**Loop.** (1) Build a surrogate from points tried so far. (2) Maximise the acquisition function over the hyperparameter space to pick the next point. (3) Evaluate `f` at that point. (4) Repeat.

For high-dimensional hyperparameter spaces, Tree-structured Parzen Estimator (TPE, Bergstra et al. 2011) often outperforms Gaussian processes. TPE is what Optuna uses by default — and what kailash-ml's `strategy="bayesian"` runs.

**Practical budget.** Bayesian optimisation usually needs fewer trials than random search to reach a given score. Typical budget: 30–100 trials for 3–5 hyperparameters. Beyond 10 hyperparameters, gains diminish and it is often faster to use informed defaults.

### Kailash HyperparameterSearch

`HyperparameterSearch(pipeline=...)` drives a `TrainingPipeline` through a search. You declare the space with `SearchSpace(params=[ParamDistribution(name, type, low=..., high=...)])` — types include `"int_uniform"`, `"uniform"`, `"log_uniform"` and `"categorical"` (with `choices=[...]`) — and the budget and objective with `SearchConfig(strategy="bayesian", n_trials=..., metric_to_optimize="auc", direction="maximize")`. These three classes live in `kailash_ml.engines.hyperparameter_search`. Every trial is one `pipeline.train(...)` call scored on the pipeline's holdout, carved from the data you pass — so pass **development rows only**, and keep the test rows for one final check. The worked example below runs a ten-trial search.

### Model Registry: Lifecycle Management

A `ModelRegistry` stores trained models as versioned artefacts together with their metrics, signature and lifecycle stage. In kailash-ml 2.2 the stages and allowed transitions are:

```
  register_model() ──► staging ──► shadow ──► production ──► archived
                          │                       ▲              │
                          └───────────────────────┘              │
                          ▲                                       │
                          └───────────── (rollback) ◄─────────────┘
```

- **staging** — every new version lands here, from `register_model()` or from `TrainingPipeline.train()`.
- **shadow** — scores live traffic in parallel with production; its predictions are logged, not acted on.
- **production** — serving real decisions. Promoting a new version to production automatically moves the previous production version to **archived**.
- **archived** — retired, kept for audit. The only way back is `archived → staging`, then up again — which is exactly how a rollback works.

Every move is `await registry.promote_model(name, version, target_stage, reason=...)`, and the reason is stored with the transition — the audit trail of *why* a model went live. (There is no `registry.promote()`; `promote_model` is the method.) An invalid move, such as `archived → shadow`, raises a `ValueError` listing the valid targets.

### ModelSignature: The Contract

A `ModelSignature` (from `kailash_ml.types`) records what goes into and comes out of a model:

```python
from kailash_ml.types import FeatureField, FeatureSchema, ModelSignature

signature = ModelSignature(
    input_schema=FeatureSchema(
        name="credit_input",
        features=[FeatureField("age", "float64"), FeatureField("income_sgd", "float64"),
                  FeatureField("debt_to_income", "float64")],
        entity_id_column="application_id",
    ),
    output_columns=["default_probability"],
    output_dtypes=["float64"],
    model_type="classifier",
)
```

Registering a model with its signature means anyone who later loads version 3 can see exactly which columns, in which types, it was trained on — and a serving layer (for example a Nexus endpoint, Module 6) can reject a request that sends 32 features to a model trained on 33, or a string where it expects a float. The signature records names and types; range rules such as "age between 18 and 100" are business validation you write in the serving layer.

## Worked Example: Search, Register, Promote, Roll Back

Following Exercise 7. To keep the search quick, work with a 30,000-applicant sample: hold out 10,000 for test, and let the search and training see only the 20,000 development rows.

```python
import asyncio
import pickle
from pathlib import Path

import polars as pl
from kailash.db import ConnectionManager
from kailash_ml import HyperparameterSearch, ModelRegistry, PreprocessingPipeline, TrainingPipeline
from kailash_ml.engines.hyperparameter_search import ParamDistribution, SearchConfig, SearchSpace
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec
from kailash_ml.interop import to_sklearn_input
from kailash_ml.types import FeatureField, FeatureSchema, MetricSpec, ModelSignature
from sklearn.metrics import roc_auc_score
from shared import MLFPDataLoader

credit = (
    MLFPDataLoader().load("mlfp02", "sg_credit_scoring.parquet")
    .drop("customer_id", "future_default_indicator")
    .sample(n=30_000, shuffle=True, seed=42)
)
test_df, dev_df = credit.head(10_000), credit.tail(20_000)
pipe = PreprocessingPipeline()
fitted = pipe.setup(dev_df, target="default", train_size=0.8, seed=42, normalize=False,
                    categorical_encoding="ordinal", imputation_strategy="median")
feature_names = [c for c in fitted.train_data.columns if c != "default"]
dev = pl.concat([fitted.train_data, fitted.test_data]).with_columns(
    pl.int_range(0, 20_000, dtype=pl.Int64).alias("application_id")
)
X_test, y_test, _ = to_sklearn_input(pipe.transform(test_df), feature_columns=feature_names,
                                     target_column="default")
schema = FeatureSchema(name="credit_input", features=[FeatureField(f, "float64") for f in feature_names],
                       entity_id_column="application_id")

space = SearchSpace(params=[
    ParamDistribution("n_estimators", "int_uniform", low=100, high=600),
    ParamDistribution("learning_rate", "log_uniform", low=0.01, high=0.3),
    ParamDistribution("num_leaves", "int_uniform", low=15, high=127),
    ParamDistribution("min_child_samples", "int_uniform", low=5, high=100),
])
config = SearchConfig(strategy="bayesian", n_trials=10, metric_to_optimize="auc",
                      direction="maximize", register_best=False)
EVAL = EvalSpec(metrics=["auc"], split_strategy="holdout", test_size=0.2)


def lgbm(params):
    return ModelSpec(model_class="lightgbm.LGBMClassifier", framework="lightgbm",
                     hyperparameters={"random_state": 42, "verbose": -1, **params})
```

Now the whole lifecycle in one coroutine — search, retrain the winner, score it once on test, register it with metrics and signature, promote it, then simulate a monthly retrain and a rollback:

```python
REGISTRY_DB = Path("mlfp03_registry.db").resolve()   # absolute path: see Lesson 3.8


async def lifecycle():
    conn = ConnectionManager(f"sqlite:///{REGISTRY_DB}")
    await conn.initialize()
    try:
        registry = ModelRegistry(conn)
        pipeline = TrainingPipeline(feature_store=None, registry=registry)

        search = await HyperparameterSearch(pipeline=pipeline).search(
            data=dev, schema=schema, base_model_spec=lgbm({}), search_space=space,
            config=config, eval_spec=EVAL, experiment_name="credit_hp_search",
        )
        print("best params:", search.best_params, "| validation AUC:", round(search.best_metrics["auc"], 3))

        final = await pipeline.train(data=dev, schema=schema, model_spec=lgbm(search.best_params),
                                     eval_spec=EVAL, experiment_name="credit_scorer_training")
        model = pickle.loads(await registry.load_artifact("credit_scorer_training", final.model_version.version))
        test_auc = float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
        print(f"test AUC (used once): {test_auc:.3f}")

        signature = ModelSignature(input_schema=schema, output_columns=["default_probability"],
                                   output_dtypes=["float64"], model_type="classifier")
        metrics = [MetricSpec(name="auc_roc", value=test_auc, split="test")]
        v1 = await registry.register_model("credit_scorer", pickle.dumps(model),
                                           metrics=metrics, signature=signature)
        if test_auc >= 0.75:   # the quality gate, computed — never assumed
            await registry.promote_model("credit_scorer", v1.version, "production",
                                         reason=f"test AUC {test_auc:.3f} >= 0.75")

        # A month later: a retrained version goes live, and v1 is archived automatically
        v2 = await registry.register_model("credit_scorer", pickle.dumps(model),
                                           metrics=metrics, signature=signature)
        await registry.promote_model("credit_scorer", v2.version, "production", reason="monthly retrain")
        print([(m.version, m.stage) for m in await registry.get_model_versions("credit_scorer")])

        # v2 misbehaves in production: roll back to v1 (archived -> staging -> production)
        await registry.promote_model("credit_scorer", v1.version, "staging", reason="rollback: v2 drift alert")
        await registry.promote_model("credit_scorer", v1.version, "production", reason="rollback: v2 drift alert")
        print([(m.version, m.stage) for m in await registry.get_model_versions("credit_scorer")])
    finally:
        await conn.close()


asyncio.run(lifecycle())
```

What a run shows: the ten-trial Bayesian search lands on a validation AUC of about 0.76–0.78 on its holdout of the 20,000 development rows (the sampler's choices vary from run to run, so the winning parameters do too); the retrained winner scores within about 0.01 of that on the 10,000 untouched test rows — consistent, because no decision was made on them. After the monthly retrain the versions read `[(2, 'production'), (1, 'archived')]`; after the rollback, `[(2, 'archived'), (1, 'production')]`. Every transition carries its reason. The scores are a little below Lesson 3.4's because each model here trains on 16,000 rows instead of 64,000 — a reminder that a search budget spent on a smaller sample buys speed, not accuracy. (On a laptop the search takes a few minutes; Exercise 7 runs twenty trials on the full development set and compares them with a four-point grid.)

Run the workflow from the Logic Nodes section and this lifecycle together and you have the whole of Exercise 7 in miniature: a reproducible run with a `run_id`, a computed promotion gate, a searched model, and a registry that can tell an auditor which version served which decision, and why.

## Try It Yourself

**Exercise A (easy).** Build a workflow that loads the HDB data, trains a `LinearRegression` on `floor_area_sqm` and `lease_commence_date` (hold out test rows first), and reports R-squared. Add a `PythonCodeNode` gate and a `SwitchNode` that route to a "promote" node only if R-squared > 0.7. Does your model pass? (Inspect `resale_price` first — the synthetic table contains implausible prices.)

**Exercise B (medium).** Compare random search and Bayesian optimisation on LightGBM for the credit dataset. Both get 30 trials. Report the best AP each achieves. Plot the cumulative-best-so-far curve for both. Does Bayesian win?

**Exercise C (hard).** Subclass `Node` to create a `SMOTENode` that performs SMOTE resampling. Register it with `@register_node`. Use it in a workflow between a split node and a train node, and make sure it resamples the training rows only — never the test rows.

## Cross-References

- **Module 1, Lesson 1.8** Data pipelines — the same load → transform → output thinking, now as a graph of nodes.
- **Lesson 3.4** Gradient boosting — the model we are tuning here.
- **Lesson 3.5** Metrics — what we optimise during search.
- **Forward link:** Lesson 3.8 uses the model registered here for production deployment.

## Deeper Dive: Bayesian Optimisation with Expected Improvement

The Expected Improvement acquisition function is the mathematical workhorse of Bayesian optimisation. At a point `theta` where the surrogate has posterior mean `mu(theta)` and standard deviation `sigma(theta)`, and the best observed score so far is `f_best`, EI is:

```
EI(theta) = E[max(0, f(theta) - f_best)]
         = (mu(theta) - f_best) * Phi(Z) + sigma(theta) * phi(Z)
```

where `Z = (mu(theta) - f_best) / sigma(theta)`, `Phi` is the standard normal CDF, and `phi` is the standard normal PDF.

Two intuitions:

- If `mu` is much larger than `f_best` (likely better than current best), EI is large — exploit this region.
- If `sigma` is large (uncertain), EI is also large — explore even if mean is not great.

EI naturally balances the two. Points with high mean dominate when the model is confident; points with high variance dominate when the model is unsure. As the search progresses and the surrogate becomes more accurate, EI concentrates on high-mean regions — the search converges.

For the log of a probability target (e.g., AUC), the EI formula is applied to the raw score. For minimisation (e.g., log loss), negate the score.

## Deeper Dive: Tree-Structured Parzen Estimator (TPE)

For high-dimensional hyperparameter spaces with conditional structure (e.g., "if optimizer is Adam, then tune beta_1; if optimizer is SGD, then tune momentum"), Gaussian processes struggle. TPE (Bergstra et al., 2011) is the alternative Optuna uses by default.

TPE splits observed points into "good" (top `gamma` fraction, say top 15%) and "bad" (the rest). It fits two density estimators:

- `l(theta)` = density over good parameters
- `g(theta)` = density over bad parameters

The acquisition function is `l(theta) / g(theta)` — the ratio of good-density to bad-density at `theta`. Points where good parameters concentrate and bad parameters are rare are preferred.

TPE scales better than GPs and handles conditional and categorical parameters naturally. For most ML hyperparameter search, TPE is the right default.

## Deeper Dive: The Workflow as a Reproducibility Artefact

A Kailash workflow is more than an execution plan — it is a reproducibility artefact. The workflow definition (nodes, parameters, connections) is code you can version in git, and every `runtime.execute(workflow.build())` returns the outputs of each node together with a unique `run_id`. Store that `run_id` with what the run produced — in the registry's promotion reason, an `ExperimentTracker` run, or a DataFlow table (Lesson 3.8) — together with the git commit and the data version.

Six months later, that record tells you exactly which workflow definition, parameters and data produced a specific model, and you can re-run it. You cannot do this with a notebook — notebooks have global state, cell ordering that can be rerun out of order, and hidden dependencies on what was last in memory. Workflows do not.

This is why production ML systems move from notebooks to workflows as they mature. A notebook is fine for exploration. A workflow is required for production.

## Reflection Questions

1. Why is the `run_id` from `runtime.execute()` important for reproducibility?
2. When would you use `PythonCodeNode` instead of a custom `Node` subclass? When the reverse?
3. Bayesian optimisation has an exploration-exploitation trade-off. What acquisition function parameter controls it, and what does tuning it do?
4. A client sends a request with 32 features to a model whose `ModelSignature` lists 33. Where should that request be rejected, and what should the error say? Now suppose a legitimate new product needs an extra feature: why is the right answer a new model version with a new signature rather than relaxing the old one?
5. Derive Expected Improvement from the definition `E[max(0, f(theta) - f_best)]` assuming `f(theta)` is Gaussian with known mean and variance.
6. Why does TPE handle conditional parameters better than Gaussian processes?

---

<a id="lesson-38"></a>

# Lesson 3.8 — Production Pipeline: DataFlow, Drift, and Deployment

## Why This Matters

Picture a telco (an illustrative composite) that deployed a customer churn model in January 2020. It was performing brilliantly. Then COVID-19 hit. Roaming stopped. Data usage spiked as workers moved home. The feature distributions shifted dramatically. The model's predictions continued to be confident, but they were now confidently wrong. By March, churn predictions had decoupled entirely from actual churn. No alarm fired because the model never "errored" — it just quietly degraded. By the time anyone noticed, months of retention budget had gone to customers who were never going to leave.

This is **model drift**. A model trained on yesterday's distribution can become useless when the world changes. Catching drift is not optional — it is the single most important operational task for a deployed ML model. You need to monitor:

- **Input drift**: are the feature distributions still what you trained on?
- **Prediction drift**: are the model's outputs still in the expected range?
- **Performance drift**: when ground truth arrives, does the model still score well?

This lesson teaches you how to build the full production pipeline: train, persist results to DataFlow, calibrate, register, monitor for drift, generate model cards, and package everything as a reproducible artefact. By the end, you will have a model that is not just accurate — it is auditable, monitored, and safe to trust.

## Core Concepts

### The Full Production Pipeline

A production ML pipeline has eight stages, four of which only exist once the model is live:

1. **Train** the model (Lessons 3.1–3.5).
2. **Calibrate** the output probabilities (Lesson 3.5).
3. **Register** the model with metadata (Lesson 3.7).
4. **Promote** to staging, then production (Lesson 3.7).
5. **Serve** predictions via an API.
6. **Log** every prediction to a database (DataFlow).
7. **Monitor** inputs, predictions, and — when available — outcomes (DriftMonitor).
8. **Retire** when replaced or when drift exceeds tolerance.

Stages 5–8 are what "production" means. Without them, you have a notebook, not a product.

### DataFlow: Persistence for ML Results

Kailash's `DataFlow` is a zero-config database layer. You declare a table as a plain Python class decorated with `@db.model` — the class annotations *are* the schema, ordinary defaults are column defaults, and an `id: int` annotation becomes an auto-generated primary key. DataFlow creates the table and gives you CRUD operations through `db.express` (and, for workflows, generated CRUD nodes).

```python
from pathlib import Path

from dataflow import DataFlow

# Use an ABSOLUTE path: DataFlow's SQLite adapter resolves a relative
# "sqlite:///evals.db" from the filesystem root and fails to open it.
db = DataFlow(f"sqlite:///{Path('mlfp03_evals.db').resolve()}")


@db.model
class ModelEvaluation:
    id: int
    model_name: str
    model_version: int
    auc: float
    average_precision: float
    brier_score: float
    dataset_version: str = "v1"


@db.model
class PredictionLog:
    id: int
    request_id: str
    model_name: str
    model_version: int
    prediction: float
    outcome: int = -1        # filled in later, when the loan's outcome is known
```

Every `db.express` method is a coroutine and takes the **model name as a string**:

```python
import asyncio


async def bookkeeping():
    await db.initialize()                       # creates the tables on first use
    try:
        await db.express.create("ModelEvaluation", {
            "model_name": "credit_scorer", "model_version": 1,
            "auc": 0.796, "average_precision": 0.380, "brier_score": 0.097,
        })
        await db.express.create("PredictionLog", {
            "request_id": "req-0001", "model_name": "credit_scorer",
            "model_version": 1, "prediction": 0.21,
        })
        log = await db.express.find_one("PredictionLog", {"request_id": "req-0001"})
        await db.express.update("PredictionLog", log["id"], {"outcome": 0})   # ground truth arrives
        history = await db.express.list("ModelEvaluation", filter={"model_name": "credit_scorer"})
        n_logged = await db.express.count("PredictionLog", {"model_name": "credit_scorer"})
        return history, n_logged
    finally:
        await db.close_async()


history, n_logged = asyncio.run(bookkeeping())
print(len(history), "evaluation row(s);", n_logged, "prediction(s) logged")
```

`db.express` covers `create`, `read` (by id), `find_one`, `list` (with `filter`, `limit`, `order_by`), `update` (by id), `delete` (by id) and `count`. That is enough for nearly all ML bookkeeping: evaluation history, prediction logs, drift checks, review decisions. Run the snippet twice and the history grows — the rows persist in the file between runs, which is the point.

### DriftMonitor: Watching the World Change

Drift detection uses statistical tests to compare the distribution of incoming features to a reference (usually the training distribution). Two tests dominate: **PSI** and **KS**.

### PSI (Population Stability Index)

PSI measures how much a distribution has shifted. For a feature with observed proportions `P_actual` in each bucket and baseline proportions `P_baseline`:

```
PSI = Sum_buckets (P_actual - P_baseline) * ln(P_actual / P_baseline)
```

This is the symmetric version of KL divergence: it is the KL divergence `D(P_actual || P_baseline) + D(P_baseline || P_actual)`, both with the same log. The higher the PSI, the more the distribution has shifted.

**Typical thresholds:**

- `PSI < 0.1`: no significant change.
- `0.1 <= PSI < 0.25`: moderate change; investigate but do not necessarily act.
- `PSI >= 0.25`: major change; the model is potentially unreliable and should be retrained.

**Computing PSI in practice.** Bucket the feature into 10 deciles using the training data quantiles as bucket boundaries. For each bucket, compute `P_actual` from the live data and `P_baseline` from the training data. Apply the formula. Clamp each `P_actual` to a minimum of, say, 0.0001 to avoid log-of-zero when a bucket is empty.

```python
import numpy as np

def psi(actual, baseline, bins=10):
    quantiles = np.quantile(baseline, np.linspace(0, 1, bins + 1))
    quantiles[0] -= 1e-9
    quantiles[-1] += 1e-9
    actual_counts, _ = np.histogram(actual, bins=quantiles)
    baseline_counts, _ = np.histogram(baseline, bins=quantiles)
    actual_prop = np.clip(actual_counts / max(actual_counts.sum(), 1), 1e-4, None)
    baseline_prop = np.clip(baseline_counts / max(baseline_counts.sum(), 1), 1e-4, None)
    return np.sum((actual_prop - baseline_prop) * np.log(actual_prop / baseline_prop))
```

### KS Test (Kolmogorov-Smirnov)

KS measures the maximum distance between two empirical cumulative distribution functions:

```
D = max_x |F_actual(x) - F_baseline(x)|
```

where `F_actual` and `F_baseline` are the ECDFs of the two samples. The test statistic `D` is the largest vertical gap between the two step functions.

KS has a known null distribution: if both samples come from the same distribution, `sqrt(n) * D` converges to the Kolmogorov distribution. The scipy function `scipy.stats.ks_2samp` returns both `D` and a p-value.

- A small p-value is evidence that the live distribution differs from the reference.
- With large batches KS detects even tiny, harmless shifts, and with many features tested at once some small p-values appear by chance — so set the threshold with both in mind (see the Bonferroni note below).

KS is more sensitive than PSI for detecting small-scale distribution changes, but it does not tell you the direction or magnitude of the shift. Use both: PSI for a continuous "how much" score, KS for a statistical test.

### Performance Drift

Input drift is a leading indicator — it may not directly harm predictions if the model is robust. Performance drift is the lagging indicator: when ground truth arrives, how does the model actually score?

Monitor rolling AUC, rolling AP, and rolling log loss over a sliding window (e.g., 30 days). Alert when any metric drops by more than 5% relative to the training benchmark.

The challenge is that ground truth often arrives late. For credit default, you need 30–180 days before you know if a loan defaulted. So performance drift is measured with a lag, while input drift is measured immediately. Combine both for full coverage.

### Configuring DriftMonitor

Kailash's `DriftMonitor` runs PSI and KS (plus a Jensen-Shannon distance) on every monitored feature, keeps the reference distribution and every report in its own database tables, and flags features that cross your thresholds:

- `DriftMonitor(conn, tenant_id=..., psi_threshold=0.2, ks_threshold=0.001)` — `conn` is an initialised `kailash.db.ConnectionManager`. Give the monitor **its own SQLite file**: the model registry's database already contains a drift-report table with a different layout, and sharing the file fails with "no column named id".
- `await monitor.set_reference_data(model_name, reference_frame, feature_columns)` — usually the training rows.
- `report = await monitor.check_drift(model_name, new_batch)` — returns a `DriftReport` with `overall_drift_detected`, `overall_severity` and one entry per feature in `report.feature_results` (`feature_name`, `psi`, `drift_detected`, ...).
- For unattended monitoring, `schedule_monitoring(...)` takes an interval, a function that fetches the latest batch and an optional `DriftSpec` describing what to check; `start_scheduler()` runs it.

Why a KS threshold of 0.001 rather than the familiar 0.05? Because the monitor runs one test per feature — 33 tests per batch on the credit data. At 0.05, even with no drift at all you would expect about 1.6 false alarms per batch. Dividing 0.05 by the number of tests (the **Bonferroni correction**, 0.05 / 33 ≈ 0.0015) keeps the chance of *any* false alarm per batch near 5%. The worked example runs the monitor on a clean and a drifted batch.

If any feature breaches its threshold, the report says so; routing that to a pager, a retraining queue or a DataFlow alert table (as Exercise 8 does) is your pipeline's job.

### Conformal Prediction

Standard classifiers give you a probability. Conformal prediction gives you a **set of plausible outputs with a coverage guarantee**. Specifically: "with probability at least 90%, the true label is in this prediction set" — and this guarantee holds regardless of the underlying model, regardless of the data distribution, as long as calibration and test points are exchangeable.

**The recipe (split conformal prediction).**

1. Train the model on a training set.
2. On a held-out calibration set of size `n`, compute a non-conformity score for each point — e.g., `s_i = 1 - p_hat(y_i | x_i)` for classification.
3. Compute the `ceil((n + 1) * (1 - alpha)) / n` quantile of the `s_i`. Call it `q`.
4. For a new point `x`, the prediction set is `{y : 1 - p_hat(y | x) <= q}`.

This set contains the true label with probability **at least** `1 - alpha`, whatever the model — `alpha` is the *miscoverage* level, so `alpha = 0.1` gives at least 90% coverage. Two conditions come with the guarantee. It is **marginal**: averaged over future cases, not promised for each individual or each sub-group. And it needs the calibration and future data to be **exchangeable** — drift breaks it. For a binary classifier a set can contain one class (a confident call), both classes (route to a human), or occasionally neither. Use the finite-sample quantile level above with `np.quantile(..., method="higher")`; plain `np.quantile(scores, 1 - alpha)` drops the `(n + 1)` correction and the default interpolation can land just below the needed order statistic.

For regression, use `s_i = |y_i - y_hat(x_i)|`, and the prediction interval is `[y_hat(x) - q, y_hat(x) + q]`.

Conformal prediction is the most widely used way to get distribution-free, finite-sample coverage guarantees on top of any model. It is the right tool when downstream decisions need principled uncertainty quantification — think medical diagnosis, legal risk assessments, safety-critical systems.

### Model Cards

A model card (Mitchell et al., 2019) is a document that accompanies every deployed model. It answers the questions a regulator, auditor, or new team member would ask:

1. **Model details**: name, version, type, training date, owner.
2. **Intended use**: what problems this model is designed to solve, what it is NOT designed for.
3. **Factors**: relevant demographic or contextual factors that affect performance.
4. **Metrics**: headline performance numbers, confidence intervals, fairness metrics.
5. **Evaluation data**: what dataset was used for evaluation, how it was collected.
6. **Training data**: provenance, size, known biases.
7. **Quantitative analyses**: disaggregated performance across groups.
8. **Ethical considerations**: known failure modes, fairness concerns, mitigation strategies.
9. **Caveats and recommendations**: what users should know before trusting the model.

Write the model card alongside the model. If you cannot write one, you do not understand the model well enough to deploy it.

### MLOps: Clean Architecture for ML

The end state of production ML is what industry calls "MLOps" — continuous integration, continuous delivery, and continuous monitoring applied to ML. Key practices:

- **Version everything**: code, data, features, models, metrics.
- **Automate training and evaluation**: every merge to main triggers a retraining run.
- **Shadow deployment**: new models serve predictions alongside production, but predictions are only logged, not acted on. After a week of shadow data, compare shadow to production.
- **Canary releases**: gradually shift traffic from old to new model (10% → 50% → 100%).
- **Rollback on metric drop**: if live metrics degrade, automatically revert to the previous version.
- **Model retirement**: models not serving traffic for 90 days are archived; metadata is kept for audit.

These practices turn one-off ML projects into a sustainable engineering function.

## Worked Example: End-to-End Production Pipeline

Following Exercise 8, this example takes the credit model from training to a monitored, documented candidate for production. The rows get four jobs (see the Deeper Dive "Why So Many Splits?"): **fit** the booster, **calibrate** its probabilities, **conformal-calibrate** the prediction sets, and **evaluate** once.

```python
import asyncio
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
from kailash.db import ConnectionManager
from kailash_ml import ModelRegistry, PreprocessingPipeline, TrainingPipeline
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec
from kailash_ml.interop import to_sklearn_input
from kailash_ml.types import FeatureField, FeatureSchema
from shared import MLFPDataLoader

credit = (
    MLFPDataLoader().load("mlfp02", "sg_credit_scoring.parquet")
    .drop("customer_id", "future_default_indicator")   # identifier + planted leak (Lesson 3.1)
    .sample(fraction=1.0, shuffle=True, seed=42)
)
test_df, dev_df = credit.head(20_000), credit.tail(80_000)
pipe = PreprocessingPipeline()
fitted = pipe.setup(dev_df, target="default", train_size=0.8, seed=42, normalize=False,
                    categorical_encoding="ordinal", imputation_strategy="median")
feature_names = [c for c in fitted.train_data.columns if c != "default"]


def to_xy(frame):
    X, y, _ = to_sklearn_input(frame, feature_columns=feature_names, target_column="default")
    return X, y.astype(int)


def as_frame(X):
    return pl.DataFrame(X, schema=feature_names, orient="row")


X_fit, y_fit = to_xy(fitted.train_data)            # 64,000 rows: train the booster
X_cal, y_cal = to_xy(fitted.test_data)            # 16,000 rows: fit the isotonic calibrator
X_test, y_test = to_xy(pipe.transform(test_df))   # 20,000 rows, split in two below
X_conf, y_conf = X_test[:10_000], y_test[:10_000]  # conformal calibration
X_eval, y_eval = X_test[10_000:], y_test[10_000:]  # final evaluation only

schema = FeatureSchema(name="credit_input", features=[FeatureField(f, "float64") for f in feature_names],
                       entity_id_column="application_id")
REGISTRY_DB = Path("mlfp03_registry.db").resolve()
MODEL_NAME = "credit_default_production"
```

**Step 1: Train through `TrainingPipeline`, then calibrate on rows the model never saw.** No class weights this time (Lesson 3.5 showed they inflate the probabilities that conformal sets and the model card depend on):

```python
async def train_and_calibrate():
    conn = ConnectionManager(f"sqlite:///{REGISTRY_DB}")
    await conn.initialize()
    try:
        registry = ModelRegistry(conn)
        pipeline = TrainingPipeline(feature_store=None, registry=registry)
        fit_frame = as_frame(X_fit).with_columns(
            pl.Series("default", y_fit),
            pl.int_range(0, len(y_fit), dtype=pl.Int64).alias("application_id"),
        )
        result = await pipeline.train(
            data=fit_frame, schema=schema,
            model_spec=ModelSpec(model_class="lightgbm.LGBMClassifier", framework="lightgbm",
                                 hyperparameters={"n_estimators": 300, "learning_rate": 0.05, "max_depth": 5,
                                                  "num_leaves": 31, "min_child_samples": 40,
                                                  "random_state": 42, "verbose": -1}),
            eval_spec=EvalSpec(metrics=["auc"], split_strategy="holdout", test_size=0.2),
            experiment_name=MODEL_NAME,
        )
        version = result.model_version.version
        base = pickle.loads(await registry.load_artifact(MODEL_NAME, version))
        calibrated = await pipeline.calibrate(base, as_frame(X_cal), pl.Series("default", y_cal),
                                              method="isotonic")
        return calibrated, version
    finally:
        await conn.close()


calibrated, version = asyncio.run(train_and_calibrate())

from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

p_eval = calibrated.predict_proba(X_eval)[:, 1]
metrics = {
    "auc": float(roc_auc_score(y_eval, p_eval)),
    "average_precision": float(average_precision_score(y_eval, p_eval)),
    "brier": float(brier_score_loss(y_eval, p_eval)),
    "log_loss": float(log_loss(y_eval, p_eval)),
}
print(f"registered base model v{version}; calibrated model on evaluation rows:",
      {k: round(v, 4) for k, v in metrics.items()})
```

On the 10,000 evaluation rows the calibrated model scores an AUC of about 0.79, average precision about 0.35, Brier about 0.098 and log loss about 0.33 — in line with Lessons 3.4 and 3.5, as it should be. The base booster sits in the registry as version 1 in `staging`; nothing here promotes it automatically.

**Step 2: Conformal prediction sets.** The score of a row is one minus the probability the model gave to what actually happened. `q_hat` is the finite-sample-corrected quantile of those scores on the conformal-calibration rows:

```python
ALPHA = 0.10

p_conf = calibrated.predict_proba(X_conf)[:, 1]
scores = np.where(y_conf == 1, 1 - p_conf, p_conf)            # 1 - p(true class)
n = len(scores)
q_hat = float(np.quantile(scores, min(np.ceil((n + 1) * (1 - ALPHA)) / n, 1.0), method="higher"))

has_default = (1 - p_eval) <= q_hat       # is "default" plausible at this alpha?
has_repay = p_eval <= q_hat               # is "repay" plausible?
covered = np.where(y_eval == 1, has_default, has_repay)
set_size = has_default.astype(int) + has_repay.astype(int)
print(f"q_hat = {q_hat:.3f}; coverage {covered.mean():.3f} (target >= {1 - ALPHA:.2f}); "
      f"singletons {np.mean(set_size == 1):.1%}, both classes {np.mean(set_size == 2):.1%}, "
      f"empty {np.mean(set_size == 0):.1%}")
```

`q_hat` comes out at about 0.62. About 94% of evaluation applicants get a single-class set — a confident call, almost always "repay" — and about 6% get both classes, the cases to route to a human underwriter. Measured coverage is about 0.898 against a target of at least 0.90. That is not a broken guarantee: the guarantee is *marginal* — an average over random draws of the calibration and test rows — and with 10,000 evaluation rows a single run fluctuates by roughly ±0.003. Coverage far below target (say 0.85) would mean something is wrong, most often that the data stopped being exchangeable.

**Step 3: Persist the evaluation with DataFlow.** A metric that only exists in a `print()` does not exist for an auditor:

```python
from dataflow import DataFlow

MONITORING_DB = Path("mlfp03_monitoring.db").resolve()
db = DataFlow(f"sqlite:///{MONITORING_DB}")    # absolute path: a relative one fails


@db.model
class ModelRunLog:
    id: int
    model_name: str
    model_version: int
    auc: float
    average_precision: float
    brier: float
    conformal_coverage: float
    status: str = "candidate"


async def persist():
    await db.initialize()
    try:
        created = await db.express.create("ModelRunLog", {
            "model_name": MODEL_NAME, "model_version": version,
            "auc": metrics["auc"], "average_precision": metrics["average_precision"],
            "brier": metrics["brier"], "conformal_coverage": float(covered.mean()),
        })
        row = await db.express.find_one("ModelRunLog", {"model_name": MODEL_NAME, "model_version": version})
        await db.express.update("ModelRunLog", row["id"], {"status": "evaluated"})
        history = await db.express.list("ModelRunLog", filter={"model_name": MODEL_NAME})
        return created, history
    finally:
        await db.close_async()


created, history = asyncio.run(persist())
print(f"{len(history)} run(s) stored; latest status: {history[-1]['status']}")
```

**Step 4: Monitor for drift.** First a hand-rolled PSI, to see the mechanics, then `DriftMonitor` on a clean batch and a deliberately drifted one:

```python
from kailash_ml import DriftMonitor


def psi(actual, baseline, bins=10):
    edges = np.unique(np.quantile(baseline, np.linspace(0, 1, bins + 1)))
    a = np.histogram(np.clip(actual, edges[0], edges[-1]), bins=edges)[0] / len(actual)
    b = np.histogram(baseline, bins=edges)[0] / len(baseline)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((a - b) * np.log(a / b)))


income = feature_names.index("income_sgd")
X_drifted = X_eval.copy()
X_drifted[:, income] = X_drifted[:, income] * 1.5 + 10_000      # simulated income shift
print(f"income_sgd PSI: clean batch {psi(X_eval[:, income], X_fit[:, income]):.3f}, "
      f"drifted batch {psi(X_drifted[:, income], X_fit[:, income]):.3f}")

DRIFT_DB = Path("mlfp03_drift.db").resolve()   # the monitor's OWN file, not the registry's


async def monitor_batches():
    conn = ConnectionManager(f"sqlite:///{DRIFT_DB}")
    await conn.initialize()
    try:
        monitor = DriftMonitor(conn, tenant_id="_single", psi_threshold=0.2,
                               ks_threshold=0.001)   # Bonferroni: 33 features tested at once
        await monitor.set_reference_data(MODEL_NAME, as_frame(X_fit), feature_names)
        for name, batch in [("clean", X_eval), ("drifted", X_drifted)]:
            report = await monitor.check_drift(MODEL_NAME, as_frame(batch))
            flagged = [f.feature_name for f in report.feature_results if f.drift_detected]
            print(f"{name:8s} overall drift={report.overall_drift_detected}  flagged={flagged}")
    finally:
        await conn.close()


asyncio.run(monitor_batches())
```

On the clean batch `income_sgd` has a PSI of about 0.001 and the monitor flags nothing; after the simulated shift its PSI jumps to about 2.6 and `DriftMonitor` flags `income_sgd` — and only `income_sgd`, because the Bonferroni-tightened KS threshold keeps the other 32 features from raising false alarms.

**Step 5: Write the model card from measured evidence.** Every number in the card below is computed in this run — including the fairness analysis — and none is typed in by hand:

```python
T_STAR = 1_500 / (1_500 + 10_000)          # Lesson 3.5's cost-optimal threshold
decline = (p_eval >= T_STAR).astype(int)
age = X_eval[:, feature_names.index("age")]
bands = np.select([age < 35, age < 50, age < 65], ["21-34", "35-49", "50-64"], default="65+")
approval = {b: float(1 - decline[bands == b].mean()) for b in np.unique(bands)}
best = max(approval.values())
di_by_age = {b: round(r / best, 2) for b, r in approval.items()}

model_card = {
    "model_details": {"name": MODEL_NAME, "base_model_version": version,
                      "type": "LightGBM + isotonic calibration",
                      "card_written": datetime.now(timezone.utc).isoformat()},
    "intended_use": {"primary": "Rank and score unsecured personal-loan applications for default risk",
                     "out_of_scope": ["Corporate or secured credit", "Fully automated declines without human review"]},
    "factors": {"protected_attributes_audited": ["race", "gender", "age band"]},
    "metrics": {**{k: round(v, 4) for k, v in metrics.items()},
                "decision_threshold": round(T_STAR, 3),
                "threshold_basis": "c_FP / (c_FP + c_FN) with illustrative costs S$1,500 / S$10,000",
                "conformal_coverage_target": 1 - ALPHA,
                "conformal_coverage_measured": round(float(covered.mean()), 3)},
    "evaluation_data": {"rows": int(len(y_eval)), "default_rate": round(float(y_eval.mean()), 3),
                        "source": "synthetic Singapore credit-scoring table (sg_credit_scoring.parquet)"},
    "training_data": {"rows": int(len(y_fit)), "default_rate": round(float(y_fit.mean()), 3),
                      "excluded_columns": ["customer_id", "future_default_indicator (post-outcome leak)"]},
    "quantitative_analyses": {"approval_disparate_impact_by_age_band": di_by_age},
    "ethical_considerations": ["Youngest age band fails the four-fifths screen (see analyses); "
                               "decision on acceptability referred to the risk committee",
                               "Model is calibrated, not equal-error-rate, across age bands (impossibility theorem)"],
    "caveats": ["Retrain or investigate when any feature's PSI exceeds 0.2 or KS p < 0.001",
                "Conformal coverage is marginal and assumes new applicants are exchangeable with recent ones"],
}
Path("model_card.json").write_text(json.dumps(model_card, indent=2))
print("disparate impact by age band:", di_by_age)
```

The fairness section is computed, not asserted: the approval-rate disparate impact by age band comes out at about 0.24, 0.66, 0.94 and 1.00 (youngest to oldest) — the same finding as Lesson 3.6 — and the card says so and names who must decide. A card that claimed `"fairness_audited": True` with a hand-typed ratio would be worse than no card, because it would look like evidence.

**Step 6: Gate, register, and promote only with a human sign-off.** Production readiness is a set of checks computed from evidence, plus a decision by an accountable person. Exercise 8.5 computes eleven such gates; here are six:

```python
from kailash_ml.types import MetricSpec, ModelSignature

gates = {
    "auc_above_0.75": metrics["auc"] >= 0.75,
    "ap_above_2x_base_rate": metrics["average_precision"] >= 2 * y_fit.mean(),
    "brier_beats_base_rate_forecast": metrics["brier"] < y_fit.mean() * (1 - y_fit.mean()),
    "conformal_coverage_met": covered.mean() >= 1 - ALPHA - 0.01,
    "no_drift_on_clean_batch": psi(X_eval[:, income], X_fit[:, income]) < 0.2,
    "model_card_written": Path("model_card.json").exists(),
}
for gate, passed in gates.items():
    print(f"  {'PASS' if passed else 'FAIL'}  {gate}")

HUMAN_SIGN_OFF = False   # set by an accountable person after reading the model card — never by code


async def register_and_maybe_promote():
    conn = ConnectionManager(f"sqlite:///{REGISTRY_DB}")
    await conn.initialize()
    try:
        registry = ModelRegistry(conn)
        mv = await registry.register_model(
            "credit_scorer_calibrated", pickle.dumps(calibrated),
            metrics=[MetricSpec(name=k, value=v, split="test", higher_is_better=k in ("auc", "average_precision"))
                     for k, v in metrics.items()],
            signature=ModelSignature(input_schema=schema, output_columns=["default_probability"],
                                     output_dtypes=["float64"], model_type="classifier"),
        )
        if all(gates.values()) and HUMAN_SIGN_OFF:
            mv = await registry.promote_model("credit_scorer_calibrated", mv.version, "production",
                                              reason="all gates passed + risk committee sign-off")
        return mv
    finally:
        await conn.close()


mv = asyncio.run(register_and_maybe_promote())
print(f"credit_scorer_calibrated v{mv.version} is in stage: {mv.stage}")
```

All six gates pass on this run, the model is registered with its metrics and signature — and it stays in `staging`. `HUMAN_SIGN_OFF` is `False` because no code can sign off on a credit model: a person who has read the model card, including the age-band finding, must. When they do, `promote_model(..., "production", reason=...)` records who decided and why. Rolling back later is the Lesson 3.7 path: `archived → staging → production`.

## Try It Yourself

**Exercise A (easy).** Compute PSI for each feature in the credit dataset, comparing the first half of the data (as baseline) to the second half (as actual). Any features with PSI > 0.1?

**Exercise B (medium).** Implement a KS-based drift detector. Use `scipy.stats.ks_2samp` and return the p-values. Compare the set of features it flags to the set PSI flags. Are they the same?

**Exercise C (hard).** Build a simulated production stream: every day, draw 200 new samples, add small Gaussian noise to one feature, pass them through the calibrated model, compute rolling AUC (with delayed labels arriving 30 days later), and compute daily PSI. Plot all three metrics over a 90-day window. At what day does drift become detectable?

## Cross-References

- **Lesson 3.5** Calibration — the calibrated model is what we serve in production.
- **Lesson 3.6** Fairness — the fairness audit feeds the model card.
- **Lesson 3.7** Registry — the pipeline ends with a promoted model.
- **Module 2, Lesson 2.3** Hypothesis testing — KS is a hypothesis test, and the multiple-testing problem behind the Bonferroni threshold.

## Deeper Dive: Conformal Coverage Guarantee

The coverage guarantee for split conformal prediction is:

```
P(y_new in C(x_new)) >= 1 - alpha
```

where `C(x_new)` is the conformal prediction set. The guarantee is marginal (averaged over the randomness of calibration and test draws) and requires only that the calibration and test points are **exchangeable** — equivalent to "i.i.d. from the same distribution" for most practical purposes.

**Why it works.** Let `s_i = s(x_i, y_i)` be the non-conformity score on the calibration set, and `s_new = s(x_new, y_new)` the score on the test point. Under exchangeability, the test point is statistically indistinguishable from a calibration point. The rank of `s_new` among `(s_1, ..., s_n, s_new)` is uniform over `{1, 2, ..., n+1}`. So:

```
P(s_new <= q_hat) = rank_cutoff / (n + 1)
```

Choosing `q_hat` as the `ceil((n+1)(1-alpha))/n` quantile of the calibration scores gives the desired coverage.

The guarantee is tight: you cannot do better than this without stronger assumptions. You can do worse if you violate exchangeability (e.g., distribution shift between calibration and test, or adaptive thresholds).

## Deeper Dive: Drift Detection Cadence

How often should you check for drift? The answer depends on:

- **Data arrival rate**. A daily batch job can check daily. A real-time stream needs a different architecture.
- **Drift velocity**. How fast can the world change in your domain? For consumer behaviour, days. For scientific instruments, months. For financial markets, minutes.
- **Cost of missed drift**. High-stakes models (credit, fraud) should check more often.
- **Cost of false alarms**. If every drift alarm triggers a retraining, false alarms are expensive.

Typical cadences:

- **Daily**: check PSI on features, check prediction distribution, alert if thresholds breached.
- **Weekly**: recompute rolling performance metrics (when ground truth is available), refresh drift baselines.
- **Monthly**: retrain baseline model as a benchmark; compare current production to freshly trained.
- **Quarterly**: full re-training and re-calibration, regardless of drift signals. Prevents slow drift accumulation.

Combine leading and lagging signals. Input drift (PSI, KS) is leading — it tells you something changed. Performance drift (AUC drop) is lagging — it tells you the model got worse. You need both.

## Deeper Dive: Why So Many Splits?

The worked example gives the rows four jobs. Why?

- **Fit** (64,000 rows): learn the model's parameters.
- **Calibration** (16,000 rows): fit the probability calibrator (Platt / isotonic). Must be separate from the fit rows because the model is over-confident on rows it trained on.
- **Conformal calibration** (10,000 rows): compute `q_hat`. The conformal guarantee needs these scores to be exchangeable with future scores, so they must come from rows that neither the model nor the calibrator has seen.
- **Evaluation** (10,000 rows): report the final model honestly, once.

Collapse any two and something stops being honest. Calibrate on the fit rows and the calibrator learns the training-set over-confidence. Calibrate on the evaluation rows and the reported Brier score has been tuned on the rows it is measured on. Compute `q_hat` on the isotonic calibration rows and the conformal scores there are systematically better than on new data, so coverage falls short. The general rule: **every component fitted from data needs data it has not seen to be evaluated on.**

## Deeper Dive: What a Complete Model Card Looks Like

The Mitchell et al. (2019) template specifies nine sections. Here are the questions each section answers:

1. **Model Details**: Name? Version? Type? Who owns it? When was it trained?
2. **Intended Use**: What is the model designed to do? Who are the intended users? What are the out-of-scope uses?
3. **Factors**: What demographic, phenotypic, environmental, or instrumentation factors affect performance?
4. **Metrics**: What metrics are reported? What thresholds were used? How were confidence intervals computed?
5. **Evaluation Data**: What datasets were used? How was evaluation data collected? Any preprocessing?
6. **Training Data**: Same questions, for training. Any known biases?
7. **Quantitative Analyses**: Performance disaggregated across the factors from section 3 (e.g., per gender, per age bracket).
8. **Ethical Considerations**: Privacy, fairness, safety, societal impact. What could go wrong?
9. **Caveats and Recommendations**: What should users know? When should they not trust the model?

Writing a model card is a forcing function. If you cannot answer these questions, the model is not ready to deploy.

## Reflection Questions

1. The worked example splits the rows four ways (fit / calibration / conformal / evaluation). What goes wrong if the isotonic calibrator and the conformal quantile share the same rows? And if the calibrator is fitted on the evaluation rows?
2. Conformal prediction has a distribution-free coverage guarantee. What assumption is required for the guarantee to hold?
3. PSI thresholds of 0.1 and 0.25 are conventions, not proofs. How would you choose thresholds for a new application?
4. Your model card says "do not use for automated rejection". A product manager removes this clause to ship faster. What do you do?
5. Derive the conformal coverage guarantee sketch from the exchangeability assumption and the rank argument.
6. Your drift monitor alerts three times a week. All three alerts turn out to be false alarms. What do you change?

---

## Module 3 Closing

You have now walked the entire supervised ML pipeline: from the raw data that enters your laptop to a calibrated, monitored, documented model serving traffic with a drift detector watching its back. Each lesson added a piece:

- Lesson 3.1 taught you to engineer and select features without leaking the future into the past.
- Lesson 3.2 gave you the bias-variance decomposition, regularisation, and the CV strategies that match your data structure.
- Lesson 3.3 added five classical models to your vocabulary: SVM, KNN, Naive Bayes, Decision Trees, and Random Forests.
- Lesson 3.4 went deep on gradient boosting — the dominant tabular algorithm — with XGBoost's second-order derivation, LightGBM's GOSS, and CatBoost's ordered boosting.
- Lesson 3.5 confronted the realities of imbalance, evaluation metrics, and calibration.
- Lesson 3.6 gave you two tools for explanation (SHAP and LIME) and the impossibility theorem that governs fairness.
- Lesson 3.7 turned your training code into a reproducible workflow with hyperparameter search and a model registry.
- Lesson 3.8 closed the loop with production persistence, drift monitoring, conformal prediction, and model cards.

The next module (MLFP04) completes the Foundation Certificate (Modules 1–4). It takes you into the unsupervised world — clustering, mixture models and the EM algorithm, dimensionality reduction, anomaly detection, association rules, topic models and recommender systems — and ends with a first look at neural networks. The Advanced Certificate (Modules 5–6) covers deep learning and vision, then LLMs and agents.

But the skeleton you built here — engineer, regularise, choose, tune, evaluate, interpret, register, monitor — is the skeleton of every ML system you will ever build. Know it by heart. Come back to this textbook when you lose your way.

---

## Appendix Z: Worked Numerical Examples

These worked examples let you verify your understanding with pencil and paper before running any code.

### Z.1: Computing Bias and Variance from Bootstrap Samples

Suppose the true function is `f(x) = 3x + 2`. At `x = 5`, the true value is `y = 17`. You have a noisy dataset and fit 10 linear regression models on different bootstrap samples. Their predictions at `x = 5` are:

```
y_hat = [15.2, 16.8, 17.5, 16.3, 18.1, 14.9, 17.9, 16.6, 15.8, 17.2]
```

Compute:

- **Mean prediction**: `(15.2 + 16.8 + ... + 17.2) / 10 = 166.3 / 10 = 16.63`.
- **Bias**: `16.63 - 17 = -0.37`. **Bias squared**: `0.137`.
- **Variance**: `(1/10) * Sum (y_hat_i - 16.63)^2`:
  - Deviations squared: `(15.2 - 16.63)^2 = 2.04`, `(16.8 - 16.63)^2 = 0.029`, `(17.5 - 16.63)^2 = 0.757`, `(16.3 - 16.63)^2 = 0.109`, `(18.1 - 16.63)^2 = 2.161`, `(14.9 - 16.63)^2 = 2.993`, `(17.9 - 16.63)^2 = 1.613`, `(16.6 - 16.63)^2 = 0.001`, `(15.8 - 16.63)^2 = 0.689`, `(17.2 - 16.63)^2 = 0.325`.
  - Sum = 10.717. Variance = 10.717 / 10 = 1.072.

At `x = 5`, this model has small bias (|−0.37|) and moderate variance (1.07). Most of the expected squared error comes from variance, not bias. The right remedy is more regularisation or more training data, not a more flexible model.

### Z.2: XGBoost Split Gain with Explicit Numbers

A node contains 6 samples. Before the split, their gradients and hessians are:

```
sample:  1    2     3     4     5     6
g:      -0.9 -0.7  -0.3  0.2   0.6   0.8
h:       0.2  0.2   0.2  0.2   0.2   0.2
```

Parent totals: `G = -0.9 - 0.7 - 0.3 + 0.2 + 0.6 + 0.8 = -0.3`. `H = 1.2`.

With `lambda = 1` and `gamma = 0.1`, consider splitting at feature threshold so that samples 1, 2, 3 go left and 4, 5, 6 go right.

- Left: `G_L = -0.9 - 0.7 - 0.3 = -1.9`. `H_L = 0.6`. Term: `(-1.9)^2 / (0.6 + 1) = 3.61 / 1.6 = 2.256`.
- Right: `G_R = 0.2 + 0.6 + 0.8 = 1.6`. `H_R = 0.6`. Term: `(1.6)^2 / 1.6 = 1.6`.
- Parent term: `(-0.3)^2 / (1.2 + 1) = 0.09 / 2.2 = 0.041`.

Gain:

```
Gain = (1/2) * [2.256 + 1.6 - 0.041] - 0.1 = (1/2) * 3.815 - 0.1 = 1.9075 - 0.1 = 1.8075
```

Positive and substantial — the split is worth making. The optimal leaf weights:

- `w_L* = -G_L / (H_L + lambda) = 1.9 / 1.6 = 1.1875`.
- `w_R* = -G_R / (H_R + lambda) = -1.6 / 1.6 = -1.0`.

Left leaf adds 1.19 to its samples' scores; right leaf subtracts 1.0.

### Z.3: PSI Computation with Actual Numbers

Suppose in training you had income distributed across 10 deciles with 100 samples per decile (all equal). In production, income shifts: the first decile now has 150 samples and the tenth decile has only 50, with other deciles unchanged at 100 each. Total new samples: `150 + 100*8 + 50 = 1000`.

Baseline proportions: `P_baseline = [0.1] * 10`.

Actual proportions: `P_actual = [0.15, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05]`.

PSI:

```
Bucket 1:  (0.15 - 0.10) * log(0.15 / 0.10) = 0.05 * 0.4055 = 0.02027
Buckets 2-9: (0.10 - 0.10) * log(1.0) = 0 each = 0 total
Bucket 10: (0.05 - 0.10) * log(0.05 / 0.10) = -0.05 * -0.6931 = 0.03466

PSI = 0.02027 + 0 + 0.03466 = 0.0549
```

PSI of 0.055 is below the 0.1 threshold — no significant drift. Now imagine a more dramatic shift: `P_actual = [0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05]`.

```
Bucket 1:  (0.30 - 0.10) * log(3) = 0.20 * 1.0986 = 0.2197
Bucket 7:  (0.05 - 0.10) * log(0.5) = -0.05 * -0.6931 = 0.0347
Buckets 8-10: same as bucket 7 = 0.0347 each, total 0.1041
Bucket 7-10 combined: 0.1388

Sum: 0.2197 + 0.1388 = 0.3585
```

PSI of 0.36 — well above the 0.25 threshold. Major drift. Alert fires, retraining triggered.

### Z.4: Conformal Quantile Calculation

You have 100 calibration samples with non-conformity scores:

```
s = [0.01, 0.03, 0.05, ..., 0.99] (sorted)
```

For 90% coverage (`alpha = 0.1`), the quantile level is:

```
q_level = ceil((100 + 1) * (1 - 0.1)) / 100 = ceil(90.9) / 100 = 91 / 100 = 0.91
```

So you take the 91st smallest score. If the sorted scores at position 91 is 0.83, then `q_hat = 0.83`. For a new point `x_new` with predicted probabilities over two classes `[0.2, 0.8]`, the non-conformity score for class 0 is `1 - 0.2 = 0.8` and for class 1 is `1 - 0.8 = 0.2`. Both are below `q_hat = 0.83`, so both classes are in the prediction set: `C(x_new) = {0, 1}`. The prediction set is "both possible" — no confident prediction.

For a more decisive point with probabilities `[0.05, 0.95]`:

- Class 0 score: `1 - 0.05 = 0.95 > 0.83` — excluded.
- Class 1 score: `1 - 0.95 = 0.05 < 0.83` — included.

Prediction set is `{1}` alone — singleton, a confident prediction.

This is the power of conformal prediction: the set size automatically reflects the model's certainty. Uncertain predictions get large sets; confident predictions get singletons.

---

## Appendix A: End-to-End Singapore Case Study

To cement the ideas from the eight lessons, walk through this end-to-end case study. It is not an exercise — it is a reading exercise. The goal is to see how every decision connects. The bank, its data and every number below are **hypothetical and illustrative**; they are not results from the course datasets.

### The Problem

A Singapore retail bank (hypothetical) wants to build a personal loan default prediction model for the Singapore market. The business context:

- **Loan product**: unsecured personal loans, S$5,000 to S$100,000, 12 to 60 month terms.
- **Base rate**: 8% of loans default within 24 months.
- **Governance context**: the bank applies MAS's FEAT principles (non-binding guidance on fairness, ethics, accountability and transparency in AI-driven decisions), so every credit decision must be explainable to the customer and to the bank's risk committee.
- **Business cost**: average loss on default is S$22,000. Average profit on a good loan is S$1,800. The cost ratio is 12:1.

### Lesson 3.1: Features

The raw data has 60 columns across three tables: applications, credit bureau pulls, and transaction history. The feature engineer:

1. Joins the three tables on `customer_id` and `application_date`.
2. Computes bureau-based features: number of open lines, total outstanding balance, credit utilisation, number of late payments in the past 24 months.
3. Computes transaction-based features: average monthly income (from salary deposits), income variability (coefficient of variation), cash-out-to-income ratio.
4. Computes temporal features: customer tenure, days since last product opened, months of transaction history.
5. Avoids leakage: every feature is computed with data strictly before `application_date`. The rolling features use polars `rolling_*_by(..., closed="left")`, so each window ends strictly before the application date.

Result: 87 features, registered in FeatureStore as `credit_default_v3`.

### Lesson 3.2: Bias-Variance and Regularisation

Initial baseline: L2-regularised logistic regression. Training log loss is a little lower than validation log loss — a small gap, so variance is modest and the limiting factor is bias. A nested 5×3 CV gives AP = 0.41 (vs base rate 0.08).

### Lesson 3.3: Model Zoo Comparison

The team tries five models using the same 5-fold stratified CV:

| Model         | AP   | Log Loss | Training Time |
| ------------- | ---- | -------- | ------------- |
| Logistic (L2) | 0.41 | 0.21     | 0.3s          |
| SVM RBF       | 0.48 | —        | 45s           |
| KNN (k=15)    | 0.32 | —        | 2s            |
| Naive Bayes   | 0.28 | 0.35     | 0.1s          |
| Random Forest | 0.54 | 0.19     | 12s           |

Random Forest wins. SVM is competitive but too slow for production retraining. Logistic is the interpretable fallback.

### Lesson 3.4: Gradient Boosting

XGBoost, LightGBM, and CatBoost all improve further:

| Model    | AP   | Log Loss | Time |
| -------- | ---- | -------- | ---- |
| XGBoost  | 0.59 | 0.17     | 25s  |
| LightGBM | 0.60 | 0.17     | 8s   |
| CatBoost | 0.61 | 0.17     | 60s  |

LightGBM picked for production: best speed/accuracy trade-off. CatBoost slightly better on AP but 7x slower.

### Lesson 3.5: Imbalance and Calibration

With base rate 8%, the team:

1. Trains LightGBM with `scale_pos_weight = (1 - 0.08) / 0.08 = 11.5` (cost-sensitive).
2. Applies isotonic calibration with `TrainingPipeline.calibrate(..., method="isotonic")` on a held-out 20% of the development rows — necessary, because the class weights inflated the raw probabilities.
3. Computes the cost-optimal threshold: `p* = c_FP / (c_FP + c_FN) = 1800 / (1800 + 22000) = 0.0756`.
4. Evaluates on held-out test: AP 0.61, Brier 0.048, reliability curve close to diagonal.

### Lesson 3.6: Interpretability and Fairness

SHAP summary plot shows the top features:

1. `credit_utilization` — higher utilisation, higher default.
2. `months_since_last_late_payment` — longer since late, lower default.
3. `income_coefficient_of_variation` — higher variability, higher default.
4. `total_outstanding_balance` — higher balance, higher default.

Fairness audit across gender:

- Male disparate impact ratio: 1.00 (baseline group).
- Female disparate impact ratio: 0.94 — within the 0.8 threshold but lower.
- Equalized odds: male TPR 0.61, female TPR 0.58; male FPR 0.11, female FPR 0.09.

The team notes the small TPR gap and documents it in the model card. No mitigation applied; the gap is small enough to be consistent with genuine risk differences.

### Lesson 3.7: Workflow and Hyperparameter Search

The full pipeline is encoded as a Kailash workflow with nodes for load → split → preprocess → train → calibrate → evaluate → register. Bayesian hyperparameter search with TPE runs 80 trials over `learning_rate`, `num_leaves`, `min_child_samples`, `reg_lambda`, improving AP from 0.60 to 0.63.

The tuned model is registered as `credit_default` version 1 in the ModelRegistry (stage: staging), with its `ModelSignature` and test-set `MetricSpec`s.

### Lesson 3.8: Production

Before promoting to staging:

1. Conformal prediction calibrated at 90% coverage gives a `q_hat` of 0.21 on the calibration set.
2. A `DriftMonitor` with its own database is given the training rows as reference and scheduled daily on all 87 features, alerting at PSI above 0.2 or a Bonferroni-corrected KS p-value below 0.05 / 87.
3. Model card written, 9 sections, reviewed by legal and compliance.
4. DataFlow `ModelEvaluation` and `PredictionLog` tables deployed; every scoring request writes a row.

The model is promoted from staging to the shadow stage. For two weeks, it scores every application in parallel with the existing model; predictions are logged but not used. After two weeks, the team compares shadow metrics to production metrics. Shadow wins. Canary rollout begins: 10% of traffic, then 50% after 48 hours, then 100% after another 48 hours.

Two months later, PSI on `total_outstanding_balance` jumps to 0.28. Investigation reveals that a new credit bureau started contributing data with a slightly different definition of "outstanding balance". The model is retrained on the updated data, registered as version 2, and promoted after passing the same shadow-canary pipeline; version 1 moves to archived, ready for a rollback.

This is the full MLOps lifecycle. Every lesson in this module was a step in this story.

## Appendix B: Formulas Reference

**Bias-Variance:**

```
E[(y - y_hat)^2] = Bias^2(y_hat) + Var(y_hat) + sigma^2
```

**Regularisation:**

```
L_ridge = Sum (y_i - x_i^T beta)^2 + lambda * Sum beta_j^2
L_lasso = Sum (y_i - x_i^T beta)^2 + lambda * Sum |beta_j|
L_enet  = Sum (y_i - x_i^T beta)^2 + lambda * (rho * Sum |beta_j| + (1-rho) * Sum beta_j^2)
```

scikit-learn: `alpha` = `lambda`, `l1_ratio` = `rho`; `Lasso`/`ElasticNet` scale the squared error by `1/(2n)`.

Bayesian reading: Ridge = MAP under `beta_j ~ N(0, tau^2)` with `lambda = sigma^2 / tau^2`.

Ridge closed form:

```
beta_ridge = (X^T X + lambda I)^(-1) X^T y
```

**SVM dual:**

```
maximise   Sum alpha_i - (1/2) Sum_{i,j} alpha_i alpha_j y_i y_j K(x_i, x_j)
subject to Sum alpha_i y_i = 0,  0 <= alpha_i <= C
```

**Gini and Entropy:**

```
G = 1 - Sum_k p_k^2
H = -Sum_k p_k log p_k
```

Information Gain:

```
IG = H(parent) - Sum_j (|child_j|/|parent|) H(child_j)
```

**Random Forest OOB:**

```
P(not in bootstrap) = (1 - 1/n)^n -> 1/e ≈ 0.368
```

**XGBoost split gain:**

```
Gain = (1/2) [ G_L^2/(H_L + lambda) + G_R^2/(H_R + lambda) - (G_L + G_R)^2/(H_L + H_R + lambda) ] - gamma
```

Optimal leaf weight:

```
w_j^* = -G_j / (H_j + lambda)
```

**Focal loss:**

```
FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
```

**Brier score:**

```
BS = (1/N) Sum (p_i - y_i)^2
```

**Log loss:**

```
LL = -(1/N) Sum [y_i log(p_i) + (1 - y_i) log(1 - p_i)]
```

**Classification metrics:**

```
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 * (Precision * Recall) / (Precision + Recall)
TPR       = TP / (TP + FN)
FPR       = FP / (FP + TN)
```

**Shapley value:**

```
phi_i = Sum_{S subset F\{i}} [|S|!(|F|-|S|-1)!/|F|!] * [f(S ∪ {i}) - f(S)]
```

Efficiency:

```
Sum_i phi_i = f(all) - f(none)
```

**Disparate impact ratio:**

```
DIR_g = P(approved | G=g) / max_h P(approved | G=h)
```

Four-fifths screen (US EEOC guideline, borrowed as a rule of thumb): investigate any group with `DIR < 0.8`.

**PSI:**

```
PSI = Sum_buckets (P_actual - P_baseline) * log(P_actual / P_baseline)
```

Thresholds: `< 0.1` no change; `0.1 - 0.25` moderate; `>= 0.25` major.

**KS statistic:**

```
D = max_x |F_actual(x) - F_baseline(x)|
```

**Cost-optimal threshold:**

```
p* = c_FP / (c_FP + c_FN)
```

**Expected Improvement (Bayesian optimisation):**

```
EI(theta) = (mu - f_best) Phi(Z) + sigma phi(Z),   Z = (mu - f_best) / sigma
```

**Conformal quantile:**

```
q_hat = quantile_{ceil((n+1)(1-alpha))/n}(s_1, ..., s_n)
```

## Appendix C: Kailash Engine Quick Reference

| Engine / class          | Import from                                    | Key calls (kailash-ml 2.2)                                                   | Lesson |
| ----------------------- | ---------------------------------------------- | ---------------------------------------------------------------------------- | ------ |
| `DataExplorer`          | `kailash_ml`                                   | `await DataExplorer().profile(df)`                                           | 3.1    |
| `FeatureSchema`, `FeatureField` | `kailash_ml.types`                     | `FeatureSchema(name, features=[...], entity_id_column=...)`                  | 3.1    |
| `FeatureEngineer`       | `kailash_ml`                                   | `generate(df, schema, strategies=[...])`, `select(..., target=, method=)`    | 3.1    |
| `FeatureStore`          | `kailash_ml`                                   | Versioned, shared feature sets (not used in the M3 exercises)                | 3.1    |
| `ExperimentTracker`     | `kailash_ml`                                   | `await ExperimentTracker.create(store_url=)`, `async with tracker.track(...)` | 3.1    |
| `PreprocessingPipeline` | `kailash_ml`                                   | `setup(dev_rows, target=...)` then `transform(test_rows)` — never `setup` on all rows | 3.2 |
| `TrainingPipeline`      | `kailash_ml`                                   | `await train(data, schema, ModelSpec, EvalSpec, experiment_name)`, `await calibrate(...)` | 3.3–3.8 |
| `ModelSpec`, `EvalSpec` | `kailash_ml.engines.training_pipeline`         | `ModelSpec(model_class=, hyperparameters=)`, `EvalSpec(metrics=, split_strategy=)` | 3.3 |
| `AutoMLEngine`          | `kailash_ml`                                   | Governed, budgeted multi-family search (not used in the M3 exercises)        | 3.4    |
| `EnsembleEngine`        | `kailash_ml`                                   | `stack(models, df, target=, fold=)`, `blend(models, df, target=)`            | 3.5    |
| `ModelVisualizer`       | `kailash_ml`                                   | ROC / PR / calibration / confusion charts; `feature_importance` = model's own split importance, not SHAP | 3.5–3.6 |
| `HyperparameterSearch`  | `kailash_ml` (+ `SearchSpace`, `ParamDistribution`, `SearchConfig` from `kailash_ml.engines.hyperparameter_search`) | `await HyperparameterSearch(pipeline=).search(...)` | 3.7 |
| `ModelRegistry`         | `kailash_ml` (+ `MetricSpec`, `ModelSignature` from `kailash_ml.types`) | `await register_model(...)`, `await promote_model(name, version, stage, reason=)` | 3.7 |
| `WorkflowBuilder`, `LocalRuntime` | `kailash.workflow.builder`, `kailash.runtime` | `add_node`, `add_connection`, `runtime.execute(workflow.build())`   | 3.7    |
| `DataFlow`              | `dataflow`                                     | `@db.model`, `await db.express.create/read/find_one/list/update/delete/count` | 3.8   |
| `DriftMonitor`          | `kailash_ml`                                   | `await set_reference_data(...)`, `await check_drift(...)` — own database file | 3.8   |

## Appendix D: Further Reading

**Foundational papers:**

- Breiman, L. (2001). Random Forests. _Machine Learning_, 45(1), 5–32.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. _KDD_.
- Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. _NeurIPS_.
- Prokhorenkova, L., et al. (2018). CatBoost: Unbiased Boosting with Categorical Features. _NeurIPS_.
- Lundberg, S., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. _NeurIPS_.
- Lundberg, S., et al. (2020). From Local Explanations to Global Understanding with Explainable AI for Trees. _Nature Machine Intelligence_.
- Lin, T.-Y., et al. (2017). Focal Loss for Dense Object Detection. _ICCV_.
- Platt, J. (1999). Probabilistic Outputs for Support Vector Machines. _Advances in Large Margin Classifiers_.
- Mitchell, M., et al. (2019). Model Cards for Model Reporting. _FAT\*_.
- Chouldechova, A. (2017). Fair Prediction with Disparate Impact. _Big Data_, 5(2).
- Kleinberg, J., Mullainathan, S., & Raghavan, M. (2016). Inherent Trade-Offs in the Fair Determination of Risk Scores. arXiv:1609.05807 (published at ITCS 2017).
- Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. _Annals of Statistics_, 29(5), 1189–1232.
- Breiman, L., Friedman, J., Olshen, R., & Stone, C. (1984). _Classification and Regression Trees_. Wadsworth. (Cost-complexity pruning; the one-standard-error rule.)
- Bergstra, J., & Bengio, Y. (2012). Random Search for Hyper-Parameter Optimization. _JMLR_, 13, 281–305.
- Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011). Algorithms for Hyper-Parameter Optimization. _NeurIPS_. (TPE.)
- Niculescu-Mizil, A., & Caruana, R. (2005). Predicting Good Probabilities with Supervised Learning. _ICML_.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. _ICML_.
- Murphy, A. H. (1973). A New Vector Partition of the Probability Score. _Journal of Applied Meteorology_, 12(4), 595–600.
- Apley, D. W., & Zhu, J. (2020). Visualizing the Effects of Predictor Variables in Black Box Supervised Learning Models. _Journal of the Royal Statistical Society Series B_, 82(4), 1059–1086. (ALE.)
- Angelopoulos, A. N., & Bates, S. (2023). Conformal Prediction: A Gentle Introduction. _Foundations and Trends in Machine Learning_, 16(4), 494–591.
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data? _NeurIPS Datasets and Benchmarks_.

**Textbooks for deeper study:**

- Hastie, T., Tibshirani, R., & Friedman, J. _The Elements of Statistical Learning_.
- Murphy, K. _Probabilistic Machine Learning: An Introduction_ and _Advanced Topics_.
- Barber, D. _Bayesian Reasoning and Machine Learning_.

**Practical resources:**

- Google's Machine Learning Crash Course — free, short, well-paced.
- fast.ai's Practical Deep Learning — focused on deep learning but the ML engineering advice is universal.
- Kaggle competitions and kernels — read winning solutions to see real decision-making.

---

_End of MLFP Module 3 Textbook._
