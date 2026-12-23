# Chapter 10: EnsembleEngine

## Overview

EnsembleEngine combines multiple trained models into stronger composite predictors. It provides four ensemble methods: `blend()` (voting), `stack()` (meta-learner), `bag()` (bootstrap aggregating), and `boost()` (AdaBoost). All methods accept polars DataFrames and auto-detect whether the task is classification or regression.

This chapter covers:

- Soft and hard voting with `blend()`
- Custom model weights for weighted averaging
- Stacking with a meta-learner via `stack()`
- Bootstrap aggregating with `bag()`
- Boosting with `boost()`
- Auto-detection of classification vs regression
- Component contributions and per-model metrics
- Serialization round-trips for all result types

## Prerequisites

| Requirement    | Details                  |
| -------------- | ------------------------ |
| Python         | 3.11+                    |
| kailash-ml     | `pip install kailash-ml` |
| sklearn        | For base model training  |
| Prior chapters | 1-9                      |
| Level          | Intermediate             |

## Concepts

### Ensemble Methods

| Method    | How It Works                                                  | When to Use                                     |
| --------- | ------------------------------------------------------------- | ----------------------------------------------- |
| `blend()` | Averages predictions (soft) or takes majority vote (hard)     | Quick improvement from diverse models           |
| `stack()` | Trains a meta-learner on cross-validated predictions          | When models make different types of errors      |
| `bag()`   | Trains copies of one model on bootstrap samples               | Reduce variance of high-variance models (trees) |
| `boost()` | Sequentially trains models, upweighting misclassified samples | Reduce bias, improve weak learners              |

### Soft vs Hard Voting

- **Soft voting**: Averages predicted probabilities, then picks the class with highest average probability. Works only with models that output probabilities.
- **Hard voting**: Each model votes for a class; the class with the most votes wins. Works with any classifier.

### Stacking

Stacking uses a two-level architecture:

1. **Base models** generate cross-validated predictions on the training set.
2. **Meta-model** (e.g., LogisticRegression) learns to combine base predictions optimally.

The engine loads the meta-model by name, so only trusted libraries are allowed: sklearn, LightGBM, XGBoost, CatBoost, PyTorch, Lightning, and kailash-ml.

### Task Auto-Detection

EnsembleEngine counts the different values in the target column. With 20 or fewer, the task is classification. With more than 20, it is regression. This determines which metrics are computed. A numeric target with only a few different values, such as a 1-to-5 rating, is therefore treated as classification.

### Fitted Models Are Fitted Again

`blend()` and `stack()` need models that are already fitted, because they score each one. They then fit fresh copies on their own training split to build the ensemble.

Read `component_contributions` with care. It scores the models exactly as you passed them in. If you fitted them on every row, they have already seen the test rows, so their scores look too good. The scores in `metrics` are fair, because each engine method fits the ensemble on its own training split.

## Key API Reference

| Method                                                                                      | Purpose           |
| ------------------------------------------------------------------------------------------- | ----------------- |
| `engine.blend(models, data, target, method, weights, test_size, seed)`                      | Voting ensemble   |
| `engine.stack(models, data, target, meta_model_class, fold, test_size, seed)`               | Stacking ensemble |
| `engine.bag(model, data, target, n_estimators, max_samples, max_features, test_size, seed)` | Bagging ensemble  |
| `engine.boost(model, data, target, n_estimators, learning_rate, test_size, seed)`           | Boosting ensemble |

### Result Types

| Type          | Key Fields                                                                                          |
| ------------- | --------------------------------------------------------------------------------------------------- |
| `BlendResult` | `n_models`, `method`, `metrics`, `weights`, `component_contributions`, `ensemble_model`             |
| `StackResult` | `meta_model_class`, `n_base_models`, `fold`, `metrics`, `component_contributions`, `ensemble_model` |
| `BagResult`   | `n_estimators`, `max_samples`, `max_features`, `metrics`, `base_model_class`, `ensemble_model`      |
| `BoostResult` | `n_estimators`, `learning_rate`, `metrics`, `base_model_class`, `ensemble_model`                    |

## Code Walkthrough

### Step 1: Train Base Models

```python
import polars as pl
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

df = pl.DataFrame({
    "feat_a": [float(i % 10) for i in range(200)],
    "feat_b": [float(i * 0.3) for i in range(200)],
    "feat_c": [float((i * 7) % 13) for i in range(200)],
    "target": [i % 2 for i in range(200)],
})

feature_cols = ["feat_a", "feat_b", "feat_c"]
X = df.select(feature_cols).to_numpy()
y = df["target"].to_numpy()

rf = RandomForestClassifier(n_estimators=20, random_state=42).fit(X, y)
gb = GradientBoostingClassifier(n_estimators=20, random_state=42).fit(X, y)
lr = LogisticRegression(max_iter=200, random_state=42).fit(X, y)
dt = DecisionTreeClassifier(random_state=42).fit(X, y)
```

### Step 2: Blend (Soft Voting)

```python
from kailash_ml import EnsembleEngine

engine = EnsembleEngine()
blend_result = engine.blend(
    models=[rf, gb, lr],
    data=df, target="target",
    method="soft", test_size=0.2, seed=42,
)

assert blend_result.n_models == 3
assert "accuracy" in blend_result.metrics
```

### Step 3: Blend with Custom Weights

```python
weighted_blend = engine.blend(
    models=[rf, gb, lr],
    data=df, target="target",
    weights=[2.0, 3.0, 1.0],  # Weight GradientBoosting highest
    method="soft", test_size=0.2, seed=42,
)
```

### Step 4: Stack with Meta-Learner

```python
stack_result = engine.stack(
    models=[rf, gb, lr],
    data=df, target="target",
    meta_model_class="sklearn.linear_model.LogisticRegression",
    fold=3, test_size=0.2, seed=42,
)

assert stack_result.n_base_models == 3
assert stack_result.fold == 3
```

### Step 5: Bag

```python
bag_result = engine.bag(
    model=dt, data=df, target="target",
    n_estimators=15, max_samples=0.8,
    max_features=0.9, test_size=0.2, seed=42,
)

assert bag_result.n_estimators == 15
```

### Step 6: Boost

```python
boost_result = engine.boost(
    model=dt, data=df, target="target",
    n_estimators=30, learning_rate=0.1,
    test_size=0.2, seed=42,
)

assert boost_result.learning_rate == 0.1
```

### Step 7: Regression Auto-Detection

```python
from sklearn.ensemble import RandomForestRegressor

regression_df = pl.DataFrame({
    "x1": [float(i) for i in range(100)],
    "x2": [float(i * 0.5) for i in range(100)],
    "price": [float(50000 + i * 1000 + (i % 7) * 500) for i in range(100)],
})
X_reg = regression_df.select(["x1", "x2"]).to_numpy()
y_reg = regression_df["price"].to_numpy()

rfr = RandomForestRegressor(n_estimators=20, random_state=42)
rfr.fit(X_reg, y_reg)

reg_blend = engine.blend(
    models=[rfr], data=regression_df,
    target="price", method="soft",
    test_size=0.2, seed=42,
)
assert set(reg_blend.metrics) == {"mse", "rmse", "mae", "r2"}
```

## Common Mistakes

| Mistake                                              | What Happens     | Fix                                                  |
| ---------------------------------------------------- | ---------------- | ---------------------------------------------------- |
| Empty model list for blend/stack                     | `ValueError`     | Provide at least one model                           |
| Invalid blend method                                 | `ValueError`     | Use `"soft"` or `"hard"`                             |
| Weight length mismatch                               | `ValueError`     | Match weights count to models count                  |
| Non-allowlisted meta_model_class                     | `ValueError`     | Use a class from an allowed library, such as sklearn |
| Passing unfitted models to blend/stack               | `NotFittedError` | Call `.fit()` before ensembling                      |
| Soft voting with a model that has no `predict_proba` | `ValueError`     | Use `method="hard"`                                  |

## Exercises

1. **Blend vs stack**: Compare soft blending and stacking on the same base models. Which produces better accuracy? Why might stacking outperform blending?

2. **Weight optimization**: Try different weight combinations for `blend()`. Can you find weights that outperform equal weighting?

3. **Bag depth analysis**: Run `bag()` with n_estimators = 5, 10, 25, 50. Plot n_estimators vs accuracy. At what point do returns diminish?

## Key Takeaways

- Four ensemble methods (blend, stack, bag, boost) cover the major combination strategies.
- Soft voting averages probabilities; hard voting takes majority vote.
- Stacking learns optimal model combination via a meta-learner.
- Bagging reduces variance; boosting reduces bias.
- Task type is auto-detected: more than 20 different target values means regression.
- Component contributions score the models you passed in, not the refitted copies inside the ensemble.

## Next Chapter

Chapter 11 covers **ModelRegistry** -- the engine that manages versioned model artifacts with lifecycle promotion (staging, shadow, production, archived).
