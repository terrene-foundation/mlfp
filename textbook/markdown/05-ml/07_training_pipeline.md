# Chapter 7: TrainingPipeline

## Overview

TrainingPipeline runs the full training workflow in one `train()` call. It checks your data against a FeatureSchema, splits it into train and test sets, trains the model described by a ModelSpec, and measures it as the EvalSpec asks. If the model is good enough, the pipeline registers it in ModelRegistry.

This chapter covers:

- Defining models with `ModelSpec` (class, hyperparameters, framework)
- Configuring evaluation with `EvalSpec` (metrics, split strategies, thresholds)
- Training with `pipeline.train()` and inspecting `TrainingResult`
- Split strategies: holdout, k-fold, stratified k-fold, walk-forward
- Minimum thresholds that keep weak models out of the registry
- Evaluating registered models on new data
- Retraining with fresh data
- The list of allowed model classes

## Prerequisites

| Requirement        | Details                               |
| ------------------ | ------------------------------------- |
| Python             | 3.11+                                 |
| kailash-ml         | `pip install kailash-ml`              |
| kailash (core SDK) | For `ConnectionManager`               |
| Prior chapters     | 5-6 (FeatureStore, ExperimentTracker) |
| Level              | Intermediate                          |

## Concepts

### ModelSpec

`ModelSpec` declares what to train. It contains:

- `model_class` -- The full class name, for example `"sklearn.ensemble.RandomForestClassifier"`
- `hyperparameters` -- A dict of constructor arguments
- `framework` -- `"sklearn"` (the default), `"lightgbm"`, or `"lightning"`
- `instantiate()` -- Creates the model object from the class name

> **Security:** Only model classes from known ML packages are allowed, such as sklearn, xgboost, lightgbm, catboost, and torch. A name like `os.system` raises `ValueError`.

### EvalSpec

`EvalSpec` declares how to evaluate. It contains:

- `metrics` -- List of metric names, such as `"accuracy"`, `"f1"`, `"r2"`, or `"rmse"`
- `split_strategy` -- `"holdout"`, `"kfold"`, `"stratified_kfold"`, or `"walk_forward"`
- `test_size` -- Share of rows to test on, for holdout and walk-forward
- `n_splits` -- Number of parts, for the two k-fold strategies
- `min_threshold` -- Optional dict of metric -> minimum value

### Split Strategies

| Strategy           | Behavior                                                    | Best For                                   |
| ------------------ | ----------------------------------------------------------- | ------------------------------------------ |
| `holdout`          | Random split into train and test                            | Most datasets                              |
| `kfold`            | Random split into `n_splits` parts; tests on the first part | Choosing the test share by number of parts |
| `stratified_kfold` | Like `kfold`, but every part keeps the same mix of classes  | Imbalanced classes                         |
| `walk_forward`     | No shuffle; tests on the last rows                          | Time-series data                           |

> **One model per train() call:** The k-fold strategies here do not average a score over all the parts. `n_splits=5` trains one model on 80% of the rows and tests it on the other 20%.

### Thresholds

When `min_threshold` is set, the pipeline compares each metric with its minimum after training. If any metric is lower, `threshold_met` is `False` and the model is not registered. Use this only with metrics where higher is better, such as accuracy. For an error metric such as RMSE, a minimum would reject the good models.

### The Target Column

You do not name the target column. The pipeline takes the first column that is not a feature, the entity ID, or the timestamp. Keep exactly one such column in your data.

## Key API Reference

| Class / Method                                                          | Purpose                                                                                                  |
| ----------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `ModelRegistry(conn, artifact_store)`                                   | Stores model versions; details in the database, files in the artifact store                              |
| `TrainingPipeline(feature_store, registry)`                             | Create the pipeline. `feature_store` can be `None`                                                       |
| `pipeline.train(data, schema, model_spec, eval_spec, experiment_name)`  | Async. Train, evaluate, and register if good enough                                                      |
| `pipeline.evaluate(model_name, version, data, schema, eval_spec)`       | Async. Evaluate a registered model on new data                                                           |
| `pipeline.retrain(model_name, schema, model_spec, eval_spec, data)`     | Async. Train again and register the next version                                                         |
| `ModelSpec(model_class, hyperparameters, framework)`                    | What to train                                                                                            |
| `EvalSpec(metrics, split_strategy, n_splits, test_size, min_threshold)` | How to evaluate                                                                                          |
| `TrainingResult`                                                        | Fields: `metrics`, `training_time_seconds`, `data_shape`, `threshold_met`, `registered`, `model_version` |

`ModelSpec`, `EvalSpec`, and this `TrainingResult` come from `kailash_ml.engines.training_pipeline`. The top-level `kailash_ml.TrainingResult` is a different class.

## Code Walkthrough

### Step 1: Set Up Infrastructure

> **Where await works:** In a notebook, you can run these lines as they are. In a `.py` file, `await` outside a function is a syntax error. Put the lines inside `async def main():` and call `asyncio.run(main())`, as the full script `textbook/python/05-ml/07_training_pipeline.py` does.

```python
import tempfile

from kailash.db.connection import ConnectionManager
from kailash_ml import FeatureField, FeatureSchema, ModelRegistry, TrainingPipeline
from kailash_ml.engines.model_registry import LocalFileArtifactStore
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec

conn = ConnectionManager("sqlite:///:memory:")
await conn.initialize()

# A new, empty folder for the model files
registry = ModelRegistry(conn, LocalFileArtifactStore(tempfile.mkdtemp()))
pipeline = TrainingPipeline(feature_store=None, registry=registry)
```

> **Keep the database and the model folder together:** This database is only in memory, so its version numbers start at 1 again each time you run the code. With a fixed folder, the new version 1 would overwrite the old model file. To keep your models, use a database file and a fixed folder, and never start a new database with an old folder.

The pipeline trains on the DataFrame that you pass to `train()`, so it needs no feature store here. To train on stored features, read them with FeatureStore first (Chapter 5).

### Step 2: Create the Data

```python
import polars as pl

df = pl.DataFrame({
    "entity_id": [f"e{i}" for i in range(200)],
    "feature_a": [float(i % 10) for i in range(200)],
    "feature_b": [float(i * 0.5) for i in range(200)],
    "feature_c": [float(i % 7) for i in range(200)],
    "target": [i % 2 for i in range(200)],
})
```

### Step 3: Define the Schema, ModelSpec, and EvalSpec

```python
schema = FeatureSchema(
    name="binary_classification",
    features=[
        FeatureField(name="feature_a", dtype="float64"),
        FeatureField(name="feature_b", dtype="float64"),
        FeatureField(name="feature_c", dtype="float64"),
    ],
    entity_id_column="entity_id",
)

model_spec = ModelSpec(
    model_class="sklearn.ensemble.RandomForestClassifier",
    hyperparameters={"n_estimators": 20, "random_state": 42},
    framework="sklearn",
)

eval_spec = EvalSpec(
    metrics=["accuracy", "f1"],
    split_strategy="holdout",
    test_size=0.2,
)
```

### Step 4: Train

```python
result = await pipeline.train(
    data=df,
    schema=schema,
    model_spec=model_spec,
    eval_spec=eval_spec,
    experiment_name="tutorial_experiment",
)

assert "accuracy" in result.metrics
assert result.threshold_met is True  # no thresholds set
assert result.registered is True
assert result.model_version.stage == "staging"
```

The model is registered under the `experiment_name`.

### Step 5: Set a Minimum Threshold

```python
strict_eval = EvalSpec(
    metrics=["accuracy"],
    split_strategy="holdout",
    test_size=0.2,
    min_threshold={"accuracy": 0.99},  # Very high
)

strict_result = await pipeline.train(
    data=df, schema=schema,
    model_spec=model_spec,
    eval_spec=strict_eval,
    experiment_name="strict_experiment",
)

# The model scores below 0.99, so it is not registered
assert strict_result.threshold_met is False
assert strict_result.registered is False
assert strict_result.model_version is None
```

### Step 6: K-Fold and Walk-Forward Splits

```python
kfold_result = await pipeline.train(
    data=df, schema=schema,
    model_spec=model_spec,
    eval_spec=EvalSpec(metrics=["accuracy"], split_strategy="kfold", n_splits=5),
    experiment_name="kfold_experiment",
)

# Walk-forward (time series)
wf_result = await pipeline.train(
    data=df, schema=schema,
    model_spec=model_spec,
    eval_spec=EvalSpec(metrics=["accuracy"], split_strategy="walk_forward", test_size=0.2),
    experiment_name="walk_forward_experiment",
)
```

### Step 7: Evaluate on New Data

```python
new_data = pl.DataFrame({
    "entity_id": [f"n{i}" for i in range(50)],
    "feature_a": [float(i % 10) for i in range(50)],
    "feature_b": [float(i * 0.3) for i in range(50)],
    "feature_c": [float(i % 5) for i in range(50)],
    "target": [i % 2 for i in range(50)],
})

eval_metrics = await pipeline.evaluate(
    model_name="tutorial_experiment",
    version=result.model_version.version,
    data=new_data,
    schema=schema,
    eval_spec=EvalSpec(metrics=["accuracy"]),
)
assert "accuracy" in eval_metrics
```

### Step 8: Retrain

```python
retrain_result = await pipeline.retrain(
    model_name="tutorial_experiment",
    schema=schema,
    model_spec=model_spec,
    eval_spec=eval_spec,
    data=new_data,
)
assert retrain_result.model_version.version == result.model_version.version + 1
```

### Step 9: Close the Connection

```python
await conn.close()
```

## Common Mistakes

| Mistake                                                      | What Happens                                  | Fix                                                  |
| ------------------------------------------------------------ | --------------------------------------------- | ---------------------------------------------------- |
| Missing feature columns or target in the data                | `ValueError`                                  | Include every schema feature and one target column   |
| Leaving extra columns in the data                            | The first extra column is taken as the target | Drop columns that are not in the schema              |
| Model class outside the allowed packages (e.g., `os.system`) | `ValueError`                                  | Use a class from an allowed package, such as sklearn |
| Invalid split strategy                                       | `ValueError`                                  | Use one of the four strategies above                 |
| Setting a threshold too high                                 | The model never registers                     | Set thresholds from baseline results                 |
| Not closing the connection                                   | The program may not exit cleanly              | Call `await conn.close()` when done                  |

## Exercises

1. **Split strategy comparison**: Train the same model with holdout, kfold, and walk_forward. How do the metrics differ? Which gives the most optimistic result?

2. **Threshold tuning**: Start with `min_threshold={"accuracy": 0.3}` and increase it until the model fails to register. What is the boundary?

3. **Retrain workflow**: Train a model, evaluate it on new data, then retrain with the new data. Does the retrained model improve?

## Key Takeaways

- TrainingPipeline validates, splits, trains, evaluates, and registers in a single call.
- ModelSpec declares what to train; EvalSpec declares how to evaluate.
- Four split strategies cover different data scenarios. Each call trains one model.
- A minimum threshold keeps weak models out of the registry.
- Only model classes from known ML packages are allowed.
- `evaluate()` and `retrain()` support the model after its first version.

## Next Chapter

Chapter 8 covers **HyperparameterSearch** -- the engine that optimizes hyperparameters using grid, random, and Bayesian search strategies.
