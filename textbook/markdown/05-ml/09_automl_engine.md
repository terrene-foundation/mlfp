# Chapter 9: AutoMLEngine

## Overview

AutoMLEngine automates the search for a good model. You describe the choices in a search space, and you write one async function that trains and scores a single candidate. The engine does the rest: it proposes candidates, enforces limits on trials, time, and cost, and keeps a record of every trial.

The engine does not train models itself. That keeps it flexible: your function can train with TrainingPipeline, with ClusteringEngine, or with anything else that gives a score.

This chapter covers:

- Setting the goal and the limits with `AutoMLConfig`
- Describing the choices with `ParamSpec`, including the model family
- Writing a trial function that turns a `Trial` into a `TrialOutcome`
- Reading `AutoMLResult` and `TrialRecord`
- Approval and budget limits for trials that cost money
- What `agent=True` does, and what it does not do

## Prerequisites

| Requirement    | Details                                      |
| -------------- | -------------------------------------------- |
| Python         | 3.11+                                        |
| kailash-ml     | `pip install kailash-ml`                     |
| Prior chapters | 7-8 (TrainingPipeline, HyperparameterSearch) |
| Level          | Intermediate                                 |

## Concepts

### How AutoML Works

The engine repeats these steps until the search is finished or a limit is reached:

1. **Propose** -- The search strategy picks the next set of values. This is a `Trial`.
2. **Check** -- The engine checks the time limit, whether the cost needs approval, and whether the budget can pay for it.
3. **Run** -- The engine calls your trial function, which returns a `TrialOutcome` with the score.
4. **Record** -- The engine saves a `TrialRecord`, also for trials that failed.

### AutoMLEngine or HyperparameterSearch?

| Use                    | When                                                                                   |
| ---------------------- | -------------------------------------------------------------------------------------- |
| `HyperparameterSearch` | You know the model family and want the best settings for it                            |
| `AutoMLEngine`         | You want to compare model families, limit cost, or keep an audit record of every trial |

### Search Strategies

| `search_strategy` | Behavior                                                          |
| ----------------- | ----------------------------------------------------------------- |
| `random`          | Random values from the space (the default)                        |
| `grid`            | Every combination. Number ranges are cut to at most 5 values each |

Two other names exist, but do not use them in this version. `halving` stops with a `TypeError` when the run starts. `bayesian` picks random values unless scikit-optimize is installed, and this course does not install it. Even with that library, `bayesian` always searches for a high score, so it is wrong for `direction="minimize"`. For a Bayesian search, use `HyperparameterSearch` from Chapter 8.

### Cost Limits

Some trials cost money, such as cloud training or a paid API call. The engine checks two limits before each trial:

1. **Approval** -- If a trial costs more than `auto_approve_threshold_microdollars`, the run stops so that a person can decide. The default threshold is 0, so any trial with a cost needs approval. `auto_approve=True` switches this check off.
2. **Budget** -- If a trial would push the total above `total_budget_microdollars`, the run stops. A budget of 0 means "no limit".

Money is counted in microdollars, which are whole numbers. 1 USD is 1,000,000 microdollars. Use `usd_to_microdollars()` to convert.

The engine only knows the cost if you tell it. Pass `estimate_trial_cost_microdollars` to `run()`.

### Using an LLM

`agent=True` does not call an LLM. An LLM is used only if your trial function or search strategy calls one. The flag gives the run a spending limit: when `total_budget_microdollars` is 0, `max_llm_cost_usd` becomes the budget.

## Key API Reference

| Class / Method                                                       | Purpose                                                                                                                                                                                                                                            |
| -------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `AutoMLEngine(config, tenant_id, actor_id, connection)`              | Create the engine. All arguments are keyword-only                                                                                                                                                                                                  |
| `engine.run(space, trial_fn, estimate_trial_cost_microdollars)`      | Async. Run the search. All arguments are keyword-only                                                                                                                                                                                              |
| `AutoMLConfig`                                                       | Fields: `task_type`, `metric_name`, `direction`, `search_strategy`, `max_trials`, `time_budget_seconds`, `total_budget_microdollars`, `auto_approve_threshold_microdollars`, `agent`, `auto_approve`, `max_llm_cost_usd`, `min_confidence`, `seed` |
| `ParamSpec(name, kind, low, high, choices)`                          | One choice. Kinds: `int`, `float`, `log_float`, `categorical`, `bool`                                                                                                                                                                              |
| `Trial`                                                              | Fields: `trial_number`, `params`, `fidelity`, `rung`                                                                                                                                                                                               |
| `TrialOutcome(trial_number, params, metric, metric_name, direction)` | What your trial function returns                                                                                                                                                                                                                   |
| `AutoMLResult`                                                       | Fields: `best_trial`, `all_trials`, `completed_trials`, `failed_trials`, `denied_trials`, `early_stopped`, `early_stopped_reason`, `cumulative_cost_microdollars`, `elapsed_seconds`                                                               |
| `TrialRecord`                                                        | Fields: `trial_number`, `params`, `metric_value`, `status`, `error`, `cost_microdollars`                                                                                                                                                           |
| `CostTracker.from_usd(ceiling_usd, tenant_id)`                       | A budget guard you can use on its own                                                                                                                                                                                                              |
| `tracker.record(microdollars, kind)`                                 | Async. Add a cost, or raise `BudgetExceeded`                                                                                                                                                                                                       |

## Code Walkthrough

The full script is `textbook/python/05-ml/09_automl_engine.py`. In a `.py` file, lines with `await` must run inside an `async def` function; in a notebook, you can run them as they are.

### Step 1: Import and Configure

```python
import tempfile

import polars as pl

from kailash.db.connection import ConnectionManager
from kailash_ml import (
    AutoMLEngine, FeatureField, FeatureSchema, ModelRegistry, TrainingPipeline,
)
from kailash_ml.automl import (
    AutoMLConfig, BudgetExceeded, CostTracker,
    ParamSpec, Trial, TrialOutcome, usd_to_microdollars,
)
from kailash_ml.engines.model_registry import LocalFileArtifactStore
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec

conn = ConnectionManager("sqlite:///:memory:")
await conn.initialize()

registry = ModelRegistry(conn, LocalFileArtifactStore(tempfile.mkdtemp()))
pipeline = TrainingPipeline(feature_store=None, registry=registry)
await registry.list_models()  # The first call creates the database tables

df = pl.DataFrame({
    "entity_id": [f"e{i}" for i in range(200)],
    "feat_a": [float(i % 10) for i in range(200)],
    "feat_b": [float(i * 0.5) for i in range(200)],
    "feat_c": [float((i * 3) % 11) for i in range(200)],
    "target": [i % 2 for i in range(200)],
})

schema = FeatureSchema(
    name="automl_demo",
    features=[
        FeatureField(name="feat_a", dtype="float64"),
        FeatureField(name="feat_b", dtype="float64"),
        FeatureField(name="feat_c", dtype="float64"),
    ],
    entity_id_column="entity_id",
)

config = AutoMLConfig(
    task_type="classification",
    metric_name="accuracy",
    direction="maximize",
    search_strategy="grid",
    max_trials=4,
    time_budget_seconds=60,
)
```

### Step 2: Describe the Search Space

Making the model family one of the choices turns a hyperparameter search into a model selection search.

```python
space = [
    ParamSpec(
        name="model_class",
        kind="categorical",
        choices=(
            "sklearn.ensemble.RandomForestClassifier",
            "sklearn.ensemble.GradientBoostingClassifier",
        ),
    ),
    ParamSpec(name="max_depth", kind="int", low=2, high=3),
]
```

### Step 3: Write the Trial Function

```python
async def classification_trial(trial: Trial) -> TrialOutcome:
    trained = await pipeline.train(
        data=df,
        schema=schema,
        model_spec=ModelSpec(
            model_class=trial.params["model_class"],
            hyperparameters={
                "max_depth": trial.params["max_depth"],
                "n_estimators": 20,
                "random_state": 42,
            },
        ),
        eval_spec=EvalSpec(metrics=["accuracy", "f1"]),
        experiment_name="automl_classification",
    )
    return TrialOutcome(
        trial_number=trial.trial_number,
        params=trial.params,
        metric=trained.metrics["accuracy"],
        metric_name="accuracy",
        direction="maximize",
    )
```

### Step 4: Run the Search

`tenant_id` and `actor_id` say which team owns the run and who started it. Both are required and are written to every record. `connection` is optional: with it, the trial records are saved in the database. The table is created the first time you use a ModelRegistry on the same connection.

```python
engine = AutoMLEngine(
    config=config,
    tenant_id="textbook",
    actor_id="student",
    connection=conn,
)
result = await engine.run(space=space, trial_fn=classification_trial)

assert result.completed_trials == 4  # 2 model families x 2 depths
assert result.failed_trials == 0
assert result.best_trial is not None

ranked = sorted(result.all_trials, key=lambda t: t.metric_value, reverse=True)
for record in ranked:
    print(record.params, record.metric_value)
```

### Step 5: Regression

For an error metric, lower is better, so set `direction="minimize"`. The trial function trains a regression model and returns its `rmse`. The full script shows it.

```python
reg_config = AutoMLConfig(
    task_type="regression",
    metric_name="rmse",
    direction="minimize",
    search_strategy="random",
    max_trials=3,
)
reg_space = [ParamSpec(name="alpha", kind="log_float", low=0.01, high=100.0)]
```

### Step 6: Limit the Cost

Each trial below costs 4 cents. Trials up to 5 cents are approved, and the whole run may spend 10 cents. Two trials fit; a third does not. `quick_trial` trains nothing, so that you can see the limits at work quickly.

```python
cheap_space = [ParamSpec(name="max_depth", kind="int", low=1, high=4)]

async def quick_trial(trial: Trial) -> TrialOutcome:
    return TrialOutcome(
        trial_number=trial.trial_number,
        params=trial.params,
        metric=float(trial.params["max_depth"]),
        metric_name="accuracy",
        direction="maximize",
    )

def four_cents(trial: Trial) -> int:
    return usd_to_microdollars(0.04)

capped = await AutoMLEngine(
    config=AutoMLConfig(
        search_strategy="grid",
        max_trials=4,
        auto_approve_threshold_microdollars=usd_to_microdollars(0.05),
        total_budget_microdollars=usd_to_microdollars(0.10),
    ),
    tenant_id="textbook",
    actor_id="student",
    connection=conn,
).run(
    space=cheap_space,
    trial_fn=quick_trial,
    estimate_trial_cost_microdollars=four_cents,
)

assert capped.early_stopped_reason == "cost_budget_exhausted"
assert capped.completed_trials == 2

await conn.close()
```

### Step 7: Use a CostTracker on Its Own

```python
tracker = CostTracker.from_usd(ceiling_usd=0.10, tenant_id="textbook")
await tracker.record(microdollars=60_000, kind="trial")
assert tracker.remaining_microdollars == 40_000

try:
    await tracker.record(microdollars=50_000, kind="trial")
except BudgetExceeded as exc:
    print(exc)  # Nothing was added to the total
else:
    raise AssertionError("Should go over the budget")
```

## Common Mistakes

| Mistake                                                    | What Happens                                                  | Fix                                                            |
| ---------------------------------------------------------- | ------------------------------------------------------------- | -------------------------------------------------------------- |
| Using `best_trial` without a check                         | `AttributeError` when no trial finished, because it is `None` | Check `best_trial is not None` and look at `failed_trials`     |
| An error inside the trial function                         | The run continues; the trial has status `failed`              | Read the `error` field of the failed records                   |
| Giving trials a cost without an approval threshold         | The run stops with `promotion_requires_approval`              | Set `auto_approve_threshold_microdollars`                      |
| Leaving `total_budget_microdollars` at 0 for costly trials | There is no spending limit                                    | Set a budget                                                   |
| NaN, infinite, or negative `max_llm_cost_usd`              | `ValueError`                                                  | Use a finite number that is not negative                       |
| Unknown task type (e.g., "unsupervised")                   | `ValueError`                                                  | Use `classification`, `regression`, `ranking`, or `clustering` |

## Exercises

1. **Add a model family**: Add `sklearn.ensemble.ExtraTreesClassifier` to the `model_class` choices and raise `max_trials` to 6. Does the winner change?

2. **Cost budgeting**: Create a `CostTracker` with a $0.01 budget. Record calls of $0.002 each until the budget is exceeded. How many calls fit?

3. **Compare strategies**: Give `max_depth` a range of 2 to 10 and run the search with `grid` and with `random`, using `max_trials=6` for both. Which one finds the better model?

## Key Takeaways

- AutoMLEngine runs the search; your trial function does the training.
- Put the model family in the search space to compare families and settings in one run.
- Limits on trials, time, approval, and budget are checked before each trial.
- Every trial is recorded, including the ones that fail.
- `agent=True` sets a spending limit. It does not call an LLM.

## Next Chapter

Chapter 10 covers **EnsembleEngine** -- the engine that combines multiple models using blending, stacking, bagging, and boosting.
