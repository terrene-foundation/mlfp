# Chapter 6: ExperimentTracker

## Overview

ExperimentTracker records your ML experiments: parameters, metrics at each training step, tags, and how each run ended. You open a run with `async with tracker.track(...) as run:`. The run is marked `FINISHED` when the block ends normally and `FAILED` when an exception escapes from it. Afterwards you can list runs, search them, plot their metric histories, and compare two runs.

This chapter covers:

- Creating a tracker with `ExperimentTracker.create()`
- Tracking a run with the context manager pattern
- Logging parameters, metrics (single and step-based), and tags
- How a run gets its status
- Starting and ending a run by hand
- Listing and searching runs as polars DataFrames
- Reading metric histories for training curves
- Comparing two runs with `diff_runs()`

## Prerequisites

| Requirement | Details                   |
| ----------- | ------------------------- |
| Python      | 3.11+                     |
| kailash-ml  | `pip install kailash-ml`  |
| polars      | Installed with kailash-ml |
| Level       | Intermediate              |

## Concepts

### The Context Manager Pattern

The preferred way to track a run is `async with tracker.track(experiment=..., run_name=...) as run:`. This pattern:

1. Creates the experiment if it does not exist.
2. Sets the run status to `RUNNING` on entry.
3. Marks the run `FINISHED` on normal exit and records the end time.
4. Marks the run `FAILED` if an exception escapes from the block, and records the error.

So every run has a clear outcome, even if your training code crashes. The fourth status, `KILLED`, is for runs that were stopped from outside.

### Step-Based Metrics

`run.log_metric(key, value, step=N)` records a value at one training step. Log the loss at every step, and you can plot a training curve later from `tracker.list_metrics(run_id)`.

### Comparing Runs

`tracker.diff_runs(run_a, run_b)` compares two runs. It shows which parameters changed, how far each metric moved, and whether the two runs used the same software versions and computer.

### NaN and Infinity

ExperimentTracker rejects `NaN` and infinite metric values. They usually mean that there is a bug in the training code, and they would make comparisons meaningless.

## Key API Reference

| Method                                            | Purpose                                                                 |
| ------------------------------------------------- | ----------------------------------------------------------------------- |
| `ExperimentTracker.create(store_url=None)`        | Async. Open the database and create the tracker                         |
| `tracker.track(experiment, run_name=...)`         | Async context manager for one run                                       |
| `tracker.start_run(experiment, run_name=...)`     | Async. Start a run by hand                                              |
| `tracker.end_run(run, status="FINISHED")`         | Async. End a run started by hand                                        |
| `run.log_params(params)`                          | Async. Log a dict of parameters                                         |
| `run.log_metric(key, value, step=None)`           | Async. Log one metric, optionally at a step                             |
| `run.log_metrics(metrics, step=None)`             | Async. Log several metrics at once                                      |
| `run.add_tag(key, value)`                         | Async. Add a tag to the run                                             |
| `run.run_id`                                      | The run's ID                                                            |
| `tracker.get_run(run_id)`                         | Async. Return one run as a `RunRecord`                                  |
| `tracker.list_experiments()`                      | Async. DataFrame with one row per experiment                            |
| `tracker.list_runs(experiment=None, status=None)` | Async. DataFrame of runs                                                |
| `tracker.search_runs(filter=...)`                 | Async. DataFrame of runs that match a filter string                     |
| `tracker.list_metrics(run_id)`                    | Async. DataFrame of logged metrics: `key`, `step`, `value`, `timestamp` |
| `tracker.diff_runs(run_a, run_b)`                 | Async. Compare two runs. Returns a `RunDiff`                            |
| `tracker.close()`                                 | Async. Close the database                                               |

### Result Types

| Type        | Main Fields                                                                                                     |
| ----------- | --------------------------------------------------------------------------------------------------------------- |
| `RunRecord` | `run_id`, `experiment`, `status`, `params`, `wall_clock_start`, `wall_clock_end`, `error_type`, `error_message` |
| `RunDiff`   | `run_id_a`, `run_id_b`, `params`, `metrics`, `environment`, `summary`                                           |

A `RunRecord` does not hold the metrics. Use `list_metrics()` to read them.

## Code Walkthrough

### Step 1: Create a Tracker

> **Where await works:** In a notebook, you can run these lines as they are. In a `.py` file, `await` outside a function is a syntax error. Put the lines inside `async def main():` and call `asyncio.run(main())`, as the full script `textbook/python/05-ml/06_experiment_tracker.py` does.

```python
from kailash_ml import ExperimentTracker

tracker = await ExperimentTracker.create(store_url="sqlite:///experiments.db")
```

If you leave out `store_url`, the tracker reads the `KAILASH_ML_STORE_URL` environment variable, or uses `~/.kailash_ml/ml.db`.

### Step 2: Track a Run

```python
async with tracker.track(experiment="churn_experiment", run_name="baseline") as run:
    # Log parameters
    await run.log_params({
        "model_class": "RandomForestClassifier",
        "n_estimators": "100",
        "max_depth": "10",
    })

    # Log step-based metrics (training curve)
    await run.log_metric("train_loss", 0.65, step=0)
    await run.log_metric("train_loss", 0.42, step=1)
    await run.log_metric("train_loss", 0.28, step=2)

    # Log several metrics at once
    await run.log_metrics({"accuracy": 0.92, "f1": 0.89}, step=0)

    # Tags help you find a run later
    await run.add_tag("team", "ml-platform")

baseline_run_id = run.run_id
```

### Step 3: Check That the Run Finished

```python
completed = await tracker.get_run(baseline_run_id)
assert completed.status == "FINISHED"
assert completed.wall_clock_end is not None
assert completed.params["model_class"] == "RandomForestClassifier"
```

### Step 4: Track a Second Run

```python
async with tracker.track(experiment="churn_experiment", run_name="improved") as run2:
    await run2.log_params({
        "model_class": "GradientBoostingClassifier",
        "n_estimators": "200",
        "learning_rate": "0.05",
    })
    await run2.log_metrics({"accuracy": 0.95, "f1": 0.93})

improved_run_id = run2.run_id
```

### Step 5: See What Happens When a Run Crashes

```python
try:
    async with tracker.track(experiment="churn_experiment", run_name="broken") as run3:
        raise RuntimeError("Training crashed")
except RuntimeError:
    pass

failed = await tracker.get_run(run3.run_id)
assert failed.status == "FAILED"
assert failed.error_type == "RuntimeError"
```

### Step 6: Start and End a Run by Hand

Use this only when you cannot put the work inside an `async with` block. You must end every run that you start.

```python
manual_run = await tracker.start_run(experiment="churn_experiment", run_name="manual")
await manual_run.log_metric("accuracy", 0.88)
await tracker.end_run(manual_run, status="FINISHED")
```

### Step 7: List and Search Runs

The results are polars DataFrames. A filter string refers to `params.<key>` or `metrics.<key>`.

```python
all_runs = await tracker.list_runs(experiment="churn_experiment")
finished = all_runs.filter(all_runs["status"] == "FINISHED")
assert finished.height >= 3  # baseline, improved, manual

found = await tracker.search_runs(
    filter="params.model_class = 'GradientBoostingClassifier'",
)
assert improved_run_id in found["run_id"].to_list()
```

> **Match the type you logged:** Write a parameter that you logged as text in quotes (`params.n_estimators = '200'`). Write one that you logged as a number without quotes.

### Step 8: Read a Metric History

```python
history = await tracker.list_metrics(baseline_run_id)
loss = history.filter(history["key"] == "train_loss").sort("step")
assert loss["step"].to_list() == [0, 1, 2]
assert loss["value"].to_list() == [0.65, 0.42, 0.28]
```

### Step 9: Compare Two Runs

```python
diff = await tracker.diff_runs(baseline_run_id, improved_run_id)
assert diff.params["model_class"].changed is True
assert round(diff.metrics["accuracy"].delta, 2) == 0.03
assert diff.environment["kailash_ml_version"].changed is False
```

### Step 10: Close the Tracker

```python
await tracker.close()
```

## Common Mistakes

| Mistake                                              | What Happens                                | Fix                                         |
| ---------------------------------------------------- | ------------------------------------------- | ------------------------------------------- |
| Logging `NaN` or infinite metrics                    | `MetricValueError` (a kind of `ValueError`) | Fix the training bug that produces them     |
| Calling `ExperimentTracker.create()` without `await` | You get a coroutine, not a tracker          | Write `await ExperimentTracker.create(...)` |
| Asking for a run that does not exist                 | `RunNotFoundError`                          | Check the run ID, or use `list_runs()`      |
| Using `start_run()` without `end_run()`              | The run stays `RUNNING`                     | Prefer `async with tracker.track(...)`      |
| Quoting a number in a search filter                  | No rows match                               | Match the type you logged                   |
| Not closing the tracker                              | The program may not exit cleanly            | Call `await tracker.close()` when done      |

## Exercises

1. **Training curve**: Track a run with 20 steps of `train_loss` and `val_loss`. Read the history with `list_metrics()` and plot it with ModelVisualizer's `training_history()`.

2. **Run comparison**: Track three models with different hyperparameters. Use `diff_runs()` to compare each one with the first. Which model did best on which metric?

3. **Search and filter**: Create 10 runs with different `learning_rate` and `batch_size` parameters. Use `search_runs()` to find all runs with one learning rate.

## Key Takeaways

- `async with tracker.track(...)` gives every run a clear outcome: `FINISHED` or `FAILED`.
- Step-based metrics let you plot training curves.
- `list_runs()`, `search_runs()`, and `list_metrics()` return polars DataFrames.
- `diff_runs()` compares the parameters, metrics, and environment of two runs.
- NaN and infinite metric values are rejected.

## Next Chapter

Chapter 7 covers **TrainingPipeline** -- the engine that trains models using ModelSpec, EvalSpec, and FeatureSchema with automatic validation, splitting, evaluation, and model registration.
