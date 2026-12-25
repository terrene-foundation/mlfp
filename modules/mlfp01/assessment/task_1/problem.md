# MLFP01 — Task 1: Chilled Delivery Log

**Weight**: 20 marks · **Dataset**: `data/mlfp01/chilled_deliveries.parquet` (13 columns)
**Outcomes assessed**: data types and parsing (1.1), filtering and derived columns
(1.2), null handling and deterministic cleaning (1.8)

## Scenario

A distributor sends chilled food from four depots to shops and kitchens in
Singapore. It merged the logs of the four depots into one file. The finance team
and the food safety team cannot use the file until it meets the data contract
below.

Nobody has listed what is wrong with the log. Finding the problems is part of
the task: inspect the data, decide what each problem is, and write a cleaning
function that enforces the contract.

Your function will be run on the full log **and on another extract from the same
depots that you have not seen**. It must enforce the contract by rule. A function
that remembers particular IDs, row positions or counts from this file will fail
on the unseen extract.

## Interface

```python
def clean_deliveries(raw: pl.DataFrame) -> pl.DataFrame: ...
```

`raw` has the same 13 columns and dtypes as the parquet file. `clean_deliveries`
works only on the frame it is given: it must not load files itself and must not
modify `raw` in place.

## Facts you can rely on

These facts are true for this log and for every other extract.

- Each depot has its own software. One depot writes all its records in the same
  way.
- Trucks leave the depots between 05:00 and 14:00, Singapore time.
- The measured temperature of the food is between -3 °C and 15 °C.
- All amounts are in Singapore dollars.
- Two different records of the same delivery never have the same `recorded_at`.

## The data contract (acceptance criteria)

**Output columns.** At least these 15 columns (any order; extra columns are
allowed):

| Column                                                                                 | What it must hold                                                                                            |
| -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `recorded_at`, `dispatched_at`, `delivered_at`                                         | Polars `Datetime` in Singapore time (UTC + 8 hours), without a time zone                                     |
| `postal_code`                                                                          | text with exactly six digits; the first digit can be 0                                                       |
| `temperature_c`                                                                        | `temperature` as a number, in degrees Celsius. If no temperature was measured, it is null. Keep the delivery |
| `amount_sgd`                                                                           | `amount` as a number, in Singapore dollars                                                                   |
| `transit_min`                                                                          | a number: minutes from `dispatched_at` to `delivered_at`                                                     |
| `price_per_kg`                                                                         | a number: `amount_sgd` divided by `weight_kg`                                                                |
| `record_id`, `delivery_id`, `depot`, `truck_id`, `product_group`, `boxes`, `weight_kg` | the same values as in `raw`                                                                                  |

Do not round any value. The grader accepts a difference of up to 0.001 in numbers.

**One row per delivery.** `record_id` names a record. `delivery_id` names a
delivery. A depot can record a delivery again to correct it. Only the latest
record counts: the one with the latest `recorded_at`. Ignore all older records,
even if the latest record is not usable. If the latest record is not usable, the
delivery is not in your output.

**A usable record** meets both rules:

1. `transit_min` is between 5 and 240, both included;
2. `amount_sgd` is more than 0. A negative amount is a refund, not a delivery.

A record that breaks a rule is not usable. Do not change its values to make it
fit.

## How you are graded (10 automated checks)

The grader computes its own expected result from the raw data. It never uses
numbers your code reports about itself.

**Two gates.** The output must be a DataFrame with all 15 columns, and your
function must not change `raw`. If a gate fails, or if your function stops with
an error on the full log, the task scores 0.

| #   | Check (2 marks each)                                                                                                                                                                                            |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Full log: look at the deliveries that have one row in `raw`. Exactly the usable ones are in your output, each once. Also, no unusable record of any delivery is in your output                                  |
| 2   | Full log: look at the deliveries that have several rows in `raw`. Each one that is in your output is there once, with its latest record. At least 90% of those whose latest record is usable are in your output |
| 3   | Full log: `recorded_at`, `dispatched_at` and `delivered_at` are correct                                                                                                                                         |
| 4   | Full log: `transit_min` and `price_per_kg` are correct for the times, the amount and the weight in your own output, and have no missing values                                                                  |
| 5   | Full log: `temperature_c` is correct, also where it is null                                                                                                                                                     |
| 6   | Full log: `amount_sgd` is correct                                                                                                                                                                               |
| 7   | Full log: `postal_code` is correct                                                                                                                                                                              |
| 8   | Full log: the seven columns that keep their values are unchanged                                                                                                                                                |
| 9   | Unseen extract: checks 1 and 2 both pass                                                                                                                                                                        |
| 10  | Unseen extract: checks 3 to 8 all pass                                                                                                                                                                          |

Marks = 2 × (checks passed). If your function stops with an error on the unseen
extract, checks 9 and 10 fail.

Checks 3 to 8 compare the records that are both in your output and in the correct
output. They are matched by `record_id`. So a wrong row does not also cost you
the marks for the values. There are two limits:

- checks 3 to 8 fail if your output has less than half of the correct records;
- checks 3, 5, 6 and 7 also fail if too many records are missing. Take the correct
  records that need a repair in that column. At least 80% of them must be in your
  output. This limit only counts which records are there. It does not look at your
  values.

A value with the wrong type counts as a wrong value.

## Rules

- **Polars only.** No pandas.
- Deterministic: no random sampling, and the same input always gives the same
  output.
- You may need functions that the lessons do not show. Look in the Polars
  documentation for `Expr.str`, `Expr.dt` and `DataFrame.unique`.
- Self-check before you submit: run `starter.py`. It loads the log, calls your
  function and prints a summary.
