# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Every student exercise can be started and leaves something to write.

These checks read the files and never run them, so they take seconds. They
catch a file that does not parse, one that already shows the whole answer, one
whose code or hints use a name that the student is never given, and one that
imports something that `shared` does not have.
"""
from __future__ import annotations

import ast
import builtins
import io
import re
import symtable
import tokenize
from collections.abc import Collection
from pathlib import Path

import pytest

COURSE = Path(__file__).resolve().parent.parent
MODULES = COURSE / "modules"
EXERCISES = sorted(
    str(path.relative_to(MODULES))
    for path in MODULES.glob("mlfp0*/local/**/*.py")
    if path.name != "__init__.py"
)

# Pages with nothing to fill in, on purpose: a page of links, or a worked
# example that says so at the top. Name the file here and give the reason.
NOTHING_TO_FILL_IN: dict[str, str] = {}

# Names that a TODO tells the student to create. Any other name that the file's
# code or hints use, and that the file never creates, is a mistake in the exercise.
TOLD_TO_CREATE: dict[str, dict[str, str]] = {
    "mlfp05/local/ex_3/01_vanilla_rnn.py": {
        "mae_day1": "the business-metrics TODO asks for it by name",
        "annual_savings": "the business-metrics TODO says to store the savings as this",
        "accuracy_improvement": "the business-metrics TODO asks for it by name",
        "base_sales": "the sales-data TODO describes this part of the series",
        "weekend_boost": "the sales-data TODO describes this part of the series",
        "payday_boost": "the sales-data TODO describes this part of the series",
    },
    "mlfp05/local/ex_3/02_lstm.py": {
        "decision": "the trading TODO says to store the BUY/HOLD/SELL label as this",
        "reasoning": "the trading TODO says to store the explanation as this",
        "predicted_5d_return": "the trading TODO says how to compute it",
        "latest_pred": "the trading TODO says which forecast window it holds",
        "res_std": "the prediction-interval TODO says to store the spread as this",
    },
    "mlfp05/local/ex_3/03_gru.py": {
        "gru_mae": "the evaluation TODO asks for it by name",
        "lstm_mae": "the evaluation TODO asks for it by name",
        "sensor_speedup": "the latency TODO asks for it by name",
        "n_alerts_gru": "the anomaly TODO asks for it by name",
        "sensor_gru": "the comment names the sensor model that the training TODO asks for",
    },
    "mlfp05/local/ex_3/04_temporal_attention.py": {
        "f1": "the evaluation TODO asks for it by name",
        "degrade_indices": "its own TODO says what to put in it",
        "annual_savings": "the savings TODO says to store the yearly figure as this",
        "ClinicalAttentionModel": "its own TODO says to build this class",
        "clinical_model": "the model TODO says to give the instance this name",
    },
}

BLANK = "____"
ALWAYS_THERE = {*dir(builtins), "__file__", "__name__", "__doc__", BLANK}


def comments(source: str) -> list[tuple[int, str]]:
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return [(t.start[0], t.string) for t in tokens if t.type == tokenize.COMMENT]


def has_blank(source: str) -> bool:
    """True for a ``____``, a ``...  # YOUR CODE HERE``, or a ``pass`` under a TODO."""
    notes = dict(comments(source))
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name) and node.id == BLANK:
            return True
        if isinstance(node, (ast.Assign, ast.Expr)) and isinstance(node.value, ast.Constant):
            lines = range(node.lineno, node.end_lineno + 1)
            if node.value.value is ... and any("YOUR CODE HERE" in notes.get(n, "") for n in lines):
                return True
        if isinstance(node, ast.Pass):
            line = node.lineno - 1
            while line in notes:
                if "TODO" in notes[line]:
                    return True
                line -= 1
    return False


def scopes(table: symtable.SymbolTable) -> list[symtable.SymbolTable]:
    return [table, *(s for child in table.get_children() for s in scopes(child))]


def names_in(source: str) -> tuple[set[str], set[str]]:
    """The names a file creates for the whole file, and those it reads from there."""
    top, *inner = scopes(symtable.symtable(source, "exercise", "exec"))
    created, read = set(), set()
    for symbol in top.get_symbols():
        if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace():
            created.add(symbol.get_name())
        if symbol.is_referenced():
            read.add(symbol.get_name())
    for scope in inner:
        for symbol in scope.get_symbols():
            if symbol.is_global():
                (created if symbol.is_assigned() else read).add(symbol.get_name())
    return created, read


def missing_names(student: str, solution: str, told: Collection[str] = ()) -> list[str]:
    """Names that the student needs, was not given and was not told to create."""
    created, read = names_in(student)
    text = "\n".join(line for _, line in comments(student))
    text = re.sub(r"([\"'])\w+\1", "", text)  # a quoted word is not a name

    # A hint such as "rng.choice(...)" or "use X_mean" needs a name that the solution
    # creates, unless the hint itself sets it. A plain word such as "loss" may be
    # ordinary English, so only names with a capital or an underscore count.
    in_hints = set(re.findall(r"(?<![\w.])([A-Za-z_]\w*)\.\w+\(", text))
    in_hints |= {w for w in re.findall(r"\w{2,}", text) if "_" in w or w != w.lower()}
    for names in re.findall(r"((?:\w+, )*\w+) =", text):
        in_hints -= set(names.split(", "))
    needed = read | (in_hints & names_in(solution)[0])
    return sorted(needed - created - ALWAYS_THERE - set(told))


def out_of_date(student: str, told: Collection[str]) -> list[str]:
    """Names in TOLD_TO_CREATE that the file now creates, or no longer mentions."""
    created, _ = names_in(student)
    text = "\n".join(line for _, line in comments(student))
    return [name for name in told if name in created or not re.search(rf"\b{name}\b", text)]


def not_in_shared(source: str) -> list[str]:
    """Imports from ``shared`` that name a file or an object that does not exist."""
    missing = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            wanted = [(alias.name, None) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            wanted = [(node.module, alias.name) for alias in node.names]
        else:
            continue
        for module, name in wanted:
            if module.split(".")[0] != "shared":
                continue
            folder = COURSE.joinpath(*module.split("."))
            file = folder / "__init__.py" if folder.is_dir() else folder.with_suffix(".py")
            if not file.exists():
                missing.append(module)
            elif name and name != "*" and not (
                name in names_in(file.read_text(encoding="utf-8"))[0]
                or (folder / f"{name}.py").exists()
                or (folder / name).is_dir()
            ):
                missing.append(f"{module}.{name}")
    return missing


@pytest.mark.parametrize("exercise", EXERCISES)
def test_exercise_can_be_started_and_has_something_to_write(exercise: str) -> None:
    student = (MODULES / exercise).read_text(encoding="utf-8")
    solution = (MODULES / exercise.replace("/local/", "/solutions/")).read_text(encoding="utf-8")
    ast.parse(student)
    assert has_blank(student) != (exercise in NOTHING_TO_FILL_IN), (
        "a student file needs at least one blank, or a reason in NOTHING_TO_FILL_IN"
    )
    told = TOLD_TO_CREATE.get(exercise, {})
    missing = missing_names(student, solution, told)
    assert not missing, f"not given to the student: {', '.join(missing)}"
    old = out_of_date(student, told)
    assert not old, f"remove from TOLD_TO_CREATE, or fix the TODO: {', '.join(old)}"
    absent = not_in_shared(student)
    assert not absent, f"not in shared/: {', '.join(absent)}"


def test_told_to_create_lists_only_real_exercises() -> None:
    assert set(TOLD_TO_CREATE) <= set(EXERCISES)
