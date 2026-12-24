# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Every student exercise can be started and leaves something to write.

These checks read the files and never run them, so they take seconds. They
catch a file that does not parse, one that already shows the whole answer, and
one whose code or hints use a name that the student is never given.
"""
from __future__ import annotations

import ast
import builtins
import io
import re
import symtable
import tokenize
from pathlib import Path

import pytest

MODULES = Path(__file__).resolve().parent.parent / "modules"
EXERCISES = sorted(
    str(path.relative_to(MODULES))
    for path in MODULES.glob("mlfp0*/local/**/*.py")
    if path.name != "__init__.py"
)

# Pages with nothing to fill in, on purpose: a page of links, or a worked
# example that says so at the top. Name the file here and give the reason.
NOTHING_TO_FILL_IN: dict[str, str] = {}

BLANK = "____"
ALWAYS_THERE = {*dir(builtins), "__file__", "__name__", "__doc__", BLANK}


def comments(source: str) -> list[tuple[int, str]]:
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return [(t.start[0], t.string) for t in tokens if t.type == tokenize.COMMENT]


def has_blank(source: str) -> bool:
    """True for a ``____``, a ``...`` to replace, or a ``pass`` under a TODO."""
    notes = dict(comments(source))
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name) and node.id == BLANK:
            return True
        if isinstance(node, (ast.Assign, ast.Expr)) and isinstance(node.value, ast.Constant):
            if node.value.value is ...:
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


def missing_names(student: str, solution: str) -> list[str]:
    """Names that the student needs, was not given and was not told to create."""
    created, read = names_in(student)
    created |= ALWAYS_THERE
    text = "\n".join(line for _, line in comments(student))
    missing = [name for name in read - created if not re.search(rf"\b{name}\b", text)]

    # A hint such as "rng.choice(...)" needs rng, which the solution creates.
    told_to_create = set(re.findall(r"\b(\w+)(?:, \w+)* =", text))
    in_hints = set(re.findall(r"(?<![\w.])([A-Za-z_]\w*)\.\w+\(", text))
    missing += (in_hints & names_in(solution)[0]) - created - told_to_create
    return sorted(set(missing))


@pytest.mark.parametrize("exercise", EXERCISES)
def test_exercise_can_be_started_and_has_something_to_write(exercise: str) -> None:
    student = (MODULES / exercise).read_text(encoding="utf-8")
    solution = (MODULES / exercise.replace("/local/", "/solutions/")).read_text(encoding="utf-8")
    ast.parse(student)
    assert has_blank(student) != (exercise in NOTHING_TO_FILL_IN), (
        "a student file needs at least one blank, or a reason in NOTHING_TO_FILL_IN"
    )
    missing = missing_names(student, solution)
    assert not missing, f"not given to the student: {', '.join(missing)}"
