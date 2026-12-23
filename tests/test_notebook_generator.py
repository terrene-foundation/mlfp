# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Regression tests: the notebook generator never drops code.

It once treated every triple quote as a page-text boundary. That deleted
multi-line string values, so notebooks crashed on names that were never set,
and it left classes that had only a docstring without a body.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from scripts.generate_selfcontained_notebook import convert_tree, py_to_cells

REPO = Path(__file__).resolve().parent.parent
SOLUTIONS = sorted(REPO.glob("modules/mlfp0*/solutions/**/*.py"))


def code_of(source: str) -> str:
    return "\n".join(
        "".join(c["source"]) for c in py_to_cells(source) if c["cell_type"] == "code"
    )


def test_module_docstring_becomes_markdown() -> None:
    cells = py_to_cells('# note\n"""Title\n\nBody."""\nx = 1\n')
    kinds = [c["cell_type"] for c in cells]
    assert kinds == ["code", "markdown", "code"]
    assert "".join(cells[1]["source"]) == "Title\n\nBody."


def test_strings_and_docstrings_stay_in_the_code() -> None:
    source = (
        '"""Module."""\n'
        'report = f"""\n# ' + "═" * 12 + "\\nnot a header\\n" + '"""\n'
        "class Problem(ValueError):\n"
        '    """Only a docstring."""\n'
        '# a """ in a comment\n'
        'done = \'"""\'\n'
        "after = 1\n"
    )
    scope: dict = {}
    exec(code_of(source), scope)
    assert "not a header" in scope["report"]
    assert scope["Problem"].__doc__ == "Only a docstring."
    assert scope["after"] == 1


@pytest.mark.parametrize("path", SOLUTIONS, ids=lambda p: str(p.relative_to(REPO)))
def test_solution_keeps_every_statement(path: Path) -> None:
    source = path.read_text()
    body = ast.parse(source).body
    if ast.get_docstring(ast.parse(source)) is not None:
        body = body[1:]
    expected = ast.dump(ast.Module(body=body, type_ignores=[]))
    assert ast.dump(ast.parse(code_of(source))) == expected


@pytest.mark.parametrize("module", [f"mlfp0{n}" for n in range(1, 7)])
@pytest.mark.parametrize(
    ("scripts", "notebooks", "blanks"),
    [
        ("solutions", "colab-selfcontained-solutions", False),
        ("local", "colab-selfcontained", True),
    ],
)
def test_notebooks_match_their_scripts(
    module: str, scripts: str, notebooks: str, blanks: bool, tmp_path: Path
) -> None:
    root = REPO / "modules" / module
    convert_tree(root / scripts, tmp_path, allow_blanks=blanks)
    fresh = {p.relative_to(tmp_path): p.read_text() for p in tmp_path.rglob("*.ipynb")}
    committed = {
        p.relative_to(root / notebooks): p.read_text()
        for p in (root / notebooks).rglob("*.ipynb")
    }
    stale = sorted(str(p) for p in fresh if fresh[p] != committed.get(p))
    assert not stale, "Run scripts/generate_selfcontained_notebook.py again"
    assert set(committed) == set(fresh), "A notebook has no script"
