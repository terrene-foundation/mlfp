# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Regression tests: the notebook generator never drops code.

It once treated every triple quote as a page-text boundary. That deleted
multi-line string values, so notebooks crashed on names that were never set,
and it left classes that had only a docstring without a body.
"""

from __future__ import annotations

import ast
import builtins
import json
import re
import symtable
from functools import lru_cache
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from scripts.generate_selfcontained_notebook import (
    COLAB_IMPORTS,
    build_cell1_content,
    convert_asyncio,
    convert_tree,
    has_side_effects,
    py_to_cells,
    strip_shared_imports,
    third_party_imports,
)

REPO = Path(__file__).resolve().parent.parent
SOLUTIONS = sorted(REPO.glob("modules/mlfp0*/solutions/**/*.py"))


def code_of(source: str) -> str:
    return "\n".join(
        "".join(c["source"]) for c in py_to_cells(source) if c["cell_type"] == "code"
    )


def converted(source: str) -> str:
    cells = convert_asyncio(py_to_cells(source))
    return "".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")


def undefined_names(code: str) -> set[str]:
    """Names that the code reads but never defines, at any level."""
    table = symtable.symtable(code, "notebook", "exec")
    defined = {s.get_name() for s in table.get_symbols() if s.is_assigned()}
    defined |= {s.get_name() for s in table.get_symbols() if s.is_imported()}
    read: set[str] = set()
    pending = [table]
    while pending:
        scope = pending.pop()
        pending += scope.get_children()
        for symbol in scope.get_symbols():
            if symbol.is_declared_global() and symbol.is_assigned():
                defined.add(symbol.get_name())
            if symbol.is_referenced() and (scope is table or symbol.is_global()):
                read.add(symbol.get_name())
    return read - defined - set(dir(builtins)) - {"__name__", "__file__"}


def test_module_docstring_becomes_markdown() -> None:
    cells = py_to_cells('# note\n"""Title\n\nBody."""\nx = 1\n')
    kinds = [c["cell_type"] for c in cells]
    assert kinds == ["code", "markdown", "code"]
    assert "".join(cells[1]["source"]) == "Title\n\nBody.\n"


def test_strings_and_docstrings_stay_in_the_code() -> None:
    source = r'''"""Module."""
report = f"""
# ════════════
not a header
asyncio.run(example())
"""
path = r"""C:\new"""
quoted = """a \""" b"""
both = """one""" + """
two"""
class Problem(ValueError):
    """Only a docstring."""
# a """ in a comment
after = 1
'''
    cells = convert_asyncio(py_to_cells(source))
    scope: dict = {}
    exec("".join("".join(c["source"]) for c in cells[1:]), scope)
    assert "# ════════════\nnot a header\nasyncio.run(example())" in scope["report"]
    assert scope["path"] == "C:\\new"
    assert scope["quoted"] == 'a """ b'
    assert scope["both"] == "one\ntwo"
    assert scope["Problem"].__doc__ == "Only a docstring."
    assert scope["after"] == 1


def test_asyncio_import_stays_while_any_cell_needs_it() -> None:
    header = "# ── Part ──\n"
    used = f"import asyncio\n{header}rows = list(asyncio.run(work()))\n"
    assert "import asyncio" in converted(used)
    unused = f"import asyncio\n{header}asyncio.run(work())\n"
    assert converted(unused).split() == ["await", "work()"]


def test_renamed_helper_keeps_its_new_name() -> None:
    source = (
        "from shared.mlfp05.ex_5 import Generator as MLPGenerator\n"
        "from shared.x import (\n    a,\n    b as c,  # why\n)\n"
        "x = 1\n"
    )
    assert strip_shared_imports(source) == ("MLPGenerator = Generator\nc = b\nx = 1\n")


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


NOTEBOOKS = sorted(REPO.glob("modules/mlfp0*/colab-selfcontained-solutions/**/*.ipynb"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: str(p.relative_to(REPO)))
def test_solution_notebook_defines_every_name(path: Path) -> None:
    cells = json.loads(path.read_text())["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    code = re.sub(r"(?m)^(\s*)[%!].*", r"\1pass", code)  # notebook commands
    # A notebook may await at the top level; plain Python may not.
    code = re.sub(r"(?m)^async (?=with|for)|\bawait ", "", code)
    assert undefined_names(code) == set()


@pytest.mark.parametrize("module", [f"mlfp0{n}" for n in range(2, 7)])
def test_notebooks_run_the_package_setup_before_the_helpers(module: str) -> None:
    """`shared/mlfpNN/__init__.py` holds settings and patches (no wandb login,
    JSON replies, warning filters). A script runs it on import; a notebook has
    to carry it, ahead of the code that needs it."""
    source = (REPO / "shared" / module / "__init__.py").read_text()
    setup = [
        ast.dump(node)
        for node in ast.parse(source).body[1:]
        if not isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    assert has_side_effects(source) == bool(setup)
    exercise = f"from shared.{module}.ex_1 import OUTPUT_DIR\n"
    cell = build_cell1_content(module, exercise)
    found = [ast.dump(node) for node in ast.parse(cell).body]
    assert set(setup) <= set(found)
    if setup:
        first_helper = min(
            cell.index(f"# ── shared/{module}/{name}")
            for name in ("_ollama_bootstrap.py", "ex_1.py")
            if f"# ── shared/{module}/{name}" in cell
        )
        assert cell.index(f"# ── shared/{module}/__init__.py ──") < first_helper


def test_package_setup_is_left_out_when_nothing_uses_it() -> None:
    assert "mlfp06/__init__.py" not in build_cell1_content("mlfp06", "x = 1\n")
    assert not has_side_effects('"""Doc."""\nfrom shared.x import y\n')
    assert has_side_effects('import os\nos.environ["A"] = "1"\n')


@pytest.mark.parametrize("deferred", [True, False])
def test_annotations_are_as_in_the_script(deferred: bool) -> None:
    """A `from __future__` import in the helper cell must not leak into an
    exercise that leaves it out because a framework reads its annotations."""
    from IPython.core.interactiveshell import InteractiveShell

    exercise = "from __future__ import annotations\n" if deferred else "import os\n"
    helpers = build_cell1_content("mlfp01", exercise)
    InteractiveShell.clear_instance()
    shell = InteractiveShell.instance()
    try:
        for cell in (helpers, exercise):
            assert shell.run_cell(cell).success
        shell.run_cell("def f(x: int): ...")
        annotation = shell.user_ns["f"].__annotations__["x"]
    finally:
        InteractiveShell.clear_instance()
    assert annotation == ("int" if deferred else int)


@pytest.mark.parametrize("path", SOLUTIONS, ids=lambda p: str(p.relative_to(REPO)))
def test_exercise_does_not_rely_on_being_a_file(path: Path) -> None:
    """A notebook cell has no `__file__`; an exercise may only ask for it safely."""
    uses = [
        node
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Name) and node.id == "__file__"
    ]
    assert not uses, "Use globals().get('__file__') and handle None"


ALL_NOTEBOOKS = sorted(REPO.glob("modules/mlfp0*/colab-selfcontained*/**/*.ipynb"))


@lru_cache(maxsize=None)
def installed_by(packages: tuple[str, ...]) -> set[str]:
    """The packages and everything they require, in the locked environment."""
    found: set[tuple[str, frozenset[str]]] = set()
    to_do = [(canonicalize_name(p), frozenset[str]()) for p in packages]
    while to_do:
        name, extras = item = to_do.pop()
        if item in found:
            continue
        found.add(item)
        try:
            requires = metadata.requires(name) or []
        except metadata.PackageNotFoundError:  # not needed on this platform
            continue
        for requirement in map(Requirement, requires):
            marker = requirement.marker
            if marker is None or any(marker.evaluate({"extra": e}) for e in extras | {""}):
                to_do.append((canonicalize_name(requirement.name), frozenset(requirement.extras)))
    return {name for name, _ in found}


@lru_cache(maxsize=None)
def cell_imports(code: str) -> set[str]:
    return third_party_imports(code, skip_guarded="# MLFP inlined helpers" in code)


def test_every_import_is_installed_by_the_notebook_or_by_colab() -> None:
    distributions = metadata.packages_distributions()
    missing: set[str] = set()
    for path in ALL_NOTEBOOKS:
        cells = json.loads(path.read_text())["cells"]
        codes = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        install = re.search(r"(?m)^!pip install -q (.+)$", "\n".join(codes))
        if install is None:  # a page that only links to other notebooks
            assert not any(map(cell_imports, codes)), path
            continue
        installed = installed_by(tuple(install.group(1).split()))
        for name in set().union(*map(cell_imports, codes)) - COLAB_IMPORTS:
            providers = {canonicalize_name(d) for d in distributions.get(name, [])}
            if not providers & installed:
                missing.add(f"{path.relative_to(REPO)}: {name}")
    assert not missing, "\n".join(sorted(missing))


def test_imports_are_found_inside_functions_but_not_in_text() -> None:
    code = '''"""
from the start
"""
import os
def f():
    import lime.lime_text as l
try:
    import ragas
except ImportError:
    from bert_score import score
'''
    assert third_party_imports(code) == {"lime", "ragas", "bert_score"}
    assert third_party_imports(code, skip_guarded=True) == {"lime"}


@pytest.mark.parametrize("number", range(1, 7))
def test_student_notebook_carries_only_recipes_of_earlier_exercises(number: int) -> None:
    (path,) = REPO.glob(f"modules/mlfp03/local/ex_5/0{number}_*.py")
    helpers = build_cell1_content("mlfp03", path.read_text())
    sources = [int(n) for n in re.findall(r"── shared/mlfp03/ex_5_recipes_(\d)\.py", helpers)]
    assert all(source < number for source in sources), sources
    assert not re.search(rf'\("5\.{number}", ', helpers)
