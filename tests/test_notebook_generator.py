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

import scripts.generate_selfcontained_notebook as generator
from scripts.generate_selfcontained_notebook import (
    COLAB_IMPORTS,
    EXERCISE,
    Namespace,
    build_cell1_content,
    convert_asyncio,
    convert_tree,
    has_side_effects,
    keep_names_apart,
    notebook_namespace,
    public_settings,
    py_to_cells,
    settings_without_default,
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


# ── Many files, one namespace ───────────────────────────────────────────


def replaced_names(notebook: Path) -> list[str]:
    """Names that mean something else in the notebook than in the script."""
    kind = "local" if notebook.parents[1].name == "colab-selfcontained" else "solutions"
    kind = kind if "colab-selfcontained-solutions" not in notebook.parts else "solutions"
    module = notebook.relative_to(REPO / "modules").parts[0]
    inside = Path(*notebook.relative_to(REPO / "modules" / module).parts[1:])
    script = REPO / "modules" / module / kind / inside.with_suffix(".py")
    wanted = notebook_namespace(module, script.read_text())  # what each file means by a name

    codes = [
        "".join(c["source"])
        for c in json.loads(notebook.read_text())["cells"]
        if c["cell_type"] == "code"
    ]
    at = next(i for i, code in enumerate(codes) if "# MLFP inlined helpers" in code)
    parts = re.split(r"(?m)^# ── (shared/\S+\.py) ──$", codes[at])[1:]
    files = dict(zip(parts[::2], parts[1::2]))
    assert list(files) == wanted.order, notebook
    exercise = "\n".join(codes[at + 1 :])
    got = Namespace(list(files.items()), exercise)

    stems = {Path(p).stem for p in files} | {Path(p).parent.name for p in files}
    suffix = re.compile(f"__({'|'.join(stems)})$")
    problems: list[str] = []

    def check(reader: str, name: str, meanings: list, upto: int, late: bool) -> None:
        if not any(meanings) and not hasattr(builtins, name):
            return
        definers = [p for p in wanted.order[:upto] if name in got.files[p].binds]
        found = wanted.origin(definers[-1], suffix.sub("", name)) if definers else None
        if late and name in got.files[EXERCISE].binds:
            found = wanted.origin(EXERCISE, name)
        if not any(wanted.same(meant, found) for meant in meanings):
            problems.append(f"{reader}: {name} is {found}, not {meanings}")

    for i, path in enumerate(wanted.order):
        for name, _, deferred in got.files[path].reads:
            plain = suffix.sub("", name)
            names = wanted.files[path]
            meanings = [wanted.origin(path, plain)]
            # `_plots.STYLE` became `STYLE`, and `import a as b` became `b = a`.
            meanings += filter(None, (wanted.imported(m, plain) for m in names.modules.values()))
            renamed = [m for alias, m, _ in names.shared_as if alias.asname and alias.name == plain]
            meanings += [wanted.imported(m, plain) for m in renamed]
            check(path, name, meanings, len(files) if deferred else i + 1, deferred)
    for alias, imported_from, _ in wanted.files[EXERCISE].shared_as:
        local = alias.asname or alias.name
        spelled = re.findall(rf"(?m)^\s*{local} = ({alias.name}(?:__\w+)?)$", exercise)
        meant = wanted.imported(imported_from, alias.name)
        before = len(problems)
        for name in spelled or [local]:
            check(EXERCISE, name, [meant], len(files), False)
        if len(problems) - before < len(spelled or [local]):
            del problems[before:]  # one of the assignments is the right one
    return problems


@pytest.mark.parametrize("module", [f"mlfp0{n}" for n in range(1, 7)])
@pytest.mark.parametrize("folder", ["colab-selfcontained", "colab-selfcontained-solutions"])
def test_every_name_means_the_same_as_in_the_script(module: str, folder: str) -> None:
    notebooks = sorted((REPO / "modules" / module / folder).rglob("*.ipynb"))
    assert notebooks
    problems = {str(p.relative_to(REPO)): replaced_names(p) for p in notebooks}
    assert not {path: found for path, found in problems.items() if found}


SHARED = {
    "ex_1.py": '''
"""EPOCHS in a text stays."""
from shared.mlfp09 import _style
from dataclasses import dataclass

EPOCHS = 1  # EPOCHS in a comment stays
SAME = 5
total = 0


@dataclass
class Config:
    EPOCHS: int = EPOCHS
    limit: int = SAME


def setup():
    return "setup of 1"


def train(epochs: int = EPOCHS, *, note: str = "") -> str:
    global total
    total += epochs
    squares = [EPOCHS * EPOCHS for EPOCHS in (2, 3)]
    return f"{EPOCHS=} {setup()} {squares} {Config().EPOCHS} {_style.COLOR}{note}"


def local_name(setup):
    EPOCHS = setup
    return (lambda: EPOCHS)()


class Tracker:
    def __init__(self):
        self._style = {"kept": 1}

    def keys(self):
        return list(self._style.keys())
''',
    "ex_2.py": '''
from shared.mlfp09.ex_1 import setup as first_setup
from shared.mlfp09.ex_1 import train

EPOCHS = 2
SAME = 5
total = 100
COLOR = "red"


async def setup():
    return "setup of 2"


def both():
    return EPOCHS, first_setup(), train(epochs=EPOCHS, note="!"), total
''',
    "_style.py": 'COLOR = "blue"\n',
    "__init__.py": "",
}
EXERCISE_SOURCE = '''
from shared.mlfp09.ex_1 import EPOCHS, SAME, Tracker, local_name, train
from shared.mlfp09.ex_2 import both


def later():
    from shared.mlfp09.ex_1 import setup

    return setup()


result = [EPOCHS, SAME, train(), local_name(7), both(), later(), Tracker().keys()]
total = "mine"
result.append(train())
'''


def test_clashing_names_are_kept_apart(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    package = tmp_path / "shared" / "mlfp09"
    package.mkdir(parents=True)
    for name, source in SHARED.items():
        (package / name).write_text(source)
    monkeypatch.setattr(generator, "REPO_ROOT", tmp_path)
    paths = [f"shared/mlfp09/{name}" for name in ("_style.py", "ex_1.py", "ex_2.py")]
    namespace = Namespace([(p, (tmp_path / p).read_text()) for p in paths], EXERCISE_SOURCE)
    assert set(namespace.harmful_clashes()) == {"EPOCHS", "COLOR", "setup", "total"}

    files, exercise = keep_names_apart(namespace)
    ex_1 = dict(files)["shared/mlfp09/ex_1.py"]
    assert '"""EPOCHS in a text stays."""' in ex_1 and "# EPOCHS in a comment stays" in ex_1
    assert "SAME = 5" in ex_1 and "    EPOCHS: int = EPOCHS\n" in ex_1

    helpers = strip_shared_imports("\n".join(source for _, source in files))
    scope: dict = {"__name__": "__main__"}
    exec(helpers + strip_shared_imports(exercise), scope)
    first = "EPOCHS=1 setup of 1 [4, 9] 1 blue"
    assert scope["result"] == [
        1, 5, first, 7, (2, "setup of 1", first + "!", 100), "setup of 1", ["kept"], first,
    ]  # fmt: skip


# ── Settings that a Colab student has no .env file for ──────────────────


def test_only_public_settings_with_a_value_are_copied() -> None:
    example = "# A=1\nCHAT_MODEL=small:1b\nHF_TOKEN=abc\nX_API_KEY=abc\nEMPTY=\nBLANK= \n"
    assert public_settings(example) == {"CHAT_MODEL": "small:1b"}


def test_settings_without_a_default_are_found() -> None:
    code = """
a = os.environ.get("A", "").strip()
b = os.environ["B"]
c = os.getenv("C")
d = os.environ.get("D") or "small"
e = os.environ.get("E", "small")
os.environ["F"] = "set here"
"""
    assert settings_without_default(ast.parse(code).body) == {"A", "B", "C"}


def test_notebooks_set_the_settings_they_cannot_do_without() -> None:
    settings = public_settings((REPO / ".env.example").read_text())
    for path in SOLUTIONS:
        if path.name == "__init__.py":
            continue
        module = path.relative_to(REPO / "modules").parts[0]
        namespace = notebook_namespace(module, path.read_text())
        needed = settings_without_default(namespace.used_statements()) & set(settings)
        for folder in ("colab-selfcontained", "colab-selfcontained-solutions"):
            inside = path.relative_to(REPO / "modules" / module / "solutions")
            notebook = REPO / "modules" / module / folder / inside.with_suffix(".ipynb")
            setup = "".join(json.loads(notebook.read_text())["cells"][0]["source"])
            copied = dict(re.findall(r"os\.environ\.setdefault\('(\w+)', '(.+)'\)", setup))
            assert copied == {name: settings[name] for name in needed}, notebook
        assert ("TOPIC_EMBED_MODEL" in needed) == (path.name == "04_bertopic.py"), path
