# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the notebook generator.

A notebook must keep every statement of its script, carry exact copies of the
`shared/` files it needs and nothing more, and install what it imports.
"""

from __future__ import annotations

import ast
import builtins
import json
import re
import shutil
import subprocess
import symtable
import sys
import tomllib
from functools import lru_cache
from importlib import metadata
from modulefinder import ModuleFinder
from pathlib import Path
from types import ModuleType

import httpx
import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import scripts.generate_selfcontained_notebook as generator
import scripts.sync_quiz_notebooks as quiz_sync
from scripts.generate_selfcontained_notebook import (
    COLAB_IMPORTS,
    convert_asyncio,
    convert_tree,
    helper_cell_source,
    ollama_bootstrap_cell_source,
    public_settings,
    py_to_cells,
    reachable_code,
    settings_without_default,
    shared_files,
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


@lru_cache(maxsize=None)
def parts_of(notebook: Path) -> tuple[list[str], dict[str, str], str]:
    """A notebook's setup cells, its helper files, and its exercise as plain Python."""
    cells = json.loads(notebook.read_text())["cells"]
    codes = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    at = next((i for i, c in enumerate(codes) if c.startswith("# @title Helper files")), None)
    if at is None:  # a page that only links to other notebooks
        setup, files, exercise = codes[:1], {}, codes[1:]
    else:
        call = ast.parse(codes[at]).body[-1].value
        setup, files, exercise = codes[:at], ast.literal_eval(call.args[0]), codes[at + 1 :]
    # A notebook may await at the top level; plain Python may not.
    code = re.sub(r"(?m)^async (?=with|for)|\bawait ", "", "\n".join(exercise))
    return setup, files, code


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
def test_solution_exercise_defines_every_name(path: Path) -> None:
    assert undefined_names(parts_of(path)[2]) == set()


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


def install_line(setup: list[str]) -> tuple[str, ...]:
    """The packages that a notebook's first cell installs, as written there."""
    return tuple(re.search(r"(?m)^!pip install -q (.+)$", setup[0]).group(1).split())


def test_install_lines_fix_every_kailash_version() -> None:
    """Without a version, pip takes a newer SDK than the lessons are checked with."""
    lock = tomllib.loads((REPO / "uv.lock").read_text())["package"]
    versions = {p["name"]: p["version"] for p in lock if "version" in p}
    needs = {p["name"]: {d["name"] for d in p.get("dependencies", [])} for p in lock}
    for line in {install_line(parts_of(path)[0]) for path in ALL_NOTEBOOKS}:
        assert any(package.startswith("kailash==") for package in line), line
        brought_in: set[str] = set()
        to_do = {Requirement(package).name for package in line}
        while to_do:
            name = to_do.pop()
            brought_in.add(name)
            to_do |= needs.get(name, set()) - brought_in
        fixed = {n for n in brought_in if n.startswith(("kailash", "kaizen")) or n == "mcp"}
        assert {f"{name}=={versions[name]}" for name in fixed} <= set(line), line


@pytest.mark.parametrize(
    ("used", "package"), [("HyperparameterSearch", "optuna"), ("BaseAgent", "ollama")]
)
def test_packages_that_kailash_asks_for_later_are_installed(used: str, package: str) -> None:
    """Kailash imports these only when the class runs, and does not install them."""
    users = [p for p in ALL_NOTEBOOKS if re.search(rf"import .*\b{used}\b", parts_of(p)[2])]
    assert users
    for path in users:
        assert package in install_line(parts_of(path)[0]), path


@lru_cache(maxsize=None)
def installed_by(packages: tuple[str, ...]) -> set[str]:
    """The packages and everything they require, in the locked environment."""
    found: set[tuple[str, frozenset[str]]] = set()
    to_do = [(canonicalize_name(Requirement(p).name), frozenset[str]()) for p in packages]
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


helper_imports = lru_cache(maxsize=None)(
    lambda text: third_party_imports(text, skip_guarded=True)
)


def test_every_import_is_installed_by_the_notebook_or_by_colab() -> None:
    distributions = metadata.packages_distributions()
    missing: set[str] = set()
    for path in ALL_NOTEBOOKS:
        setup, files, exercise = parts_of(path)
        imports = set().union(
            *map(third_party_imports, [*setup, exercise]), *map(helper_imports, files.values())
        )
        installed = installed_by(install_line(setup))
        for name in imports - COLAB_IMPORTS:
            providers = {canonicalize_name(d) for d in distributions.get(name, [])}
            if not providers & installed:
                missing.add(f"{path.relative_to(REPO)}: {name}")
    assert not missing, "\n".join(sorted(missing))


def test_datasets_is_installed_where_the_data_loader_needs_it() -> None:
    """Every notebook has `load_hf`; only those that call it need its package."""
    users = [p for p in ALL_NOTEBOOKS if ".load_hf(" in str(parts_of(p)[1:])]
    assert users
    for path in users:
        assert "datasets" in install_line(parts_of(path)[0]), path


QUIZ = REPO / "modules/mlfp05/quiz"


def test_quiz_notebooks_match_their_harness_and_the_lock_file() -> None:
    assert quiz_sync.sync(QUIZ, check=True) == 0, "Run scripts/sync_quiz_notebooks.py again"


@pytest.mark.parametrize("name", ["README.md", "quiz_harness.py", "mlfp05_quiz.ipynb"])
def test_student_quiz_files_do_not_name_the_answers(name: str) -> None:
    text = (QUIZ / name).read_text().lower()
    assert not re.findall(r"saturat|vanish|q5target|5e-4", text)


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
    files = shared_files(path.read_text())
    sources = [int(n) for n in re.findall(r"ex_5_recipes_(\d)\.py", " ".join(files))]
    assert all(source < number for source in sources), sources
    assert not re.search(rf'\("5\.{number}", ', "".join(files.values()))


# ── The helper files ────────────────────────────────────────────────────


@pytest.mark.parametrize("path", ALL_NOTEBOOKS, ids=lambda p: str(p.relative_to(REPO)))
def test_notebook_carries_exactly_the_files_it_imports(path: Path, tmp_path: Path) -> None:
    _, files, exercise = parts_of(path)
    for name, text in files.items():
        assert text.encode() == (REPO / name).read_bytes(), name
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    script = tmp_path / "exercise.py"
    script.write_text(exercise)
    finder = ModuleFinder(path=[str(tmp_path)])  # Python's own search, in these files only
    finder.run_script(str(script))
    missing, maybe = finder.any_missing_maybe()
    assert not [m for m in missing + maybe if m.split(".")[0] == "shared"]
    found = {m.__file__ for name, m in finder.modules.items() if name.split(".")[0] == "shared"}
    assert found == {str(tmp_path / name) for name in files}


def test_helper_cell_wins_over_other_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An imported or installed `shared` must not hide the files in the cell,
    and running an edited cell again must replace the files in use."""
    repo, other, work = tmp_path / "repo", tmp_path / "other", tmp_path / "work"
    for folder, value in ((repo, "from the notebook"), (other, "from elsewhere")):
        (folder / "shared").mkdir(parents=True)
        (folder / "shared" / "__init__.py").write_text(f"VALUE = r'{value}\\n é'\n")
    work.mkdir()
    monkeypatch.setattr(generator, "REPO_ROOT", repo)
    cell = helper_cell_source(shared_files("from shared import VALUE\n"))
    program = f"""
import sys
sys.path.insert(0, {str(other)!r})
import shared
print(shared.VALUE)
for cell in ({cell!r}, {cell.replace("from the", "edited in the")!r}):
    exec(cell)
    from shared import VALUE
    print(VALUE)
"""
    done = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", program],
        cwd=work, capture_output=True, encoding="utf-8", check=True,
    )  # fmt: skip
    values = [line for line in done.stdout.splitlines() if "✓" not in line]
    assert values == [
        r"from elsewhere\n é", r"from the notebook\n é", r"edited in the notebook\n é",
    ]  # fmt: skip


def test_helper_cell_keeps_the_course_folders_own_files(tmp_path: Path) -> None:
    """Run in the course folder, it must not undo changes to `shared/`."""
    (tmp_path / "modules" / "mlfp01").mkdir(parents=True)
    own = tmp_path / "shared" / "__init__.py"
    own.parent.mkdir()
    own.write_text("VALUE = 'changed, not committed'\n")
    cell = helper_cell_source(
        {"shared/__init__.py": "VALUE = 'from the notebook'\n", "shared/new.py": "x = 1\n"}
    )
    program = f"exec({cell!r})\nimport shared\nprint(shared.VALUE)"
    done = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", program],
        cwd=tmp_path, capture_output=True, encoding="utf-8", check=True,
    )  # fmt: skip
    assert done.stdout.splitlines()[-1] == "changed, not committed"
    assert own.read_text() == "VALUE = 'changed, not committed'\n"
    assert not (tmp_path / "shared" / "new.py").exists()


@pytest.mark.parametrize("text", ["x = '''a'''\n", "x = 1"])
def test_a_helper_file_that_cannot_be_copied_exactly_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="shared/x.py"):
        helper_cell_source({"shared/x.py": text})


# ── The Ollama setup cell of module 6 ───────────────────────────────────


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A machine without zstd and Ollama; returns the programs that were run."""
    ran: list[str] = []
    families = ["llama3.2:3b"]

    def run(command: list[str], *, check: bool = False, **_: object) -> object:
        assert isinstance(command, list), "a pipe would hide a failed download"
        ran.append(" ".join(command))
        failed = "no-network" in ran and command[0] == "curl"
        if failed and check:
            raise subprocess.CalledProcessError(22, command)
        return subprocess.CompletedProcess(command, 22 if failed else 0, "", "")

    def popen(command: str, **_: object) -> None:
        ran.append(command)

    def get(url: str, **_: object) -> httpx.Response:
        if not any("ollama serve" in command for command in ran):
            raise httpx.ConnectError("no daemon")
        tags = {"models": [{"name": name} for name in families]}
        return httpx.Response(200, json=tags, request=httpx.Request("GET", url))

    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(httpx, "get", get)
    return ran


def run_setup_cell() -> None:
    exec(ollama_bootstrap_cell_source("ex_1"), {})


def run_setup_function() -> None:
    from shared.mlfp06._ollama_bootstrap import colab_install_and_start_ollama

    colab_install_and_start_ollama()


@pytest.mark.parametrize("setup", [run_setup_cell, run_setup_function])
def test_colab_gets_zstd_before_the_ollama_installer(
    setup, machine: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "google.colab", ModuleType("google.colab"))
    setup()
    assert [command.split()[0] for command in machine] == [
        "apt-get", "apt-get", "curl", "sh", "nohup",
    ]  # fmt: skip
    assert machine[1].endswith("zstd")


@pytest.mark.parametrize("setup", [run_setup_cell, run_setup_function])
def test_a_failed_ollama_download_stops_the_setup(
    setup, machine: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "google.colab", ModuleType("google.colab"))
    machine.append("no-network")
    with pytest.raises((subprocess.CalledProcessError, RuntimeError), match="curl"):
        setup()
    assert not any(command.startswith("sh ") for command in machine)


@pytest.mark.parametrize("setup", [run_setup_cell, run_setup_function])
def test_nothing_is_installed_on_a_students_own_machine(setup, machine: list[str]) -> None:
    with pytest.raises(RuntimeError, match="ollama serve"):
        setup()
    assert machine == []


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


def test_only_code_that_can_run_is_searched_for_settings() -> None:
    helper = """
import os
first = os.environ["ALWAYS"]
def used(): return deeper()
def deeper(): return os.environ["USED"]
def unused(): return os.environ["UNUSED"]
"""
    code = reachable_code("from shared.x import used\nused()\n", [helper])
    assert settings_without_default(code) == {"ALWAYS", "USED"}


def test_notebooks_set_the_settings_they_cannot_do_without() -> None:
    settings = public_settings((REPO / ".env.example").read_text())
    for path in SOLUTIONS:
        if path.name == "__init__.py":
            continue
        module = path.relative_to(REPO / "modules").parts[0]
        source = path.read_text()
        code = reachable_code(source, list(shared_files(source).values()))
        needed = settings_without_default(code) & set(settings)
        for folder in ("colab-selfcontained", "colab-selfcontained-solutions"):
            inside = path.relative_to(REPO / "modules" / module / "solutions")
            notebook = REPO / "modules" / module / folder / inside.with_suffix(".ipynb")
            setup = parts_of(notebook)[0][0]
            copied = dict(re.findall(r"os\.environ\.setdefault\('(\w+)', '(.+)'\)", setup))
            assert copied == {name: settings[name] for name in needed}, notebook
        assert ("TOPIC_EMBED_MODEL" in needed) == (path.name == "04_bertopic.py"), path
