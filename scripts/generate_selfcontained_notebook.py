#!/usr/bin/env python3
# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Generate self-contained Colab notebooks from exercise .py files.

A self-contained notebook carries all `shared/` helpers inline in Cell 1,
so students can open it in Colab and run without git-cloning the course
repo or editing a FORK_URL.

Usage:
    # Single file
    python scripts/generate_selfcontained_notebook.py \
        modules/mlfp05/solutions/ex_1/01_standard_ae.py \
        --out modules/mlfp05/colab-selfcontained-solutions/ex_1/01_standard_ae.ipynb

    # Whole exercise directory (batch)
    python scripts/generate_selfcontained_notebook.py \
        --solutions modules/mlfp05/solutions \
        --local modules/mlfp05/local \
        --out-solutions modules/mlfp05/colab-selfcontained-solutions \
        --out-students modules/mlfp05/colab-selfcontained

Design contract
---------------
- Cell 0 = pip install + nest_asyncio + GPU check (no git clone).
- Cell 1 = inlined helpers (`shared/kailash_helpers.py` if imported,
  `shared/data_loader.py` if imported, per-module `shared/mlfpNN/ex_N.py`,
  and per-module `shared/mlfpNN/diagnostics` if imported).
- Cells 2+ = exercise content with every `from shared.*` removed
  (including full multi-line parenthesised forms) and duplicate
  `from __future__ import annotations` lines deduplicated.

Every emitted code cell is `ast.parse`d (after stripping IPython magics
and known `# TODO` / `____` scaffold lines) before the notebook is
written to disk. A SyntaxError aborts the generation with a pointer to
the offending cell.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import json
import re
import sys
from functools import lru_cache
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────
# Import stripping
# ─────────────────────────────────────────────────────────────────────


def _alias_lines(import_text: str) -> list[str]:
    """Return `alias = name` for each `name as alias` in an import statement.

    The helper itself is inlined under its own name, so only the alias still
    has to be created.
    """
    indent = import_text[: len(import_text) - len(import_text.lstrip())]
    names = re.sub(r"#[^\n]*", "", import_text).split("import", 1)[1]
    pairs = re.findall(r"\b(\w+)\s+as\s+(\w+)\b", names)
    return [f"{indent}{alias} = {name}" for name, alias in pairs if alias != name]


def strip_shared_imports(source: str) -> str:
    """Remove every `from shared.*` import statement from `source`.

    An import that renames a helper is replaced by an assignment.

    Handles three forms:
        from shared.X import a, b, c
        from shared.X import (a, b, c)
        from shared.X import (
            a,
            b,
            c,
        )

    The multi-line form is the one that the original (buggy) M5
    generator mishandled, leaving an orphan indented tuple body.
    """
    lines = source.split("\n")
    out: list[str] = []
    i = 0
    single_line = re.compile(r"^\s*from\s+shared(\.|\s+import)")
    paren_open = re.compile(r"^\s*from\s+shared[\w.]*\s+import\s*\(\s*$")
    paren_inline = re.compile(r"^\s*from\s+shared[\w.]*\s+import\s*\([^)]*\)\s*$")
    while i < len(lines):
        line = lines[i]
        # Inline parenthesised form on a single line
        if paren_inline.match(line):
            out.extend(_alias_lines(line))
            i += 1
            continue
        # Multi-line parenthesised form: skip until the matching `)`
        if paren_open.match(line):
            start = i
            i += 1
            while i < len(lines) and not re.match(r"^\s*\)\s*$", lines[i]):
                i += 1
            out.extend(_alias_lines("\n".join(lines[start:i])))
            # Skip the closing `)` itself
            if i < len(lines):
                i += 1
            continue
        # Simple single-line form
        if single_line.match(line):
            out.extend(_alias_lines(line))
            i += 1
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def dedupe_future_imports(source: str) -> str:
    """Collapse repeated `from __future__ import annotations` to one.

    Inlined helpers + exercise source both declare it; duplicates are
    harmless but noisy.
    """
    seen = False
    out: list[str] = []
    for line in source.split("\n"):
        if re.match(r"^\s*from\s+__future__\s+import\s+annotations\s*$", line):
            if seen:
                continue
            seen = True
        out.append(line)
    return "\n".join(out)


def strip_copyright_header(source: str) -> str:
    """Remove the `# Copyright ... / # SPDX-License-Identifier: ...` prefix."""
    lines = source.split("\n")
    i = 0
    while i < len(lines) and (
        lines[i].startswith("# Copyright") or lines[i].startswith("# SPDX")
    ):
        i += 1
    return "\n".join(lines[i:])


# ─────────────────────────────────────────────────────────────────────
# Helper content inlining
# ─────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).parent.parent


def load_helper(rel: str) -> str:
    """Read a shared helper file and strip its copyright header."""
    path = REPO_ROOT / rel
    if not path.exists():
        return ""
    return strip_copyright_header(path.read_text())


def collect_helper_imports(source: str) -> set[str]:
    """Return the set of `shared.*` top-level modules imported by `source`."""
    mods: set[str] = set()
    for line in source.split("\n"):
        m = re.match(r"^\s*from\s+(shared(?:\.[\w.]+)?)\s+import\b", line)
        if m:
            mods.add(m.group(1))
    return mods


def collect_helper_imports_transitive(exercise_source: str) -> set[str]:
    """Walk the `shared.*` import graph to fixpoint.

    An exercise imports `shared.mlfp02.ex_1`; that helper then imports
    `shared.data_loader` and `shared.kailash_helpers`. Those must also be
    inlined or the helper crashes at runtime with NameError. This does a
    BFS over the imports so every transitive dependency surfaces.
    """
    seen: set[str] = set()
    frontier = collect_helper_imports(exercise_source)
    while frontier:
        next_frontier: set[str] = set()
        for mod in frontier:
            if mod in seen:
                continue
            seen.add(mod)
            path = _shared_import_to_path(mod)
            if path and path.exists():
                content = path.read_text()
                next_frontier |= collect_helper_imports(content)
        frontier = next_frontier - seen
    return seen


def _shared_import_to_path(imp: str) -> Path | None:
    """Map `shared.X` import string to the file on disk that defines it.

    Special case: `from shared import MLFPDataLoader` (top-level `shared`
    package) maps to `shared/__init__.py`, whose own `from shared.X import`
    statements the transitive walk will then pick up.
    """
    parts = imp.split(".")
    # e.g. ["shared"] → shared/__init__.py
    init_py = REPO_ROOT / Path(*parts) / "__init__.py"
    if init_py.exists():
        return init_py
    # e.g. ["shared", "mlfp05", "ex_1"] → shared/mlfp05/ex_1.py
    candidate_py = REPO_ROOT / Path(*parts).with_suffix(".py")
    if candidate_py.exists():
        return candidate_py
    return None


def strip_relative_imports(source: str) -> str:
    """Remove `from .x import y` and `from .x.y import z` lines.

    When a subpackage like `shared/mlfp06/diagnostics/` is flattened into
    one cell, its internal relative imports become invalid — the symbols
    are already defined in the same namespace from earlier inlined files.
    """
    lines = source.split("\n")
    out: list[str] = []
    i = 0
    single_line = re.compile(r"^\s*from\s+\.[\w.]*\s+import\b")
    paren_open = re.compile(r"^\s*from\s+\.[\w.]*\s+import\s*\(\s*$")
    paren_inline = re.compile(r"^\s*from\s+\.[\w.]*\s+import\s*\([^)]*\)\s*$")
    while i < len(lines):
        line = lines[i]
        if paren_inline.match(line):
            out.extend(_alias_lines(line))
            i += 1
            continue
        if paren_open.match(line):
            start = i
            i += 1
            while i < len(lines) and not re.match(r"^\s*\)\s*$", lines[i]):
                i += 1
            out.extend(_alias_lines("\n".join(lines[start:i])))
            if i < len(lines):
                i += 1
            continue
        if single_line.match(line):
            out.extend(_alias_lines(line))
            i += 1
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def has_side_effects(source: str) -> bool:
    """True if a package `__init__` does more than document and import names."""
    body = ast.parse(source).body
    if body and ast.get_docstring(ast.Module(body=body, type_ignores=[])) is not None:
        body = body[1:]
    return any(not isinstance(n, (ast.Import, ast.ImportFrom)) for n in body)


def helper_paths(module: str, exercise_source: str) -> list[str]:
    """Every `shared/` file the exercise needs, in the order to inline them.

    Uses the transitive closure of `shared.*` imports — an exercise that
    only imports `shared.mlfpNN.ex_1` still pulls in `shared.data_loader`
    and `shared.kailash_helpers` if `ex_1.py` itself imports them.
    """
    imports = collect_helper_imports_transitive(exercise_source)
    paths: list[str] = []

    # Order matters: kailash_helpers is imported by diagnostics which is
    # imported by ex_N — inline top-down so forward references resolve.
    if any(i == "shared" or i.startswith("shared.") for i in imports):
        paths.append("shared/kailash_helpers.py")
    # data_loader is referenced by some ex_N helpers via `from shared.data_loader`
    if "shared.data_loader" in imports:
        paths.append("shared/data_loader.py")
    # `shared/__init__.py` pulls run_profile in for everyone; inline it only
    # where one of its functions is used.
    if "shared.run_profile" in imports and re.search(
        r"\brun_(alerts|compare|profile|report)\b", exercise_source
    ):
        paths.append("shared/run_profile.py")

    # Importing any `shared.mlfpNN.*` first runs `shared/mlfpNN/__init__.py`.
    # Inline it at the same point when it does more than re-export names:
    # settings and patches must be in place before the code that needs them.
    package_init = f"shared/{module}/__init__.py"
    if any(i.startswith(f"shared.{module}") for i in imports):
        if has_side_effects(load_helper(package_init)):
            paths.append(package_init)

    # M6 Ollama bootstrap — every M6 ex_N.py imports from this module, so
    # it must be inlined BEFORE the per-module diagnostics and ex_N files
    # (which call make_delegate / DEFAULT_CHAT_MODEL from the bootstrap).
    if f"shared.{module}._ollama_bootstrap" in imports:
        paths.append(f"shared/{module}/_ollama_bootstrap.py")

    # Per-module diagnostics: a single file in M5 (print_prescription_pad), a
    # subpackage in M6. M5's DLDiagnostics itself ships in kailash-ml and is
    # installed by the Cell 0 pip line.
    if f"shared.{module}.diagnostics" in imports:
        paths.append(f"shared/{module}/diagnostics.py")
        # The subpackage: leaves first, then the files that use them.
        order = [
            "_judges",
            "_plots",
            "_traces",
            "retrieval",
            "output",
            "alignment",
            "interpretability",
            "governance",
            "agent",
            "observatory",
            "__init__",
        ]
        paths += [f"shared/{module}/diagnostics/{name}.py" for name in order]

    # Per-exercise ex_N.py, then any companion ex_N_<topic>.py that builds on it
    for imp in sorted(imports):
        if m := re.match(rf"^shared\.{module}\.(ex_\d+(?:_\w+)?)$", imp):
            paths.append(f"shared/{module}/{m.group(1)}.py")
    return [path for path in paths if (REPO_ROOT / path).exists()]


def notebook_namespace(module: str, exercise_source: str) -> Namespace:
    """The helper files and the exercise as they will meet in the notebook."""
    paths = helper_paths(module, exercise_source)
    files = [(path, rewrite_repo_root_resolution(load_helper(path))) for path in paths]
    return Namespace(files, exercise_source)


def build_cell1_content(module: str, exercise_source: str) -> str:
    """Every `shared/` helper the exercise needs, as one cell body."""
    files, _ = keep_names_apart(notebook_namespace(module, exercise_source))
    return helper_cell_source(module, files, exercise_source)


def helper_cell_source(module: str, files: list[tuple[str, str]], exercise_source: str) -> str:
    parts: list[str] = [
        "# ══════════════════════════════════════════════════════════════════",
        "# MLFP inlined helpers — DO NOT EDIT (collapse this cell!)",
        f"# Auto-generated by scripts/generate_selfcontained_notebook.py for {module}",
        "# ══════════════════════════════════════════════════════════════════",
        "from __future__ import annotations",
        "",
    ]
    for path, source in files:
        parts += [f"# ── {path} ──", source, ""]
    # Helpers that import `from shared.*`, or `from .x` inside a subpackage,
    # find those names defined earlier in this cell.
    body = strip_relative_imports(strip_shared_imports("\n".join(parts)))
    body = dedupe_future_imports(body)
    if needs_real_annotations(exercise_source):
        body += RESET_FUTURE_IMPORTS
    return body


# In a notebook, `from __future__ import annotations` in one cell stays on for
# every later cell, and the helpers above use it. An exercise that leaves it
# out needs its annotations to be real types, as they are in its script.
RESET_FUTURE_IMPORTS = """
# Later cells need real type annotations, so switch the import above off again.
from IPython import get_ipython

if get_ipython() is not None:
    get_ipython().compile.reset_compiler_flags()
"""


def needs_real_annotations(exercise_source: str) -> bool:
    return not re.search(
        r"(?m)^from __future__ import annotations", exercise_source
    )


def rewrite_repo_root_resolution(source: str) -> str:
    """Make `REPO_ROOT = Path(__file__).resolve().parents[N]` Colab-safe.

    Helper files resolve the repo root from `__file__` so that data dirs
    live alongside the source tree. In a Colab cell, `__file__` is not
    defined — and when it IS defined (e.g. our tempfile test harness),
    `.parents[N]` escapes the filesystem. Rewrite to `Path.cwd()`, which
    is `/content` in Colab (writable, consistent) and the repo root when
    running tests from that CWD.
    """
    # Handle both .parents[N] (multi-level up) and .parent (one-level up)
    source = re.sub(
        r"Path\(__file__\)\.resolve\(\)\.parents\[\d+\]",
        "Path.cwd()",
        source,
    )
    source = re.sub(
        r"Path\(__file__\)\.resolve\(\)\.parent\b",
        "Path.cwd()",
        source,
    )
    return source


# ─────────────────────────────────────────────────────────────────────
# One namespace for many files: keep names apart
# ─────────────────────────────────────────────────────────────────────
#
# In a script every shared file is a module with its own names. The notebook
# puts them all into one namespace, so when two files (or a file and the
# exercise) define the same name, the last definition replaces the others.
# `keep_names_apart` finds the names where that changes what some code reads,
# and renames them in the files that must give way: `EPOCHS` of ex_1.py
# becomes `EPOCHS__ex_1`. A repeated name that changes nothing stays.

EXERCISE = "exercise"
Position = tuple[int, int]  # line (from 1), column (in UTF-8 bytes)
Symbol = tuple[str, str]  # the file that defines a name, and the name


class GlobalNames:
    """Where one source file defines and reads its global names."""

    def __init__(self, source: str, package: str = "") -> None:
        self.source = source
        self.package = package  # what a relative import starts from
        self.lines = source.encode().split(b"\n")
        self.binds: dict[str, list[tuple[int, object]]] = {}  # name -> (statement, what)
        self.reads: list[tuple[str, int, bool]] = []  # (name, statement, inside a function)
        self.tokens: list[tuple[str, Position]] = []  # every place that spells a global name
        self.import_as: list[tuple[str, ast.alias]] = []  # global names set by an import
        self.shared: dict[str, tuple[str, str]] = {}  # name -> (shared module, its name there)
        self.shared_as: list[tuple[ast.alias, str, bool]] = []  # (alias, module, top level)
        self.modules: dict[str, str] = {}  # `from . import _plots`: name -> module
        self.module_reads: list[tuple[str, str, ast.Attribute, bool]] = []  # `_plots.STYLE`
        self._scopes: list[tuple[str, set[str], set[str]]] = []  # (kind, local, global)
        self._deferred = 0
        self._statement = 0
        self._body = ast.parse(source).body
        for self._statement, statement in enumerate(self._body):
            self._visit(statement)

    # -- scopes --

    def _is_global(self, name: str) -> bool:
        for depth, (kind, local, declared_global) in enumerate(reversed(self._scopes)):
            if name in declared_global:
                return True
            if name in local and (kind != "class" or depth == 0):
                return False
        return True

    def _bind(self, name: str, what: object, position: Position | None) -> None:
        if self._scopes and self._scopes[-1][0] == "class":
            if name not in self._scopes[-1][2]:
                self._scopes[-1][1].add(name)
                return
        if self._is_global(name):
            self.binds.setdefault(name, []).append((self._statement, what))
            if position is not None:
                self.tokens.append((name, position))

    def _statement_text(self) -> str:
        return ast.dump(self._body[self._statement])

    def _in_scope(self, kind: str, local: set[str], declared: set[str], nodes: list) -> None:
        self._scopes.append((kind, local, declared))
        for node in nodes:
            self._visit(node)
        self._scopes.pop()

    # -- syntax tree --

    def _visit(self, node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            self._visit_function(node)
        elif isinstance(node, ast.ClassDef):
            for part in [*node.decorator_list, *node.bases, *node.keywords]:
                self._visit(part)
            self._in_scope("class", set(), set(), node.body)
            self._bind(node.name, self._statement_text(), self._name_after_keyword(node))
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            self._visit(node.generators[0].iter)
            local = {n for g in node.generators for n in _stored_names(g.target)}
            parts = [p for p in ast.iter_child_nodes(node) if not isinstance(p, ast.comprehension)]
            for i, g in enumerate(node.generators):
                parts += [*([g.iter] if i else []), *g.ifs]
            self._in_scope("comprehension", local, set(), parts)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            self._visit_import(node)
        elif isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            for part in node.orelse:
                self._visit(part)
        elif isinstance(node, ast.Name):
            position = (node.lineno, node.col_offset)
            if not isinstance(node.ctx, ast.Load):
                self._bind(node.id, self._statement_text(), position)
            elif self._is_global(node.id):
                self.reads.append((node.id, self._statement, self._deferred > 0))
                self.tokens.append((node.id, position))
        elif isinstance(node, ast.Attribute) and self._is_module(node.value):
            module = self.modules[node.value.id]
            self.module_reads.append((module, node.attr, node, self._deferred > 0))
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            self._visit_assignment(node)
        elif isinstance(node, ast.Global):
            line = self.lines[node.lineno - 1]
            for name in node.names:
                found = re.search(rb"\b%s\b" % name.encode(), line[node.col_offset + 6 :])
                self.tokens.append((name, (node.lineno, node.col_offset + 6 + found.start())))
        else:
            if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
                self._bind(node.name, self._statement_text(), None)
            for part in ast.iter_child_nodes(node):
                self._visit(part)

    def _is_module(self, node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Name) and node.id in self.modules and self._is_global(node.id)
        )

    def _name_after_keyword(self, node: ast.AST) -> Position:
        line = self.lines[node.lineno - 1]
        found = re.compile(rb"(?:async\s+)?(?:def|class)\s+").match(line, node.col_offset)
        return node.lineno, found.end()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> None:
        a = node.args
        arguments = [*a.posonlyargs, *a.args, *a.kwonlyargs, *filter(None, (a.vararg, a.kwarg))]
        for part in [*a.defaults, *a.kw_defaults, *(x.annotation for x in arguments)]:
            if part is not None:
                self._visit(part)
        body = [node.body] if isinstance(node, ast.Lambda) else node.body
        if not isinstance(node, ast.Lambda):
            for part in [*node.decorator_list, *([node.returns] if node.returns else [])]:
                self._visit(part)
            self._bind(node.name, self._statement_text(), self._name_after_keyword(node))
        local, declared = _local_names(body)
        local |= {x.arg for x in arguments}
        self._deferred += 1
        self._in_scope("function", local - declared, declared, body)
        self._deferred -= 1

    def _visit_assignment(self, node: ast.AST) -> None:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for part in (getattr(node, "annotation", None), node.value):
            if part is not None:
                self._visit(part)
        for target in targets:
            if isinstance(node, ast.AugAssign) and isinstance(target, ast.Name):
                if self._is_global(target.id):
                    self.reads.append((target.id, self._statement, self._deferred > 0))
            if isinstance(node, ast.AnnAssign) and node.value is None:
                continue  # `x: int` alone sets nothing
            self._visit(target)

    def _visit_import(self, node: ast.Import | ast.ImportFrom) -> None:
        module = getattr(node, "module", None) or ""
        if getattr(node, "level", 0):
            module = f"{self.package}.{module}".rstrip(".")
        is_shared = isinstance(node, ast.ImportFrom) and module.split(".")[0] == "shared"
        for alias in node.names:
            name = alias.asname or alias.name.split(".")[0]
            if not is_shared:
                target = f"{module}.{alias.name}" if module else alias.name
                target = target if alias.asname or module else name
                before = len(self.tokens)
                self._bind(name, ("import", target), (0, 0))
                if len(self.tokens) > before:  # a global name; its text is in the alias
                    self.tokens.pop()
                    self.import_as.append((name, alias))
                continue
            top_level = not self._scopes
            if _shared_import_to_path(f"{module}.{alias.name}") is not None:
                self.modules[name] = f"{module}.{alias.name}"
                continue
            self.shared_as.append((alias, module, top_level))
            if top_level:
                self.shared[name] = (module, alias.name)
                if name != alias.name:  # the notebook gets the line `name = original`
                    self.binds.setdefault(name, []).append((self._statement, "alias"))


_global_names = lru_cache(maxsize=256)(GlobalNames)


def _stored_names(node: ast.AST) -> set[str]:
    return {
        n.id for n in ast.walk(node) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)
    }


def _local_names(body: list[ast.AST]) -> tuple[set[str], set[str]]:
    """Names a function body sets itself, and names it declares `global`."""
    local: set[str] = set()
    declared: set[str] = set()
    to_do = list(body)
    while to_do:
        node = to_do.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            local.add(node.name)
            continue
        if isinstance(node, ast.Lambda):
            continue
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            walrus = [n.target for n in ast.walk(node) if isinstance(n, ast.NamedExpr)]
            local |= {t.id for t in walrus}
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            local |= {a.asname or a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.Global):
            declared |= set(node.names)
        elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            local.add(node.id)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            local.add(node.name)
        to_do += ast.iter_child_nodes(node)
    return local, declared


def _is_new_container(statement: ast.stmt) -> bool:
    """True for `REGISTRY = {}`: two of these look alike but must not be mixed."""
    value = getattr(statement, "value", None)
    if isinstance(value, ast.Call):
        return ast.unparse(value.func) in {"dict", "list", "set", "defaultdict", "deque"}
    return isinstance(value, (ast.List, ast.Dict)) and ast.unparse(value) in {"[]", "{}"}


class Namespace:
    """The global names of the helper files, in notebook order, and the exercise."""

    def __init__(self, files: list[tuple[str, str]], exercise_source: str) -> None:
        self.order = [path for path, _ in files]
        self.files = {path: _global_names(source, _package_of(path)) for path, source in files}
        self.files[EXERCISE] = _global_names(exercise_source)

    def names_of(self, path: str) -> GlobalNames:
        if path not in self.files:  # a package that only passes names on
            self.files[path] = _global_names(load_helper(path), _package_of(path))
        return self.files[path]

    def origin(self, path: str, name: str) -> Symbol | None:
        """The definition that `name` means in the file `path`."""
        names = self.names_of(path)
        if name in names.shared and name not in names.binds:
            return self.imported(*names.shared[name])
        return (path, name) if name in names.binds else None

    def imported(self, module: str, name: str) -> Symbol | None:
        """The definition that `from module import name` gives."""
        path = _shared_import_to_path(module)
        return path and self.origin(path.relative_to(REPO_ROOT).as_posix(), name)

    def same(self, a: Symbol | None, b: Symbol | None, assumed: frozenset = frozenset()) -> bool:
        """True if it makes no difference which of the two definitions is used."""
        a, b = self._without_alias(a), self._without_alias(b)
        if a == b or (a, b) in assumed:
            return True
        if a is None or b is None:
            return False
        names_a, names_b = self.names_of(a[0]), self.names_of(b[0])
        binds_a, binds_b = names_a.binds[a[1]], names_b.binds[b[1]]
        if [what for _, what in binds_a] != [what for _, what in binds_b]:
            return False
        if all(isinstance(what, tuple) for _, what in binds_a):  # the same import
            return True
        for names, binds in ((names_a, binds_a), (names_b, binds_b)):
            if any(_is_new_container(names._body[statement]) for statement, _ in binds):
                return False
        statements = {s for s, _ in binds_a}
        return all(
            self.same(self.origin(a[0], read), self.origin(b[0], read), assumed | {(a, b)})
            for read, statement, _ in names_a.reads
            if statement in statements
        )

    def _without_alias(self, symbol: Symbol | None) -> Symbol | None:
        if symbol is not None:
            names = self.names_of(symbol[0])
            if [what for _, what in names.binds[symbol[1]]] == ["alias"]:
                return self._without_alias(self.imported(*names.shared[symbol[1]]))
        return symbol

    def definers(self, name: str) -> list[str]:
        return [path for path in self.order if name in self.names_of(path).binds]

    def harmful_clashes(self) -> dict[str, list[str]]:
        """Names that some code would read with another file's meaning, and where."""
        harmful: dict[str, list[str]] = {}
        own = self.files[EXERCISE].binds

        def check(reader: str, name: str, wanted: Symbol | None, upto: int, late: bool) -> None:
            if wanted is None and not hasattr(builtins, name):
                return  # not defined in the script either
            name = wanted[1] if wanted else name
            found = [p for p in self.order[:upto] if name in self.names_of(p).binds]
            got = (found[-1], name) if found else None
            if late and name in own:
                got = (EXERCISE, name)
            if not self.same(wanted, got):
                harmful.setdefault(name, []).append(reader)

        for i, path in enumerate(self.order):
            names = self.files[path]
            for name, _, deferred in names.reads:
                upto = len(self.order) if deferred else i + 1
                check(path, name, self.origin(path, name), upto, deferred)
            for module, name, _, deferred in names.module_reads:
                upto = len(self.order) if deferred else i + 1
                check(path, name, self.imported(module, name), upto, deferred)
            for alias, module, top_level in names.shared_as:
                if not top_level or alias.asname:
                    upto = i + 1 if top_level else len(self.order)
                    check(path, alias.name, self.imported(module, alias.name), upto, not top_level)
        for alias, module, _ in self.files[EXERCISE].shared_as:
            wanted = self.imported(module, alias.name)
            check(EXERCISE, alias.name, wanted, len(self.order), False)
        return harmful

    def used_statements(self) -> list[ast.stmt]:
        """Statements of the helpers and the exercise that can run in this notebook."""
        used: set[tuple[str, int]] = set()
        exercise = self.files[EXERCISE]
        to_do = [(EXERCISE, i) for i in range(len(exercise._body))]
        for path in self.order:  # everything but functions and classes runs at once
            body = self.files[path]._body
            to_do += [(path, i) for i, node in enumerate(body) if not _is_definition(node)]
        wanted = [self.imported(module, alias.name) for alias, module, _ in exercise.shared_as]
        while to_do or wanted:
            if wanted:
                symbol = self._without_alias(wanted.pop())
                if symbol:
                    binds = self.names_of(symbol[0]).binds[symbol[1]]
                    to_do += [(symbol[0], statement) for statement, _ in binds]
                continue
            item = path, statement = to_do.pop()
            if item in used:
                continue
            used.add(item)
            names = self.names_of(path)
            wanted += [self.origin(path, n) for n, at, _ in names.reads if at == statement]
        return [self.names_of(path)._body[i] for path, i in sorted(used)]

    def new_names(self) -> dict[Symbol, str]:
        """New names for the definitions that must give way."""
        renamed: dict[Symbol, str] = {}
        exercise = self.files[EXERCISE]
        for name in self.harmful_clashes():
            definers = self.definers(name)
            if name in exercise.binds:
                keeper: Symbol | None = (EXERCISE, name)
            elif name in exercise.shared:
                keeper = self.origin(EXERCISE, name)
            elif hasattr(builtins, name):
                keeper = None
            else:
                keeper = (definers[-1], name)
            for path in definers:
                if keeper is None or not self.same((path, name), keeper):
                    stem = Path(path).stem
                    stem = Path(path).parent.name if stem == "__init__" else stem
                    renamed[path, name] = f"{name}__{stem}"
        return renamed

    def rewrite(self, path: str, renamed: dict[Symbol, str]) -> str:
        """The source of `path` with the new names, everything else unchanged."""
        names = self.files[path]
        edits: list[tuple[int, int, int, str]] = []  # line, start, end, new text

        def flat(symbol: Symbol | None, name: str) -> str:
            return renamed.get(symbol, symbol[1]) if symbol else name

        for name, (line, start) in names.tokens:
            new = flat(self.origin(path, name), name)
            if new != name:
                edits.append((line, start, start + len(name.encode()), new))
        for name, alias in names.import_as:
            new = flat((path, name), name)
            if new != name:
                edits.append(_alias_edit(alias, alias.name, new))
        for alias, module, top_level in names.shared_as:
            new = flat(self.imported(module, alias.name), alias.name)
            local = alias.asname or alias.name
            if top_level and path != EXERCISE:
                # The other lines of this file use the new name directly.
                local = flat((path, local), local) if alias.asname else new
            if (new, local) != (alias.name, alias.asname or alias.name):
                edits.append(_alias_edit(alias, new, local))
        for module, name, node, _ in names.module_reads:
            new = flat(self.imported(module, name), name)
            edits.append((node.lineno, node.col_offset, node.end_col_offset, new))

        lines = list(names.lines)
        for line, start, end, new in sorted(set(edits), reverse=True):
            text = lines[line - 1]
            lines[line - 1] = text[:start] + new.encode() + text[end:]
        return b"\n".join(lines).decode()


def _is_definition(node: ast.stmt) -> bool:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))


def _alias_edit(alias: ast.alias, name: str, local: str) -> tuple[int, int, int, str]:
    text = name if name == local else f"{name} as {local}"
    return alias.lineno, alias.col_offset, alias.end_col_offset, text


def _package_of(path: str) -> str:
    return ".".join(Path(path).parent.parts)


def keep_names_apart(namespace: Namespace) -> tuple[list[tuple[str, str]], str]:
    """The helper files and the exercise, with new names where one is needed."""
    renamed = namespace.new_names()
    files = [(path, namespace.rewrite(path, renamed)) for path in namespace.order]
    return files, namespace.rewrite(EXERCISE, renamed)


# ─────────────────────────────────────────────────────────────────────
# Cell 0: pip + GPU boilerplate
# ─────────────────────────────────────────────────────────────────────


# Installed in every notebook.
BASE_PACKAGES = (
    "kailash",
    "polars",
    "plotly",
    "gdown",
    "python-dotenv",
    "nest-asyncio",
    "httpx",
)

# Imports that work on every Colab machine without installing anything.
COLAB_IMPORTS = {"IPython", "PIL", "datasets", "matplotlib", "torch", "torchvision"}

# Import name -> pip package, for imports that neither of the above provides.
# tests/test_notebook_generator.py fails when a notebook imports something that
# neither its install cell nor Colab provides; add the package here then.
IMPORT_PACKAGES = {
    "kailash_ml": "kailash-ml",
    "kailash_align": "kailash-align",
    "pact": "kailash-pact",
    "nexus": "kailash-nexus",
    "kailash_mcp": "kailash-mcp",
    "kaizen": "kailash-kaizen",
    "kaizen_agents": "kaizen-agents",
    "bertopic": "bertopic",
    "catboost": "catboost",
    "gymnasium": "gymnasium",
    "hdbscan": "hdbscan",
    "imblearn": "imbalanced-learn",
    "lime": "lime",
    "mcp": "mcp",
    "mlxtend": "mlxtend",
    "peft": "peft",
    "safetensors": "safetensors",
    "shap": "shap",
    "torch_geometric": "torch-geometric",
    "transformers": "transformers",
    "yfinance": "yfinance",
}


def _is_import_guard(node: ast.AST) -> bool:
    """True for `if TYPE_CHECKING:` and for `try:` with `except ImportError:`."""
    if isinstance(node, ast.If):
        return "TYPE_CHECKING" in ast.unparse(node.test)
    return isinstance(node, ast.Try) and any(
        h.type is not None and "ImportError" in ast.unparse(h.type) for h in node.handlers
    )


def third_party_imports(source: str, *, skip_guarded: bool = False) -> set[str]:
    """Top-level names of the packages that `source` imports, at any depth.

    `skip_guarded` leaves out imports the code can do without: type-only ones,
    and those in a `try:` that handles ImportError.
    """
    names: set[str] = set()
    to_do: list[ast.AST] = [ast.parse(_strip_magics(source))]
    while to_do:
        node = to_do.pop()
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split(".")[0])
        elif skip_guarded and _is_import_guard(node):
            to_do += node.orelse
        else:
            to_do += ast.iter_child_nodes(node)
    return names - set(sys.stdlib_module_names) - {"shared"}


def detect_packages(source: str, helper_source: str) -> list[str]:
    """Which pip packages do the exercise and its inlined helpers need?

    Everything an exercise imports is installed. The helpers are shared by many
    exercises, so their guarded imports stay optional.
    """
    names = third_party_imports(source) | third_party_imports(helper_source, skip_guarded=True)
    return [*BASE_PACKAGES, *(pkg for name, pkg in IMPORT_PACKAGES.items() if name in names)]


_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.I)


def public_settings(env_example: str) -> dict[str, str]:
    """The settings in .env.example that have a value and are no secret."""
    pairs = re.findall(r"(?m)^([A-Z][A-Z0-9_]*)=(.+)$", env_example)
    return {k: v.strip() for k, v in pairs if v.strip() and not _SECRET_NAME.search(k)}


def settings_without_default(statements: list[ast.stmt]) -> set[str]:
    """Environment variables that the code reads and has no other value for."""
    found: set[str] = set()
    to_do: list[ast.AST] = list(statements)
    while to_do:
        node = to_do.pop()
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            to_do.append(node.values[-1])  # `read or default`
            continue
        to_do += ast.iter_child_nodes(node)
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            if ast.unparse(node.value).endswith("environ"):
                found.add(ast.unparse(node.slice).strip("'"))
        elif isinstance(node, ast.Call) and ast.unparse(node.func).endswith(
            ("environ.get", "getenv")
        ):
            if len(node.args) == 1 or ast.unparse(node.args[1]) in {"''", "None"}:
                found.add(ast.unparse(node.args[0]).strip("'"))
    return found


# ─────────────────────────────────────────────────────────────────────
# Cell 0a: Ollama bootstrap (M6 only)
# ─────────────────────────────────────────────────────────────────────


def _lesson_from_path(path: Path) -> str | None:
    """Parse the ``ex_N`` lesson id from a solution path, or return None."""
    for part in path.parts:
        if re.fullmatch(r"ex_\d+", part):
            return part
    return None


# Mirrors LESSON_MODELS in shared/mlfp06/_ollama_bootstrap.py. Duplicated
# here (not imported) because this generator runs without the repo's
# .venv on its path in some CI paths, and we want the Cell 0 body to be
# deterministic text that does not require a runtime import from shared/.
_M6_LESSON_MODELS: dict[str, list[str]] = {
    "ex_1": ["llama3.2:3b"],
    "ex_2": ["qwen2.5:0.5b", "llama3.2:3b"],
    "ex_3": ["qwen2.5:0.5b", "llama3.2:3b"],
    "ex_4": ["llama3.2:3b", "nomic-embed-text"],
    "ex_5": ["llama3.2:3b"],
    "ex_6": ["llama3.2:3b"],
    "ex_7": ["llama3.2:3b"],
    "ex_8": ["llama3.2:3b"],
}


def ollama_bootstrap_cell_source(lesson_id: str) -> str:
    """Generate the Colab-only Ollama bootstrap cell for an M6 lesson.

    The cell is idempotent: re-running is free if Ollama is already
    installed and the models are already pulled. It is a no-op on local
    (where students run ``ollama serve`` in a terminal themselves).
    """
    models = _M6_LESSON_MODELS.get(lesson_id, ["llama3.2:3b"])
    models_literal = repr(models)
    return (
        "# ══════════════════════════════════════════════════════════════════\n"
        "# M6 Ollama bootstrap — local LLMs, no API keys\n"
        "# On Colab: installs + starts Ollama and pulls this lesson's models.\n"
        "# Locally: verifies the daemon is running and models are pulled.\n"
        "# ══════════════════════════════════════════════════════════════════\n"
        f"_LESSON_MODELS = {models_literal}\n"
        "import sys, os, time, shutil, subprocess\n"
        "import httpx\n"
        "\n"
        "_OLLAMA_BASE_URL = os.environ.get('OLLAMA_BASE_URL', "
        "'http://localhost:11434')\n"
        "_IN_COLAB = 'google.colab' in sys.modules\n"
        "\n"
        "def _daemon_up(timeout_s=1.0):\n"
        "    try:\n"
        "        r = httpx.get(f'{_OLLAMA_BASE_URL}/api/tags', timeout=timeout_s)\n"
        "        r.raise_for_status()\n"
        "        return r.json()\n"
        "    except Exception:\n"
        "        return None\n"
        "\n"
        "if _IN_COLAB and shutil.which('ollama') is None:\n"
        "    print('[ollama] installing binary …')\n"
        "    subprocess.run(\n"
        "        'curl -fsSL https://ollama.com/install.sh | sh',\n"
        "        shell=True, check=True,\n"
        "    )\n"
        "\n"
        "if _IN_COLAB and _daemon_up() is None:\n"
        "    print('[ollama] starting daemon …')\n"
        "    subprocess.Popen(\n"
        "        'nohup ollama serve > /tmp/ollama.log 2>&1 &',\n"
        "        shell=True,\n"
        "    )\n"
        "    deadline = time.monotonic() + 30\n"
        "    while time.monotonic() < deadline and _daemon_up() is None:\n"
        "        time.sleep(0.5)\n"
        "\n"
        "_tags = _daemon_up(timeout_s=2.0)\n"
        "if _tags is None:\n"
        "    raise RuntimeError(\n"
        "        f'Ollama daemon not reachable at {_OLLAMA_BASE_URL}. '\n"
        "        'On Colab: re-run this cell. Locally: run `ollama serve`.'\n"
        "    )\n"
        "\n"
        "_have = {m.get('name','').split(':',1)[0] for m in _tags.get('models', [])}\n"
        "for _model in _LESSON_MODELS:\n"
        "    _fam = _model.split(':', 1)[0]\n"
        "    if _fam in _have:\n"
        "        continue\n"
        "    if _IN_COLAB:\n"
        "        print(f'[ollama] pulling {_model} (one-time) …')\n"
        "        subprocess.run(['ollama', 'pull', _model], check=True)\n"
        "    else:\n"
        "        raise RuntimeError(\n"
        "            f'Model {_model!r} not pulled. Run: ollama pull {_model}'\n"
        "        )\n"
        "\n"
        "print(\n"
        "    '✓ Ollama ready at', _OLLAMA_BASE_URL,\n"
        "    '— models:', _LESSON_MODELS,\n"
        ")\n"
    )


def cell0_source(packages: list[str], settings: dict[str, str] | None = None) -> str:
    pkgs = " ".join(packages)
    setup = "".join(f"os.environ.setdefault({k!r}, {v!r})\n" for k, v in (settings or {}).items())
    if setup:
        setup = f"# Settings for this notebook. You may change them.\nimport os\n{setup}\n"
    return (
        "# ══════════════════════════════════════════════════════════════════\n"
        "# Colab setup — self-contained. No git clone, no FORK_URL, no sys.path.\n"
        "# Before running: Runtime → Change runtime type → T4 GPU (free tier)\n"
        "# ══════════════════════════════════════════════════════════════════\n"
        f"!pip install -q {pkgs}\n"
        "\n"
        "import nest_asyncio; nest_asyncio.apply()\n"
        "\n"
        f"{setup}"
        "import torch\n"
        "if torch.cuda.is_available():\n"
        "    print(f'✓ GPU available: {torch.cuda.get_device_name(0)}')\n"
        "else:\n"
        "    print('⚠ No GPU — training will be slow. Runtime → Change runtime type → T4 GPU')\n"
        "\n"
        "print('✓ Setup complete. All helpers defined in the next cell.')"
    )


# ─────────────────────────────────────────────────────────────────────
# Exercise body → cells
# ─────────────────────────────────────────────────────────────────────


def _open_triple_quote(line: str, open_quote: str | None) -> str | None:
    """Return the triple quote still open after `line`, or None.

    `open_quote` is the triple quote open before the line. Triple quotes inside
    comments or ordinary strings do not count.
    """
    i = 0
    while i < len(line):
        if open_quote:
            if line[i] == "\\":
                i += 2
            elif line.startswith(open_quote, i):
                open_quote = None
                i += 3
            else:
                i += 1
        elif line[i] == "#":
            break
        elif line.startswith(('"""', "'''"), i):
            open_quote = line[i : i + 3]
            i += 3
        elif line[i] in "\"'":
            quote, i = line[i], i + 1
            while i < len(line) and line[i] != quote:
                i += 2 if line[i] == "\\" else 1
            i += 1
        else:
            i += 1
    return open_quote


def py_to_cells(source: str) -> list[dict]:
    """Split a Python exercise file into notebook cells.

    Segmentation rules:
    - Module docstring → markdown cell (function and class docstrings, and
      multi-line string values, are code and stay in their cell)
    - `# ══════` section headers → markdown h2
    - `# ── section ──` markers → markdown h3
    - Everything else between markers → code cells
    """
    lines = source.split("\n")
    cells: list[dict] = []
    current: list[str] = []
    open_quote: str | None = None
    seen_code = False

    def flush():
        nonlocal current
        code = "\n".join(current).strip()
        if code:
            cells.append(make_code_cell(code))
        current = []

    i = 0
    while i < len(lines):
        line = lines[i]
        # The module docstring: the first statement in the file.
        opening = re.match(r"[rR]?(\"\"\"|''')", line)
        if not seen_code and opening:
            quote = opening.group(1)
            doc_lines = [line[opening.end() :]]
            while quote not in doc_lines[-1] and i + 1 < len(lines):
                i += 1
                doc_lines.append(lines[i])
            doc_lines[-1] = doc_lines[-1].split(quote)[0]
            flush()
            md = "\n".join(doc_lines).strip()
            if md:
                cells.append(make_markdown_cell(md))
            seen_code = True
            i += 1
            continue

        # Inside a multi-line string every line is code, even one that looks
        # like a section header.
        if open_quote:
            current.append(line)
            open_quote = _open_triple_quote(line, open_quote)
            i += 1
            continue

        if re.match(r"^# [═]{10,}", line):
            flush()
            j = i + 1
            title_lines: list[str] = []
            while j < len(lines) and not re.match(r"^# [═]{10,}", lines[j]):
                if lines[j].startswith("# ") and lines[j] != "#":
                    title_lines.append(lines[j][2:])
                elif lines[j] == "#":
                    title_lines.append("")
                else:
                    break
                j += 1
            if j < len(lines) and re.match(r"^# [═]{10,}", lines[j]):
                j += 1
            if title_lines:
                cells.append(make_markdown_cell("## " + "\n".join(title_lines).strip()))
            i = j
            continue

        if re.match(r"^# ── .+──", line):
            flush()
            title = line.strip("# ─").strip()
            cells.append(make_markdown_cell(f"### {title}"))
            i += 1
            continue

        if line.strip() and not line.startswith("#"):
            seen_code = True
        open_quote = _open_triple_quote(line, open_quote)
        current.append(line)
        i += 1
    flush()
    return cells


def make_code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.split("\n")],
    }


def make_markdown_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.split("\n")],
    }


def convert_asyncio(cells: list[dict]) -> list[dict]:
    """`asyncio.run(func())` → `await func()` for top-level await in Colab.

    Only one-line calls at column 0 change. Calls inside functions, and calls
    spread over several lines, keep `asyncio.run`: `await` would be a syntax
    error in a plain `def`, and Cell 0 applies nest_asyncio, so they work.
    Lines inside multi-line strings are never touched.
    """
    out: list[dict] = []
    for cell in cells:
        if cell["cell_type"] != "code":
            out.append(cell)
            continue
        open_quote: str | None = None
        lines: list[str] = []
        for line in "".join(cell["source"]).split("\n"):
            in_string = open_quote is not None
            open_quote = _open_triple_quote(line, open_quote)
            if not in_string:
                # Match dotted function names too (km.train, foo.bar.baz).
                line = re.sub(
                    r"^(\w[\w, ]*)\s*=\s*asyncio\.run\((\w+(?:\.\w+)*)\((.*?)\)\)",
                    r"\1 = await \2(\3)",
                    line,
                )
                line = re.sub(
                    r"^asyncio\.run\((\w+(?:\.\w+)*)\((.*?)\)\)",
                    r"await \1(\2)",
                    line,
                )
            lines.append(line)
        out.append({**cell, "source": [l + "\n" for l in lines]})

    # Drop `import asyncio` only when no cell still needs it.
    code = "".join("".join(c["source"]) for c in out if c["cell_type"] == "code")
    if "asyncio" not in code.replace("import asyncio", ""):
        for cell in out:
            if cell["cell_type"] == "code":
                src = re.sub(r"(?m)^import asyncio\n?", "", "".join(cell["source"]))
                cell["source"] = src.splitlines(keepends=True)
    return out


def make_notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10.0"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# ─────────────────────────────────────────────────────────────────────
# AST validation
# ─────────────────────────────────────────────────────────────────────


def _strip_magics(src: str) -> str:
    return "\n".join(
        l for l in src.splitlines() if not l.lstrip().startswith(("%", "!", "?"))
    )


def _has_scaffold_blanks(src: str) -> bool:
    """Student notebooks may have `# TODO` / `____` blanks that don't parse."""
    return "# TODO" in src or "____" in src


def validate_cells(cells: list[dict], *, path: Path, allow_blanks: bool) -> None:
    for i, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        clean = _strip_magics(src).strip()
        if not clean:
            continue
        try:
            ast.parse(clean)
        except SyntaxError as e:
            if allow_blanks and _has_scaffold_blanks(src):
                # Expected for student cells with `# TODO` placeholders
                continue
            raise SyntaxError(
                f"{path}: cell {i} failed AST parse at line {e.lineno}: {e.msg}"
            ) from e


# ─────────────────────────────────────────────────────────────────────
# Top-level build
# ─────────────────────────────────────────────────────────────────────


def build_notebook(source_py: Path, *, module: str, allow_blanks: bool) -> dict:
    raw = source_py.read_text()
    namespace = notebook_namespace(module, raw)
    files, exercise = keep_names_apart(namespace)
    cell1_body = helper_cell_source(module, files, raw)
    body = strip_copyright_header(exercise)
    body = strip_shared_imports(body)
    body = dedupe_future_imports(body)

    packages = detect_packages(raw, cell1_body)
    needed = settings_without_default(namespace.used_statements())
    example = public_settings((REPO_ROOT / ".env.example").read_text())
    settings = {name: value for name, value in example.items() if name in needed}

    cells = [make_code_cell(cell0_source(packages, settings))]

    # M6 lessons need a real LLM. Insert the Ollama bootstrap cell between
    # the pip-install cell and the inlined-helpers cell so the daemon is
    # already running by the time any helper imports kaizen_agents.
    if module == "mlfp06":
        lesson = _lesson_from_path(source_py)
        if lesson is not None:
            cells.append(make_code_cell(ollama_bootstrap_cell_source(lesson)))

    cells.append(make_code_cell(cell1_body))
    cells.extend(convert_asyncio(py_to_cells(body)))

    validate_cells(cells, path=source_py, allow_blanks=allow_blanks)
    return make_notebook(cells)


def module_for(path: Path) -> str:
    for part in path.parts:
        if re.fullmatch(r"mlfp0\d", part):
            return part
    raise ValueError(f"cannot infer module from path: {path}")


def convert_one(source_py: Path, out_ipynb: Path, *, allow_blanks: bool) -> None:
    module = module_for(source_py)
    nb = build_notebook(source_py, module=module, allow_blanks=allow_blanks)
    out_ipynb.parent.mkdir(parents=True, exist_ok=True)
    with open(out_ipynb, "w") as f:
        json.dump(nb, f, indent=1)


def convert_tree(src_root: Path, out_root: Path, *, allow_blanks: bool) -> int:
    n = 0
    for py in sorted(src_root.rglob("*.py")):
        if py.name == "__init__.py":
            continue
        rel = py.relative_to(src_root).with_suffix(".ipynb")
        convert_one(py, out_root / rel, allow_blanks=allow_blanks)
        n += 1
    return n


# ─────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", nargs="?", help="Single .py file to convert")
    ap.add_argument("--out", help="Output .ipynb path (with --file)")
    ap.add_argument("--solutions", help="Solutions directory root (batch mode)")
    ap.add_argument("--local", help="Local/student directory root (batch mode)")
    ap.add_argument("--out-solutions", help="Output dir for solution notebooks")
    ap.add_argument("--out-students", help="Output dir for student notebooks")
    args = ap.parse_args()

    if args.file:
        convert_one(
            Path(args.file),
            Path(args.out) if args.out else Path(args.file).with_suffix(".ipynb"),
            allow_blanks=False,
        )
        print(f"✓ {args.file} → {args.out}")
        return

    if args.solutions and args.out_solutions:
        n = convert_tree(
            Path(args.solutions), Path(args.out_solutions), allow_blanks=False
        )
        print(f"✓ solutions: {n} notebooks → {args.out_solutions}")

    if args.local and args.out_students:
        n = convert_tree(Path(args.local), Path(args.out_students), allow_blanks=True)
        print(f"✓ students:  {n} notebooks → {args.out_students}")

    if not any([args.file, args.solutions, args.local]):
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
