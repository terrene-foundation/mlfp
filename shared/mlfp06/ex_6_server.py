# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
Run the MCP server of MLFP06 Exercise 6.4 from a notebook.

The MCP client starts the server as a separate program, so the server has to
be a file. A script is one already; a notebook is not. ``save_server_script``
writes the parts of the notebook that the server needs to a file, and checks
that the file starts. ``NotebookMCPClient`` is an MCPClient that keeps the
server's messages in a log file.
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from kailash_mcp import MCPClient

_HELPER_CELL = "# MLFP inlined helpers"  # the notebook's second line of helpers

_KEY_NAME = re.compile(
    r"(api|access|secret|private|auth)_?key|secret|password|credential|(^|_)token$", re.I
)
_KEY_VALUE = re.compile(r"^(sk-|hf_|gh[pousr]_|github_pat_|AKIA|AIza)\w")

_FUTURE = "from __future__ import annotations"  # must be the file's first line of code
_SERVER_FILE = '''\
"""MCP server written by the Exercise 6.4 notebook. Do not edit: run Task 3 again."""
{future}

import sys

protocol_stdout, sys.stdout = sys.stdout, sys.stderr  # stdout is for MCP only

{code}

sys.stdout = protocol_stdout
if "--check" not in sys.argv:
    mcp_server.run()
'''


def _names(node: ast.AST, context: type[ast.expr_context]) -> set[str]:
    return {
        n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, context)
    }


def _inner_names(statement: ast.stmt) -> set[str]:
    """Names that exist only inside a function or a comprehension."""
    inner: set[str] = set()
    for node in ast.walk(statement):
        if isinstance(node, ast.comprehension):
            inner |= _names(node.target, ast.Store)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            inner |= {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)}
            inner |= _names(node, ast.Store)
    return inner


def _defines(statement: ast.stmt) -> set[str]:
    """Names that a top-level statement defines for later cells."""
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {statement.name}
    names = _names(statement, ast.Store) - _inner_names(statement)
    for node in ast.walk(statement):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {a.asname or a.name.split(".")[0] for a in node.names}
    return names


def _uses(statement: ast.stmt) -> set[str]:
    """Names from other cells or from Python itself that a statement uses."""
    return _names(statement, ast.Load) - _inner_names(statement)


def _is_tool(statement: ast.stmt) -> bool:
    """True for a function registered with @mcp_server.tool()."""
    return isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
        "mcp_server" in {n.id for n in ast.walk(d) if isinstance(n, ast.Name)}
        for d in statement.decorator_list
    )


def _sets_a_key(tree: ast.AST) -> bool:
    """True if the code holds a password or an API key as text."""
    pairs: list[tuple[Any, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            pairs += [(target, node.value) for target in node.targets]
        elif isinstance(node, ast.AnnAssign):
            pairs.append((node.target, node.value))
        elif isinstance(node, ast.keyword):
            pairs.append((node.arg, node.value))
        elif isinstance(node, ast.Dict):
            pairs += zip(node.keys, node.values)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _KEY_VALUE.match(node.value):
                return True
    for target, value in pairs:
        if isinstance(target, ast.Subscript):
            target = target.slice
        name = target if isinstance(target, str) else ""
        for field in ("id", "attr", "value"):  # x = ..., a.x = ..., {"x": ...}
            name = name or str(getattr(target, field, ""))
        is_text = isinstance(value, ast.JoinedStr) or (
            isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value
        )
        if is_text and _KEY_NAME.search(name):
            return True
    return False


def server_code(cells: list[str]) -> str:
    """Pick what the server needs out of the notebook cells that were run.

    That is the helper cell, the last ``mcp_server`` and the tools registered
    on it, and every import, function and value those use. Anything else, such
    as prints, tests and experiments, is left out.
    """
    helpers = ""
    statements: list[ast.stmt] = []
    for cell in cells:
        try:
            tree = ast.parse(cell)
        except SyntaxError:
            continue  # it did not run in the notebook either
        if _HELPER_CELL in cell:
            helpers = cell
        else:
            statements += tree.body

    servers = [i for i, s in enumerate(statements) if "mcp_server" in _defines(s)]
    if not servers:
        raise RuntimeError("No mcp_server found. Run the cells of Task 2 first.")
    tools = {s.name: i for i, s in enumerate(statements) if i > servers[-1] and _is_tool(s)}

    needed: set[int] = set()
    to_do = [servers[-1], *tools.values()]
    while to_do:
        i = to_do.pop()
        if i in needed:
            continue
        needed.add(i)
        for name in _uses(statements[i]) - {"mcp_server"}:
            found = [j for j, s in enumerate(statements) if j != i and name in _defines(s)]
            before = [j for j in found if j < i]
            # The value it was run with, and the newest one if that came later.
            to_do += {before[-1] if before else found[-1], found[-1]} if found else ()

    picked = [statements[i] for i in sorted(needed)]
    for part in [ast.parse(helpers), *picked]:
        if _sets_a_key(part):
            raise RuntimeError(
                "The server needs a cell that contains a password or an API key, and "
                "keys must not be written to a file. Put the key in your .env file, "
                "read it with os.environ, run that cell again, then run Task 3 again."
            )
    code = "\n\n".join([helpers, *(ast.unparse(s) for s in picked)])
    # The file has this line once, at the top, where Python requires it.
    return re.sub(rf"(?m)^{_FUTURE}\n", "", code)


def save_server_script(notebook: dict[str, Any], path: Path) -> Path:
    """Save the notebook's MCP server to ``path`` and check that it starts.

    ``notebook`` is the notebook's ``globals()``; Jupyter and Colab keep the
    code of every cell that was run in its ``In`` list.
    """
    program = _SERVER_FILE.format(future=_FUTURE, code=server_code(notebook["In"]))
    path.write_text(program, encoding="utf-8")
    print(f"Saved your server (its imports, helpers, data loading and tools) to {path}")
    check = subprocess.run(
        [sys.executable, str(path), "--check"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if check.returncode != 0:
        last_lines = "\n".join(check.stderr.strip().splitlines()[-15:])
        raise RuntimeError(f"The MCP server in {path} did not start:\n{last_lines}")
    return path


@contextmanager
def _server_messages_to(log: Path) -> Iterator[None]:
    """While this is active, servers that start write their messages to ``log``.

    The MCP client hands its own sys.stderr to the server process. In a
    notebook the student cannot see that output, and some notebooks replace
    sys.stderr with an object that no other program can write to.
    """
    from mcp.client.stdio import stdio_client

    original = stdio_client.__wrapped__.__defaults__
    with log.open("a", encoding="utf-8") as file:
        stdio_client.__wrapped__.__defaults__ = tuple(
            file if hasattr(default, "write") else default for default in original
        )
        try:
            yield
        finally:
            stdio_client.__wrapped__.__defaults__ = original


class NotebookMCPClient(MCPClient):
    """An MCPClient for notebooks: the server's messages go to a log file."""

    def __init__(self, log: Path) -> None:
        super().__init__()
        self.log = log
        log.write_text("")

    async def discover_tools(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        with _server_messages_to(self.log):
            return await super().discover_tools(*args, **kwargs)

    async def call_tool(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        with _server_messages_to(self.log):
            return await super().call_tool(*args, **kwargs)
