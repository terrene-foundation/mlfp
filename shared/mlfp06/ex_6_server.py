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
import symtable
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from kailash_mcp import MCPClient

_KEY_NAME = re.compile(
    r"(api|access|secret|private|auth)_?key|secret|password|credential|(^|_)token$", re.I
)
_KEY_VALUE = re.compile(r"^(sk-|hf_|gh[pousr]_|github_pat_|AKIA|AIza)\w")

_SERVER_FILE = """\
# MCP server written by the Exercise 6.4 notebook. Do not edit: run Task 3 again.
from __future__ import annotations

import sys

sys.path.insert(0, {folder!r})  # the notebook's folder, for `shared`
protocol_stdout, sys.stdout = sys.stdout, sys.stderr  # stdout is for MCP only

{code}

sys.stdout = protocol_stdout
if "--check" not in sys.argv:
    mcp_server.run()
"""


class _OwnScope(ast.NodeTransformer):
    """Turn list, set and dict comprehensions into generator expressions.

    Python lists the loop variable of a comprehension among the names of the
    module; that of a generator expression stays inside it.
    """

    def visit_ListComp(self, node: ast.ListComp | ast.SetComp) -> ast.AST:
        self.generic_visit(node)
        return ast.GeneratorExp(node.elt, node.generators)

    visit_SetComp = visit_ListComp

    def visit_DictComp(self, node: ast.DictComp) -> ast.AST:
        self.generic_visit(node)
        pair = ast.Tuple([node.key, node.value], ast.Load())
        return ast.GeneratorExp(pair, node.generators)


def _names(statement: ast.stmt) -> tuple[set[str], set[str]]:
    """The names a top-level statement defines, and those it uses from elsewhere."""
    tree = _OwnScope().visit(ast.parse(ast.unparse(statement)))
    try:
        table = symtable.symtable(ast.unparse(tree), "<cell>", "exec")
    except SyntaxError:  # Python refused to run it, for example `nonlocal x` in a cell
        return set(), set()
    defines = {s.get_name() for s in table.get_symbols() if s.is_assigned() or s.is_imported()}
    uses: set[str] = set()
    scopes = [table]
    while scopes:
        scope = scopes.pop()
        scopes += scope.get_children()
        uses |= {
            s.get_name()
            for s in scope.get_symbols()
            if s.is_referenced() and (scope is table or s.is_global())
        }
    if isinstance(statement, (ast.For, ast.AsyncFor)):  # the loop sets its own variable
        targets = {n.id for n in ast.walk(statement.target) if isinstance(n, ast.Name)}
        uses -= targets - {n.id for n in ast.walk(statement.iter) if isinstance(n, ast.Name)}
    return defines, uses


def _is_tool(statement: ast.stmt) -> bool:
    """True for a function registered with @mcp_server.tool()."""
    decorators = getattr(statement, "decorator_list", [])
    return any("mcp_server" in ast.unparse(d) for d in decorators)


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

    That is the last ``mcp_server`` and the tools registered on it, and every
    import, function and value those use. Anything else, such as prints, tests
    and experiments, is left out.
    """
    statements: list[ast.stmt] = []
    for cell in cells:
        try:
            statements += ast.parse(cell).body
        except SyntaxError:
            continue  # it did not run in the notebook either
    # The server file has `from __future__ import annotations` as its first line.
    statements = [s for s in statements if getattr(s, "module", None) != "__future__"]
    names = [_names(s) for s in statements]

    servers = [i for i, (defines, _) in enumerate(names) if "mcp_server" in defines]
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
        for name in names[i][1] - {"mcp_server"}:
            found = [j for j, (defines, _) in enumerate(names) if j != i and name in defines]
            before = [j for j in found if j < i]
            # The value it was run with, and the newest one if that came later.
            to_do += {before[-1] if before else found[-1], found[-1]} if found else ()

    if any("SERVER_CONFIG" in defines | uses for defines, uses in (names[i] for i in needed)):
        raise RuntimeError(
            "Your server code uses a name that a later task sets while it talks to the "
            "server, so the server would start itself. Give that name in your Task 2 "
            "cells a different spelling, run them again, then run Task 3 again."
        )
    picked = [statements[i] for i in sorted(needed)]
    if any(map(_sets_a_key, picked)):
        raise RuntimeError(
            "The server needs a cell that contains a password or an API key, and "
            "keys must not be written to a file. Put the key in your .env file, "
            "read it with os.environ, run that cell again, then run Task 3 again."
        )
    return "\n\n".join(map(ast.unparse, picked))


def save_server_script(notebook: dict[str, Any], path: Path) -> Path:
    """Save the notebook's MCP server to ``path`` and check that it starts.

    ``notebook`` is the notebook's ``globals()``; Jupyter and Colab keep the
    code of every cell that was run in its ``In`` list.
    """
    code = server_code(notebook["In"])
    program = _SERVER_FILE.format(folder=str(Path.cwd()), code=code)
    path.write_text(program, encoding="utf-8")
    print(f"Saved your server (its imports, data loading and tools) to {path}")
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
