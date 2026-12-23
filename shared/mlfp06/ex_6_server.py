# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
Run the MCP server of MLFP06 Exercise 6.4 from a notebook.

The MCP client starts the server as a separate program, so the server has to
be a file. A script is one already; a notebook is not. ``save_server_script``
writes the cells the student has run to a file that builds the same server
and then serves it over stdio.
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path
from typing import Any

# Cells that install packages, or that define or use SERVER_CONFIG.
_LEFT_OUT = re.compile(r"(?m)^get_ipython[(]|^SERVER_CONFIG\b|[(]SERVER_CONFIG\b")

_REPLAY = '''\
"""The cells of the Exercise 6.4 notebook, run again as an MCP server."""
import sys
import traceback

protocol_stdout, sys.stdout = sys.stdout, sys.stderr  # stdout is for MCP only
sys.argv = sys.argv[:1]
CELLS = {cells!r}
for number, cell in enumerate(CELLS, start=1):
    try:
        exec(compile(cell, f"<cell {{number}}>", "exec"), globals())
    except Exception:  # it failed in the notebook too, before it was corrected
        traceback.print_exc()
sys.stdout = protocol_stdout
mcp_server.run()
'''


def save_server_script(notebook: dict[str, Any], path: Path) -> Path:
    """Write the cells run so far to ``path`` as a server program.

    ``notebook`` is the notebook's ``globals()``; Jupyter and Colab keep the
    code of every cell that was run in its ``In`` list. Cells that install
    packages or that talk to the server (they use SERVER_CONFIG) are left out.
    """
    cells = [c for c in notebook["In"] if c.strip() and not _LEFT_OUT.search(c)]
    path.write_text(_REPLAY.format(cells=cells), encoding="utf-8")
    _give_server_a_real_stderr(path.with_suffix(".log"))
    return path


def _give_server_a_real_stderr(log: Path) -> None:
    """Send the server's messages to ``log`` if the notebook has no real stderr.

    The MCP client hands its own sys.stderr to the server process. Some
    notebooks replace sys.stderr with an object no other program can write to.
    """
    try:
        sys.stderr.fileno()
    except (AttributeError, io.UnsupportedOperation):
        from mcp.client.stdio import stdio_client

        stdio_client.__wrapped__.__defaults__ = (log.open("w", encoding="utf-8"),)
