#!/usr/bin/env python3
# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Update the install cell and the inlined harness of a module's quiz notebooks.

The quiz notebooks (``modules/mlfpNN/quiz/mlfpNN_quiz{,_solutions}.ipynb``)
are self-contained for Colab: Cell 1 carries the module's ``quiz_harness.py``
inline. ``generate_selfcontained_notebook.py`` only covers exercises, so
without this script the inlined copy drifts from the source harness — the
M5 quiz shipped a pre-kailash-ml course-local DLDiagnostics for that reason.

Two things are rewritten: the ``!pip install`` line of Cell 0, which gets the
same packages and versions as an exercise notebook with these imports, and
Cell 1 (its stale outputs are cleared). The other cells are hand-authored and
left untouched.

Usage:
    .venv/bin/python scripts/sync_quiz_notebooks.py modules/mlfp05/quiz
    .venv/bin/python scripts/sync_quiz_notebooks.py modules/mlfp05/quiz --check
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from generate_selfcontained_notebook import (  # noqa: E402
    detect_packages,
    make_code_cell,
    strip_copyright_header,
)

_FUTURE = re.compile(r"^\s*from\s+__future__\s+import\s+annotations\s*$")
_CELL1_MARKER = "# ── quiz_harness.py ──"
_INSTALL_LINE = re.compile(r"(?m)^!pip install .*$")


def build_cell1_source(harness: Path) -> str:
    body = strip_copyright_header(harness.read_text())
    body = "\n".join(line for line in body.split("\n") if not _FUTURE.match(line))
    source = f"from __future__ import annotations\n\n{_CELL1_MARKER}\n{body.strip()}\n"
    ast.parse(source)  # fail loudly before touching any notebook
    return source


def sync(quiz_dir: Path, *, check: bool) -> int:
    harness = quiz_dir / "quiz_harness.py"
    if not harness.exists():
        print(f"✗ {harness} not found", file=sys.stderr)
        return 1
    expected = make_code_cell(build_cell1_source(harness))
    install = f"!pip install -q {' '.join(detect_packages(harness.read_text(), []))}"
    notebooks = sorted(quiz_dir.glob("*_quiz*.ipynb"))
    if not notebooks:
        print(f"✗ no *_quiz*.ipynb under {quiz_dir}", file=sys.stderr)
        return 1

    drifted = 0
    for path in notebooks:
        nb = json.loads(path.read_text())
        cell0, cell1 = nb["cells"][:2]
        setup, found = _INSTALL_LINE.subn(install, "".join(cell0["source"]))
        if found != 1:
            print(f"✗ {path}: Cell 0 needs exactly one !pip install line", file=sys.stderr)
            return 1
        if _CELL1_MARKER not in "".join(cell1["source"]):
            print(f"✗ {path}: Cell 1 is not the inlined harness cell", file=sys.stderr)
            return 1
        if cell1["source"] == expected["source"] and "".join(cell0["source"]) == setup:
            print(f"✓ {path} — in sync")
            continue
        drifted += 1
        if check:
            print(f"✗ {path} — Cell 0 or 1 drifted from {harness.name} or uv.lock")
            continue
        cell0["source"] = setup.splitlines(keepends=True)
        nb["cells"][1] = expected
        # Match the existing on-disk format so the diff is Cells 0 and 1 only.
        path.write_text(json.dumps(nb, indent=1))
        print(f"↻ {path} — Cells 0 and 1 updated")
    return 1 if (check and drifted) else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("quiz_dir", type=Path, help="e.g. modules/mlfp05/quiz")
    ap.add_argument("--check", action="store_true", help="report drift, write nothing")
    args = ap.parse_args()
    sys.exit(sync(args.quiz_dir, check=args.check))


if __name__ == "__main__":
    main()
