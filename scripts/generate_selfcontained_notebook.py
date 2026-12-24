#!/usr/bin/env python3
# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Generate self-contained Colab notebooks from exercise .py files.

A self-contained notebook carries the `shared/` files its exercise needs and
saves them next to itself, so students can open it in Colab and run it
without git-cloning the course repo.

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
- Cell 0 = pip install + nest_asyncio + GPU check (no git clone). The
  Kailash packages get their versions from `uv.lock`: run this script again
  after you change that file.
- Next cell = the helper files. It saves exact copies of the `shared/` files
  the exercise needs, and makes sure Python imports those. (Module 6 has the
  Ollama setup cell before it.)
- Remaining cells = the exercise, with the same `from shared...` imports as
  its script.

Every emitted code cell is `ast.parse`d (after stripping IPython magics
and known `# TODO` / `____` scaffold lines) before the notebook is
written to disk. A SyntaxError aborts the generation with a pointer to
the offending cell.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import tomllib
from functools import lru_cache
from importlib.util import resolve_name
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent


# ─────────────────────────────────────────────────────────────────────
# Helper files
# ─────────────────────────────────────────────────────────────────────


def strip_copyright_header(source: str) -> str:
    """Remove the `# Copyright ... / # SPDX-License-Identifier: ...` prefix."""
    lines = source.split("\n")
    i = 0
    while i < len(lines) and (
        lines[i].startswith("# Copyright") or lines[i].startswith("# SPDX")
    ):
        i += 1
    return "\n".join(lines[i:])


_parse = lru_cache(maxsize=None)(ast.parse)


def imported_modules(source: str, package: str = "") -> set[str]:
    """Every dotted name that `source` may import, at any depth.

    `from a.b import c` gives `a.b` and `a.b.c`, because `c` can be a module.
    """
    names: set[str] = set()
    for node in ast.walk(_parse(source)):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package or None)
            names |= {module, *(f"{module}.{alias.name}" for alias in node.names)}
    return names


def shared_files(exercise_source: str) -> dict[str, str]:
    """The `shared/` files that the exercise needs: path -> text.

    Follows imports as Python does: importing `shared.mlfp05.ex_1` also runs
    `shared/__init__.py` and `shared/mlfp05/__init__.py`.
    """
    files: dict[str, str] = {}
    to_do = imported_modules(exercise_source)
    while to_do:
        parts = to_do.pop().split(".")
        if parts[0] != "shared":
            continue
        for end in range(1, len(parts) + 1):
            module = Path(*parts[:end])
            for path in (module / "__init__.py", module.with_suffix(".py")):
                if path.as_posix() not in files and (REPO_ROOT / path).is_file():
                    text = (REPO_ROOT / path).read_text(encoding="utf-8")
                    files[path.as_posix()] = text
                    to_do |= imported_modules(text, ".".join(path.parent.parts))
    return dict(sorted(files.items()))


_HELPER_CELL = """\
# @title Helper files: run this cell. You do not need to read it.
# It saves the course's helper files in a folder named `shared`, next to this
# notebook. The exercise imports from them. If you change a file, change it
# here, run this cell again, and then run the exercise from its first cell.
import importlib
import sys
from pathlib import Path


def save_helper_files(files):
    if Path("modules/mlfp01").is_dir() and Path("shared").is_dir():
        print("✓ This is the course folder: using the helper files it already has")
    else:
        for name, text in files.items():
            path = Path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\\n")
        print(f"✓ Saved {len(files)} helper files in {Path('shared').resolve()}")
    # Use these files, not a copy loaded earlier or another package named `shared`.
    for name in list(sys.modules):
        if name.split(".")[0] == "shared":
            del sys.modules[name]
    sys.path.insert(0, str(Path.cwd()))
    importlib.invalidate_caches()


save_helper_files({
%s
})"""


def helper_cell_source(files: dict[str, str]) -> str:
    """The cell that saves `files` and makes Python import them."""
    for path, text in files.items():
        if "'''" in text or not text.endswith("\n"):
            raise ValueError(f"{path}: use \"\"\" instead of ''', and end the last line")
    entries = [f"\"{path}\": r'''{text}'''," for path, text in files.items()]
    return _HELPER_CELL % "\n\n".join(entries)


def make_helper_cell(files: dict[str, str]) -> dict:
    """The helper cell, folded in Colab (`cellView`) and in Jupyter."""
    cell = make_code_cell(helper_cell_source(files))
    cell["metadata"] = {"cellView": "form", "jupyter": {"source_hidden": True}}
    return cell


# ─────────────────────────────────────────────────────────────────────
# Cell 0: pip + GPU boilerplate
# ─────────────────────────────────────────────────────────────────────


# Installed in every notebook.
BASE_PACKAGES = (
    "kailash",
    "polars",
    "plotly",
    "python-dotenv",
    "nest-asyncio",
    "httpx",
)

# Imports that every notebook program has without installing anything.
COLAB_IMPORTS = {"IPython"}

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
    "datasets": "datasets",
    "gymnasium": "gymnasium",
    "hdbscan": "hdbscan",
    "imblearn": "imbalanced-learn",
    "lime": "lime",
    "matplotlib": "matplotlib",
    "mcp": "mcp",
    "mlxtend": "mlxtend",
    "peft": "peft",
    "safetensors": "safetensors",
    "shap": "shap",
    "torch_geometric": "torch-geometric",
    "torchvision": "torchvision",
    "transformers": "transformers",
    "yfinance": "yfinance",
}

# Classes and functions that need one more package, but only ask for it once they
# run. The first two are from Kailash; load_hf is in shared/data_loader.py.
ENGINE_PACKAGES = {"HyperparameterSearch": "optuna", "BaseAgent": "ollama", "load_hf": "datasets"}


def _is_import_guard(node: ast.AST) -> bool:
    """True for `if TYPE_CHECKING:`, `try:` with `except ImportError:`, and a
    function in ENGINE_PACKAGES, whose package is only installed if it is used."""
    if isinstance(node, ast.FunctionDef):
        return node.name in ENGINE_PACKAGES
    if isinstance(node, ast.If):
        return "TYPE_CHECKING" in ast.unparse(node.test)
    return isinstance(node, ast.Try) and any(
        h.type is not None and "ImportError" in ast.unparse(h.type) for h in node.handlers
    )


def third_party_imports(source: str, *, skip_guarded: bool = False) -> set[str]:
    """Top-level names of the packages that `source` imports, at any depth.

    `skip_guarded` leaves out imports the code can do without: see
    `_is_import_guard`.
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
            to_do += getattr(node, "orelse", [])
        else:
            to_do += ast.iter_child_nodes(node)
    return names - set(sys.stdlib_module_names) - {"shared"}


@lru_cache(maxsize=None)
def locked_packages() -> dict[str, dict]:
    """The packages that notebooks install in their uv.lock version, by name.

    These are the Kailash packages, and `mcp`: version 2 has no FastMCP, and
    without it the server of kailash-mcp 0.2.15 cannot run (exercise 6.4 of
    module 6). Every other package may be the newest one, or the one Colab has.
    """
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    return {
        package["name"]: package
        for package in lock["package"]
        if package["name"].startswith(("kailash", "kaizen")) or package["name"] == "mcp"
    }


def pin_versions(packages: list[str]) -> list[str]:
    """Fix the version of every package in `locked_packages` that the install brings in.

    The lessons are checked with those versions. Without a version pip installs
    the newest one, also for a package that only another package needs.
    """
    locked = locked_packages()
    found: list[str] = []
    to_do = list(packages)
    while to_do:
        name = to_do.pop(0)
        if name in locked and name not in found:
            found.append(name)
            to_do += [needed["name"] for needed in locked[name]["dependencies"]]
    pins = [f"{name}=={locked[name]['version']}" for name in found]
    return pins + [name for name in packages if name not in locked]


def detect_packages(source: str, helpers: list[str]) -> list[str]:
    """Which pip packages do the exercise and its helper files need?

    Everything an exercise imports is installed. The helpers are shared by many
    exercises, so their guarded imports stay optional.
    """
    names = third_party_imports(source)
    for text in helpers:
        names |= third_party_imports(text, skip_guarded=True)
    used = set().union(*(_names_in(_parse(text)) for text in [source, *helpers]))
    wanted = [pkg for name, pkg in IMPORT_PACKAGES.items() if name in names]
    wanted += [pkg for name, pkg in ENGINE_PACKAGES.items() if name in used]
    return pin_versions([*BASE_PACKAGES, *wanted])


_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.I)


def public_settings(env_example: str) -> dict[str, str]:
    """The settings in .env.example that have a value and are no secret."""
    pairs = re.findall(r"(?m)^([A-Z][A-Z0-9_]*)=(.+)$", env_example)
    return {k: v.strip() for k, v in pairs if v.strip() and not _SECRET_NAME.search(k)}


@lru_cache(maxsize=None)
def _names_in(node: ast.AST) -> set[str]:
    """Every name, attribute and imported name that the code mentions."""
    parts = list(ast.walk(node))
    return (
        {n.id for n in parts if isinstance(n, ast.Name)}
        | {n.attr for n in parts if isinstance(n, ast.Attribute)}
        | {n.name for n in parts if isinstance(n, ast.alias)}
    )


def reachable_code(source: str, helpers: list[str]) -> list[ast.AST]:
    """The exercise, and the helper code it can run, judged by names alone.

    A helper function or class counts once reachable code mentions its name.
    """
    used: list[ast.AST] = []
    found: list[ast.AST] = [_parse(source)]
    rest: list[ast.AST] = [node for text in helpers for node in _parse(text).body]
    names: set[str | None] = {None}  # statements without a name always run
    while found:
        used += found
        names = names.union(*map(_names_in, found))
        found = [node for node in rest if getattr(node, "name", None) in names]
        rest = [node for node in rest if getattr(node, "name", None) not in names]
    return used


def settings_without_default(statements: list[ast.AST]) -> set[str]:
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
        "    if shutil.which('zstd') is None:  # the installer unpacks with it\n"
        "        subprocess.run(['apt-get', 'update', '-qq'], check=True)\n"
        "        subprocess.run(['apt-get', 'install', '-y', '-qq', 'zstd'], check=True)\n"
        "    _script = '/tmp/ollama_install.sh'\n"
        "    _url = 'https://ollama.com/install.sh'\n"
        "    subprocess.run(['curl', '-fsSL', '-o', _script, _url], check=True)\n"
        "    subprocess.run(['sh', _script], check=True)\n"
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
        "_tags = _daemon_up(timeout_s=10.0)\n"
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
        "# Colab setup — self-contained. No git clone needed.\n"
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
        "print('✓ Setup complete.')"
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
    files = shared_files(raw)
    helpers = list(files.values())

    packages = detect_packages(raw, helpers)
    needed = settings_without_default(reachable_code(raw, helpers))
    example = public_settings((REPO_ROOT / ".env.example").read_text())
    settings = {name: value for name, value in example.items() if name in needed}

    cells = [make_code_cell(cell0_source(packages, settings))]

    # M6 lessons need a real LLM. Insert the Ollama bootstrap cell between
    # the pip-install cell and the helper cell so the daemon is already
    # running by the time any helper imports kaizen_agents.
    if module == "mlfp06":
        lesson = _lesson_from_path(source_py)
        if lesson is not None:
            cells.append(make_code_cell(ollama_bootstrap_cell_source(lesson)))

    if files:
        cells.append(make_helper_cell(files))
    cells.extend(convert_asyncio(py_to_cells(strip_copyright_header(raw))))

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
