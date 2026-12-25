# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""The student repository must never get answers, and the build script must
never delete anything outside its target."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "build-student-repo.sh"
SHIPPED = [
    "modules/mlfp05/local/ex_1.py",
    "modules/mlfp05/colab-selfcontained/ex_1.ipynb",
    "modules/mlfp05/readings/deck.pdf",
    "modules/mlfp05/quiz/README.md",
    "modules/mlfp05/quiz/mlfp05_quiz.ipynb",
    "modules/mlfp05/assessment/README.md",
    "modules/mlfp05/assessment/a/problem.md",
]
WITHHELD = [
    "modules/mlfp05/quiz/INSTRUCTOR.md",
    "modules/mlfp05/quiz/mlfp05_quiz_solutions.ipynb",
    "modules/mlfp05/assessment/INSTRUCTOR.md",
    "modules/mlfp05/assessment/grading_harness.py",
    "modules/mlfp05/assessment/a/solution.py",
    "modules/mlfp05/assessment/a/grader.py",
    "modules/mlfp05/assessment/a/_data.py",
]

pytestmark = pytest.mark.skipif(shutil.which("rsync") is None, reason="needs rsync")


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """A small course repository with files to ship and files to withhold."""
    root = tmp_path / "source"
    for name in [*SHIPPED, *WITHHELD, "data/a.csv", "shared/a.py"]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x")
    (root / "pyproject.toml").write_text('[project]\nname = "mlfp"\n')
    (root / "scripts").mkdir()
    shutil.copy(SCRIPT, root / "scripts")
    return root


def build(source: Path, *args: str, cwd: Path | None = None, **env: str) -> int:
    command = ["bash", str(source / "scripts" / SCRIPT.name), *args]
    return subprocess.run(command, cwd=cwd, env={**os.environ, **env}).returncode


def check(target: Path) -> None:
    assert [n for n in SHIPPED if not (target / n).is_file()] == []
    assert [n for n in WITHHELD if (target / n).exists()] == []


def test_build_ships_no_answers_and_keeps_a_target_below_dot_claude(
    source: Path, tmp_path: Path
) -> None:
    target = tmp_path / ".claude" / "student"
    assert build(source, str(target)) == 0
    check(target)


def test_sync_removes_answers_from_an_older_build(source: Path, tmp_path: Path) -> None:
    target = tmp_path / "student"
    assert build(source, str(target)) == 0
    for name in WITHHELD:
        (target / name).write_text("old answer")
    assert build(source, "--sync", str(target)) == 0
    check(target)


def test_sync_refuses_a_folder_that_is_not_a_student_repository(
    source: Path, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text("keep")
    assert build(source, "--sync", str(tmp_path)) != 0
    assert build(source, "--sync", str(source)) != 0
    assert (tmp_path / ".env").exists()
    assert (source / WITHHELD[0]).exists()


def test_cdpath_does_not_change_the_target(source: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    (other / "student").mkdir(parents=True)
    (other / "student" / ".env").write_text("keep")
    work = tmp_path / "work"
    work.mkdir()
    assert build(source, "student", cwd=work, CDPATH=str(other)) == 0
    check(work / "student")
    assert (other / "student" / ".env").exists()


@pytest.mark.parametrize("name", [*WITHHELD, "scripts/generate_datasets.py"])
def test_git_does_not_publish_an_answer_file(name: str, tmp_path: Path) -> None:
    """Instructors copy the answers into the course; `git add` must skip them."""
    shutil.copy(SCRIPT.parent.parent / ".gitignore", tmp_path)
    (tmp_path / name).parent.mkdir(parents=True)
    (tmp_path / name).write_text("x")
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    subprocess.run(["git", "-C", tmp_path, "add", "-A"], check=True)
    listed = subprocess.run(
        ["git", "-C", tmp_path, "ls-files"], check=True, capture_output=True, text=True
    ).stdout.split()
    assert listed == [".gitignore"]
