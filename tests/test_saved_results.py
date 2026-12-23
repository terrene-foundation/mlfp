# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Regression tests: an exercise works when no earlier exercise has run.

Each Colab notebook starts on an empty machine, so a result that another
exercise saves is not there. The shared code then recreates it. These tests
run the exercise that normally saves the result and the shared recipe on the
same small data set, and require identical output, so the two cannot drift.
"""

from __future__ import annotations

import asyncio
import json
import os
import pickle
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLBACKEND", "Agg")


def run_solution(relative: str, until: str) -> dict:
    """Run a solution file up to the line that starts with ``until``."""
    source = (REPO / "modules" / relative).read_text()
    head, found, _ = source.partition(f"\n{until}")
    assert found, f"{relative} has no line that starts with {until!r}"
    scope: dict = {"__name__": "exercise"}
    exec(compile(head, relative, "exec"), scope)
    return scope


def credit_like(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, 5)).round(2)
    p = 1 / (1 + np.exp(-(2.5 * X[:, 0] + 1.5 * X[:, 1] - 2.5)))
    return X, (rng.rand(n) < p).astype(int)


@pytest.fixture()
def lightgbm() -> None:
    """Skip only on a Mac without libomp, which LightGBM needs from Homebrew."""
    try:
        import lightgbm  # noqa: F401
    except OSError as exc:
        if sys.platform == "darwin" and "libomp" in str(exc):
            pytest.skip("LightGBM needs libomp on this Mac: brew install libomp")
        raise


# ── Exercise 3.5: saved strategy probabilities ──────────────────────────


@pytest.fixture()
def ex_5(lightgbm, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    from shared.mlfp03 import ex_5, ex_5_recipes  # noqa: F401 — adds recipes

    X_train, y_train = credit_like(900, seed=1)
    X_test, y_test = credit_like(200, seed=2)
    splits = (X_train, y_train, X_test, y_test, float(y_train.mean()))
    monkeypatch.setattr(ex_5, "load_credit_splits", lambda: splits)
    monkeypatch.setattr(ex_5, "PROBA_STORE", tmp_path / "exercise.parquet")
    return ex_5


def test_recipes_equal_what_the_exercises_save(
    ex_5, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name, until in [
        ("01_metrics_and_baseline", "# ── Checkpoint 1"),
        ("02_sampling_strategies", "# ── Checkpoint 2"),
        ("03_loss_functions", "# ── Checkpoint 3"),
        ("05_calibration", "# ── Checkpoint 5"),
    ]:
        run_solution(f"mlfp03/solutions/ex_5/{name}.py", until)
    assert set(ex_5.list_saved_strategies()) == set(ex_5.RECIPES)
    saved = {name: ex_5.load_strategy_proba(name) for name in ex_5.RECIPES}

    monkeypatch.setattr(ex_5, "PROBA_STORE", tmp_path / "recreated.parquet")
    for name, expected in saved.items():
        np.testing.assert_array_equal(ex_5.load_strategy_proba(name), expected, name)
    assert len({v.tobytes() for v in saved.values()}) == len(saved)


def test_missing_strategy_is_announced_and_trained_once(
    ex_5, capsys: pytest.CaptureFixture[str]
) -> None:
    first = ex_5.load_strategy_proba("baseline")
    assert capsys.readouterr().out.startswith("Not found: the 'baseline'")
    np.testing.assert_array_equal(ex_5.load_strategy_proba("baseline"), first)
    assert capsys.readouterr().out == ""


def test_saved_strategy_is_never_replaced(ex_5) -> None:
    mine = np.linspace(0, 1, 200)
    ex_5.save_strategy_proba("baseline", mine)
    ex_5.load_strategy_proba("cost_sensitive_scale")
    np.testing.assert_array_equal(ex_5.load_strategy_proba("baseline"), mine)


def test_unknown_strategy_is_an_error(ex_5) -> None:
    with pytest.raises(KeyError, match="no_such_strategy"):
        ex_5.load_strategy_proba("no_such_strategy")


# ── Exercise 3.8: model card and production model ───────────────────────


@pytest.fixture()
def ex_8(lightgbm, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    from shared.mlfp03 import ex_8, ex_8_evidence

    X_train, y_train = credit_like(4000, seed=3)
    X_test, y_test = credit_like(2000, seed=8)
    rng = np.random.RandomState(5)
    split = {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": [f"f{i}" for i in range(5)],
        "test_groups": {
            "race": rng.choice(["a", "b"], 2000),
            "gender": rng.choice(["x", "y"], 2000),
            "age_band": rng.choice(["<30", "60+"], 2000),
        },
    }

    def use(folder: str) -> None:
        """Start on an empty machine: new files, new registry."""
        out = tmp_path / folder
        out.mkdir()
        monkeypatch.chdir(out)
        monkeypatch.setattr(ex_8, "OUTPUT_DIR", out)
        monkeypatch.setattr(ex_8, "DB_URL", f"sqlite:///{(out / 'models.db').as_posix()}")
        for module in (ex_8, ex_8_evidence):
            monkeypatch.setattr(module, "CARD_PATH", out / "card.md")
            monkeypatch.setattr(module, "CARD_EVIDENCE_PATH", out / "card.json")

    monkeypatch.setattr(ex_8, "load_credit_split", lambda: split)
    return SimpleNamespace(
        split=split, use=use, module=ex_8, ensure=lambda: ex_8_evidence.ensure_evidence(split)
    )


def card_state(module) -> tuple[str, dict]:
    evidence = json.loads(module.CARD_EVIDENCE_PATH.read_text())
    evidence.pop("created")
    card = re.sub(r"(?m)^- \*\*Date\*\*.*$", "", module.CARD_PATH.read_text())
    return card, evidence


def registry_state(module, X_test: np.ndarray) -> tuple[list, dict, np.ndarray]:
    async def read():
        registry, conn = await module.open_registry()
        try:
            name = module.PRODUCTION_MODEL_NAME
            versions = await registry.get_model_versions(name)
            live = await registry.get_model(name, stage="production")
            model = pickle.loads(await registry.load_artifact(name, live.version))
        finally:
            await conn.close()
        metrics = {m.name: (m.value, m.higher_is_better) for m in live.metrics}
        return sorted((v.version, v.stage) for v in versions), metrics, model

    stages, metrics, model = asyncio.run(read())
    return stages, metrics, model.predict_proba(X_test)[:, 1]


def test_evidence_equals_what_8_3_and_8_4_leave_behind(ex_8) -> None:
    X_test = ex_8.split["X_test"]
    ex_8.use("exercises")
    run_solution("mlfp03/solutions/ex_8/03_model_card.py", "# ── Checkpoint 2")
    run_solution("mlfp03/solutions/ex_8/04_deployment_pipeline.py", "# ── Checkpoint 2")
    card, evidence = card_state(ex_8.module)
    stages, metrics, proba = registry_state(ex_8.module, X_test)
    assert stages == [(1, "production"), (2, "archived")]

    ex_8.use("recreated")
    ex_8.ensure()
    assert card_state(ex_8.module) == (card, evidence)
    again = registry_state(ex_8.module, X_test)
    assert again[:2] == (stages, metrics)
    np.testing.assert_array_equal(again[2], proba)


def test_existing_evidence_is_left_alone(ex_8, capsys: pytest.CaptureFixture[str]) -> None:
    ex_8.use("once")
    ex_8.ensure()
    assert capsys.readouterr().out.count("Not found:") == 2
    card = ex_8.module.CARD_PATH.read_text() + "my own note\n"
    ex_8.module.CARD_PATH.write_text(card)
    stages = registry_state(ex_8.module, ex_8.split["X_test"])[0]
    ex_8.ensure()
    assert "Not found:" not in capsys.readouterr().out
    assert ex_8.module.CARD_PATH.read_text() == card
    assert registry_state(ex_8.module, ex_8.split["X_test"])[0] == stages


def test_a_model_that_fails_the_gates_leaves_no_production_evidence(ex_8) -> None:
    from kailash_ml.engines.model_registry import ModelNotFoundError

    ex_8.use("bad_model")
    ex_8.split["y_test"] = np.random.RandomState(6).permutation(ex_8.split["y_test"])
    with pytest.raises(RuntimeError, match="Promotion blocked"):
        ex_8.ensure()
    with pytest.raises(ModelNotFoundError):
        registry_state(ex_8.module, ex_8.split["X_test"])


# ── Exercise 6.8: trained adapter ───────────────────────────────────────


def test_adapter_training_run_equals_exercise_2_6(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    import kailash_align

    from shared.mlfp06 import ex_2, ex_8_adapter

    runs: list[tuple] = []

    class RecordingPipeline:
        """Records the run instead of training a language model."""

        def __init__(self, config) -> None:
            self.config = config

        async def train(self, dataset, adapter_name: str) -> SimpleNamespace:
            folder = Path(self.config.experiment_dir)
            settings = {**vars(self.config), "experiment_dir": folder.parts[-3:]}
            runs.append((settings, dataset.to_dict(), adapter_name))
            return SimpleNamespace(
                training_metrics={"train_loss": 1.0}, adapter_path=str(folder)
            )

    rows = pl.DataFrame({"instruction": ["Rate: good"] * 4, "response": ["positive"] * 4})
    monkeypatch.setattr(kailash_align, "AlignmentPipeline", RecordingPipeline)
    monkeypatch.setattr(ex_2, "OUTPUT_DIR", tmp_path / "outputs" / "ex2_finetuning")
    for module in (ex_2, ex_8_adapter):
        monkeypatch.setattr(module, "load_imdb_sft", lambda: (rows, rows[:3], rows[3:]))

    run_solution("mlfp06/solutions/ex_2/06_sft_alignment_pipeline.py", "# ── Checkpoint 3")
    ex_8_adapter.train_sft_adapter()
    exercise, recreated = runs
    assert recreated == exercise
    assert exercise[0]["experiment_dir"] == ("outputs", "ex2_finetuning", "sft_output")


# ── Exercise 6.4: a notebook as an MCP server ───────────────────────────


def test_notebook_cells_serve_the_last_corrected_tool(tmp_path: Path) -> None:
    from kailash_mcp import MCPClient

    from shared.mlfp06.ex_6_server import save_server_script

    tool = """@mcp_server.tool()
def add(a: int, b: int = 1) -> str:
    'Add two numbers.'
    return str(a {op} b)
"""
    helpers = (REPO / "shared/mlfp06/ex_6_server.py").read_text()
    cells = [
        "",
        "get_ipython().system('pip install -q anything')",
        helpers,  # the notebook carries this very file: it must not be left out
        "from kailash_mcp import MCPServer\nprint('noise on stdout')",
        "mcp_server = ____",
        "mcp_server = MCPServer(name='notebook', transport='stdio')\n" + tool.format(op="-"),
        "SERVER_CONFIG = {}\nraise SystemExit('a client cell ran in the server')",
        "x = await client.call_tool(SERVER_CONFIG, 'add', {})",
        "mcp_server = MCPServer(name='notebook', transport='stdio')\n" + tool.format(op="+"),
        "assert save_server_script",
    ]
    script = save_server_script({"In": cells}, tmp_path / "server.py")
    assert "a client cell ran" not in script.read_text()
    config = {"transport": "stdio", "command": sys.executable, "args": [str(script)]}

    async def talk() -> tuple[list, dict]:
        client = MCPClient()
        tools = await client.discover_tools(config, timeout=120)
        return tools, await client.call_tool(config, "add", {"a": 2, "b": 3}, timeout=120)

    tools, reply = asyncio.run(talk())
    assert [t["name"] for t in tools] == ["add"]
    assert tools[0]["parameters"]["properties"]["a"]["type"] == "integer"
    assert reply["success"] and reply["content"] == "5"
