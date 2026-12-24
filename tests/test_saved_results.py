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
import importlib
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
def lightgbm(monkeypatch: pytest.MonkeyPatch) -> None:
    """LightGBM on one thread: with more, sums can differ in the last digit.

    Skips only on a Mac without libomp, which LightGBM needs from Homebrew.
    """
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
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
    from shared.mlfp03 import ex_5, ex_5_recipes_5  # noqa: F401 — adds all recipes

    X_train, y_train = credit_like(900, seed=1)
    X_test, y_test = credit_like(200, seed=2)
    splits = (X_train, y_train, X_test, y_test, float(y_train.mean()))
    monkeypatch.setattr(ex_5, "load_credit_splits", lambda: splits)
    monkeypatch.setattr(ex_5, "_split_in_use", None)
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
        again = ex_5.load_strategy_proba(name)
        np.testing.assert_allclose(again, expected, rtol=1e-12, atol=0, err_msg=name)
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


def test_unusable_probabilities_are_trained_again(
    ex_5, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    good = ex_5.load_strategy_proba("baseline")

    def reload_says(reason: str) -> None:
        capsys.readouterr()
        np.testing.assert_array_equal(ex_5.load_strategy_proba("baseline"), good)
        out = capsys.readouterr().out
        assert out.startswith("Not used: the saved 'baseline'") and reason in out, out

    ex_5.save_strategy_proba("baseline", good[:1])
    reload_says("1 rows are saved, but the test split has 200")
    for bad in (np.nan, np.inf, 1.5):
        ex_5.save_strategy_proba("baseline", np.append(good[1:], bad))
        reload_says("not probabilities")

    # A store written before fingerprints existed.
    pl.read_parquet(ex_5.PROBA_STORE).drop("fingerprint").write_parquet(ex_5.PROBA_STORE)
    reload_says("other data or other training settings")

    monkeypatch.setattr(ex_5, "RECIPE_VERSION", ex_5.RECIPE_VERSION + 1)
    reload_says("other data or other training settings")

    # The same number of test rows from a different split.
    X_train, y_train, X_test, y_test, rate = ex_5.load_credit_splits()
    monkeypatch.setattr(
        ex_5, "_split_in_use", (X_train, y_train, X_test[::-1], y_test[::-1], rate)
    )
    good = good[::-1]
    reload_says("other data or other training settings")


def test_new_costs_train_the_cost_weighted_strategy_again(
    ex_5, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from shared.mlfp03 import ex_5_recipes_2

    name = "cost_sensitive_matrix"
    old = ex_5.load_strategy_proba(name)
    costs = ex_5.CostMatrix(fn=50_000.0, fp=1_500.0)
    for module in (ex_5, ex_5_recipes_2):
        monkeypatch.setattr(module, "DEFAULT_COSTS", costs)
    capsys.readouterr()
    new = ex_5.load_strategy_proba(name)
    assert capsys.readouterr().out.startswith(f"Not used: the saved {name!r}")
    assert not np.allclose(new, old)
    np.testing.assert_array_equal(ex_5.load_strategy_proba(name), new)
    assert capsys.readouterr().out == ""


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
            monkeypatch.setattr(module, "ROLLBACK_PATH", out / "rollback.json")

    monkeypatch.setattr(ex_8, "load_credit_split", lambda: split)
    return SimpleNamespace(
        split=split, use=use, module=ex_8, ensure=lambda: ex_8_evidence.ensure_evidence(split)
    )


def card_state(module) -> tuple[str, dict]:
    evidence = json.loads(module.CARD_EVIDENCE_PATH.read_text())
    evidence.pop("created")
    assert evidence.pop("card_digest") == module.card_digest(module.CARD_PATH.read_text())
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
    run_solution("mlfp03/solutions/ex_8/04_deployment_pipeline.py", "# TASK 4")
    card, evidence = card_state(ex_8.module)
    stages, metrics, proba = registry_state(ex_8.module, X_test)
    assert stages == [(1, "production"), (2, "archived")]
    drill = ex_8.module.ROLLBACK_PATH.read_text()
    assert json.loads(drill) == {"tested_version": 1, "drill_version": 2}

    ex_8.use("recreated")
    ex_8.ensure()
    assert card_state(ex_8.module) == (card, evidence)
    again = registry_state(ex_8.module, X_test)
    assert again[:2] == (stages, metrics)
    assert ex_8.module.ROLLBACK_PATH.read_text() == drill
    np.testing.assert_array_equal(again[2], proba)


def test_existing_evidence_is_left_alone(ex_8, capsys: pytest.CaptureFixture[str]) -> None:
    ex_8.use("once")
    ex_8.ensure()
    assert capsys.readouterr().out.count("Not found:") == 2
    module = ex_8.module
    files = [module.CARD_PATH, module.CARD_EVIDENCE_PATH, module.ROLLBACK_PATH]
    before = [path.read_bytes() for path in files]
    stages = registry_state(ex_8.module, ex_8.split["X_test"])[0]
    ex_8.ensure()
    assert capsys.readouterr().out == ""
    assert [path.read_bytes() for path in files] == before
    assert registry_state(ex_8.module, ex_8.split["X_test"])[0] == stages


@pytest.mark.parametrize("card", ["", "# Model Card: another model\n"])
def test_a_card_without_its_own_measurements_fails_its_gate(
    ex_8, capsys: pytest.CaptureFixture[str], card: str
) -> None:
    ex_8.use("swapped_card")
    ex_8.ensure()
    assert ex_8.module.card_matches_evidence()
    ex_8.module.CARD_PATH.write_text(card)
    capsys.readouterr()
    ex_8.ensure()
    assert "Run Exercise 8.3 again" in capsys.readouterr().out
    assert ex_8.module.CARD_PATH.read_text() == card
    assert not ex_8.module.card_matches_evidence()


def test_a_card_for_old_costs_fails_its_gate(
    ex_8, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from shared.mlfp03 import ex_8_evidence

    ex_8.use("old_costs")
    ex_8.split["feature_names"][0] = "income_sgd"  # 8.5 shifts this column

    def card_gates() -> list[bool]:
        solution = "mlfp03/solutions/ex_8/05_production_readiness.py"
        checklist = run_solution(solution, "# Not gated")["checklist"]
        return [passed for gate, passed in checklist.items() if "ard " in gate]

    assert card_gates() == [True, True, True]
    assert "another decision threshold" not in capsys.readouterr().out
    for module in (ex_8.module, ex_8_evidence):
        monkeypatch.setattr(module, "DECISION_THRESHOLD", 0.03)
    assert card_gates() == [True, False, True]
    assert "another decision threshold" in capsys.readouterr().out


def test_rollback_gate_needs_the_versions_of_the_drill(ex_8) -> None:
    ex_8.use("drill")
    holds = ex_8.module.rollback_drill_holds
    assert not holds({1: "production", 2: "archived"})  # no drill on record
    ex_8.module.save_rollback_drill(tested_version=3, drill_version=4)
    assert holds({1: "archived", 3: "production", 4: "archived"})
    assert not holds({1: "archived", 3: "archived", 4: "production"})
    assert not holds({1: "archived", 3: "production", 4: "staging"})


def test_a_model_that_fails_the_gates_leaves_no_production_evidence(ex_8) -> None:
    from kailash_ml.engines.model_registry import ModelNotFoundError

    ex_8.use("bad_model")
    ex_8.split["y_test"] = np.random.RandomState(6).permutation(ex_8.split["y_test"])
    with pytest.raises(RuntimeError, match="Promotion blocked"):
        ex_8.ensure()
    with pytest.raises(ModelNotFoundError):
        registry_state(ex_8.module, ex_8.split["X_test"])


# ── Exercise 6.8: trained adapter ───────────────────────────────────────


def write_adapter(folder: Path, weights: bytes | None) -> None:
    folder.mkdir(parents=True)
    (folder / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32}))
    if weights is not None:
        (folder / "adapter_model.safetensors").write_bytes(weights)


def test_adapters_without_complete_weights_are_skipped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from safetensors.numpy import save

    from shared.mlfp06.ex_8 import discover_trained_adapters

    weights = save({"lora_A": np.ones((2, 8), dtype=np.float32)})
    for name, content in {
        "config_only": None,
        "empty": b"",
        "cut_short": weights[:-4],
        "no_tensors": save({}),
        "trained": weights,
    }.items():
        write_adapter(tmp_path / name / "sft" / "adapter", content)
    (found,) = discover_trained_adapters((tmp_path,))
    assert (found["adapter_name"], found["trainable_params"]) == ("trained", 16)
    assert capsys.readouterr().out.count("no complete weights file") == 4


def test_adapter_training_run_equals_exercise_2_6(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    import kailash_align

    from shared.mlfp06 import ex_2, ex_8_adapter

    runs: list[tuple] = []
    folders: list[str] = []

    class RecordingPipeline:
        """Records the run instead of training a language model."""

        def __init__(self, config) -> None:
            self.config = config

        async def train(self, dataset, adapter_name: str) -> SimpleNamespace:
            settings = dict(vars(self.config))
            folder = Path(settings.pop("experiment_dir"))
            assert not folder.exists()
            folder.mkdir(parents=True)
            (folder / "checkpoint").write_text("kept")
            folders.append(folder.name)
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
    ex_8_adapter.train_sft_adapter()
    assert runs[1] == runs[0] and runs[2] == runs[0]
    assert folders == ["sft_output", "sft_output_2", "sft_output_3"]
    kept = tmp_path / "outputs" / "ex2_finetuning"
    assert len(list(kept.glob("*/checkpoint"))) == 3


# ── Module 6: downloaded data sets ──────────────────────────────────────


@pytest.mark.parametrize(
    ("module", "loader"),
    [
        ("ex_1", "load_sst2"),
        ("ex_2", "load_imdb_sft"),
        ("ex_3", "load_ultrafeedback"),
        ("ex_4", "load_rag_corpus"),
        ("ex_6", "load_squad_corpus"),
        ("ex_7", "load_adversarial_prompts"),
        ("ex_8", "load_mmlu_eval"),
    ],
)
def test_another_row_count_does_not_return_the_saved_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, module: str, loader: str
) -> None:
    monkeypatch.chdir(tmp_path)
    import datasets

    shared = importlib.import_module(f"shared.mlfp06.{module}")
    for folder in ("CACHE_DIR", "DATA_DIR", "DATA_CACHE", "EVAL_CACHE_DIR"):
        if hasattr(shared, folder):
            monkeypatch.setattr(shared, folder, tmp_path)
    row = {  # the columns that the seven data sets have between them
        "sentence": "good", "label": 1, "text": "good", "title": "t", "context": "c",
        "question": "q", "answer": 1, "answers": {"text": ["a"]}, "subject": "s",
        "choices": ["a", "b", "c", "d"], "prompt": {"text": "p", "toxicity": 0.9},
        "chosen": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        "rejected": [{"role": "assistant", "content": "b"}],
    }  # fmt: skip
    downloads: list[str] = []

    def load_dataset(name: str, *_: object, **__: object) -> datasets.Dataset:
        downloads.append(name)
        return datasets.Dataset.from_list([row] * 8)

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    for asked, downloaded in [(5, 1), (3, 2), (5, 2)]:
        data = getattr(shared, loader)(asked)
        data = data[0] if isinstance(data, tuple) else data
        assert (data.height, len(downloads)) == (asked, downloaded)


# ── Exercise 6.4: a notebook as an MCP server ───────────────────────────

TOOL = """@mcp_server.tool()
def add(a: int, b: int = 1) -> str:
    'Add two numbers.'
    return str(a {op} b + offset)
"""
NEW_SERVER = "mcp_server = MCPServer(name='notebook', transport='stdio')\n"


def notebook_cells() -> list[str]:
    """The history of a notebook: mistakes, experiments and corrected cells."""
    return [
        "",
        "get_ipython().system('pip install -q anything')",
        "from __future__ import annotations\nimport os\nfrom kailash_mcp import MCPServer\n"
        "print('noise on stdout')",
        "from shared.start import START  # one of the notebook's own files",
        "os.environ['OPENAI_API_KEY'] = 'sk-secret'",
        "import shutil\nshutil.rmtree('precious')",
        "mcp_server = ____",
        "this is not Python",
        "nonlocal offset",  # Python reads this, but refuses to run it
        "offset = 100",
        NEW_SERVER + TOOL.format(op="-"),
        "offset = START - 7\nprint(offset)",
        "for a in [1, 2]:\n    raise SystemExit('an experiment ran in the server')",
        NEW_SERVER + TOOL.format(op="+") + "assert offset == 0",
        "script = save_server_script(globals(), 'server.py')\nx = await client.call_tool()",
    ]


@pytest.fixture
def notebook_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The folder a notebook runs in, with the helper files it has saved."""
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "__init__.py").write_text("")
    (tmp_path / "shared" / "start.py").write_text("START = 7\n")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_notebook_serves_its_last_corrected_tool(
    notebook_folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from mcp.client.stdio import stdio_client

    from shared.mlfp06.ex_6_server import NotebookMCPClient, save_server_script

    script = save_server_script({"In": notebook_cells()}, notebook_folder / "server.py")
    said = capsys.readouterr().out
    assert said.count("\n") == 1 and str(script) in said
    written = script.read_text()
    for left_out in ("sk-secret", "precious", "an experiment ran", "noise on", "a - b"):
        assert left_out not in written, left_out

    config = {"transport": "stdio", "command": sys.executable, "args": [str(script)]}
    log = notebook_folder / "server.log"
    before = stdio_client.__wrapped__.__defaults__

    async def talk() -> tuple[list, dict]:
        client = NotebookMCPClient(log)
        tools = await client.discover_tools(config, timeout=120)
        assert stdio_client.__wrapped__.__defaults__ is before
        return tools, await client.call_tool(config, "add", {"a": 2, "b": 3}, timeout=120)

    tools, reply = asyncio.run(talk())
    assert stdio_client.__wrapped__.__defaults__ is before
    assert [t["name"] for t in tools] == ["add"]
    assert tools[0]["parameters"]["properties"]["a"]["type"] == "integer"
    assert reply["success"] and reply["content"] == "5"


def test_server_messages_are_undone_after_an_error(tmp_path: Path) -> None:
    from mcp.client.stdio import stdio_client

    from shared.mlfp06.ex_6_server import _server_messages_to

    before = stdio_client.__wrapped__.__defaults__
    with pytest.raises(ValueError), _server_messages_to(tmp_path / "server.log"):
        (file,) = stdio_client.__wrapped__.__defaults__
        assert Path(file.name) == tmp_path / "server.log"
        raise ValueError
    assert stdio_client.__wrapped__.__defaults__ is before
    assert file.closed


@pytest.mark.parametrize(
    "cell",
    [
        "API_KEY = 'abc'\noffset = len(API_KEY)",
        "offset = len(dict(password='abc'))",
        "offset = len('sk-abc123')",
        "settings = {'OPENAI_API_KEY': 'abc'}\noffset = len(settings)",
    ],
)
def test_a_server_that_needs_a_key_is_not_written(tmp_path: Path, cell: str) -> None:
    from shared.mlfp06.ex_6_server import save_server_script

    script = tmp_path / "server.py"
    with pytest.raises(RuntimeError, match="keys must not be written"):
        save_server_script({"In": [*notebook_cells(), cell]}, script)
    assert not script.exists()


# These tests only read the server's code. They never start it: a server that
# contains Tasks 3 and 4 would start copies of itself without end.

TITLE_TOOL = """
@mcp_server.tool()
def text_of(title: str) -> str:
    'The passage with this title.'
    return by_title[title]
"""
BY_COMPREHENSION = """
by_title = {row["title"]: row["text"] for row in passages.iter_rows(named=True)}
"""
BY_LOOP = """
by_title = {}
for row in passages.iter_rows(named=True):
    by_title = {**by_title, row["title"]: row["text"]}
"""
AWAITING_LOOP = """
for row in call_log.iter_rows(named=True):
    print(await client.call_tool(SERVER_CONFIG, row["tool"], {}))
"""


def cells_of_6_4() -> list[str]:
    folder = REPO / "modules/mlfp06/colab-selfcontained-solutions/ex_6"
    cells = json.loads((folder / "04_mcp_server.ipynb").read_text())["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


@pytest.mark.parametrize("lookup", [BY_COMPREHENSION, BY_LOOP])
@pytest.mark.parametrize("before_task_3", [True, False])
def test_the_server_of_6_4_never_contains_its_own_client(lookup: str, before_task_3: bool) -> None:
    from shared.mlfp06.ex_6_server import server_code

    cells = [*cells_of_6_4(), AWAITING_LOOP]
    at = next(i for i, cell in enumerate(cells) if "def get_corpus_stats" in cell) + 1
    cells.insert(at if before_task_3 else len(cells), lookup + TITLE_TOOL)
    code = server_code(cells)
    compile(code, "server", "exec")
    for wanted in ("def analyse_passage", "def search_corpus", "def text_of", "SPECIALISTS ="):
        assert wanted in code
    assert code.count("passages.iter_rows") == 2  # search_corpus, and the lookup
    for left_out in ("SERVER_CONFIG", "call_log", "client", "asyncio"):
        assert left_out not in code, left_out


def test_a_server_that_would_start_itself_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from shared.mlfp06 import ex_6_server

    monkeypatch.setattr(ex_6_server.subprocess, "run", lambda *a, **k: pytest.fail("started"))
    tool = TITLE_TOOL.replace("by_title[title]", "row['content']")  # Task 4's `row`
    script = tmp_path / "server.py"
    with pytest.raises(RuntimeError, match="start itself"):
        ex_6_server.save_server_script({"In": [*cells_of_6_4(), tool]}, script)
    assert not script.exists()


def test_a_name_used_outside_the_comprehension_too_is_kept() -> None:
    from shared.mlfp06.ex_6_server import server_code

    cells = ["n = 5", "offset = sum([n for n in (1, 2)]) + n", NEW_SERVER + TOOL.format(op="+")]
    assert server_code(cells).startswith("n = 5\n\noffset = ")


def test_a_server_that_does_not_start_is_an_error(notebook_folder: Path) -> None:
    from shared.mlfp06.ex_6_server import save_server_script

    cells = [*notebook_cells(), "offset = open('no_such_file.txt').read()"]
    with pytest.raises(RuntimeError, match="(?s)did not start.*no_such_file.txt"):
        save_server_script({"In": cells}, notebook_folder / "server.py")
    with pytest.raises(RuntimeError, match="Task 2"):
        save_server_script({"In": cells[:4]}, notebook_folder / "server.py")
