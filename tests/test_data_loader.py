# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""The data loader finds the course data in the repository, in Colab and elsewhere.

No test here uses the network. Run: uv run pytest tests/test_data_loader.py -v
"""

from __future__ import annotations

import pickle
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from shared import data_loader
from shared.data_loader import MLFPDataLoader

LFS_POINTER = b"version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 9\n"


@pytest.fixture
def downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Colab without Drive, and a web site with three files; returns the files asked for."""
    asked: list[str] = []
    site = {
        "mlfp01/rain.csv": b"mm\n5\n",
        "mlfp04/frame.pkl": pickle.dumps(pl.DataFrame({"mm": [6]})),
        "mlfp05/big.csv": LFS_POINTER,
    }

    def get(url: str, **_: object) -> SimpleNamespace:
        name = url.removeprefix(f"{data_loader._DOWNLOAD_URL}/")
        asked.append(name)
        return SimpleNamespace(
            status_code=200 if name in site else 404,
            content=site.get(name, b"404: Not Found"),
            raise_for_status=lambda: None,
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data_loader, "_is_colab", lambda: True)
    monkeypatch.setattr(data_loader, "_colab_data_root", lambda: tmp_path / "no-drive")
    monkeypatch.setattr(data_loader.requests, "get", get)
    return asked


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The course repository, seen from a folder inside it."""
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "data" / "mlfp01").mkdir(parents=True)
    (tmp_path / "data" / "mlfp01" / "rain.csv").write_text("mm\n8\n")
    (tmp_path / "modules").mkdir()
    monkeypatch.chdir(tmp_path / "modules")
    monkeypatch.setattr(data_loader, "_is_colab", lambda: False)
    return tmp_path


@pytest.mark.parametrize("colab", [True, False])
def test_outside_the_repository_a_file_is_downloaded_once(
    colab: bool, downloads: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data_loader, "_is_colab", lambda: colab)
    for _ in range(2):
        assert MLFPDataLoader().load("mlfp01", "rain.csv")["mm"].to_list() == [5]
    path = MLFPDataLoader().load_raw("mlfp01", "rain.csv")
    assert path == tmp_path / ".data_cache" / "mlfp01" / "rain.csv"
    assert [p.name for p in path.parent.iterdir()] == ["rain.csv"]
    assert MLFPDataLoader().list_files("mlfp01") == ["rain.csv"]
    assert downloads == ["mlfp01/rain.csv"]


def test_load_raw_downloads_and_a_pickle_can_be_read(downloads: list[str]) -> None:
    assert MLFPDataLoader().load_raw("mlfp04", "frame.pkl").is_file()
    assert MLFPDataLoader.mlfp04("frame.pkl")["mm"].to_list() == [6]
    assert downloads == ["mlfp04/frame.pkl"]


def test_a_connected_drive_folder_comes_first(
    downloads: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drive = tmp_path / "drive"
    (drive / "mlfp01").mkdir(parents=True)
    (drive / "mlfp01" / "rain.csv").write_text("mm\n7\n")
    monkeypatch.setattr(data_loader, "_colab_data_root", lambda: drive)
    assert MLFPDataLoader().load("mlfp01", "rain.csv")["mm"].to_list() == [7]
    assert downloads == []


def test_the_repository_uses_its_own_file(downloads: list[str], repository: Path) -> None:
    assert MLFPDataLoader().load("mlfp01", "rain.csv")["mm"].to_list() == [8]
    assert MLFPDataLoader().list_files("mlfp01") == ["rain.csv"]
    assert downloads == []


@pytest.mark.parametrize("load", [MLFPDataLoader.load, MLFPDataLoader.load_raw])
def test_the_repository_does_not_download_a_missing_file(
    load, downloads: list[str], repository: Path
) -> None:
    with pytest.raises(FileNotFoundError, match="mlfp01/snow.csv"):
        load(MLFPDataLoader(), "mlfp01", "snow.csv")
    assert downloads == []


def test_a_wrong_name_says_which_file_is_missing(downloads: list[str]) -> None:
    with pytest.raises(FileNotFoundError, match="no data file mlfp01/snow.csv"):
        MLFPDataLoader().load("mlfp01", "snow.csv")
    with pytest.raises(ValueError, match="Unknown module 'mlfp99'"):
        MLFPDataLoader().load("mlfp99", "rain.csv")
    assert downloads == ["mlfp01/snow.csv"]


def test_no_internet_gives_a_plain_message(
    downloads: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_internet(url: str, **_: object) -> None:
        raise data_loader.requests.ConnectionError("a long technical text")

    monkeypatch.setattr(data_loader.requests, "get", no_internet)
    with pytest.raises(ConnectionError, match="Check your internet connection") as caught:
        MLFPDataLoader().load("mlfp01", "rain.csv")
    assert "technical" not in str(caught.value)
    assert caught.value.__suppress_context__


def test_a_git_lfs_pointer_is_not_taken_for_data(downloads: list[str], tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="Git LFS pointer"):
        MLFPDataLoader().load("mlfp05", "big.csv")
    assert not (tmp_path / ".data_cache").exists()
