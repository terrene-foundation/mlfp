# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Unified data loading for MLFP course — supports local and Colab."""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl
import requests

logger = logging.getLogger(__name__)

# The data/ folder of the public course repository
_DOWNLOAD_URL = "https://raw.githubusercontent.com/terrene-foundation/mlfp/main/data"

# Module subfolders of the data folder
_MODULES = {
    "mlfp01",
    "mlfp02",
    "mlfp03",
    "mlfp04",
    "mlfp05",
    "mlfp06",
    "mlfp_assessment",
}


def _is_colab() -> bool:
    """Detect if running inside Google Colab."""
    try:
        import google.colab  # noqa: F401

        return True
    except ImportError:
        return False


def _colab_data_root() -> Path:
    """The class data folder, for someone who has connected Google Drive in Colab."""
    return Path("/content/drive/MyDrive/mlfp_data")


def _download(module: str, filename: str, cache: Path) -> Path:
    """Download a file from the public course repository into the cache folder."""
    url = f"{_DOWNLOAD_URL}/{module}/{filename}"
    logger.info("Downloading %s", url)
    try:
        response = requests.get(url, timeout=60)
        if response.status_code == 404:
            raise FileNotFoundError(
                f"The course has no data file {module}/{filename} ({url})"
            )
        response.raise_for_status()
    except requests.RequestException as problem:
        raise ConnectionError(
            f"Could not download {module}/{filename} ({type(problem).__name__}). "
            "Check your internet connection, then run this again."
        ) from None
    if response.content.startswith(b"version https://git-lfs"):
        raise RuntimeError(
            f"{url} is only a Git LFS pointer, a short text without the data. "
            "Tell your instructor: the course must store this file in another way."
        )

    path = cache / module / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    # Save under another name first, so that a stopped download leaves no broken file.
    part = path.with_name(path.name + ".part")
    part.write_bytes(response.content)
    part.replace(path)
    return path


def _read_file(path: Path) -> pl.DataFrame:
    """Read a data file into a polars DataFrame."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pl.read_csv(path, try_parse_dates=True)
    elif suffix == ".parquet":
        return pl.read_parquet(path)
    elif suffix == ".json":
        return pl.read_json(path)
    elif suffix in (".p", ".pickle", ".pkl"):
        import pickle

        with open(path, "rb") as f:
            obj = pickle.load(f)  # noqa: S301
        if isinstance(obj, pl.DataFrame):
            return obj
        raise TypeError(
            f"Cannot convert pickle object of type {type(obj)} to polars DataFrame. "
            f"Convert the pickle to parquet upstream: pl.from_pandas(obj).write_parquet('out.parquet')"
        )
    else:
        raise ValueError(
            f"Unsupported file format: {suffix}. Use .csv, .parquet, or .json"
        )


def _repo_data_dir() -> Path | None:
    """Find the repo-local data/ directory by walking up from cwd."""
    for parent in [Path.cwd(), *Path.cwd().parents]:
        candidate = parent / "data"
        if candidate.is_dir() and (parent / "pyproject.toml").exists():
            return candidate
    return None


class MLFPDataLoader:
    """Load MLFP course datasets with automatic source resolution.

    Resolution order:
    1. Colab: the Drive folder /content/drive/MyDrive/mlfp_data/, if there is one.
       Elsewhere: the data/ folder of the course repository, if you are inside it.
    2. A file downloaded earlier, in .data_cache/
    3. A download from the public course repository into .data_cache/

    Usage:
        loader = MLFPDataLoader()
        df = loader.load("mlfp01", "hdb_resale.parquet")

    Shortcut:
        df = MLFPDataLoader.mlfp01("hdb_resale.parquet")
    """

    def __init__(self, cache_dir: Path | str | None = None):
        self._cache = Path(cache_dir) if cache_dir else Path.cwd() / ".data_cache"
        self._repo_data = None if _is_colab() else _repo_data_dir()
        own_folder = _colab_data_root() if _is_colab() else self._repo_data
        self._folders = [own_folder, self._cache] if own_folder else [self._cache]

    def _find(self, module: str, filename: str) -> Path:
        """Return the path of a data file, and download the file if needed."""
        if module not in _MODULES:
            raise ValueError(
                f"Unknown module '{module}'. Available: {sorted(_MODULES)}"
            )

        for folder in self._folders:
            path = folder / module / filename
            if path.exists():
                return path
        # The repository has all files of its modules, so a download cannot help.
        if self._repo_data and (self._repo_data / module).is_dir():
            raise FileNotFoundError(
                f"File not found: {module}/{filename} (not in {self._repo_data / module})"
            )
        return _download(module, filename, self._cache)

    def load_raw(self, module: str, filename: str) -> Path:
        """Return the file path without reading into memory.

        Use this for image directories, audio files, or any data that torch/HF
        loads directly rather than via polars. A missing file is downloaded
        first. A directory cannot be downloaded: it must be on this machine.

        Args:
            module: Module subfolder (e.g., "mlfp05")
            filename: File or directory name (e.g., "fashion_mnist", "cifar10")

        Returns:
            Path to the local file or directory.
        """
        return self._find(module, filename)

    @staticmethod
    def load_hf(
        dataset_name: str,
        split: str = "train",
        streaming: bool = False,
    ):
        """Load a HuggingFace dataset directly (not via polars).

        Use this for large datasets (millions of rows) or multimodal data
        (images, audio) that don't fit into a DataFrame.

        Args:
            dataset_name: HuggingFace dataset ID (e.g., "zalando-datasets/fashion_mnist")
            split: Dataset split ("train", "test", "validation")
            streaming: If True, returns an IterableDataset for memory-efficient processing

        Returns:
            HuggingFace Dataset or IterableDataset object.
        """
        from datasets import load_dataset

        logger.info(
            "Loading HuggingFace dataset: %s (split=%s, streaming=%s)",
            dataset_name,
            split,
            streaming,
        )
        return load_dataset(dataset_name, split=split, streaming=streaming)

    def load(self, module: str, filename: str) -> pl.DataFrame:
        """Load a dataset file as a polars DataFrame.

        Args:
            module: Module subfolder (e.g., "mlfp01", "mlfp_assessment")
            filename: File name within the module folder (e.g., "hdb_resale.parquet")

        Returns:
            polars DataFrame with the loaded data.
        """
        path = self._find(module, filename)
        logger.info("Loading %s/%s (%s)", module, filename, path)
        return _read_file(path)

    def list_files(self, module: str) -> list[str]:
        """List the data files of a module that are already on this machine."""
        if module not in _MODULES:
            raise ValueError(
                f"Unknown module '{module}'. Available: {sorted(_MODULES)}"
            )

        roots = [folder / module for folder in self._folders]
        return sorted({f.name for root in roots for f in root.glob("*") if f.is_file()})

    # -- Module shortcuts --

    @classmethod
    def mlfp01(cls, filename: str) -> pl.DataFrame:
        """Load from mlfp01 (Data Pipelines & Visualisation)."""
        return cls().load("mlfp01", filename)

    @classmethod
    def mlfp02(cls, filename: str) -> pl.DataFrame:
        """Load from mlfp02 (Statistical Mastery)."""
        return cls().load("mlfp02", filename)

    @classmethod
    def mlfp03(cls, filename: str) -> pl.DataFrame:
        """Load from mlfp03 (Supervised ML)."""
        return cls().load("mlfp03", filename)

    @classmethod
    def mlfp04(cls, filename: str) -> pl.DataFrame:
        """Load from mlfp04 (Unsupervised ML)."""
        return cls().load("mlfp04", filename)

    @classmethod
    def mlfp05(cls, filename: str) -> pl.DataFrame:
        """Load from mlfp05 (Deep Learning & Vision)."""
        return cls().load("mlfp05", filename)

    @classmethod
    def mlfp06(cls, filename: str) -> pl.DataFrame:
        """Load from mlfp06 (LLMs, Agents & Transformation)."""
        return cls().load("mlfp06", filename)

    @classmethod
    def assessment(cls, filename: str) -> pl.DataFrame:
        """Load from mlfp_assessment (capstone datasets)."""
        return cls().load("mlfp_assessment", filename)
