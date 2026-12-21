"""Path resolution helpers for DynaST.

Directory resolution honors explicit environment variables so that DynaST
works cleanly both from a source checkout and when installed as a wheel:

- ``DYNAST_DATA_DIR``: root directory for downloaded/demo datasets
  (defaults to ``<repo>/data`` inside a checkout, else ``~/.cache/dynast/data``).
- ``DYNAST_RESULTS_DIR``: root directory for outputs and checkpoints
  (defaults to ``<repo>/results`` inside a checkout, else ``./dynast_results``).
- ``DYNAST_CACHE_DIR``: cache directory for downloaded archives
  (defaults to ``DYNAST_DATA_DIR``).
"""
from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path | None:
    """Return the enclosing source-checkout root if ``pyproject.toml`` exists."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists() and (parent / "dynast").is_dir():
            return parent
    return None


def cache_dir(*parts: str, create: bool = True) -> Path:
    """Return the DynaST cache directory (controlled by ``DYNAST_CACHE_DIR``)."""
    env = os.environ.get("DYNAST_CACHE_DIR") or os.environ.get("DYNAST_DATA_DIR")
    base = Path(env).expanduser() if env else Path.home() / ".cache" / "dynast"
    target = base.joinpath(*parts) if parts else base
    if create:
        target.mkdir(parents=True, exist_ok=True)
    return target


def data_dir(*parts: str, create: bool = True) -> Path:
    """Return the datasets directory (controlled by ``DYNAST_DATA_DIR``)."""
    env = os.environ.get("DYNAST_DATA_DIR")
    if env:
        base = Path(env).expanduser()
    else:
        root = repo_root()
        base = (root / "data") if root is not None else (Path.home() / ".cache" / "dynast" / "data")
    target = base.joinpath(*parts) if parts else base
    if create:
        target.mkdir(parents=True, exist_ok=True)
    return target


def results_dir(*parts: str, create: bool = True) -> Path:
    """Return the outputs directory (controlled by ``DYNAST_RESULTS_DIR``)."""
    env = os.environ.get("DYNAST_RESULTS_DIR")
    if env:
        base = Path(env).expanduser()
    else:
        root = repo_root()
        base = (root / "results") if root is not None else (Path.cwd() / "dynast_results")
    target = base.joinpath(*parts) if parts else base
    if create:
        target.mkdir(parents=True, exist_ok=True)
    return target


def log_dir(*parts: str, create: bool = True) -> Path:
    """Return the logs directory (under ``DYNAST_RESULTS_DIR/logs``)."""
    return results_dir("logs", *parts, create=create)
