"""Paths shared by the evaluation package and the standalone cluster scripts.

Read overrides at call time so a worker can configure each episode independently.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SIMULATOR_ROOT: Path = REPO_ROOT / "simulator"
REFERENCE_DIR = REPO_ROOT / "reference_trajectories"
SIMULATOR_SRC: Path = SIMULATOR_ROOT / "src"


def _prepend(path: Path) -> None:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def ensure_simulator_importable() -> None:
    """Use the checkout only when the environment doesn't supply the simulator."""
    if "evaluation_benchmarks" in sys.modules or importlib.util.find_spec("evaluation_benchmarks") is not None:
        return
    _prepend(SIMULATOR_SRC)
    _prepend(REPO_ROOT)


def _override(*names: str) -> Path | None:
    for name in names:
        if value := os.environ.get(name):
            return Path(value).expanduser()
    return None


def runs_root() -> Path:
    """Root containing staged code, replays and agent runs."""
    return _override("HERA_RUNS_DIR", "HERA_RUNS") or (REPO_ROOT / "outputs" / "runs")


def assets_root() -> Path:
    return _override("HERA_ASSETS_DIR", "HERA_ASSET_ROOT", "HERA_ASSET_BASE") or (REPO_ROOT / "data" / "assets")


def patch_store_root() -> Path:
    return _override("HERA_PATCHES_DIR", "HERA_PATCH_STORE") or (REPO_ROOT / "data" / "asset-patches")


def ffmpeg_binary() -> str | None:
    """Use the configured FFmpeg executable or search PATH."""
    if override := os.environ.get("HERA_FFMPEG"):
        if executable := shutil.which(os.path.expanduser(override)):
            return executable
    return shutil.which("ffmpeg")


def benchmark_scope_path() -> Path:
    return SIMULATOR_ROOT / "scenes" / "benchmark_scope80.json"


def splits_manifest_path() -> Path:
    """Split membership stays in the shared tree regardless of scene overrides."""
    return SIMULATOR_ROOT / "scenes" / "splits.json"


def scenes_root(split: str | None = None, scenes_dir: str | os.PathLike | None = None) -> Path:
    """Select a scene pack. Without a split, only general overrides apply."""
    if split is not None:
        from hera_eval.splits import split_config
        name, config = split_config(split)
    if scenes_dir is not None:
        return Path(scenes_dir).expanduser()
    shared = SIMULATOR_ROOT / "scenes"
    if split is None:
        return _override("HERA_SCENES_DIR") or shared

    if root := _override(f"HERA_{name.upper()}_SCENES_DIR", "HERA_SCENES_DIR"):
        return root
    subdir = config["default_scenes_subdir"]
    # A track that normally shares scenes may also ship its own pack.
    pack = SIMULATOR_ROOT / (f"scenes_{name}" if subdir == "scenes" else subdir)
    return pack if pack.is_dir() else shared


def scoring_capabilities_path() -> Path:
    return SIMULATOR_ROOT / "scoring_spec" / "checkpoint_capabilities.json"


if __name__ == "__main__":
    # Raw file entrypoints can run from an uninstalled checkout and any working directory.
    _prepend(REPO_ROOT)
