"""Rfranka's config and file locations, importable without Isaac (the offline planner and layout tools use it; the
robot adapter `robots.rfranka` builds on it)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

from evaluation_benchmarks.core import assets

CONFIG_PATH = assets.robot_config_dir('rfranka') / 'rfranka.yaml'


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text())


def load_config(path: Path = CONFIG_PATH) -> dict:
    return _load(str(path))


def usd(config: Optional[dict] = None) -> Path:
    config = config or load_config()
    return assets.HERA_ASSET_ROOT / config['asset_usd']


def ik_files(config: Optional[dict] = None) -> Tuple[Path, Path]:
    """(URDF, robot descriptor) of the Franka: copied next to the asset by scripts/build_rfranka_asset.py."""
    kin = usd(config).parent / 'kinematics'
    return kin / 'lula_franka_gen.urdf', kin / 'robot_descriptor.yaml'
