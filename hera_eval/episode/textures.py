"""Make a scene's textures readable by the renderer.

RTX's texture loader can silently fall back to a placeholder when image files live on a
network filesystem. The same files on local disk render correctly.

`localize(stage, out_dir)` uses the simulator's `texture_localization.localize_textures` to
copy images to a local cache. It updates only the session layer, preserving the scene file,
geometry, physics and episode.

`hera_eval.episode.launch.episode` calls this after the scene is loaded by default.
"""
from __future__ import annotations

import os
from pathlib import Path


def mirror_dir() -> Path:
    """Return the local cache shared by episodes. Files are keyed by content."""
    root = os.environ.get("HERA_CACHE_ROOT") or os.environ.get("TMPDIR") or "/tmp"
    return Path(root) / "hera-local-textures"


def localize(stage, out_dir) -> dict:
    """Copy the stage's textures to local disk and re-point the stage at them. Returns the receipt."""
    from evaluation_benchmarks import assets
    from evaluation_benchmarks.texture_localization import localize_textures

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return localize_textures(stage, assets.HERA_ASSET_ROOT, mirror_dir(), out_dir / "texture_remap.json.gz")
