"""Named benchmark splits and episode lookup across shared and separate scene packs."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from hera_eval import paths


def _manifest() -> dict:
    manifest = json.loads(paths.splits_manifest_path().read_text(encoding="utf-8"))
    if manifest.get("schema") != "hera-splits/v1":
        raise ValueError(f"Unsupported split manifest schema: {manifest.get('schema')!r}")
    if set(manifest["splits"]) != {"magic"} or manifest["splits"]["magic"]["default_eval_mode"] != "magic":
        raise ValueError("Expected the Magic Grasp benchmark split")
    return manifest


def list_splits() -> dict[str, dict]:
    """Return the benchmark tracks keyed by canonical name."""
    return _manifest()["splits"]


def split_config(name: str) -> tuple[str, dict]:
    """Look up the canonical name and settings together, accepting split aliases."""
    manifest = _manifest()
    canonical = manifest["aliases"].get(name, name)
    if canonical not in manifest["splits"]:
        choices = ", ".join([*manifest["splits"], *manifest["aliases"]])
        raise ValueError(f"Unknown split {name!r}. Choose from {choices}.")
    return canonical, manifest["splits"][canonical]


def canonical_split(name: str) -> str:
    return split_config(name)[0]


def split_episodes(split: str = "magic") -> list[str]:
    """Return the split's episode IDs in manifest order."""
    return split_config(split)[1]["episodes"]


def split_default_eval_mode(split: str) -> str:
    return split_config(split)[1]["default_eval_mode"]


def parse_episode_id(spec: str) -> tuple[str, str]:
    """Return (case stem, scene ID) from an episode ID, run folder or episode path."""
    path = Path(spec)
    if path.suffix == ".json" and path.parent.name == "episodes":
        case, scene = path.stem, path.parent.parent.name
    else:
        case, _, scene = str(spec).replace("--", "@").partition("@")
    if not all(re.fullmatch(r"\w+(?:-\w+)*", part) for part in (case, scene)):
        raise ValueError(f"Expected case@scene, case--scene or a scene/episodes/case.json path, got {spec!r}")
    return case, scene


def resolve_episode_path(
    episode_spec: str, *, split: str | None = None, scenes_dir: str | os.PathLike | None = None
) -> Path:
    """Resolve an episode, inheriting missing files from the shared scene tree."""
    root = paths.scenes_root(split, scenes_dir)
    shared = paths.SIMULATOR_ROOT / "scenes"
    supplied = Path(episode_spec).expanduser()
    if not supplied.is_absolute() and not supplied.is_file():
        supplied = paths.SIMULATOR_ROOT / supplied
    if supplied.is_file():
        supplied = supplied.resolve()
        # An existing file can be redirected only if it identifies a scene and case.
        if supplied.parent.name == "episodes" and (scenes_dir is not None or root != shared):
            override = root / supplied.parent.parent.name / "episodes" / supplied.name
            if override.is_file():
                return override.resolve()
        return supplied

    case, scene = parse_episode_id(episode_spec)
    relative = Path(scene) / "episodes" / f"{case}.json"
    roots = (root, shared) if root != shared else (shared,)
    for directory in roots:
        candidate = directory / relative
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Episode {relative} not found in {' or '.join(map(str, roots))}")
