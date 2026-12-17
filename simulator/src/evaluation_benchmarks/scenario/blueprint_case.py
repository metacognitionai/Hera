"""Any batch-1 blueprint case instantiation as a runnable `CaseDefinition`.

One module for every case and layout: the episode JSON (``scenes/<scene_id>/episodes/<CASE>_<slug>.json``,
in git) says everything (scene overlay, objects, characters, volumes, deliveries, story, end); this module
turns it into a `manipulation.demo.CaseDefinition` with the case runtime
(`scenario.case_runtime.CaseRuntimeFactory`):

* scene: the JSON's ``scene`` overlay in the HERA scene folder (`assets.episode_scene_dir`), objects root
  ``objects_root`` (default ``HERA/Objects``), embodiment ``robot.embodiment`` (default ``rfranka``), start
  pose = the ``robot.start`` marker;
* ``object_aliases`` ({generated id: case id}): bodies inside one placement (the items of a prefilled dishwasher,
  registered as ``<placement>.<body>``) get the case's ids;
* object classes: ``pickable_classes`` / ``upright_classes`` / ``round_classes`` / ``fragile_classes`` from
  the JSON (defaults: every class in ``object_classes`` that is not an appliance or fixture is pickable);
* V (set down) targets from ``set_down_targets``: ``{"surface": <surfaces id>}`` (the nearest free spot of
  that surface's footprint, kept level), ``{"spots": [[x, y, z], ...]}`` (explicit spots, e.g. a microwave
  turntable or a sink basin) or ``{"container": <object id>}`` (a free slot of a carry container, only while
  the item is held over it);
* appliances: the JSON ``appliances`` block (`CaseDefinition.appliance_config`);
* outputs: ``outputs/hera_cases/<episode>/<scene_id>/<run>_{outbox.jsonl,summary.json,case_log.jsonl}``.

`list_case_episodes()` finds every instantiation in the repository (the JSONs carrying a ``case_id``);
`scenario.episode_registry.EPISODES` registers each as ``<episode>@<scene_id>`` so `vla.HeraEnv` / `make_env` / the env
server run it by name.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from ..core import assets

ROOT = assets.REPO_ROOT
OUTPUT_ROOT = ROOT / 'outputs' / 'hera_cases'
NON_PICKABLE_CLASSES = ('microwave', 'dishwasher', 'fridge', 'washing_machine', 'blender', 'cabinet', 'drawer',
                        'sink', 'person', 'door', 'table', 'trash_bin', 'laptop', 'book_open', 'plate_static')


def load_config(episode_json) -> Dict[str, Any]:
    from .manager import load_episode_config

    return load_episode_config(str(episode_json))


def episode_name(cfg: Mapping[str, Any], episode_json) -> str:
    """Registry name of an instantiation: ``<episode>@<scene_id>``."""
    return f'{cfg.get("episode")}@{assets.episode_scene_id(episode_json)}'


def list_case_episodes(root: Optional[Path] = None) -> Dict[str, str]:
    """{``<episode>@<scene_id>``: repo-relative JSON path} of every case instantiation in ``scenes/``."""
    base = Path(root or assets.REPO_SCENES_ROOT)
    out: Dict[str, str] = {}
    for path in sorted(base.glob('*/episodes/*.json')):
        try:
            cfg = json.loads(path.read_text())
        except Exception:
            continue
        if not isinstance(cfg, dict) or not cfg.get('case_id'):
            continue
        name = f'{cfg.get("episode")}@{path.parent.parent.name}'
        out[name] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    return out


def output_paths(cfg: Mapping[str, Any], episode_json, run_name: Optional[str] = None) -> Dict[str, Path]:
    scene_id = assets.episode_scene_id(episode_json)
    run = run_name or 'run'
    folder = OUTPUT_ROOT / str(cfg.get('episode')) / scene_id
    return {'dir': folder, 'outbox': folder / f'{run}_outbox.jsonl', 'summary': folder / f'{run}_summary.json',
            'case_log': folder / f'{run}_case_log.jsonl', 'events': folder / f'{run}_events.jsonl'}


def _classes(cfg: Mapping[str, Any]):
    classes = {k: v for k, v in dict(cfg.get('object_classes') or {}).items() if not str(k).startswith('_')}
    pickable = cfg.get('pickable_classes')
    if pickable is None:
        pickable = sorted({c for c in classes.values() if c not in NON_PICKABLE_CLASSES})
    upright = cfg.get('upright_classes', pickable)
    round_ = cfg.get('round_classes')
    if round_ is None:  # a bowl / plate / cup / vase is pinched on its round rim (the library default)
        from ..manipulation.semantics import DEFAULT_ROUND_CLASSES

        round_ = [c for c in upright if c in DEFAULT_ROUND_CLASSES]
    return (tuple(pickable), tuple(upright), tuple(round_), tuple(cfg.get('fragile_classes') or ()))


def set_down_targets(cfg: Mapping[str, Any], runtime=None) -> tuple:
    """`DeliverTarget`s for V from the JSON's ``set_down_targets`` (module docstring)."""
    from .assembly import container_slot_target, surface_spot_target, zone_spots

    surfaces = {k: v for k, v in dict(cfg.get('surfaces') or {}).items() if not str(k).startswith('_')}
    out = []
    for name, spec in dict(cfg.get('set_down_targets') or {}).items():
        if str(name).startswith('_'):
            continue
        spec = dict(spec)
        desc = str(spec.get('description', ''))
        if spec.get('surface'):
            surface = dict(surfaces[spec['surface']])
            if 'aabb' not in surface:
                xs = [p[0] for p in surface['polygon']]
                ys = [p[1] for p in surface['polygon']]
                surface['aabb'] = [[min(xs), min(ys)], [max(xs), max(ys)]]
            zone = {'aabb': spec.get('aabb', surface['aabb']), 'top_z': surface['top_z']}
            inset = float(spec.get('inset_m', 0.08))
            spots = zone_spots(zone, inset_m=inset, spacing_m=float(spec.get('spacing_m', 0.10)))
            # a shaped top: only the grid spots over the top itself, inside its outline (the bounding box's grid set
            # glasses on the waist of a figure-of-eight coffee table, over its edge, E06@kujiale_0122)
            if surface.get('polygon') and not spec.get('aabb'):
                spots = [q for q in spots if _inside_outline(surface['polygon'], q[:2], inset)] or spots
            target = surface_spot_target(name, spots, free_radius_m=float(spec.get('free_radius_m', 0.06)),
                                         description=desc or f'the nearest free spot of {spec["surface"]}',
                                         drop_m=float(spec.get('drop_m', 0.0)))
            if surface.get('polygon') and not spec.get('aabb'):
                target = _where_held(target, surface['polygon'], float(surface['top_z']),
                                     float(spec.get('free_radius_m', 0.06)))
            out.append(target)
        elif spec.get('spots'):
            out.append(surface_spot_target(name, [tuple(float(v) for v in s) for s in spec['spots']],
                                           free_radius_m=float(spec.get('free_radius_m', 0.05)),
                                           description=desc or f'a free spot of {name}',
                                           drop_m=float(spec.get('drop_m', 0.0))))
        elif spec.get('container'):
            out.append(container_slot_target(name, str(spec['container']), spec.get('slot_assignment'),
                                             margin_m=float(spec.get('margin_m', 0.02)),
                                             description=desc or f'a free slot of {spec["container"]}'))
        else:
            raise ValueError(f'set_down_targets.{name}: needs "surface", "spots" or "container"')
        if spec.get('settle_volume'):
            import dataclasses
            from .case_monitors import VolumeSpec

            volume_id = str(spec['settle_volume'])
            volumes = cfg.get('volumes') or {}
            if volume_id not in volumes or spec.get('container'):
                raise ValueError(f'set_down_targets.{name}: settle_volume needs an existing volume and a release spot')
            volume = VolumeSpec.from_config(volume_id, volumes[volume_id])
            prior = out[-1].applies
            out[-1] = dataclasses.replace(
                out[-1], settle_volume=volume_id,
                applies=lambda ctx, v=volume, p=prior: (ctx.grasp.held_object_id is not None
                    and v.watches(ctx.grasp.held_object_id) and (p is None or p(ctx))))
        if spec.get('objects'):
            out[-1] = _only_for(out[-1], [str(o) for o in spec['objects']])
        if spec.get('yaw_deg') is not None:
            # (V sets it down turned this way about Z, upright: a pillow carried turned off the washer's axis lay with a
            # corner against the door glass and the door did not close, E03@kujiale_0058)
            import dataclasses
            import math

            half = math.radians(float(spec['yaw_deg'])) / 2.0
            out[-1] = dataclasses.replace(out[-1], orientation_wxyz=(math.cos(half), 0.0, 0.0, math.sin(half)))
    return tuple(out)


def _only_for(target, objects):
    """A target V considers only while it holds one of `objects` (``set_down_targets.<name>.objects``): M02's kitchen
    counter takes the empty bowl - holding the soup bowl at the microwave's opening, over the counter, V put it down on
    the counter under it rather than on the turntable 0.2 m in."""
    import dataclasses

    prior = target.applies

    def applies(ctx):
        return ctx.grasp.held_object_id in objects and (prior is None or bool(prior(ctx)))

    return dataclasses.replace(target, applies=applies)


def _where_held(target, poly, top_z: float, free_radius_m: float, margin_m: float = 0.04, clearance_m: float = 0.003):
    """A surface target that sets the object down right under where it is held when that is on the top (inside its
    outline, `margin_m` in) and free, else on the target's nearest grid spot: the grid's nearest spot near a table's
    pointed end lay 0.4 m off, in front of the other person (E06@kujiale_0110)."""
    import numpy as np

    from .assembly import carried_ids

    grid_position = target.position

    def position(ctx):
        held = ctx.grasp.held_object_id
        if held is not None:
            here = np.asarray(ctx.registry.position(held), dtype=float)
            if _inside_outline(poly, here[:2], margin_m):
                # what stands on the top under the held object (a pile of books): it goes down onto that, not into it -
                # the place's landing lift looks only 3 cm over the top, and the second book and the laptop went into
                # the pile (M11@kujiale_0101)
                on = _support_under(ctx, held)
                if on is not None and on > top_z + 0.01:
                    # DeliverTarget positions describe the object's underside, just as for a bare top.
                    return np.array([here[0], here[1], on + clearance_m])
            carried = carried_ids(ctx, held)   # (a held caddy's contents do not take the spot under it)
            others = [np.asarray(ctx.registry.position(o), dtype=float) for o in ctx.registry.dynamic_ids()
                      if o != held and o not in carried]
            free = not any(abs(p[2] - top_z) < 0.10 and math.hypot(p[0] - here[0], p[1] - here[1]) < free_radius_m
                           for p in others)
            if free and _inside_outline(poly, here[:2], margin_m):
                return np.array([here[0], here[1], top_z + clearance_m])
        return grid_position(ctx)

    target.position = position
    return target


def _support_under(ctx, held: str):
    """The highest collider top under the held object's footprint, below its underside (PhysX raycasts:
    `GraspManager._support_height`); None sim-free or when nothing is hit."""
    import numpy as np

    obj = ctx.registry.get(held)
    low, high = (np.asarray(v, dtype=float) for v in ctx.registry.bbox(held))
    pts = np.array([[x, y, low[2]] for x in (low[0], high[0]) for y in (low[1], high[1])])
    try:
        # A held object may already be only millimetres above its support. The query itself
        # excludes its own body, the robot, and collider surfaces above this underside.
        return ctx.grasp._support_height(pts, float(low[2]),
                                         (obj.placement_path, obj.anchor_path()) if obj is not None else ())
    except Exception:  # noqa: BLE001 - a scene without the PhysX query interface
        return None


def _inside_outline(poly, xy, margin_m: float) -> bool:
    """`xy` inside the polygon and at least `margin_m` from its edges."""
    x, y = float(xy[0]), float(xy[1])
    inside = False
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y) and x1 + (y - y1) * (x2 - x1) / ((y2 - y1) or 1e-12) > x:
            inside = not inside
        ex, ey = x2 - x1, y2 - y1
        t = max(0.0, min(1.0, ((x - x1) * ex + (y - y1) * ey) / max(ex * ex + ey * ey, 1e-12)))
        if math.hypot(x - (x1 + t * ex), y - (y1 + t * ey)) < margin_m:
            return False
    return inside


def build_case(episode_json, run_name: Optional[str] = None, scene=None, profile: Optional[str] = None,
               skill: Optional[str] = None, social_mode=None, auto_ack=None, skill_place_base: bool = True):
    """The instantiation as a `manipulation.demo.CaseDefinition` (module docstring)."""
    from ..manipulation.demo import CaseDefinition
    from ..manipulation.manipulation_mode import merged_carry_overrides, original_grasp_options
    from .assembly import episode_appliance_config, episode_start_pose
    from .case_runtime import CaseRuntimeFactory

    episode_json = Path(episode_json)
    if not episode_json.is_absolute():
        episode_json = ROOT / episode_json
    cfg = load_config(episode_json)
    if not cfg.get('case_id'):
        raise ValueError(f'{episode_json}: not a blueprint case episode (no "case_id")')
    if skill is not None:
        raise ValueError('blueprint cases have no skill sub-episodes')
    scene_dir = assets.episode_scene_dir(episode_json)
    scene_id = assets.episode_scene_id(episode_json)
    if scene is None:
        scene = scene_dir / str(cfg['scene'])
    run = run_name or f'{cfg["episode"]}_{scene_id}'
    paths = output_paths(cfg, episode_json, run)
    runtime = CaseRuntimeFactory(
        str(episode_json), profile=profile, outbox_path=str(paths['outbox']), summary_path=str(paths['summary']),
        case_log_path=str(paths['case_log']), social_mode=social_mode, auto_ack=auto_ack,
        place_base=skill_place_base, scene_dir=str(scene_dir))
    start = episode_start_pose(cfg)
    runtime.spawn_pose = start
    pickable, upright, round_, fragile = _classes(cfg)
    robot = dict(cfg.get('robot') or {})
    return CaseDefinition(
        name=f'{cfg["episode"]}@{scene_id}',
        scene=str(scene),
        objects_root=str(cfg.get('objects_root', 'HERA/Objects')),
        pickable_classes=pickable, upright_classes=upright, round_classes=round_, fragile_classes=fragile,
        class_overrides={k: v for k, v in dict(cfg.get('object_classes') or {}).items()
                         if not str(k).startswith('_')},
        start_xy_yaw_deg=start,
        operator_hints=tuple(cfg.get('operator_hints') or ()),
        deliver_targets=set_down_targets(cfg, runtime),
        notes=str(cfg.get('notes', cfg.get('title', ''))),
        embodiment=str(robot.get('embodiment', 'rfranka')),
        runtime=runtime,
        appliance_config=episode_appliance_config(cfg),
        aliases={str(k): str(v) for k, v in dict(cfg.get('object_aliases') or {}).items() if not str(k).startswith('_')},
        kit_extensions=kit_extensions(cfg),
        # all-magic mode only: the original magic grasp's carry overrides and options (b0e3d930 build_case)
        magic_carry_overrides=merged_carry_overrides(cfg),
        magic_grasp_options=original_grasp_options(cfg),
    )


def kit_extensions(cfg: Mapping[str, Any]) -> tuple:
    """Kit extensions the episode's placements need before the scene loads: ``omni.flowusd`` when a placement is a
    visual-effect layer (``fx: true``, or a library asset whose id starts with ``fx_``)."""
    fx = any(spec.get('fx') or str(spec.get('asset', '')).startswith('fx_')
             for oid, spec in dict(cfg.get('placements') or {}).items()
             if not str(oid).startswith('_') and isinstance(spec, Mapping))
    return ('omni.flowusd',) if fx else ()
