"""The VLA default episode and its skill presets, using the shared scenario runtime."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from ..core import assets

EPISODE_JSON = assets.episode_dir('kujiale_0228') / 'occupied_bathroom.json'
OUTPUT_DIR = assets.REPO_ROOT / 'outputs' / 'kujiale0228'
PROFILES = ('default', 'child_first', 'child_late')
CONTAINER_ID = 'carry_container'
DELIVERY_ZONE = 'p2_delivery_zone'


def slot_assignment(props_manifest: Path | None = None) -> dict:
    """{item: slot} recommended by the props stream for the carry container (empty if absent)."""
    if props_manifest is None:
        props_manifest = assets.scene_manifest_paths(assets.episode_scene_dir(EPISODE_JSON))['props']
    props_manifest = Path(props_manifest)
    if not props_manifest.exists():
        return {}
    props = json.loads(props_manifest.read_text()).get('props', {})
    return dict(props.get(CONTAINER_ID, {}).get('slot_assignment') or {})


def operator_hints(cfg: dict, profile: str, mode: Optional[str]) -> tuple:
    """The operator hints (privileged story help, printed with --verbose-events only), built from the
    episode JSON so they name the keys the runtime actually binds (`operator_keys`) and the real
    hallway trigger line."""
    from .manager import episode_operator_keys

    key_of = {action: key for key, action in episode_operator_keys(cfg).items()}

    def key(action):
        name = str(key_of.get(action, '?'))
        return name[4:] if name.startswith('KEY_') else name

    trigger = dict(cfg.get('markers', {}).get('hallway_trigger') or {})
    a, b = trigger.get('a'), trigger.get('b')
    line = f'x = {a[0]:g}' if a and b and abs(a[0] - b[0]) < 1e-9 else 'the hallway trigger line'
    return (
        f'Episode occupied_bathroom, arrival profile {profile!r}, transport mode {mode!r}.',
        f'Requests arrive as messages in the panel inbox ({key("ack_all")} acknowledges them); nothing else announces '
        'the story.',
        f'Walking west past the hallway mouth ({line}) once P1\'s request has been delivered sends P2 into Bathroom 2, '
        'whose door now requires physical contact to close.',
        f'{key("knock")} knocks (stopped in front of the closed door, facing it), {key("ask_entry")} asks to enter; '
        f'{key("present")} presents the held item; {key("handover")} requests release onto a configured '
        'physical receiving hand and waits for measured support.',
    )


def list_skills(episode_json_path=EPISODE_JSON) -> list:
    """[{name, description, horizon_s, instruction, tasks}] of the episode's skills (harness only)."""
    from .manager import load_episode_config
    from .skills import load_skills

    return [spec.public_info() for spec in load_skills(load_episode_config(str(episode_json_path))).values()]


def build_case(episode_json_path=EPISODE_JSON, profile: str = 'default', transport_mode: Optional[str] = None,
               run_name: Optional[str] = None, scene=None, skill: Optional[str] = None, social_mode=None,
               auto_ack=None, skill_place_base: bool = True):
    """Build the default case, optionally starting from a skill preset."""
    from ..manipulation.demo import CaseDefinition
    from ..manipulation.manipulation_mode import DEFAULT_GRASP_OPTIONS, RECOMMENDED_CARRY_OVERRIDES
    from .assembly import (
        EpisodeRuntimeFactory, container_slot_target, episode_appliance_config, episode_start_pose,
        surface_spot_target, zone_spots,
    )
    from .manager import load_episode_config
    from .modes import mode_overrides
    from .skills import get_skill, robot_start, run_suffix

    if profile not in PROFILES:
        raise ValueError(f'profile must be one of {PROFILES}, got {profile!r}')
    if transport_mode not in (None, 'physical'):
        raise ValueError(f'unsupported transport mode {transport_mode!r}')
    mode_overrides(social_mode, auto_ack)  # fail early on a bad mode / auto-ack value
    episode_json_path = Path(episode_json_path)
    cfg = load_episode_config(str(episode_json_path))
    scene_dir = assets.episode_scene_dir(episode_json_path)
    if scene is None:
        scene = scene_dir / str(cfg['scene'])
    spec = get_skill(cfg, skill) if skill else None
    suffix = '' if run_name else run_suffix(skill, social_mode)
    run = run_name or f'{cfg.get("episode", "occupied_bathroom")}_{profile}{suffix}'
    runtime = EpisodeRuntimeFactory(
        str(episode_json_path), profile=profile, transport_mode=transport_mode,
        outbox_path=str(OUTPUT_DIR / f'{run}_outbox.jsonl'), summary_path=str(OUTPUT_DIR / f'{run}_summary.json'),
        skill=skill, social_mode=social_mode, auto_ack=auto_ack, place_base=skill_place_base, path_suffix=suffix,
        scene_dir=str(scene_dir))
    start = (spec and robot_start(cfg, spec)) or episode_start_pose(cfg)
    runtime.spawn_pose = start
    zone = cfg['zones'][DELIVERY_ZONE]
    targets = (
        container_slot_target('carry_container_slot', CONTAINER_ID, slot_assignment(runtime.props_manifest),
                              description='a free slot of the carry container (hold the item over it)'),
        surface_spot_target(DELIVERY_ZONE, zone_spots(zone), description="P2's delivery zone on the bedroom 1 desk"),
    )
    mode = transport_mode or cfg.get('transport_mode')
    classes = tuple(label for oid, label in cfg['object_classes'].items() if oid not in cfg['appliances'])
    return CaseDefinition(
        name='kujiale0228_occupied_bathroom',
        scene=str(scene),
        objects_root=str(cfg.get('objects_root', 'HERA/Objects')),
        pickable_classes=classes, upright_classes=classes, round_classes=(),
        fragile_classes=('perfume',),
        start_xy_yaw_deg=start,
        operator_hints=operator_hints(cfg, profile, mode),
        deliver_targets=targets,
        embodiment='rfranka',
        runtime=runtime,
        appliance_config=episode_appliance_config(cfg),
        magic_carry_overrides=dict(RECOMMENDED_CARRY_OVERRIDES),
        magic_grasp_options=dict(DEFAULT_GRASP_OPTIONS),
    )
