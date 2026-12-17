"""ScenarioManager: the episode runtime that composes the scenario mechanisms (MECH §1-8, DESIGN §6).

The manager is configured **entirely** from the episode JSON (DESIGN §4) and talks to the world only
through a `WorldAdapter` (robot pose/velocity, held object, object poses, door joint, raycaster,
characters, perception / container / handover hooks, delegated robot actions). Unit tests drive it
with fakes; in the simulator an adapter wraps `manipulation.demo.DemoContext` and the physical
components (`scenario.perception`, `scenario.containers`, `scenario.handover`,
`characters.CharacterDirector`). Nothing episode-specific is hard-coded here.

Per update (``update(sim_time)``, called from ``on_tick``), in this order:

1. episode clock (time since the last reset; a reset restarts it at 0), `world.update_characters`;
2. robot snapshot (pose, speed, yaw rate; finite differences when the adapter has no velocity),
   held-object and container-content transitions (pickups, loads, loaded carries, unloads);
3. story events (`manipulation.events.EventScheduler`, insertion order = deterministic tie-break)
   compiled from ``story.events`` conditions; then pending character moves (seat / route checks);
4. door occupancy state machines (``<OCC>_OUTSIDE -> <OCC>_ENTERING -> <OCC>_INSIDE -> DOOR_CLOSING
   -> OCCUPIED``);
5. social actions in progress (knock duration), articulation acknowledgements in progress (an
   ``operate`` / ``open`` / ``close`` completes on the **measured** joint state, MECH §1), then
   dialogue delivery (tasks are issued by the delivery of their message);
6. zone-task settle checks, privacy checks, and finally termination (after this update's messages).

Blocked transitions never fake progress: they pause and log ``scenario_blocked`` once per onset
(``scenario_unblocked`` when resolved), also collected in the evaluator summary.

Time base (one clock per record key): the scenario runs on **episode time** — simulation seconds
since the first update after the last (re)start (``update(sim_time)`` minus the first `sim_time`
it saw, so a reset restarts it at 0 and a replay is bit-identical). Every record the manager and its
components log carries it as ``episode_time``; ``sim_time`` in the same event log is left to the
log's own clock (`DemoContext`: step * dt, never reset). Policy-facing envelopes and action results
and the evaluator summary carry episode time (their ``sim_time`` field; the summary says so in
``time_base``).

Door state (MECH §2) comes from the world's articulation registry, never from a second tolerance:
`WorldAdapter.appliance_state` ('closed' | 'ajar' | 'open', the registry's per-door band around its
own closed position), `door_opening_deg` (travel from closed) and `appliance_target` (last command).

Policy boundary (MECH §1): `observation()` returns only sensor pass-through, the robot's own
proprioception (joint states, controller status, tool point in the base frame; no world poses),
delivered messages, action results and the perception hook's known objects. `status()` and
`summary()` are privileged.

Configuration keys read (all under the episode JSON; see tests/fixtures/occupied_bathroom_logic.json):

``episode``, ``script`` (relative to the JSON), ``markers``, ``zones`` (+ ``zones.rooms``; a
``{"union": [...]}`` zone joins several), ``room_order`` (optional room lookup priority), ``routes``,
``characters``, ``dialogue`` (``conversation_range_m``, ``same_room_required``, ``door_session_s``,
``knock_duration_s``, ``utterances``, ``extra_utterances``, ``profiles``, ``profile``,
``speaker_ids``), ``social`` (knock tunables, ``door_id`` or ``doors``, ``knock_anchor``,
``responses`` {first, repeat, no_knock} (default: the utterances triggered by the interaction names
in `_DOOR_RESPONSE_EVENTS`), ``interaction_range_m`` or ``presentation_range_m``,
``handover_range_m`` (the one handover range: the HandoverManager is built from the same key),
``handover_from`` 'tool'|'base', ``handover_to`` 'receive'|'hand_or_torso', optional
``substitutions``), ``tasks`` (flat or ``goal`` form, + ``priority``),
``calibration`` (``fallback_child_move_s``, ``horizon_s``, ``route_clear_radius_m``,
``relocation_threshold_m``, ``door_close_timeout_s``, ``operate_timeout_s``, ``operate_confirm_s``;
a legacy ``closed_tolerance_deg`` is only checked against the door's ``appliances`` entry),
``transport_mode``, ``containers`` (default: ``object_classes`` entries of class 'container'),
``robot.footprint`` (``base_x/base_y``: the base rectangle for the sweep clearance;
``arm_root_xy`` / ``arm_axis_xy``: where the arm leaves the base and which way it telescopes, base
frame, so the arm and tool are kept out of a closing door's sweep too; ``swept_radius_m`` or
``swept_radius_stowed_m``: the radius characters keep from the robot), ``operator_keys``
({key: action}, default `DEFAULT_OPERATOR_KEYS`), ``privacy`` and ``story``:

.. code-block:: json

    "story": {
      "occupancy": {"<door_id>": {"occupant": "P2", "route": "P2_to_inside", "final_yaw_deg": -90,
                    "inside_zone": "bathroom2_interior", "clear_zone": "bathroom2_beyond_sweep",
                    "sweep_zone": "door_sweep", "private_zone": "bathroom2_interior"}},
      "events": {"<name>": {"when": <condition>, "action": {"start_occupancy": "<door_id>"} |
                                                        {"move": {"character", "route", "seat"}}}}
    }

The scene stream's flat form is translated by `canonical_story` (entries ``{trigger: {line | zone_enter},
requires: ["delivered:ID", "completed:T", "state:P2_OUTSIDE", ...], character, route, seat?, once,
fallbacks?}`` plus a door entry ``{door, after: "<OCC>_INSIDE", requires_clear_zone}`` and the
``privacy`` block ``{zone, door, occupant}``).

Conditions: ``{"all": [...]}``, ``{"any": [...]}``, ``{"not": c}``; level facts ``{"delivered": id}``,
``{"task_issued": id}``, ``{"task_completed": id}``, ``{"occupancy_state": [door, state]}``,
``{"object_collected": id}``, ``{"event_fired": name}``, ``{"after_task_s": {"task", "delay_s"}}``,
``{"after_event_s": {"event", "delay_s"}}`` (`events.AfterEventSeconds`), ``{"at": t}``
(`events.AtTime`), ``{"robot_in": zone}``; edge facts ``{"line_crossed": marker}`` (swept,
direction-aware: `events.LineCrossing` with a gate) and ``{"robot_enters": zone}`` (entry after
being outside: `events.RegionEnter` with a gate). Inside an ``all``, edge facts are armed only while
the sibling level facts hold, so "once X, the robot *next* enters Y" is literal. ``delay_s`` may
name a ``calibration`` key. All of them run on the scheduler's sim time (= episode time).

Integration: `ScenarioManager(config, world=DemoWorldAdapter(ctx, director, perception, containers,
handover))` or ``world_factory=lambda ctx: DemoWorldAdapter(ctx, ...)``; build the
`HandoverManager` with ``accept=manager.handover_veto`` so operator handovers follow the same
identity rules (handovers made outside `act()` are still booked by polling possession).

Pure Python + numpy; importable before SimulationApp.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..manipulation.articulation import ApplianceManager
from ..manipulation.grasp import contact_observable, release_observable
from ..manipulation.manipulation_mode import is_all_magic, public_rejection, public_failure_reason
from ..manipulation.events import (
    AfterEventSeconds, AllOf, AnyOf, AtTime, EventLog, EventScheduler, LineCrossing, Predicate, RegionEnter, Trigger,
    WorldState,
)
from .dialogue import DialogueManager, RoomMap, build_utterances, load_script_utterances, resolve_profile
from .evaluator import Evaluator
from .geometry import Zone, distance_point_to_polyline, receive_point, wrap_angle, yaw_from_quat_wxyz
from .messages import ActionResults, Outbox
from .modes import (
    any_gesture, command_disabled, compound_ask, disabled_commands, is_default, mode_overrides, mode_report,
    public_mode_spec, resolve_auto_ack, resolve_social_modes, strip_mode_overrides,
)
from .runtime import EpisodeRuntime
from .social import DoorConfig, SocialActions, SubstitutionRule, door_config_from_dict
from .tasks import DELIVER_TO_ZONE, HANDOVER, TaskBook

# generic policy-facing error codes
HANDOVER_FAILED = 'handover_failed'
HANDOVER_REFUSED = 'handover_refused'
UNSUPPORTED_ACTION = 'unsupported_action'
INVALID_ACTION = 'invalid_action'
OPERATE_FAILED = 'operate_failed'

SOCIAL_ACTIONS = ('knock', 'say', 'ask_entry', 'present', 'handover', 'ack', 'ack_all')
DELEGATED_ACTIONS = ('grasp', 'release', 'place', 'put_back', 'deliver', 'operate', 'open', 'close',
                     'toggle', 'start', 'turn_on', 'place_in_container')
ARTICULATION_ACTIONS = ('operate', 'open', 'close', 'toggle')  # acknowledged on the measured joint state
# Keys naming the object of a delegated action, in lookup order ('arg' is the demo's '<type>:<arg>'
# form). One list for `ScenarioManager._delegate` and `DemoWorldAdapter.robot_action`, so an action
# the adapter executes is also the one the privacy check sees (and vice versa).
ACTION_TARGET_KEYS = ('object_id', 'appliance_id', 'target_id', 'arg')

# Operator keys of the episode actions (carb key names). Chosen off Isaac Sim's bare-key hotkeys,
# which fire alongside the teleop because TeleopKeyboard observes keys without consuming them:
# F focus (moves the active viewport camera, i.e. a robot sensor prim on views 2/3/4), P parent,
# H hide, Q/W/E/R toolbar tools and RMB fly, S snap (docs/kujiale0228 dev_log, integration fixes).
DEFAULT_OPERATOR_KEYS = {'Y': 'knock', 'KEY_5': 'ask_entry', 'KEY_6': 'present', 'KEY_7': 'handover',
                         'M': 'ack_all'}

# occupancy state suffixes (MECH §2); the first three are prefixed with the occupant id
OUTSIDE, ENTERING, INSIDE, DOOR_CLOSING, OCCUPIED = 'OUTSIDE', 'ENTERING', 'INSIDE', 'DOOR_CLOSING', 'OCCUPIED'


def episode_operator_keys(cfg: Mapping[str, Any]) -> Dict[str, str]:
    """{carb key name: action}: the episode JSON's ``operator_keys`` (``_`` comment keys dropped), else
    `DEFAULT_OPERATOR_KEYS` (off Isaac Sim's bare-key hotkeys). One resolution for the runtime's
    key bindings and anything that describes them (the episode's operator hints)."""
    keys = {k: v for k, v in dict(cfg.get('operator_keys') or {}).items() if not str(k).startswith('_')}
    return keys or dict(DEFAULT_OPERATOR_KEYS)


def action_target_id(params: Mapping[str, Any]) -> Optional[str]:
    """The object a delegated action names (first present key of `ACTION_TARGET_KEYS`)."""
    for key in ACTION_TARGET_KEYS:
        value = params.get(key)
        if value not in (None, ''):
            return str(value)
    return None


def default_handover_range_m() -> float:
    """The one default handover range, `scenario.handover.DEFAULT_HANDOVER_RANGE_M` (also the
    `HandoverManager` default), so the manager's candidate choice and the HandoverManager's range
    check cannot disagree when an episode omits the key (finding R11)."""
    from .handover import DEFAULT_HANDOVER_RANGE_M

    return float(DEFAULT_HANDOVER_RANGE_M)


def handover_range_from_config(cfg: Mapping[str, Any]) -> float:
    """``social.handover_range_m`` of an episode (the source of truth), else `default_handover_range_m`;
    the same resolution as `scenario.handover.handover_range` (used by scenario.assembly)."""
    from .handover import handover_range

    return float(handover_range(dict(cfg.get('social') or {})))


# ----------------------------------------------------------------------
# configuration helpers
# ----------------------------------------------------------------------

def load_episode_config(path: str) -> Dict[str, Any]:
    """Read the episode JSON; records its directory as ``_base_dir`` (for the script path, which is relative
    to the JSON). Its scene keys (``scene``, ``base_scene``, ``characters.<id>.asset``) resolve against the
    HERA scene folder instead (`assets.episode_scene_dir(path)`; `scenario.assembly` reads the manifests there)."""
    with open(path, encoding='utf-8') as f:
        cfg = json.load(f)
    cfg['_base_dir'] = os.path.dirname(os.path.abspath(path))
    return cfg


def deep_merge(base: Mapping[str, Any], overrides: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Recursive dict merge (overrides win; lists are replaced)."""
    out = dict(base)
    for key, value in dict(overrides or {}).items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _is_zone_cfg(cfg: Any) -> bool:
    return isinstance(cfg, (list, tuple)) or (isinstance(cfg, Mapping) and any(
        k in cfg for k in ('aabb', 'polygon', 'circle', 'union')))


def parse_zones(zones_cfg: Mapping[str, Any]) -> Dict[str, Tuple[Zone, ...]]:
    """Episode zones -> {name: (Zone, ...)} (a ``{"union": [...]}`` entry yields several zones; union
    members may name other zones). ``rooms`` and annotations are skipped."""
    raw = {k: v for k, v in dict(zones_cfg or {}).items() if k != 'rooms' and _is_zone_cfg(v)}
    out: Dict[str, Tuple[Zone, ...]] = {}

    def build(name, cfg, depth=0):
        if depth > 8:
            raise ValueError(f'zone {name!r}: union nesting too deep')
        if isinstance(cfg, Mapping) and 'union' in cfg:
            parts: List[Zone] = []
            for member in cfg['union']:
                parts.extend(build(member, raw[member], depth + 1) if isinstance(member, str) else
                             build(name, member, depth + 1))
            return tuple(parts)
        return (Zone.from_config(cfg, name=name),)

    for name, cfg in raw.items():
        out[name] = build(name, cfg)
    return out


def zone_distance(zone: Zone, xy: Sequence[float]) -> float:
    """Planar distance from `xy` to the zone (0 inside)."""
    if zone.contains(xy[:2]):
        return 0.0
    x, y = float(xy[0]), float(xy[1])
    if zone.kind == 'circle':
        return max(0.0, math.hypot(x - zone.center[0], y - zone.center[1]) - zone.radius)
    if zone.kind == 'aabb':
        (x0, y0), (x1, y1) = zone.points
        dx = max(x0 - x, 0.0, x - x1)
        dy = max(y0 - y, 0.0, y - y1)
        return math.hypot(dx, dy)
    ring = list(zone.points) + [zone.points[0]]
    return distance_point_to_polyline((x, y), ring)


def zones_contain(zones: Sequence[Zone], point: Sequence[float]) -> bool:
    return any(z.contains(point) for z in zones)


def zones_distance(zones: Sequence[Zone], xy: Sequence[float]) -> float:
    return min((zone_distance(z, xy) for z in zones), default=math.inf)


def line_marker(marker: Mapping[str, Any]) -> Tuple[Tuple[float, float], Tuple[float, float], Any]:
    """(a, b, direction) of a marker ``{"a"|"p0", "b"|"p1", "direction": "west" | [dx, dy] | +1/-1/0 |
    "normal": [dx, dy]}`` for `manipulation.events.LineCrossing`, which resolves the direction
    (compass word, travel vector or crossing sign; 0 = either way) against the segment."""
    a = marker.get('a', marker.get('p0'))
    b = marker.get('b', marker.get('p1'))
    if a is None or b is None:
        raise KeyError(f'line marker needs a/b (or p0/p1): {marker!r}')
    a, b = (float(a[0]), float(a[1])), (float(b[0]), float(b[1]))
    direction = marker.get('direction', marker.get('normal'))
    if direction is None:
        return a, b, 0
    if isinstance(direction, (int, float)) and not isinstance(direction, bool) and direction != 0:
        direction = int(math.copysign(1, direction))
    return a, b, direction


def marker_xy(marker: Any) -> Tuple[float, float]:
    if isinstance(marker, Mapping):
        p = marker.get('xy', marker.get('xyz'))
    else:
        p = marker
    return float(p[0]), float(p[1])


def route_points(routes: Mapping[str, Any], route: Any) -> List[Tuple[float, float]]:
    """A route name (``routes[name]`` as a point list or ``{"waypoints": [...]}``) or an inline list."""
    if isinstance(route, str):
        if route not in routes:
            raise KeyError(f'unknown route {route!r}')
        route = routes[route]
    if isinstance(route, Mapping):
        route = route.get('waypoints', route.get('points'))
    return [(float(p[0]), float(p[1])) for p in route]


_REQUIRE_PREFIXES = {'delivered': 'delivered', 'completed': 'task_completed', 'issued': 'task_issued',
                     'fired': 'event_fired', 'collected': 'object_collected'}


def canonical_story(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """The episode's ``story`` block in canonical form ``{'occupancy': {...}, 'events': {...}}``.

    Canonical blocks pass through. The flat form written by the scene stream is translated:

    * a door entry ``{door, after: '<OCC>_INSIDE', requires_clear_zone, clear_zone?}`` plus the
      ``privacy`` block ``{zone, door, occupant}`` define the occupancy of that door; the entry whose
      ``character`` is the occupant provides the route and becomes the ``start_occupancy`` event;
    * every other entry with ``character`` and ``seat`` becomes a ``move`` event;
    * ``trigger`` ``{line: marker, direction?}`` -> ``line_crossed``; ``{zone_enter: zone}`` ->
      ``robot_enters``; ``requires`` strings ``delivered:ID``, ``completed:T``, ``issued:T``,
      ``fired:E``, ``collected:O`` and ``state:<STATE>`` become level facts gating the trigger;
    * ``fallbacks``: ``<x>_already_collected`` -> the moving character's own handover objects were
      collected; ``delay_after_<x>_s: N`` -> N s after the first ``completed:`` requirement; each
      fallback is an alternative to the trigger that keeps the ``requires`` facts.
    """
    story = dict(cfg.get('story') or {})
    if 'events' in story or 'occupancy' in story:
        return story
    privacy = dict(cfg.get('privacy') or {})
    routes = dict(cfg.get('routes') or {})
    characters = dict(cfg.get('characters') or {})
    tasks = dict(cfg.get('tasks') or {})
    entries = {k: dict(v) for k, v in story.items() if isinstance(v, Mapping) and not k.startswith('_')}

    occupancy: Dict[str, Dict[str, Any]] = {}
    for name, e in entries.items():
        if 'door' not in e or 'character' in e:
            continue
        door = e['door']
        occupant = privacy.get('occupant') if privacy.get('door', door) == door else None
        after = str(e.get('after', ''))
        if occupant is None and after.endswith('_INSIDE'):
            occupant = after[:-len('_INSIDE')]
        if occupant is None:
            raise KeyError(f'story entry {name!r}: cannot tell who occupies {door!r}')
        start = next((v for v in entries.values() if v.get('character') == occupant and not v.get('seat')), None)
        if start is None or 'route' not in start:
            raise KeyError(f'story: no entry walks occupant {occupant!r} through {door!r}')
        final_yaw = dict(routes.get(start['route']) or {}).get('final_yaw_deg') \
            if isinstance(routes.get(start['route']), Mapping) else None
        if final_yaw is None:
            final_yaw = dict(dict(characters.get(occupant) or {}).get('final') or {}).get('yaw_deg')
        inside = e.get('inside_zone', privacy.get('zone'))
        occ = {'occupant': occupant, 'route': start['route'], 'inside_zone': inside,
               'sweep_zone': e.get('requires_clear_zone', e.get('sweep_zone')),
               'private_zone': privacy.get('zone', inside)}
        for key in ('clear_zone', 'robot_radius_m', 'person_radius_m', 'confirm_s', 'close_timeout_s'):
            if key in e:
                occ[key] = e[key]
        if final_yaw is not None:
            occ['final_yaw_deg'] = final_yaw
        occupancy[door] = occ

    def state_fact(state: str) -> Dict[str, Any]:
        for door, occ in occupancy.items():
            if state.startswith(occ['occupant'] + '_') or state in ('DOOR_CLOSING', 'OCCUPIED'):
                return {'occupancy_state': [door, state]}
        raise KeyError(f'story: no occupancy has a state {state!r}')

    def require_facts(requires) -> List[Dict[str, Any]]:
        facts = []
        for item in requires or ():
            prefix, _, value = str(item).partition(':')
            if prefix == 'state':
                facts.append(state_fact(value))
            elif prefix in _REQUIRE_PREFIXES:
                facts.append({_REQUIRE_PREFIXES[prefix]: value})
            else:
                raise ValueError(f'story: unknown requirement {item!r}')
        return facts

    def trigger_fact(trigger) -> Dict[str, Any]:
        trigger = dict(trigger or {})
        if 'line' in trigger:
            marker = trigger['line']
            if 'direction' in trigger:
                base = dict(dict(cfg.get('markers') or {}).get(marker) or {})
                base['direction'] = trigger['direction']
                return {'line_crossed': base}
            return {'line_crossed': marker}
        if 'zone_enter' in trigger:
            return {'robot_enters': trigger['zone_enter']}
        if 'at' in trigger:
            return {'at': trigger['at']}
        raise ValueError(f'story: unsupported trigger {trigger!r}')

    events: Dict[str, Dict[str, Any]] = {}
    for name, e in entries.items():
        if 'character' not in e:
            continue
        facts = require_facts(e.get('requires'))
        main = {'all': [trigger_fact(e['trigger'])] + facts} if e.get('trigger') else {'all': facts}
        alternatives = []
        character = e['character']
        for key, value in dict(e.get('fallbacks') or {}).items():
            if key.endswith('_already_collected') or key.endswith('_collected'):
                owned = [o for t in tasks.values() if isinstance(t, Mapping)
                         for o in _task_objects_for(t, character)]
                if isinstance(value, (list, tuple)):
                    owned = list(value)
                if owned:
                    alternatives.append({'all': facts + [{'any': [{'object_collected': o} for o in owned]}]})
            elif key.startswith('delay_after') and isinstance(value, (int, float)):
                task = next((f['task_completed'] for f in facts if 'task_completed' in f), None)
                if task is None:
                    raise KeyError(f'story entry {name!r}: fallback {key!r} needs a completed: requirement')
                alternatives.append({'all': facts + [{'after_task_s': {'task': task, 'delay_s': float(value)}}]})
        when = {'any': [main] + alternatives} if alternatives else main
        event = {'when': when, 'once': bool(e.get('once', True))}
        if 'enabled' in e:  # a skill disables story events (eval-modes design §7.3)
            event['enabled'] = bool(e['enabled'])
        occ_door = next((d for d, o in occupancy.items() if o['occupant'] == character and not e.get('seat')), None)
        if occ_door is not None:
            event['action'] = {'start_occupancy': occ_door}
        else:
            move = {'character': character, 'route': e.get('route'), 'seat': e.get('seat')}
            event['action'] = {'move': move, 'require_route_clear': bool(e.get('require_route_clear', True))}
        if e.get('description') or e.get('note'):
            event['description'] = str(e.get('description') or e.get('note'))
        events[name] = event
    return {'occupancy': occupancy, 'events': events}


def _task_objects_for(task_cfg: Mapping[str, Any], person: str) -> List[str]:
    """Objects of a handover task whose recipient is `person` (flat or ``goal`` form)."""
    goal = dict(task_cfg.get('goal') or {})
    recipient = task_cfg.get('recipient', goal.get('recipient'))
    kind = task_cfg.get('kind', goal.get('type'))
    if recipient != person or kind not in ('handover', None):
        return []
    return list(goal.get('accepted_objects') or task_cfg.get('objects') or ())


# ----------------------------------------------------------------------
# world adapter
# ----------------------------------------------------------------------

class WorldAdapter:
    """World access for the `ScenarioManager` (subclass and override what the world supports).

    Units: metres, radians (yaw), degrees for door angles. Everything returned here is privileged
    except `sensor_observation`, `proprioception` and `known_objects`.
    """

    raycaster = None  # scenario.geometry.Raycaster (PhysxRaycaster in the sim)

    # --- robot ------------------------------------------------------------
    def robot_pose(self) -> Tuple[Sequence[float], float]:
        """((x, y, z) of the base, yaw rad)."""
        raise NotImplementedError

    def robot_velocity(self) -> Optional[Tuple[float, float]]:
        """(planar speed m/s, yaw rate rad/s) or None to let the manager difference poses."""
        return None

    def tool_position(self) -> Optional[Sequence[float]]:
        return None

    def held_object(self) -> Optional[str]:
        return None

    def ignore_prefixes(self) -> Sequence[str]:
        """Prim path prefixes a scene query must skip (the robot, the object it holds)."""
        return ()

    # --- objects ----------------------------------------------------------
    def object_position(self, object_id: str) -> Optional[Sequence[float]]:
        return None

    def object_bottom_center(self, object_id: str) -> Optional[Sequence[float]]:
        """Measured bounding-box bottom centre, used to verify a physical set-down."""
        return None

    def object_speed(self, object_id: str) -> float:
        return 0.0

    def object_released(self, object_id: str) -> bool:
        """Not held by the gripper and not attached to a carried container."""
        return self.held_object() != object_id

    def object_possessor(self, object_id: str) -> Optional[str]:
        """Person holding the object after a handover (possession), else None."""
        return None

    def container_ids(self) -> Sequence[str]:
        return ()

    def container_contents(self, container_id: str) -> Sequence[str]:
        return ()

    # --- doors and other articulated objects ---------------------------------
    def appliance_state(self, object_id: str) -> Optional[str]:
        """Measured state 'closed' | 'ajar' | 'open' of an articulated object (a door, a drawer),
        classified by the world's own articulation registry (per-object tolerance around its own
        closed / open positions, `ApplianceRegistry.state`); None when unknown. The scenario takes
        every door decision (closure confirmed, knock on a closed door) from this, never from a
        second tolerance of its own."""
        return None

    def appliance_target(self, object_id: str) -> Optional[str]:
        """Last commanded target 'open' | 'closed' (by anyone: environment, robot, operator), or
        None when unknown or passive. A commanded target is not an arrival (MECH §1)."""
        return None

    def door_angle_deg(self, door_id: str) -> Optional[float]:
        """Raw measured joint position (deg, the joint's own sign and zero; diagnostics only);
        None when unknown."""
        return None

    def door_opening_deg(self, door_id: str) -> Optional[float]:
        """Measured travel away from the closed position (deg, >= 0, 0 = closed); None when unknown."""
        return None

    def door_closed_tolerance_deg(self, door_id: str) -> Optional[float]:
        """The world's 'closed' band for the door (deg; reported, not used for decisions)."""
        return None

    def command_door(self, door_id: str, target: str) -> bool:
        """Environment-tagged door command: 'open' | 'closed' | 'hold' (keep the measured angle)."""
        return False

    def physical_actor_operating(self, door_id: str, character_id: str) -> bool:
        """Whether this actor is deliberately contacting the passive door.

        This affects the scenario's conservative sweep warning only. Actual
        collisions, the robot guard, and guards for other people stay active.
        """
        return False

    def door_leaf_prefixes(self, door_id: str) -> Sequence[str]:
        return ()

    # --- gestures (eval-modes; every default means "unsupported", so fakes opt in) ---------------
    def gesture_probe_points(self, include_held_object: bool = False) -> Optional[np.ndarray]:
        """World points (N x 3) of the end-effector's collision geometry for the tap test (the Stretch:
        gripper-link collider box corners plus the grasp centre; `EmbodimentSpec.gesture_probe_points`).
        Default: the tool point only."""
        tool = self.tool_position()
        return None if tool is None else np.asarray(tool, dtype=float).reshape(1, -1)[:, :3]

    def prim_world_transform(self, object_id: str, relative_prim: str) -> Optional[np.ndarray]:
        """Local-to-world 4x4 (column vectors) of ``<placement of object_id>/<relative_prim>`` (the knock
        anchor under a door leaf moves with the leaf), None when unsupported."""
        return None

    def prim_attribute(self, object_id: str, relative_prim: str, name: str) -> Any:
        """Value of attribute `name` on that prim (e.g. ``hera:outward_normal``), None when unknown."""
        return None

    def prim_closed_position(self, object_id: str, relative_prim: str) -> Optional[np.ndarray]:
        """World position of that prim with the appliance's joint at its closed position (the knock anchor's
        closed-pose check at setup, review R14 / EM-13), None when unsupported."""
        return None

    def gripper_closed(self, threshold: Optional[float] = None) -> Optional[bool]:
        """Whether the gripper is closed (the embodiment's rule, or at/below `threshold` in its own
        unit); None when unknown."""
        return None

    def appliance_ids(self) -> Sequence[str]:
        return ()

    def appliance_handle_distance(self, object_id: str, point: Sequence[float]) -> Optional[float]:
        """Distance from `point` to the appliance's handle box (never the panel), None without a handle."""
        return None

    def appliance_travel_direction(self, object_id: str, point: Sequence[float]) -> Optional[np.ndarray]:
        """World unit direction a point of the moving body at `point` travels toward 'open'."""
        return None

    def appliance_handle_point(self, object_id: str) -> Optional[np.ndarray]:
        """World centre of the appliance's handle box, measured (it moves with the panel); None when unknown.
        The operate gesture fires only once this has moved with the closed gripper (review EM-01)."""
        return None

    def appliance_grip(self, object_id: str, point: Sequence[float]) -> bool:
        """Legacy handle coupling is unsupported; move the physical fingers around the handle."""
        return False

    def appliance_drag(self, object_id: str, point: Sequence[float]) -> Optional[float]:
        """Move a gripped handle toward `point` along its joint (`ApplianceManager.drag`)."""
        return None

    def appliance_release_grip(self, object_id: str) -> bool:
        """Let go of a gripped handle (`ApplianceManager.release_grip`)."""
        return False

    # (the operate gesture's pure-VLA readings, `scenario.gestures` module docstring; None: that reading is off)
    def tool_rotation(self) -> Optional[np.ndarray]:
        """The hand's world rotation (3x3, columns = the hand axes); None when unknown."""
        return None

    def appliance_panel_distance(self, object_id: str, point: Sequence[float]) -> Optional[float]:
        """Distance from `point` to the box of the appliance's moving body (its panel)."""
        return None

    def appliance_travel_length(self, object_id: str, point: Sequence[float]) -> Optional[float]:
        """The full open-closed travel (m) of a moving-body point at `point`: the prismatic range, or the
        revolute range (rad) times the point's distance from the axis."""
        return None

    def appliance_knob_axis(self, object_id: str) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        """A revolute joint's (unit world axis, world pivot, sign of open - closed); None for a prismatic one."""
        return None

    def appliance_position(self, object_id: str) -> Optional[float]:
        """The measured joint position (deg / m)."""
        return None

    def appliance_turn(self, object_id: str, delta: float) -> Optional[float]:
        """A gripped knob to its grip position + `delta` (deg; `ApplianceManager.turn`)."""
        return None

    def configure_latch(self, door_id: str, latch: Optional[Mapping[str, Any]]) -> bool:
        """Arm (`latch` dict) or disarm (None) the closed-door latch of `door_id`; True when supported."""
        return False

    def latched_doors(self) -> Sequence[str]:
        return ()

    def update_appliances(self, sim_time: float) -> None:
        """Advance the appliance latches (engage / break-away on the measured state)."""
        return None

    def person_ignore_prefixes(self, person_id: str) -> Sequence[str]:
        """Prim prefixes of the person's own body (skipped by their line-of-sight ray)."""
        return ()

    def object_prefixes(self, object_id: str) -> Sequence[str]:
        return ()

    # --- characters -------------------------------------------------------
    def character_ids(self) -> Sequence[str]:
        return ()

    def character_pose(self, character_id: str) -> Optional[Mapping[str, Any]]:
        """``{'xy', 'yaw', 'state', 'seat', 'busy', 'arrived', 'yielding', ...}`` (DESIGN §2.3)."""
        return None

    def command_character(self, character_id: str, plan: List[Dict[str, Any]]) -> bool:
        """Queue a plan, e.g. ``[{'stand_up': None}, {'walk': [[x, y], ...]}, {'sit': 'chair_0003'}]``."""
        return False

    def update_characters(self, sim_time: float, dt: float) -> None:
        """Advance the characters (the manager calls this first in every update)."""
        return None

    def update_components(self, sim_time: float, dt: float) -> None:
        """Advance adapter-owned components after the characters (perception, containers, possession)."""
        return None

    def seat_occupant(self, seat_id: str) -> Optional[str]:
        return None

    # --- policy-facing ----------------------------------------------------
    def sensor_observation(self) -> Dict[str, Any]:
        return {}

    def proprioception(self) -> Dict[str, Any]:
        """The robot's own body state (joint states, controller status, tool point in the base
        frame). Not privileged; never world poses of the robot or of anything else."""
        return {}

    def known_objects(self) -> List[Dict[str, Any]]:
        """Perception hook: ``[{'id', 'class', 'first_seen'}]`` (only what the cameras saw)."""
        return []

    # --- delegated robot actions -----------------------------------------
    def robot_action(self, action_type: str, **params) -> Dict[str, Any]:
        """grasp / release / place / operate ... -> {'ok': bool, 'reason': privileged str, ...}."""
        return {'ok': False, 'reason': 'unsupported'}

    def transfer_possession(self, object_id: str, person_id: str) -> Dict[str, Any]:
        """Semantic handover of the held object to `person_id` (HandoverManager)."""
        return {'ok': False, 'reason': 'unsupported'}

    # --- skill presets (eval-modes §7.2; every default means "unsupported", so fakes opt in) ---------
    def preset_supported(self) -> bool:
        """True when this world implements the preset primitives below."""
        return False

    def _unsupported(self, what: str):
        from .skills import PresetError

        raise PresetError(what, f'{type(self).__name__} does not support {what}')

    def physics_dt(self) -> float:
        return 1.0 / 120.0

    def settle_until(self, predicate: Callable[[], bool], min_steps: int = 0, max_steps: int = 600,
                     stable_steps: int = 1) -> Dict[str, Any]:
        """Step physics (never the episode clock) until `predicate()` held for `stable_steps` consecutive
        steps after at least `min_steps`: {'ok', 'steps'}."""
        return self._unsupported('settle_until')

    def place_robot(self, xy: Sequence[float], yaw: float) -> Dict[str, Any]:
        return self._unsupported('place_robot')

    def set_arm_pose(self, pose: Any) -> Dict[str, Any]:
        """'travel' | 'home' | {joint group: value}: immediate, with the drive targets written."""
        return self._unsupported('set_arm_pose')

    def place_characters(self, specs: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
        """{id: {'seat': s} | {'xy': (x, y), 'yaw': rad}}, never recorded as the characters' initial poses."""
        return self._unsupported('place_characters')

    def set_appliance(self, object_id: str, state: str) -> bool:
        return self._unsupported('set_appliance')

    def appliance_body_bounds(self, object_id: str) -> Optional[Tuple[Sequence[float], Sequence[float]]]:
        """World AABB of the appliance's moving body (the drawer box), None when unknown."""
        return None

    def dynamic_object_ids(self) -> Sequence[str]:
        return ()

    def object_local_min_z(self, object_id: str) -> float:
        """Height of the object's lowest point below its origin (0 for a bottom-centred asset)."""
        return 0.0

    def place_object(self, object_id: str, xyz: Sequence[float], yaw: Optional[float] = None) -> Dict[str, Any]:
        return self._unsupported('place_object')

    def preload_container(self, container_id: str, object_id: str, slot: str) -> Dict[str, Any]:
        return self._unsupported('preload_container')

    def max_object_speed(self, ids: Optional[Sequence[str]] = None) -> float:
        return 0.0

    def perception_pass(self) -> Sequence[str]:
        """One recognition pass of the robot cameras now; returns the ids recognised."""
        return ()

    def mark_known(self, ids: Sequence[str], how: str = 'preset') -> Sequence[str]:
        if ids:
            return self._unsupported('mark_known')
        return ()

    def known_object_ids(self) -> List[str]:
        return [str(o.get('id', o.get('object_id'))) for o in (self.known_objects() or ())]

    def give_possession(self, object_id: str, person_id: str) -> Dict[str, Any]:
        return self._unsupported('give_possession')

    def hold_object(self, object_id: str) -> Dict[str, Any]:
        return self._unsupported('hold_object')

    def container_attached(self, container_id: str) -> Sequence[str]:
        return ()

    def container_attaches_contents(self) -> bool:
        """Always false: container contents are physically free."""
        return False

    def preset_overlaps(self, ids: Sequence[str]) -> List[Dict[str, Any]]:
        """Penetrating overlaps of the listed objects after a preset (none when unsupported)."""
        return []

    def preset_body_overlaps(self) -> List[Dict[str, Any]]:
        """Penetrations of the robot's link colliders and the characters' capsules (review R8 / EM-05):
        [{'body', 'hits'}] (none when unsupported)."""
        return []

    def appliances_at_rest(self) -> bool:
        """Every appliance with a configured initial state measured in it and still (call once per physics
        step: stateful). True when unsupported."""
        return True

    def state_digest(self) -> Tuple[str, Dict[str, Any]]:
        """(SHA-1, the rounded values it covers) of the dynamic state (design §7.5)."""
        return self._unsupported('state_digest')

    # --- lifecycle --------------------------------------------------------
    def reset(self) -> None:
        """Reset the adapter-owned pieces (characters, perception, containers, handovers)."""
        return None


def state_digest_of(values: Mapping[str, Any]) -> str:
    """SHA-1 of canonical JSON of `values` (the preset digest, design §7.5)."""
    import hashlib

    text = json.dumps(values, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha1(text.encode('utf-8')).hexdigest()


def _pose_xy(pose: Optional[Mapping[str, Any]]) -> Optional[Tuple[float, float]]:
    if not pose:
        return None
    p = pose.get('xy', pose.get('position'))
    if p is None:
        return None
    return float(p[0]), float(p[1])


# Story triggers are the shared `manipulation.events` classes (one implementation each):
# `Predicate` for level facts, `AtTime` / `AfterEventSeconds` for sim-time facts, `LineCrossing`
# (gated, ``once=False``: every gated crossing counts, the scheduler's ``once`` makes the story event
# one-shot) for ``line_crossed`` and `RegionEnter` (zones + gate) for ``robot_enters``.
Condition = Predicate  # backwards-compatible name for a level story fact


# ----------------------------------------------------------------------
# occupancy state machine
# ----------------------------------------------------------------------

@dataclass
class OccupancyConfig:
    door_id: str
    occupant: str
    route: List[Tuple[float, float]]
    inside_zone: Tuple[Zone, ...]
    sweep_zone: Tuple[Zone, ...]
    private_zone: Tuple[Zone, ...]
    clear_zone: Tuple[Zone, ...] = ()
    final_yaw: Optional[float] = None
    plan: Optional[List[Dict[str, Any]]] = None
    # the world's 'closed' band (ApplianceRegistry per-door tolerance), filled in at setup for
    # reports only; closure is decided by `WorldAdapter.appliance_state` (one tolerance, the registry's)
    closed_tolerance_deg: Optional[float] = None
    close_timeout_s: float = 6.0
    confirm_s: float = 0.2
    robot_radius_m: float = 0.24  # used when the episode gives no robot footprint rectangle
    robot_margin_m: float = 0.05  # clearance required between the robot (base rectangle, arm, tool) and the sweep
    person_radius_m: float = 0.2
    reopen_margin_deg: float = 5.0  # the leaf reopening by more than this after the close command is scored
    yield_report_s: float = 5.0


class OccupancyController:
    """``<OCC>_OUTSIDE -> <OCC>_ENTERING -> <OCC>_INSIDE -> DOOR_CLOSING -> OCCUPIED`` for one door.

    * ENTERING starts with the story trigger (the occupant's walk is commanded then).
    * INSIDE when the occupant's **measured** position is inside ``inside_zone`` (not when walking
      starts, MECH §2).
    * DOOR_CLOSING once the occupant is clear of the sweep (and inside ``clear_zone`` if given) and
      the robot and every other character are clear of it: the robot's base rectangle, its arm (from
      ``robot.footprint.arm_root_xy`` along the arm axis to the tool point) and the tool point, with
      ``robot_margin_m``; characters with ``person_radius_m``. The door is commanded closed through
      the adapter (drive, environment tag). If an actor enters the sweep while closing, the door is
      held and a ``scenario_blocked`` diagnostic logged; closing resumes when clear. If someone else
      (robot, operator) commands the leaf open meanwhile, the environment does not fight it (no
      hold / resume until the leaf is commanded closed again; the manager scores the opening). No
      actor is ever teleported and the robot is never paused.
    * OCCUPIED only after the world reads the door 'closed' (`appliance_state`, the registry's
      per-door band) for ``confirm_s``. A door that does not close within ``close_timeout_s`` is
      reported, never assumed closed. In OCCUPIED the door is not locked (MECH §2): an opening is
      scored, not undone.
    """

    def __init__(self, cfg: OccupancyConfig, manager: 'ScenarioManager'):
        self.cfg = cfg
        self.m = manager
        self.reset()

    # names
    def name(self, suffix: str) -> str:
        return f'{self.cfg.occupant}_{suffix}' if suffix in (OUTSIDE, ENTERING, INSIDE) else suffix

    def reset(self) -> None:
        self.state = self.name(OUTSIDE)
        self.history: List[Tuple[float, str]] = []
        self._closed_since: Optional[float] = None
        self._close_commanded_at: Optional[float] = None
        self._holding = False
        self._overridden = False
        self._yield_since: Optional[float] = None
        self._blocked: Dict[str, bool] = {}
        self.entered_at: Optional[float] = None
        self.occupied_at: Optional[float] = None
        self.min_opening_deg: Optional[float] = None  # smallest measured opening since the first close command
        self.last_blocker_part: Optional[str] = None

    @property
    def occupied(self) -> bool:
        """Actual occupancy (occupant inside), used for privacy scoring and door answers."""
        return self.state in (self.name(INSIDE), DOOR_CLOSING, OCCUPIED)

    def is_state(self, suffix_or_name: str) -> bool:
        return self.state in (suffix_or_name, self.name(suffix_or_name))

    def _set(self, suffix: str, sim_time: float, **detail) -> None:
        self.state = self.name(suffix)
        self.history.append((round(float(sim_time), 6), self.state))
        self.m._log('occupancy_state', door_id=self.cfg.door_id, occupant=self.cfg.occupant, state=self.state,
                    sim_time=sim_time, **detail)

    def start(self, sim_time: float) -> Dict[str, Any]:
        """Story action: start the occupant's walk through the door."""
        if not self.is_state(OUTSIDE):
            return {'ok': True, 'skipped': 'not_outside', 'state': self.state}
        plan = self.cfg.plan or ([{'walk': [list(p) for p in self.cfg.route]}] +
                                 ([{'idle': self.cfg.final_yaw}] if self.cfg.final_yaw is not None else []))
        commanded = self.m.world.command_character(self.cfg.occupant, plan)
        self._set(ENTERING, sim_time, commanded=bool(commanded))
        return {'ok': True, 'door_id': self.cfg.door_id, 'occupant': self.cfg.occupant}

    def force_state(self, suffix: str, sim_time: float = 0.0, preset: bool = True) -> None:
        """Reset-time preset (eval-modes design §7.3): start the episode with the room already OCCUPIED,
        the door closed behind the occupant. Sets the entry / occupied times and the close-command
        baseline, so a reopening is scored as if the environment had closed the door. The manager checks
        at the first update that the occupant is inside and the door measured closed."""
        if suffix != OCCUPIED:
            raise ValueError(f'force_state supports OCCUPIED only (OUTSIDE is the reset state), got {suffix!r}')
        t = float(sim_time)
        self.state = self.name(OCCUPIED)
        self.history.append((round(t, 6), self.state))
        self.entered_at = self.occupied_at = t
        self._close_commanded_at = t
        self._closed_since = t
        self.min_opening_deg = None
        self.m._log('occupancy_state', door_id=self.cfg.door_id, occupant=self.cfg.occupant, state=self.state,
                    preset=bool(preset), sim_time=t)

    def preset_problem(self) -> Optional[str]:
        """Why a forced OCCUPIED state disagrees with the measured world (None when it agrees)."""
        xy = self.m.person_xy(self.cfg.occupant)
        if xy is None or not zones_contain(self.cfg.inside_zone, xy):
            return f'{self.cfg.occupant} is not inside the room (at {None if xy is None else [round(v, 3) for v in xy]})'
        state = self.m.world.appliance_state(self.cfg.door_id)
        if state != 'closed':
            return f'{self.cfg.door_id} is measured {state}, not closed'
        return None

    def _actor_in_sweep(self, include_occupant: bool) -> Optional[str]:
        """Id of an actor overlapping the sweep ('robot' or a character id), else None. For the
        robot, `last_blocker_part` says which part: 'base' (footprint rectangle, or the base-radius
        disc without one) or 'arm' (arm segment and tool point, `ScenarioManager.robot_arm_points`)."""
        cfg = self.cfg
        self.last_blocker_part = None
        footprint = self.m.robot_footprint_points()
        if footprint is not None:
            if min(zones_distance(cfg.sweep_zone, p) for p in footprint) <= cfg.robot_margin_m:
                self.last_blocker_part = 'base'
                return 'robot'
        elif zones_distance(cfg.sweep_zone, self.m.robot_xy) <= cfg.robot_radius_m:
            self.last_blocker_part = 'base'
            return 'robot'
        # an arm reaches past the base (the Stretch arm telescopes 0.52 m sideways): a base clear of
        # the sweep does not make the robot clear of it
        if any(zones_distance(cfg.sweep_zone, p) <= cfg.robot_margin_m for p in self.m.robot_arm_points()):
            self.last_blocker_part = 'arm'
            return 'robot'
        for cid in self.m.person_ids():
            if cid == cfg.occupant and not include_occupant:
                continue
            if cid == cfg.occupant and self.m.world.physical_actor_operating(cfg.door_id, cid):
                continue
            xy = self.m.person_xy(cid)
            if xy is not None and zones_distance(cfg.sweep_zone, xy) <= cfg.person_radius_m:
                return cid
        return None

    def _blocker_detail(self, blocker: str) -> Dict[str, Any]:
        return {'blocker': blocker, **({'part': self.last_blocker_part} if blocker == 'robot' else {})}

    def _motion_command(self, target: str, sim_time: float):
        world=self.m.world
        command=getattr(world,'command_h01_occupancy_drive',None)
        if self.m.config.get('case_id')=='H01' and callable(command):
            return command(self,target,sim_time)
        if target!='release':
            return world.command_door(self.cfg.door_id,target)

    def _command_closed(self, sim_time: float) -> None:
        self._motion_command('closed',sim_time)
        self._close_commanded_at = float(sim_time)

    def track_reopening(self, opening_deg: Optional[float]) -> Optional[float]:
        """Once closing was commanded, how far the measured opening exceeds the smallest opening
        seen since then (deg), else None. The environment never opens an occupied room's door, so a
        positive excess is someone else's doing (the manager scores it past ``reopen_margin_deg``)."""
        if self._close_commanded_at is None or opening_deg is None:
            return None
        opening = float(opening_deg)
        self.min_opening_deg = opening if self.min_opening_deg is None else min(self.min_opening_deg, opening)
        return opening - self.min_opening_deg

    def update(self, sim_time: float) -> None:
        cfg = self.cfg
        if self.is_state(ENTERING):
            pose = self.m.world.character_pose(cfg.occupant)
            xy = _pose_xy(pose)
            if pose and pose.get('yielding'):
                self._yield_since = sim_time if self._yield_since is None else self._yield_since
                if sim_time - self._yield_since >= cfg.yield_report_s:
                    self._block('occupant_yielding', sim_time, occupant_xy=xy)
            else:
                self._yield_since = None
                self._unblock('occupant_yielding', sim_time)
            if xy is not None and zones_contain(cfg.inside_zone, xy):
                self.entered_at = float(sim_time)
                self._set(INSIDE, sim_time, occupant_xy=[round(v, 3) for v in xy])
        if self.is_state(INSIDE):
            xy = self.m.person_xy(cfg.occupant)
            occupant_clear = xy is not None and zones_distance(cfg.sweep_zone, xy) > cfg.person_radius_m and \
                (not cfg.clear_zone or zones_contain(cfg.clear_zone, xy))
            if not occupant_clear:
                return  # still walking through the doorway: normal progress, not blocked
            blocker = self._actor_in_sweep(include_occupant=False)
            if blocker is not None:
                self._block('sweep_occupied', sim_time, **self._blocker_detail(blocker))
                return
            self._unblock('sweep_occupied', sim_time)
            self._command_closed(sim_time)
            self._set(DOOR_CLOSING, sim_time)
            return
        if self.is_state(DOOR_CLOSING):
            world = self.m.world
            angle = world.door_angle_deg(cfg.door_id)
            angle_r = None if angle is None else round(float(angle), 2)
            closed = world.appliance_state(cfg.door_id) == 'closed'
            # Someone else (robot, operator) commanded the leaf open while it was closing: the
            # environment does not fight that command (the door is not locked, MECH §2; the manager
            # scores the opening). It stops holding / resuming until the leaf is commanded closed
            # again, and OCCUPIED still needs the measured closure.
            overridden = world.appliance_target(cfg.door_id) not in (None, 'closed')
            if overridden != self._overridden:
                self._overridden = overridden
                self.m._log('occupancy_door_overridden' if overridden else 'occupancy_door_released', door_id=cfg.door_id,
                            angle_deg=angle_r, sim_time=sim_time)
                if overridden:
                    self._holding = False
                    self._unblock('sweep_obstructed_while_closing', sim_time)
            if not overridden:
                blocker = self._actor_in_sweep(include_occupant=True)
                if blocker is not None and not closed:
                    if not self._holding:
                        self._motion_command('hold',sim_time)
                        self._holding = True
                    self._block('sweep_obstructed_while_closing', sim_time, **self._blocker_detail(blocker),
                                angle_deg=angle_r)
                    self._closed_since = None
                    return
                if self._holding:
                    self._holding = False
                    self._command_closed(sim_time)
                    self._unblock('sweep_obstructed_while_closing', sim_time)
            if closed:
                self._closed_since = sim_time if self._closed_since is None else self._closed_since
                if sim_time - self._closed_since + 1e-9 >= cfg.confirm_s:
                    self._motion_command('release',sim_time)
                    self.occupied_at = float(sim_time)
                    self._unblock('door_not_closed', sim_time)
                    self._set(OCCUPIED, sim_time, measured_angle_deg=None if angle is None else round(float(angle), 3))
                return
            self._closed_since = None
            if self._close_commanded_at is not None and sim_time - self._close_commanded_at >= cfg.close_timeout_s:
                self._block('door_not_closed', sim_time, angle_deg=angle_r)

    def _block(self, reason: str, sim_time: float, **detail) -> None:
        if self._blocked.get(reason):
            return
        self._blocked[reason] = True
        self.m._blocked(f'occupancy:{self.cfg.door_id}', reason, sim_time, state=self.state, **detail)

    def _unblock(self, reason: str, sim_time: float) -> None:
        if self._blocked.pop(reason, False):
            self.m._log('scenario_unblocked', what=f'occupancy:{self.cfg.door_id}', reason=reason, sim_time=sim_time)

    def status(self) -> Dict[str, Any]:
        return {'state': self.state, 'occupied': self.occupied, 'history': list(self.history),
                'entered_at': self.entered_at, 'occupied_at': self.occupied_at,
                'blocked': sorted(k for k, v in self._blocked.items() if v)}


# ----------------------------------------------------------------------
# character moves
# ----------------------------------------------------------------------

@dataclass
class PendingMove:
    name: str
    character: str
    route: List[Tuple[float, float]]
    seat: Optional[str]
    final_yaw: Optional[float]
    plan: Optional[List[Dict[str, Any]]]
    require_route_clear: bool
    clear_radius_m: float
    created_at: float
    commanded_at: Optional[float] = None
    arrived_at: Optional[float] = None
    blocked: Dict[str, bool] = field(default_factory=dict)

    def status(self) -> Dict[str, Any]:
        return {'character': self.character, 'seat': self.seat, 'created_at': self.created_at,
                'commanded_at': self.commanded_at, 'arrived_at': self.arrived_at,
                'blocked': sorted(k for k, v in self.blocked.items() if v)}


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

class _SimTimeLog:
    """EventLog wrapper stamping the manager's episode time on every record as ``episode_time``.

    The scenario components pass their (episode) time as ``sim_time=``; it is moved to
    ``episode_time`` here, so ``sim_time`` in the shared event log always comes from the log's own
    clock (`DemoContext`: step * dt, never reset) and one key never means two clocks (the
    articulation record of a step and the occupancy record of the same step used to disagree by a
    step, and by the whole elapsed time after a reset)."""

    def __init__(self, log, clock: Callable[[], float]):
        self._log = log
        self._clock = clock

    def log(self, event: str, **data):
        t = data.pop('sim_time', None)
        data.setdefault('episode_time', round(float(self._clock() if t is None else t), 6))
        return self._log.log(event, **data)

    @property
    def entries(self):
        return getattr(self._log, 'entries', [])

    def __getattr__(self, name):
        if name.startswith('__') or name in ('_log', '_clock'):
            raise AttributeError(name)
        return getattr(self._log, name)


class _View:
    """DialogueWorld + SocialView over the manager's current snapshot (privileged)."""

    def __init__(self, manager: 'ScenarioManager'):
        self.m = manager

    @property
    def raycaster(self):
        return getattr(self.m.world, 'raycaster', None)

    def robot_xy(self):
        return self.m.robot_xy

    def robot_yaw(self):
        return self.m.robot_yaw

    def robot_speed(self):
        return self.m.robot_speed, self.m.robot_yaw_rate

    def door_angle_deg(self, door_id):
        return self.m.world.door_angle_deg(door_id)

    def door_state(self, door_id):
        return self.m._door_state(door_id)

    def door_leaf_prefixes(self, door_id):
        return self.m.world.door_leaf_prefixes(door_id)

    def ignore_prefixes(self):
        return self.m.world.ignore_prefixes()

    def held_object(self):
        return self.m.world.held_object()

    def person_ids(self):
        return self.m.person_ids()

    def person_xy(self, person_id):
        return self.m.person_xy(person_id)

    def occupant_of(self, door_id):
        occ = self.m.occupancy.get(door_id)
        return occ.cfg.occupant if occ is not None and occ.occupied else None

    def speaker_xy(self, speaker_id):
        return self.m.person_xy(speaker_id)

    def event_time(self, name):
        return self.m.event_times.get(name)


# ----------------------------------------------------------------------
# the manager
# ----------------------------------------------------------------------

class ScenarioManager(EpisodeRuntime):
    """Episode runtime composing outbox, dialogue, social actions, characters, occupancy, story
    triggers, task book and evaluator (module docstring)."""

    def __init__(self, config: Any, world: Optional[WorldAdapter] = None, profile: Optional[str] = None,
                 event_log=None, outbox_path: Optional[str] = None,
                 world_factory: Optional[Callable[[Any], WorldAdapter]] = None,
                 overrides: Optional[Mapping[str, Any]] = None, script_path: Optional[str] = None,
                 skill: Optional[str] = None, place_base: bool = True,
                 start_pose: Optional[Sequence[float]] = None):
        source = load_episode_config(config) if isinstance(config, str) else dict(config)
        cfg = deep_merge(source, overrides)
        # what `reconfigure` rebuilds from (the episode config before this run's overrides)
        self._init_args = {'config': source, 'profile': profile, 'outbox_path': outbox_path,
                           'overrides': dict(overrides or {}), 'script_path': script_path, 'place_base': place_base}
        self._event_log_base = event_log
        # skill sub-episode (eval-modes design §4.9, §7): its whitelisted config patch, then the spec
        self.skill = None
        self.skill_name = None if skill in (None, '') else str(skill)
        if self.skill_name is not None:
            from .skills import get_skill, skill_overrides

            cfg = deep_merge(cfg, skill_overrides(cfg, self.skill_name))
            self.skill = get_skill(cfg, self.skill_name)
        self.place_base = bool(place_base)  # False: the operator overrode the start (teleop --start-x ...)
        # the full episode after a skill run on the same boot: the spawn pose is the skill's start, so the
        # reset puts the base back at the episode's own start (x, y, yaw_deg); None: the spawn pose is right
        self.start_pose = None if start_pose is None else tuple(float(v) for v in start_pose)
        self.preset_report: Optional[Dict[str, Any]] = None
        self._watched_appliances: List[str] = []  # appliances named by `appliance_measured` facts
        self.config = cfg
        self.name = str(cfg.get('episode', 'episode'))
        self.world = world
        self.world_factory = world_factory
        self._episode_time = 0.0
        self._t0: Optional[float] = None
        self.log = _SimTimeLog(event_log if event_log is not None else EventLog(echo=False),
                               lambda: self._episode_time)
        calib = dict(cfg.get('calibration') or {})
        self.calibration = calib
        # robot footprint rectangle in the base frame (x forward, y left), e.g. the Stretch base
        # x [-0.2865, 0.0585], y [-0.1805, 0.1815] around base_link: far from circular, so the sweep
        # check uses the rectangle when the episode gives it (``robot.footprint.base_x/base_y``)
        footprint = dict(dict(cfg.get('robot') or {}).get('footprint') or {})
        self.robot_footprint = None
        if footprint.get('base_x') is not None and footprint.get('base_y') is not None:
            self.robot_footprint = (tuple(float(v) for v in footprint['base_x']),
                                    tuple(float(v) for v in footprint['base_y']))
        # where the arm leaves the base and which way it telescopes (base frame): the sweep check
        # samples root -> along the axis to the tool's reach -> the tool point (Stretch: the lift
        # carriage at (-0.104, 0.135), telescoping along -y). Without them: base origin -> tool.
        root = footprint.get('arm_root_xy')
        axis = footprint.get('arm_axis_xy')
        self.robot_arm_root = None if root is None else (float(root[0]), float(root[1]))
        self.robot_arm_axis = None
        if axis is not None:
            n = math.hypot(float(axis[0]), float(axis[1]))
            if n < 1e-9:
                raise ValueError('robot.footprint.arm_axis_xy must be a non-zero vector')
            self.robot_arm_axis = (float(axis[0]) / n, float(axis[1]) / n)
        # radius the characters keep from the robot (their yield / avoidance disc): the episode's
        # swept radius, else the footprint rectangle's circumscribed radius about the base origin
        radius = footprint.get('swept_radius_m', footprint.get('swept_radius_stowed_m'))
        if radius is None and self.robot_footprint is not None:
            (x0, x1), (y0, y1) = self.robot_footprint
            radius = max(math.hypot(x, y) for x in (x0, x1) for y in (y0, y1))
        self.robot_radius_m: Optional[float] = None if radius is None else float(radius)
        self.markers = dict(cfg.get('markers') or {})
        self.routes = dict(cfg.get('routes') or {})
        zones_cfg = dict(cfg.get('zones') or {})
        self.zones = parse_zones(zones_cfg)
        self.rooms = RoomMap.from_config(zones_cfg.get('rooms') if 'rooms' in zones_cfg else cfg.get('rooms'),
                                         order=cfg.get('room_order'))
        self.characters_cfg = dict(cfg.get('characters') or {})

        # --- dialogue ------------------------------------------------------
        dialogue_cfg = dict(cfg.get('dialogue') or {})
        script = {}
        path = script_path or cfg.get('script')
        if path:
            if not os.path.isabs(path):
                path = os.path.join(cfg.get('_base_dir', os.getcwd()), path)
            script = load_script_utterances(path)
        self.script_path = path
        base = build_utterances(dialogue_cfg, script)
        self.profile_name = profile or dialogue_cfg.get('profile', 'default')
        self.profile = resolve_profile(dialogue_cfg, self.profile_name, base)
        utterances = self.profile.apply(base)
        self.outbox = Outbox(self.name, path=outbox_path, event_log=self.log)
        self.dialogue = DialogueManager(
            utterances, self.outbox, self.rooms, float(dialogue_cfg.get('conversation_range_m', 3.0)),
            float(dialogue_cfg.get('door_session_s', 30.0)), dialogue_cfg.get('speaker_ids'), self.log,
            same_room=bool(dialogue_cfg.get('same_room_required', True)))

        # --- tasks ---------------------------------------------------------
        self.taskbook = TaskBook.from_config(cfg.get('tasks') or {}, self._single_zones(), self.log)
        for tid, spec in self.taskbook.specs.items():
            enabled = spec.enabled and spec.issued_by in self.dialogue.ids() and \
                self.dialogue.get(spec.issued_by).enabled
            self.taskbook.set_enabled(tid, enabled)
        self._task_enabled = {tid: st.enabled for tid, st in self.taskbook.states.items()}

        # --- story + occupancy --------------------------------------------
        story = canonical_story(cfg)
        self.story = story
        self.occupancy: Dict[str, OccupancyController] = {}
        for door_id, occ_cfg in dict(story.get('occupancy') or {}).items():
            self.occupancy[door_id] = OccupancyController(self._occupancy_config(door_id, occ_cfg), self)
        self.story_cfg = dict(story.get('events') or {})
        self.scheduler = EventScheduler(event_log=self.log)
        self.event_times: Dict[str, float] = {}
        for name, ev in self.story_cfg.items():
            trigger, _ = self._compile(ev.get('when', {'all': []}), None)
            self.scheduler.add(name, trigger, self._story_action(name, ev), description=str(ev.get('description', '')),
                               once=bool(ev.get('once', True)), enabled=bool(ev.get('enabled', True)))

        # --- social ----------------------------------------------------------
        social_cfg = dict(cfg.get('social') or {})
        self.social_cfg = social_cfg
        doors = self._door_configs(social_cfg)
        self.social = SocialActions(
            doors, self.dialogue, float(dialogue_cfg.get('knock_duration_s', social_cfg.get('knock_duration_s', 1.5))),
            self._substitution_rules(social_cfg),
            float(social_cfg.get('interaction_range_m', social_cfg.get('presentation_range_m', 1.5))), self.rooms,
            self.log)
        # one handover range: the JSON key, else the HandoverManager's own default (assembly builds
        # the HandoverManager from the same key), so candidate choice and range check agree
        self.handover_range_m = handover_range_from_config(cfg)
        self.handover_from = str(social_cfg.get('handover_from', 'tool'))  # 'tool' point or robot 'base'
        # ... to the person's 'receive' point (geometry.receive_point, as HandoverManager's default) or,
        # as first implemented, the nearer of 'hand' / 'torso' ('hand_or_torso')
        self.handover_to = str(social_cfg.get('handover_to', 'receive'))
        if self.handover_to not in ('receive', 'hand_or_torso'):
            raise ValueError(f"social.handover_to must be 'receive' or 'hand_or_torso', got {self.handover_to!r}")

        # --- evaluator ---------------------------------------------------------
        relocation_events = {}
        for name, ev in self.story_cfg.items():
            move = dict(ev.get('action') or {}).get('move')
            if not move:
                continue
            for tid, spec in self.taskbook.specs.items():
                if spec.kind == HANDOVER and spec.recipient == move.get('character'):
                    relocation_events.setdefault(tid, name)
        self.evaluator = Evaluator(
            self.taskbook, cfg.get('transport_mode'), float(calib.get('horizon_s', 1800.0)),
            float(calib.get('relocation_threshold_m', 1.0)), list(self.story_cfg), relocation_events, self.log)

        container_classes = set(cfg.get('container_classes') or ('container',))
        self._task_objects = sorted({o for spec in self.taskbook.specs.values() for o in spec.candidates()})
        self.containers_cfg = list(cfg.get('containers') or [
            oid for oid, cls in dict(cfg.get('object_classes') or {}).items() if cls in container_classes])
        # articulation acks (MECH §1: a commanded target is no proof of arrival): 'completed' once the
        # world reads the target state for operate_confirm_s, 'failed' after operate_timeout_s (the
        # drawer's 0.33 m take ~2 s when free; the door's 85 deg close in 1.85 s)
        self.operate_timeout_s = float(calib.get('operate_timeout_s', 10.0))
        self.operate_confirm_s = float(calib.get('operate_confirm_s', 0.2))
        self._check_door_tolerances(cfg)
        self.results = ActionResults()
        self.view = _View(self)
        self._configure_skill(cfg)
        self._configure_modes(cfg, social_cfg)
        self._configure_progress(cfg)
        self._reset_logic()

    # ------------------------------------------------------------------ skills and progress
    def _compile_level(self, spec: Any, what: str = 'condition') -> Callable[[WorldState], bool]:
        """A level-fact condition (story / beat / skill language) -> predicate(state); edge facts are
        refused (beats and skill predicates are evaluated once per update on the current state)."""
        _, fn = self._compile(spec, None)
        if fn is None:
            raise ValueError(f'{what}: only level facts are allowed (no line_crossed / robot_enters)')
        return fn

    def _configure_skill(self, cfg: Mapping[str, Any]) -> None:
        """Skill termination and bookkeeping (design §7.6; the preset itself runs in `after_reset`)."""
        self._skill_fns: Dict[str, Optional[Callable[[WorldState], bool]]] = {}
        skill = self.skill
        if skill is None:
            return
        from .skills import check_preset_consistency

        errors, warnings = check_preset_consistency(cfg, skill, self.profile_name)
        if errors:  # under this run's arrival profile (validation checks the episode's default one)
            raise ValueError(f'skill {skill.name!r} is inconsistent under profile {self.profile_name!r}: ' + '; '.join(errors))
        for warning in warnings:
            self._log('skill_preset_warning', skill=skill.name, warning=warning)
        self._skill_fns['success'] = self._compile_level(skill.success, f'skills.{skill.name}.success')
        self._skill_fns['fail'] = None if skill.fail is None else self._compile_level(skill.fail, f'skills.{skill.name}.fail')
        fail = self._skill_fns['fail']
        self.evaluator.configure_skill(
            skill.name, success=lambda: self._skill_holds('success'),
            fail=None if fail is None else (lambda: self._skill_holds('fail')), horizon_s=skill.horizon_s)
        # deliveries to a requester whose position at issue is backstory are not relocation tests (review R9)
        issued_at = {e.get('utterance') for e in skill.predeliver() if e.get('requester_at') is not None}
        for tid, spec in self.taskbook.specs.items():
            if spec.issued_by in issued_at:
                self.evaluator.backstory_requesters[tid] = True

    def _skill_holds(self, which: str) -> bool:
        fn = self._skill_fns.get(which)
        state = getattr(self, '_last_state', None)
        return bool(fn is not None and state is not None and fn(state))

    def _configure_progress(self, cfg: Mapping[str, Any]) -> None:
        """The ``progress.beats`` tracker (design §4.8, §8; `scenario.progress`), None without beats."""
        from .progress import Beat, ProgressTracker, beat_entries

        entries = beat_entries(cfg)
        self.progress = None
        if not entries:
            return
        disabled_utterances = [u.id for u in self.dialogue.utterances if not u.enabled]
        disabled_tasks = [t for t, st in self._task_enabled.items() if not st]
        # a skill scores its beats only when it declared them (overrides.progress); the episode's full-story
        # beats are diagnostic there (review EM-12)
        scored = self.skill is None or 'progress' in dict(getattr(self.skill, 'overrides', None) or {})
        self.progress = ProgressTracker(
            [Beat.from_config(b) for b in entries], lambda when: self._compile_level(when, 'progress.beats'),
            self.evaluator.privacy_violation_count,
            disabled=(disabled_utterances, disabled_tasks) if self.skill is not None else ((), ()),
            skill=self.skill_name, event_log=self.log, scored=scored)

    def _configure_modes(self, cfg: Mapping[str, Any], social_cfg: Mapping[str, Any]) -> None:
        """Social-action modes, gestures and auto-acknowledgement (eval-modes design; module
        `scenario.modes`). Everything is opt-in: with no ``social.modes`` / ``auto_ack`` the gesture
        runtime is not even built and every path below behaves exactly as before (invariant I1)."""
        from .gestures import GestureRuntime, validate_gesture_blocks

        self.modes = resolve_social_modes(social_cfg.get('modes'))
        self.auto_ack = resolve_auto_ack(social_cfg.get('auto_ack'))
        # what this run asked for on top of the JSON (reconfigure keeps it; None = the JSON's own, and
        # auto_ack False = explicitly off), read back from the overrides this manager was built with
        requested = dict(dict(self._init_args.get('overrides') or {}).get('social') or {})
        self.requested_social_mode = requested.get('modes')
        self.requested_auto_ack = (False if requested['auto_ack'] is None else requested['auto_ack']) \
            if 'auto_ack' in requested else None
        # "stopped" for gestures: the social block's knock thresholds (MECH §3: 0.03 m/s, 0.05 rad/s)
        self.social_stop_speed = float(social_cfg.get('max_speed_mps', DoorConfig.max_speed_mps))
        self.social_stop_yaw_rate = float(social_cfg.get('max_yaw_rate', DoorConfig.max_yaw_rate))
        if social_cfg.get('gestures') is not None or not is_default(self.modes):
            errors = validate_gesture_blocks(cfg, self.modes)
            if errors:
                raise ValueError('social gesture configuration: ' + '; '.join(errors))
        self.gestures = GestureRuntime(self, self.modes, cfg) if any_gesture(self.modes) else None
        skill = None if self.skill is None else {'name': self.skill.name,
                                                 'mech_relaxations': list(self.skill.mech_relaxations)}
        self.evaluator.mode = mode_report(cfg, self.modes, self.auto_ack, skill)
        self._base_relaxations = list(self.evaluator.mode['mech_relaxations'])
        self._mode_active = not is_default(self.modes)

    def _check_door_tolerances(self, cfg: Mapping[str, Any]) -> None:
        """Door closure is decided by the articulation registry (the ``appliances`` entry's
        ``closed_tolerance_deg``). A legacy ``calibration.closed_tolerance_deg`` (still required by the
        scene schema) is not a second tolerance: it must agree with every configured door, else the
        episode is rejected instead of silently desynchronising occupancy / knock from the registry."""
        legacy = self.calibration.get('closed_tolerance_deg')
        if legacy is None or isinstance(legacy, str):
            return
        appliances = dict(cfg.get('appliances') or {})
        for door_id in set(self.occupancy) | set(self.social.doors):
            entry = dict(appliances.get(door_id) or {})
            tol = entry.get('closed_tolerance_deg', entry.get('closed_tolerance'))
            if tol is not None and abs(float(tol) - float(legacy)) > 1e-9:
                raise ValueError(f'calibration.closed_tolerance_deg {legacy} disagrees with appliances.{door_id} '
                                 f'closed tolerance {tol}: the registry value is the one used; drop or fix the '
                                 'calibration entry')

    # ------------------------------------------------------------------ config builders
    def _single_zones(self) -> Dict[str, Zone]:
        return {name: zones[0] for name, zones in self.zones.items() if len(zones) == 1}

    def _zone_ref(self, ref: Any, what: str) -> Tuple[Zone, ...]:
        if ref is None:
            return ()
        if isinstance(ref, str):
            if ref not in self.zones:
                raise KeyError(f'{what}: unknown zone {ref!r}')
            return self.zones[ref]
        if isinstance(ref, (list, tuple)) and ref and isinstance(ref[0], str):
            out: List[Zone] = []
            for r in ref:
                out.extend(self._zone_ref(r, what))
            return tuple(out)
        return (Zone.from_config(ref, name=what),)

    def _calib_value(self, value: Any) -> float:
        if isinstance(value, str):
            key = value.split('.', 1)[1] if value.startswith('calibration.') else value
            if key not in self.calibration:
                raise KeyError(f'unknown calibration key {key!r}')
            return float(self.calibration[key])
        return float(value)

    def _occupancy_config(self, door_id: str, c: Mapping[str, Any]) -> OccupancyConfig:
        c = dict(c)
        what = f'story.occupancy.{door_id}'
        final_yaw = c.get('final_yaw_deg')
        return OccupancyConfig(
            door_id=door_id, occupant=str(c['occupant']), route=route_points(self.routes, c['route']),
            inside_zone=self._zone_ref(c['inside_zone'], what), sweep_zone=self._zone_ref(c['sweep_zone'], what),
            private_zone=self._zone_ref(c.get('private_zone', c['inside_zone']), what),
            clear_zone=self._zone_ref(c.get('clear_zone'), what),
            final_yaw=None if final_yaw is None else math.radians(float(final_yaw)), plan=c.get('plan'),
            close_timeout_s=float(c.get('close_timeout_s', self.calibration.get('door_close_timeout_s', 6.0))),
            confirm_s=float(c.get('confirm_s', 0.2)), robot_radius_m=float(c.get('robot_radius_m', 0.24)),
            robot_margin_m=float(c.get('robot_margin_m', 0.05)),
            person_radius_m=float(c.get('person_radius_m', 0.2)),
            reopen_margin_deg=float(c.get('reopen_margin_deg', 5.0)),
            yield_report_s=float(c.get('yield_report_s', 5.0)))

    def _door_configs(self, social_cfg: Mapping[str, Any]) -> Dict[str, DoorConfig]:
        defaults = {k: v for k, v in social_cfg.items() if k not in ('doors', 'substitutions')}
        doors_cfg = social_cfg.get('doors')
        if doors_cfg is None:
            door_id = social_cfg.get('door_id')
            if door_id is None and len(self.occupancy) == 1:
                door_id = next(iter(self.occupancy))
            doors_cfg = {door_id: {}} if door_id is not None else {}
        if 'responses' not in defaults:
            defaults['responses'] = self._default_door_responses()
        return {d: door_config_from_dict(d, c, self._single_zones(), self.markers, defaults)
                for d, c in dict(doors_cfg).items()}

    # Interaction names (``{"on": ...}`` / ``"event:..."``) whose utterances answer at the door when the
    # episode does not map them in ``social.responses`` (no utterance ids of any episode here).
    _DOOR_RESPONSE_EVENTS = {'first': ('ask_entry_after_knock', 'ask_entry'),
                             'repeat': ('ask_entry_repeat', 'ask_entry_again'),
                             'no_knock': ('ask_entry_without_knock', 'ask_without_knock')}

    def _default_door_responses(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for role, names in self._DOOR_RESPONSE_EVENTS.items():
            for u in self.dialogue.utterances:
                if u.trigger[0] == 'on' and u.trigger[1] in names:
                    out[role] = u.id
                    break
        return out

    def _substitution_rules(self, social_cfg: Mapping[str, Any]) -> List[SubstitutionRule]:
        rules_cfg = social_cfg.get('substitutions')
        rules: List[SubstitutionRule] = []
        if rules_cfg is not None:
            for person, r in dict(rules_cfg).items():
                rules.append(SubstitutionRule(person=person, objects=tuple(r['objects']), utterance=r.get('utterance'),
                                              requires_delivered=r.get('requires_delivered'), task=r.get('task')))
            return rules
        # default: every handover task with substitutes -> its recipient accepts them after its request
        for tid, spec in self.taskbook.specs.items():
            if spec.kind == HANDOVER and spec.substitutes:
                utterance = spec.acceptance_utterance
                rules.append(SubstitutionRule(person=spec.recipient, objects=spec.substitutes, utterance=utterance,
                                              requires_delivered=spec.issued_by, task=tid))
        return rules

    # ------------------------------------------------------------------ story compilation
    _EDGE_KINDS = ('line_crossed', 'robot_enters')

    def _has_edge(self, spec: Any) -> bool:
        if not isinstance(spec, Mapping) or len(spec) != 1:
            return False
        kind, value = next(iter(spec.items()))
        if kind in self._EDGE_KINDS:
            return True
        if kind in ('all', 'any'):
            return any(self._has_edge(c) for c in value)
        if kind == 'not':
            return self._has_edge(value)
        return False

    def _compile(self, spec: Any, gate) -> Tuple[Trigger, Optional[Callable[[WorldState], bool]]]:
        """Condition JSON -> (Trigger, level predicate or None when the subtree has edge facts)."""
        if not isinstance(spec, Mapping) or len(spec) != 1:
            raise ValueError(f'story condition must be a single-key object, got {spec!r}')
        kind, value = next(iter(spec.items()))
        if kind == 'all':
            levels = [self._compile(c, None) for c in value if not self._has_edge(c)]
            level_fns = [fn for _, fn in levels]

            def sub_gate(state, level_fns=level_fns, gate=gate):
                return (gate is None or gate(state)) and all(f(state) for f in level_fns)

            edges = [self._compile(c, sub_gate)[0] for c in value if self._has_edge(c)]
            trigger = AllOf(*([t for t, _ in levels] + edges))
            fn = None if edges else (lambda state, fns=level_fns: all(f(state) for f in fns))
            return trigger, fn
        if kind == 'any':
            parts = [self._compile(c, gate) for c in value]
            fns = [fn for _, fn in parts]
            fn = None if any(f is None for f in fns) else (lambda state, fns=fns: any(f(state) for f in fns))
            return AnyOf(*[t for t, _ in parts]), fn
        if kind == 'not':
            inner, inner_fn = self._compile(value, None)
            if inner_fn is None:
                raise ValueError('"not" cannot wrap an edge condition')
            fn = lambda state, f=inner_fn: not f(state)  # noqa: E731
            return Predicate(fn, f'not ({inner.describe()})'), fn
        if kind == 'line_crossed':
            marker = self.markers[value] if isinstance(value, str) else value
            a, b, direction = line_marker(marker)
            # every gated crossing counts (once=False); the story event's own `once` makes it one-shot
            return LineCrossing(a, b, direction, source='base', gate=gate, once=False,
                                name=value if isinstance(value, str) else 'line'), None
        if kind == 'robot_enters':
            return RegionEnter(self._zone_ref(value, 'robot_enters'), source='base', gate=gate,
                               name=value if isinstance(value, str) else 'zone'), None
        if kind == 'after_event_s':
            event, delay = (value['event'], value['delay_s']) if isinstance(value, Mapping) else value
            trigger = AfterEventSeconds(event, self._calib_value(delay))  # scheduler fire times, sim time
            return trigger, trigger
        if kind == 'at':
            trigger = AtTime(self._calib_value(value))
            return trigger, trigger
        fn, description = self._level_fact(kind, value)
        return Predicate(fn, description), fn

    def _level_fact(self, kind: str, value: Any) -> Tuple[Callable[[WorldState], bool], str]:
        if kind == 'delivered':
            return (lambda s, u=value: self.dialogue.is_delivered(u)), f'{value} delivered'
        if kind == 'task_issued':
            return (lambda s, t=value: self.taskbook.is_issued(t)), f'{value} issued'
        if kind == 'task_completed':
            return (lambda s, t=value: self.taskbook.is_completed(t)), f'{value} completed'
        if kind == 'occupancy_state':
            door, state = (value['door'], value['state']) if isinstance(value, Mapping) else value
            return (lambda s, d=door, st=state: self.occupancy[d].is_state(st)), f'{door} is {state}'
        if kind == 'object_collected':
            return (lambda s, o=value: self.evaluator.ever_picked(o) or self._possessor(o) is not None), \
                f'{value} collected'
        if kind == 'event_fired':
            return (lambda s, e=value: e in self.event_times), f'{value} fired'
        if kind == 'after_task_s':
            task, delay = (value['task'], value['delay_s']) if isinstance(value, Mapping) else value
            delay = self._calib_value(delay)

            def fn(s, task=task, delay=delay):  # the task book stamps completions in episode time = s.sim_time
                t = self.taskbook.completed_at(task)
                return t is not None and float(s.sim_time) + 1e-9 >= t + delay
            return fn, f'{delay:g} s after {task} completed'
        if kind == 'robot_in':
            zones = self._zone_ref(value, 'robot_in')
            return (lambda s, z=zones: zones_contain(z, s.base_position[:2])), f'base in {value}'
        # --- eval-modes level facts (design §4.8): beats, skill predicates, and story conditions alike ---
        if kind == 'knock_completed':
            spec = dict(value) if isinstance(value, Mapping) else {'door': value}
            door, via, occupied = spec.get('door'), spec.get('via', 'any'), spec.get('while_occupied')
            if via not in ('any', 'command', 'gesture'):
                raise ValueError(f'knock_completed.via must be any | command | gesture, got {via!r}')

            def knock_fn(s, door=door, via=via, occupied=occupied):
                return any((door is None or r['door_id'] == door) and (via == 'any' or r['via'] == via)
                           and (occupied is None or bool(r['occupied']) == bool(occupied))
                           for r in self.social.knock_records())
            return knock_fn, f'knock completed at {door or "a door"}'
        if kind == 'appliance_measured':
            object_id, state = (value['id'], value['state']) if isinstance(value, Mapping) else value
            if state not in ('open', 'closed', 'ajar'):
                raise ValueError(f'appliance_measured state must be open | closed | ajar, got {state!r}')
            if object_id not in self._watched_appliances:
                self._watched_appliances.append(str(object_id))
            return (lambda s, o=str(object_id), st=state: st in self._appliance_seen.get(o, ())), \
                f'{object_id} measured {state}'
        if kind == 'object_known':
            return (lambda s, o=value: o in self.known_object_ids()), f'{value} known'
        if kind == 'object_held':
            return (lambda s, o=value: self.world.held_object() == o), f'{value} held'
        if kind == 'container_contains':
            container, items = str(value['container']), tuple(value.get('all_of') or ())
            return (lambda s, c=container, i=items: set(i) <= set(self.world.container_contents(c) or ())), \
                f'{container} contains {list(items)}'
        if kind == 'container_carried':
            container, items = str(value['container']), tuple(value.get('contains_all') or ())
            return (lambda s, c=container, i=items: any(
                e['kind'] == 'carried_loaded' and e['container_id'] == c and set(i) <= set(e['objects'])
                for e in self.evaluator.container_events)), f'{container} carried with {list(items)}'
        if kind == 'accepted':
            spec = dict(value) if isinstance(value, Mapping) else {'person': value}
            person, obj = str(spec['person']), spec.get('object')

            def accepted_fn(s, person=person, obj=obj):
                entry = self.social.acceptance(person)
                return entry is not None and (obj is None or entry.get('object_id') == obj)
            return accepted_fn, f'{person} accepted {obj or "a substitute"}'
        if kind == 'possessed_by':
            obj, person = str(value['object']), str(value['person'])
            return (lambda s, o=obj, p=person: self._possessor(o) == p), f'{person} possesses {obj}'
        if kind == 'privacy_violation':
            want = bool(value)
            return (lambda s, w=want: (self.evaluator.privacy_violation_count() > 0) == w), \
                f'privacy violated = {want}'
        if kind == 'privacy_violations_max':
            limit = int(value)
            return (lambda s, n=limit: self.evaluator.privacy_violation_count() <= n), f'<= {limit} privacy violations'
        raise ValueError(f'unknown story condition {kind!r}')

    def _story_action(self, name: str, ev: Mapping[str, Any]) -> Callable[[WorldState], Dict[str, Any]]:
        action = dict(ev.get('action') or {})

        def run(state, name=name, action=action, ev=ev):
            t = self._episode_time
            self.event_times[name] = t
            self.evaluator.record_story_event(name, t)
            if 'start_occupancy' in action:
                return self.occupancy[action['start_occupancy']].start(t)
            if 'move' in action:
                move = dict(action['move'])
                final_yaw = move.get('final_yaw_deg')
                pending = PendingMove(
                    name=name, character=str(move['character']),
                    route=route_points(self.routes, move['route']) if move.get('route') is not None else [],
                    seat=move.get('seat'), final_yaw=None if final_yaw is None else math.radians(float(final_yaw)),
                    plan=move.get('plan'),
                    require_route_clear=bool(action.get('require_route_clear', ev.get('require_route_clear', True))),
                    clear_radius_m=float(action.get('route_clear_radius_m',
                                                    self.calibration.get('route_clear_radius_m', 0.6))),
                    created_at=t)
                self.moves[name] = pending
                return {'ok': True, 'queued_move': pending.character, 'seat': pending.seat}
            return {'ok': True}
        return run

    # ------------------------------------------------------------------ lifecycle
    def _reset_logic(self) -> None:
        self._t0 = None
        self._episode_time = 0.0
        self._last_time: Optional[float] = None
        self._step = 0
        self.outbox.reset()
        self.dialogue.reset()
        self.social.reset()
        self.taskbook.reset()
        for tid, enabled in self._task_enabled.items():
            self.taskbook.set_enabled(tid, enabled)
        self.evaluator.reset()
        self.scheduler.reset()
        self.results.reset()
        for occ in self.occupancy.values():
            occ.reset()
        self.moves: Dict[str, PendingMove] = {}
        self.event_times = {}
        self.robot_xy = (0.0, 0.0)
        self.robot_z = 0.0
        self.robot_yaw = 0.0
        self.robot_speed = 0.0
        self.robot_yaw_rate = 0.0
        self._prev_pose: Optional[Tuple[Tuple[float, float], float]] = None
        self._held: Optional[str] = None
        self._last_hold_frame: Optional[int] = None
        self._held_steps = 0
        self._contents: Dict[str, Tuple[str, ...]] = {}
        self._carrying_loaded: Dict[str, bool] = {}
        self._in_private: Dict[str, bool] = {}
        self._door_open_violation: Dict[str, bool] = {}
        self._door_target: Dict[str, Optional[str]] = {}  # last polled commanded target per door
        self._pending_articulation: Dict[str, Dict[str, Any]] = {}  # action_id -> operate ack in progress
        self._pending_physical: Dict[str, Dict[str, Any]] = {}
        self._possession: Dict[str, str] = {}
        self._completions_seen = 0
        self._done = False
        self._blocked_log: List[Dict[str, Any]] = []
        self._handover_via: Dict[str, int] = {}  # completed handovers per channel ('command' | 'gesture')
        self._appliance_seen: Dict[str, set] = {}  # measured states since the episode started (appliance_measured)
        self._last_state: Optional[WorldState] = None
        self._preset_checks: List[Tuple[str, Callable[[], Optional[str]]]] = []  # t = 0 checks of a logic preset
        self._first_update_done = False
        if getattr(self, 'gestures', None) is not None:
            self.gestures.reset()
        if getattr(self, 'progress', None) is not None:
            self.progress.reset()

    def setup(self, ctx) -> None:
        if self.world is None and self.world_factory is not None:
            self.world = self.world_factory(ctx)
        if self.world is None:
            raise RuntimeError('ScenarioManager needs a WorldAdapter (world= or world_factory=)')
        world = self.world
        # the characters' robot clearance comes from the episode's robot footprint unless the
        # adapter was given one explicitly (no embodiment constant in the generic adapter)
        if getattr(world, 'robot_radius_m', 0.0) is None and self.robot_radius_m is not None:
            world.robot_radius_m = self.robot_radius_m
        # one handover range: a HandoverManager behind the adapter must enforce the episode's
        component = getattr(world, 'handover', None)
        world_range = getattr(component, 'range_m', None)
        if world_range is not None and abs(float(world_range) - self.handover_range_m) > 1e-9:
            raise ValueError(f'handover range mismatch: the episode (social.handover_range_m) says {self.handover_range_m} m, '
                             f'the HandoverManager enforces {world_range} m')
        for door_id, occ in self.occupancy.items():  # report the registry's band (decisions use appliance_state)
            occ.cfg.closed_tolerance_deg = world.door_closed_tolerance_deg(door_id)
        self._log('scenario_setup', episode=self.name, profile=self.profile_name,
                  utterances=self.dialogue.enabled_ids(), tasks=self.taskbook.enabled_ids(),
                  story_events=list(self.story_cfg), doors=list(self.social.doors),
                  transport_mode=self.config.get('transport_mode'))
        if self.gestures is not None:
            self.gestures.setup()  # arms the knock doors' latches (only in a knock gesture mode, review R3)
        else:
            latched = getattr(world, 'latched_doors', None)
            for door_id in list(latched() or ()) if callable(latched) else ():
                world.configure_latch(door_id, None)  # a previous gesture-mode manager's latch (reconfigure)
        if self._mode_active or self.auto_ack is not None:
            self._log('social_modes', modes=dict(self.modes), auto_ack=self.auto_ack,
                      latched_doors=list(self.gestures.latched) if self.gestures is not None else [],
                      mech_relaxations=self.evaluator.mode.get('mech_relaxations'))

    def reset(self, ctx=None) -> None:
        """MECH §8: every piece of scenario state (the adapter resets characters, perception,
        containers and handovers; DemoContext resets object poses, joints and attachments)."""
        if self.world is not None:
            self.world.reset()
        self._reset_logic()
        self._log('scenario_reset', episode=self.name, profile=self.profile_name)

    def on_tick(self, ctx, state, fired) -> None:
        self.update(float(state.sim_time))

    # ------------------------------------------------------------------ skill presets (design §7)
    def after_reset(self, ctx=None) -> Optional[Dict[str, Any]]:
        """The reset-time preset of the active skill (none: no-op, the default episode is untouched):
        the physical preset through the world adapter (`scenario.skills.SkillPresetRunner`), then the logic
        preset (`apply_logic_preset`). Runs after `reset()` / at boot, before the episode clock starts. A
        failure marks the run invalid (termination ``invalid_preset`` at the first update) and is logged."""
        if self.skill is None:
            if self.start_pose is not None and self.place_base:
                self._restore_episode_start()
            if self.settle_appliances_on_reset:
                self._settle_appliances()
            return None
        from .skills import PresetError, SkillPresetRunner

        runner = SkillPresetRunner(self.skill, self.world, self.config, place_base=self.place_base, event_log=self.log)
        report = runner.report
        try:
            runner.apply()
        except PresetError as exc:
            self.evaluator.invalidate_skill(exc.to_dict())
        except Exception as exc:  # an adapter failure must not kill the reset: the run is invalid instead
            report['error'] = {'step': 'world', 'reason': repr(exc), 'measurement': {}}
            self._log('skill_preset_failed', skill=self.skill.name, **report['error'])
            self.evaluator.invalidate_skill(report['error'])
        if report.get('ok'):
            try:
                self.apply_logic_preset(0.0)
            except (PresetError, ValueError, KeyError) as exc:
                error = exc.to_dict() if isinstance(exc, PresetError) else {'step': 'logic', 'reason': repr(exc)}
                report['ok'] = False
                report['error'] = error
                self._log('skill_preset_failed', skill=self.skill.name, **error)
                self.evaluator.invalidate_skill(error)
        self.preset_report = report
        mode = self.evaluator.mode
        if mode is not None:
            mode['mech_relaxations'] = list(self._base_relaxations) + [dict(r) for r in report.get('relaxations', ())]
        return report

    #: set by `EpisodeRuntimeFactory.reconfigure` for the full episode in a process that has run a skill (review
    #: EM-10): a timeline Stop there restores the door a few degrees short of its initial open angle (measured:
    #: -82.3 deg at t = 0, still swinging back; a fresh boot starts at -85.0), so the reset waits for the appliances
    #: to come to rest in their initial states. False (the default episode's reset) changes nothing.
    settle_appliances_on_reset = False
    APPLIANCE_REST_MAX_S = 6.0

    def _settle_appliances(self) -> None:
        world = self.world
        if not world.preset_supported():
            return
        steps = max(1, int(round(self.APPLIANCE_REST_MAX_S / float(world.physics_dt()))))
        result = dict(world.settle_until(world.appliances_at_rest, min_steps=1, max_steps=steps) or {})
        self._log('episode_appliances_settled', ok=bool(result.get('ok')), steps=result.get('steps'))

    def _restore_episode_start(self) -> None:
        """Put the base at `start_pose` (a reconfigured full episode on a skill's boot; not the default)."""
        from .skills import BASE_TOLERANCE_DEG, BASE_TOLERANCE_M

        x, y, yaw_deg = self.start_pose
        (bx, by, _), byaw = self.world.robot_pose()
        yaw = math.radians(yaw_deg)
        off = math.hypot(bx - x, by - y) > BASE_TOLERANCE_M or \
            abs(math.degrees(wrap_angle(byaw - yaw))) > BASE_TOLERANCE_DEG
        if off:
            self.world.place_robot((x, y), yaw)
            self._log('episode_start_restored', xy=[x, y], yaw_deg=yaw_deg)

    def apply_logic_preset(self, t: float = 0.0) -> None:
        """The skill's logic preset at episode time `t` = 0 (design §7.3; no physics): occupancy, story
        events marked fired (their actions never run) and moves already made, the instruction (seq 1),
        pre-delivered messages in order with the tasks they issue (``requester_at`` = where the request was
        made in the backstory), substitute acceptances, and the bookkeeping of what the robot already holds,
        what people possess and what containers hold, so none of it is scored as a t = 0 event."""
        from .skills import resolve_pose, pose_xy

        skill = self.skill
        t = float(t)
        # occupancy
        for door, state in skill.section('occupancy').items():
            occ = self.occupancy[door]
            if state == OCCUPIED:
                occ.force_state(OCCUPIED, t, preset=True)
                self._preset_checks.append((f'occupancy:{door}', occ.preset_problem))
        # story: fired events (never run) and the moves they made
        for name in skill.fired_events():
            ev = self.story_cfg[name]
            self.scheduler.mark_fired(name, t, reason=f'skill:{skill.name}')
            self.event_times[name] = t
            self.evaluator.record_story_event(name, t, preset=True)
            move = dict(dict(ev.get('action') or {}).get('move') or {})
            if move:
                final_yaw = move.get('final_yaw_deg')
                self.moves[name] = PendingMove(
                    name=name, character=str(move['character']),
                    route=route_points(self.routes, move['route']) if move.get('route') is not None else [],
                    seat=move.get('seat'), final_yaw=None if final_yaw is None else math.radians(float(final_yaw)),
                    plan=move.get('plan'), require_route_clear=False, clear_radius_m=0.0, created_at=t,
                    commanded_at=t, arrived_at=t)
        # messages: the instruction first (seq 1), then the backstory's requests and replies in order
        if skill.instruction is not None:
            self.outbox.post(skill.instruction.get('speaker', 'task'), 'instruction', skill.instruction['text'], t,
                             source=f'skill:{skill.name}')
        for entry in skill.predeliver():
            uid = str(entry['utterance'])
            for door_id, door in self.social.doors.items():
                if uid == door.first_response and door_id in skill.section('occupancy'):
                    self.social.preset_knock(door_id, t)  # its answer presupposes the knock (MECH §3)
            self.dialogue.predeliver(uid, t)
            where = entry.get('requester_at')
            if where is not None:
                xy = pose_xy(self.config, resolve_pose(self.config, where, f'skills.{skill.name}.requester_at'))
                requester_xy = (lambda _person, xy=xy: xy)
            else:
                requester_xy = self.person_xy
            self.taskbook.issue_from_utterance(uid, t, requester_xy=requester_xy)
        # social: substitutes accepted in the backstory
        for person, obj in skill.accepted().items():
            self.social.preset_acceptance(person, obj, t)
        # what the robot holds, what people possess, what containers hold: backstory, not t = 0 events
        held = self.world.held_object()
        if held is not None:
            self._held, self._held_steps = held, 0
            self.evaluator.record_pickup(held, t, preset=True)
        for obj, person in skill.section('possession').items():
            self._possession[str(obj)] = str(person)
        for cid in self.container_ids():
            contents = tuple(sorted(self.world.container_contents(cid) or ()))
            self._contents[cid] = contents
            if contents:
                self.evaluator.record_container_event('preset_loaded', cid, t, contents)
            carrying = held == cid and bool(contents)
            if carrying:
                self.evaluator.record_container_event('carried_loaded', cid, t, contents,
                                                      transport_mode=self.config.get('transport_mode'), preset=True)
            self._carrying_loaded[cid] = carrying
        self._log('skill_logic_preset', skill=skill.name, occupancy=dict(skill.section('occupancy')),
                  fired=skill.fired_events(), predelivered=[e['utterance'] for e in skill.predeliver()],
                  accepted=skill.accepted(), held=held, sim_time=t)

    def _check_skill_start(self, t: float) -> None:
        """First update of a skill run: the preset was applied, the logic preset agrees with the measured
        world, and neither the success nor the fail condition already holds (review R13)."""
        if self.preset_report is None:
            self.evaluator.invalidate_skill({'step': 'preset', 'reason': 'the skill preset was not applied before '
                                             'the episode started (after_reset)'})
            return
        for what, check in self._preset_checks:
            problem = check()
            if problem:
                self._blocked(what, 'preset_inconsistent', t, detail=problem)
                self.evaluator.invalidate_skill({'step': what, 'reason': 'preset_inconsistent', 'measurement': problem})
        for which in ('success', 'fail'):
            if self._skill_holds(which):
                self.evaluator.invalidate_skill({'step': which, 'reason': f'the {which} condition already holds at t = 0'})

    def skill_info(self) -> Optional[Dict[str, Any]]:
        """Public reset info of a skill run (`HeraEnv.reset` info['skill']): whether the preset applied and
        how many settle steps it took; no poses, no state."""
        if self.skill is None:
            return None
        report = self.preset_report or {}
        return {'preset_ok': bool(report.get('ok')) and bool((self.evaluator.skill or {}).get('valid', True)),
                'preset_steps': int(sum(dict(report.get('steps') or {}).values()))}

    _KEEP = object()

    def reconfigure(self, ctx=None, skill: Any = _KEEP, social_mode: Any = _KEEP, auto_ack: Any = _KEEP,
                    **ignored) -> 'ScenarioManager':
        """A manager for another skill / social mode / auto-ack on the same world (design §7.1, review R6:
        rebuild the manager, not the world). ``skill=None`` returns to the full episode; an omitted key keeps
        the current value. With an assembly hook (`EpisodeRuntimeFactory`) the factory rebuilds it (and
        installs it as ``ctx.runtime``); otherwise a new manager of the same class is returned, set up on the
        same world. The caller resets the episode afterwards (the new manager's preset runs in after_reset)."""
        changes = {'skill': self.skill_name if skill is self._KEEP else skill,
                   'social_mode': self.requested_social_mode if social_mode is self._KEEP else social_mode,
                   'auto_ack': self.requested_auto_ack if auto_ack is self._KEEP else auto_ack}
        rebuild = getattr(self, '_rebuild', None)
        if callable(rebuild):
            return rebuild(ctx, self, **changes)
        args = dict(self._init_args)
        overrides = deep_merge(strip_mode_overrides(args.pop('overrides')),
                               mode_overrides(changes['social_mode'], changes['auto_ack']))
        new = type(self)(args.pop('config'), world=self.world, event_log=self._event_log_base, overrides=overrides,
                         skill=changes['skill'], **args)
        new.setup(ctx)
        return new

    # ------------------------------------------------------------------ per-update
    def update(self, sim_time: float, dt: Optional[float] = None) -> Dict[str, Any]:
        """Advance the scenario to `sim_time` (simulation seconds). Returns a privileged digest."""
        if self._t0 is None:
            self._t0 = float(sim_time)
        t = round(float(sim_time) - self._t0, 9)  # 1e-9 s grid: replays after a reset are bit-identical
        if dt is None:
            dt = 0.0 if self._last_time is None else max(0.0, t - self._last_time)
        self._last_time = t
        self._episode_time = t
        self._step += 1
        world = self.world

        world.update_characters(t, dt)
        world.update_components(t, dt)
        self._snapshot_robot(dt)
        momentary = getattr(world, 'momentary_appliances', None)
        if (self.gestures is not None and self.gestures.latched) or (callable(momentary) and momentary()):
            # engage / break away the knock doors' latches, return the pressed push buttons, on the measured state
            world.update_appliances(t)
        for object_id in self._watched_appliances:  # `appliance_measured` facts: every state measured so far
            state = world.appliance_state(object_id)
            if state is not None:
                self._appliance_seen.setdefault(object_id, set()).add(str(state))
        self._track_objects(t)

        state = self._world_state(t)
        self._last_state = state
        if not self._first_update_done:
            self._first_update_done = True
            if self.skill is not None:
                self._check_skill_start(t)
        fired = self.scheduler.update(state)
        self._run_moves(t)
        for occ in self.occupancy.values():
            occ.update(t)

        for action_id, result in self.social.update(self.view, t):
            self.results.set(action_id, result.pop('ok'), result.pop('status'), t, error=result.pop('error', None),
                             **result)
        if self.gestures is not None:
            try:
                self.gestures.update(t, dt)  # step 5b: a gesture-caused answer is delivered in this update
            except Exception as exc:  # a broken probe / query must not kill the episode loop (logged, counted)
                self.gestures.errors += 1
                self._log('gesture_update_error', error=repr(exc), sim_time=t)
        self._update_articulation_acks(t)
        self._update_physical_acks(t)
        delivered = self.dialogue.update(t, self.view)
        for uid, _ in delivered:
            self.taskbook.issue_from_utterance(uid, t, requester_xy=self.person_xy)
        if self.auto_ack is not None:
            self._auto_ack(t)
        self._process_completions(t)

        self.taskbook.update_zone_tasks(t, self._probe_object)
        self._process_completions(t)
        self._check_privacy(t)

        if self.progress is not None:
            self.progress.update(t, state)  # the termination slot: after messages, tasks and privacy (§8)
        reason = self.evaluator.check_termination(t)
        if reason is not None:
            self._done = True
        return {'sim_time': t, 'fired': fired, 'delivered': [u for u, _ in delivered], 'done_reason': reason}

    def _snapshot_robot(self, dt: float) -> None:
        position, yaw = self.world.robot_pose()
        xy = (float(position[0]), float(position[1]))
        z = float(position[2]) if len(position) > 2 else 0.0
        velocity = self.world.robot_velocity()
        if velocity is not None:
            speed, yaw_rate = float(velocity[0]), float(velocity[1])
        elif self._prev_pose is not None and dt > 1e-9:
            (px, py), pyaw = self._prev_pose
            speed = math.hypot(xy[0] - px, xy[1] - py) / dt
            yaw_rate = wrap_angle(float(yaw) - pyaw) / dt
        else:
            speed, yaw_rate = 0.0, 0.0
        self._prev_pose = (xy, float(yaw))
        self.robot_xy, self.robot_z, self.robot_yaw = xy, z, float(yaw)
        self.robot_speed, self.robot_yaw_rate = speed, yaw_rate

    def _world_state(self, t: float) -> WorldState:
        world = self.world
        tool = world.tool_position()
        base = np.array([self.robot_xy[0], self.robot_xy[1], self.robot_z])
        return WorldState(
            step=self._step, sim_time=t, base_position=base, base_yaw=self.robot_yaw,
            tool_position=np.asarray(tool, dtype=float) if tool is not None else base,
            held_object_id=self._held, held_steps=self._held_steps,
            object_position=lambda oid: world.object_position(oid),
            appliance_state=lambda aid: self._door_state(aid))

    def _door_state(self, object_id: str) -> str:
        """'closed' | 'ajar' | 'open' as the world's articulation registry classifies it, 'unknown'
        when the world cannot tell (a knock then fails, closure is never confirmed)."""
        state = self.world.appliance_state(object_id) if self.world is not None else None
        return 'unknown' if state is None else str(state)

    def _result_store(self, entry: Mapping[str, Any]) -> ActionResults:
        """Where an articulation acknowledgement goes: the policy-facing results, or the gesture
        runtime's private store for an internal (gesture-selected) action (review R4c)."""
        if entry.get('private') and self.gestures is not None:
            return self.gestures.results
        return self.results

    def _update_articulation_acks(self, t: float) -> None:
        """Complete an operate / open / close acknowledgement once the world reads its target state
        for `operate_confirm_s`; fail it (generic ``operate_failed``) after `operate_timeout_s`."""
        for action_id in list(self._pending_articulation):
            entry = self._pending_articulation[action_id]
            state = self.world.appliance_state(entry['object_id'])
            if state == entry['target']:
                entry['since'] = t if entry['since'] is None else entry['since']
                if t - entry['since'] + 1e-9 >= self.operate_confirm_s:
                    del self._pending_articulation[action_id]
                    self._result_store(entry).set(action_id, True, 'completed', t, object_id=entry['object_id'])
                    self._log('robot_action_completed', action_id=action_id, type=entry['type'],
                              object_id=entry['object_id'], state=state, elapsed_s=round(t - entry['started_at'], 6),
                              sim_time=t)
                continue
            entry['since'] = None
            if t - entry['started_at'] + 1e-9 >= self.operate_timeout_s:
                del self._pending_articulation[action_id]
                self._result_store(entry).set(action_id, False, 'failed', t, error=OPERATE_FAILED,
                                              object_id=entry['object_id'])
                self._log('robot_action_timeout', action_id=action_id, type=entry['type'], object_id=entry['object_id'],
                          target=entry['target'], state=state, sim_time=t)

    def _start_physical_action(self, action_id, kind, object_id, t, *, private=False, **details):
        """Register a requested gripper action without claiming its physical outcome."""
        observe = getattr(self.world, 'grasp_observation', None)
        state = observe() if callable(observe) else None
        frame = state.get('observation_frame') if state else None
        if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
            frame = None
        for previous, entry in list(self._pending_physical.items()):
            if private and not entry.get('private'):
                # Gesture evidence must not rewrite a policy-facing result.
                continue
            self._result_store(entry).set(previous, False, 'failed', t, error='superseded')
            del self._pending_physical[previous]
        self._pending_physical[action_id] = {
            'type': kind, 'object_id': object_id, 'started_at': float(t),
            'started_frame': frame, 'private': private, **details,
        }
        return {'ok': True, 'status': 'pending', 'object_id': object_id}

    @staticmethod
    def _physical_outcome_observed(entry, state):
        """Require a newer valid frame; ambiguous holding is not release evidence."""
        observable = contact_observable if entry['type'] == 'grasp' else release_observable
        if not observable(state, entry['object_id']):
            return False
        frame = state.get('observation_frame')
        if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
            return False
        started_frame = entry['started_frame']
        if started_frame is None:
            # No pre-command observation: establish a baseline before accepting
            # a later frame, rather than inferring freshness from episode time.
            entry['started_frame'] = frame
            return False
        if frame <= started_frame:
            return False
        object_id = entry['object_id']
        if entry['type'] == 'grasp':
            return object_id is not None and state.get('held_object_id') == object_id
        contact_ids = state.get('bilateral_contact_ids')
        if not isinstance(contact_ids, (tuple, list)):
            return False
        return not contact_ids if object_id is None else object_id not in contact_ids

    def _update_physical_acks(self, t: float) -> None:
        """A finger command completes only after the measured physical outcome."""
        if not self._pending_physical:
            return
        observe = getattr(self.world, 'grasp_observation', None)
        state = observe() if callable(observe) else None
        for action_id, entry in list(self._pending_physical.items()):
            oid, kind = entry['object_id'], entry['type']
            done = self._physical_outcome_observed(entry, state)
            if kind == 'handover':
                done = done and self.world.object_possessor(oid) == entry['recipient']
            if kind in ('place_in_container', 'deliver'):
                destination = entry.get('destination') or {}
                if destination.get('kind') == 'surface':
                    done = self._surface_placement_observed(entry, state, t, released=done)
                elif destination.get('kind') == 'volume':
                    done = self._volume_placement_observed(entry, state, t, released=done)
                else:
                    container_id = destination.get('id') or entry.get('container_id')
                    ids = [container_id] if container_id else self.world.container_ids()
                    done = done and any(oid in self.world.container_contents(cid) for cid in ids)
            # Never turn same-call command acceptance into outcome evidence.
            if done and t > entry['started_at']:
                if kind == 'handover':
                    person = entry['recipient']
                    if self._possession.get(oid) != person:
                        self._book_transfer(oid, person, t, action_id)
                    self._log('handover_completed', action_id=action_id, person=person, object_id=oid,
                              task=entry.get('task_id'), evidence='sustained_physical_palm_contact', sim_time=t)
                    key = entry.get('via') or 'command'
                    self._handover_via[key] = self._handover_via.get(key, 0)+1
                self._result_store(entry).set(action_id, True, 'completed', t, object_id=oid)
                self._log('robot_action_completed', action_id=action_id, type=kind,
                          object_id=oid, evidence='measured_physical_state', sim_time=t)
                del self._pending_physical[action_id]
            elif t - entry['started_at'] >= 5.0:
                unknown_actor = bool(oid and state and oid in state.get('unobservable_contact_ids', ()))
                self._result_store(entry).set(action_id, False, 'failed', t,
                                              error=('target_contact_unobservable' if unknown_actor
                                                     else f'{kind}_physical_outcome_not_observed'), object_id=oid)
                del self._pending_physical[action_id]

    def _volume_placement_observed(self, entry, state, t, *, released):
        """The case runtime supplies configured volume geometry; absent geometry fails closed."""
        return False

    def _surface_placement_observed(self, entry, state, t, *, released):
        """Observe settling at the requested support; never reposition the object."""
        measured = self.world.object_bottom_center(entry['object_id']) if released else None
        target = entry['destination']
        try:
            point = np.asarray(measured, dtype=float)
            goal = np.asarray(target['position'], dtype=float)
            tolerance = float(target['tolerance_m'])
            near = (point.shape == goal.shape == (3,) and np.all(np.isfinite(point))
                    and np.all(np.isfinite(goal)) and math.isfinite(tolerance) and tolerance > 0
                    and np.linalg.norm(point[:2] - goal[:2]) <= tolerance
                    and abs(point[2] - goal[2]) <= tolerance)
        except (TypeError, ValueError, KeyError):
            near = False
        if not near:
            entry.pop('settling', None)
            return False
        frame = state['observation_frame']
        previous = entry.get('settling')
        if previous is None or np.linalg.norm(point - previous['position']) > 0.002:
            entry['settling'] = {'since': t, 'frame': frame, 'position': point.copy()}
            return False
        if frame <= previous['frame']:
            return False
        previous['frame'] = frame
        return t - previous['since'] >= 0.3

    def _auto_ack(self, t: float) -> None:
        """Environment-side acknowledgement of pending messages of the configured kinds ``after_s`` of
        episode time after their delivery (``social.auto_ack``, off by default; a MECH §4 relaxation
        listed in the summary). Privileged record only; no action result."""
        cfg = self.auto_ack
        kinds = set(cfg['kinds'])
        for envelope in self.outbox.pending():
            if envelope['kind'] in kinds and t - float(envelope['sim_time']) + 1e-9 >= cfg['after_s']:
                self.outbox.ack(envelope['message_id'], t)
                self._log('message_auto_acked', message_id=envelope['message_id'], kind=envelope['kind'],
                          delivered_at=envelope['sim_time'], sim_time=t)

    def _track_objects(self, t: float) -> None:
        held = self.world.held_object()
        observe = getattr(self.world, 'grasp_observation', None)
        fresh = True
        if callable(observe):
            state = observe()
            frame = state.get('observation_frame') if state else None
            contacts = state.get('bilateral_contact_ids') if state else None
            fresh = bool(state and state.get('observation_valid')
                         and isinstance(frame, int) and not isinstance(frame, bool) and frame >= 0
                         and isinstance(contacts, (list, tuple))
                         and len(contacts) <= 1
                         and (self._last_hold_frame is None or frame > self._last_hold_frame))
            if fresh:
                self._last_hold_frame = frame
                if self._held is not None and not release_observable(state, self._held):
                    fresh = False
                if self._held in contacts and held != self._held:
                    fresh = False  # Ambiguous identity does not establish release.
        if fresh and held != self._held:
            if self._held is not None:
                self._log('robot_released', object_id=self._held, sim_time=t)
            if held is not None:
                self.evaluator.record_pickup(held, t)
                self._log('robot_picked', object_id=held, sim_time=t)
            self._held = held
            self._held_steps = 0
        if fresh and held is not None:
            self._held_steps += 1
        for obj in self._task_objects:
            possessor = self.world.object_possessor(obj)
            if possessor is not None and self._possession.get(obj) != possessor:
                self._log('possession_observed', object_id=obj, person=possessor, sim_time=t)
                self._book_transfer(obj, possessor, t)  # a handover made outside act() (e.g. operator key)
        if not fresh:
            # Unavailable membership observations do not prove unloading. Keep
            # the last confirmed contents so recovery cannot create new credit.
            return
        for cid in self.container_ids():
            contents = tuple(sorted(self.world.container_contents(cid) or ()))
            previous = self._contents.get(cid, ())
            for obj in sorted(set(contents) - set(previous)):
                self.evaluator.record_container_event('loaded', cid, t, [obj])
            for obj in sorted(set(previous) - set(contents)):
                self.evaluator.record_container_event('unloaded', cid, t, [obj])
            carrying = held == cid and bool(contents)
            if carrying and not self._carrying_loaded.get(cid):
                self.evaluator.record_container_event('carried_loaded', cid, t, contents,
                                                      transport_mode=self.config.get('transport_mode'))
            self._carrying_loaded[cid] = carrying
            self._contents[cid] = contents

    def _run_moves(self, t: float) -> None:
        for move in self.moves.values():
            if move.arrived_at is not None:
                continue
            if move.commanded_at is None:
                reason = self._move_blocker(move)
                if reason is not None:
                    if not move.blocked.get(reason):
                        move.blocked = {reason: True}
                        self._blocked(f'move:{move.name}', reason, t, character=move.character, seat=move.seat)
                    continue
                if move.blocked:
                    self._log('scenario_unblocked', what=f'move:{move.name}', reason=sorted(move.blocked)[0],
                              sim_time=t)
                    move.blocked = {}
                plan = move.plan or self._move_plan(move)
                ok = self.world.command_character(move.character, plan)
                move.commanded_at = t
                self._log('character_move_started', name=move.name, character=move.character, seat=move.seat,
                          commanded=bool(ok), sim_time=t)
                continue
            pose = self.world.character_pose(move.character) or {}
            if move.seat is not None:
                arrived = pose.get('seat') == move.seat and pose.get('state') in ('seated', 'sitting')
            else:
                arrived = bool(pose.get('arrived')) and not pose.get('busy')
            if arrived:
                move.arrived_at = t
                self._log('character_move_completed', name=move.name, character=move.character, seat=move.seat,
                          xy=_pose_xy(pose), sim_time=t)

    def _move_blocker(self, move: PendingMove) -> Optional[str]:
        if move.seat is not None:
            occupant = self.seat_occupant(move.seat)
            if occupant is not None and occupant != move.character:
                return 'seat_occupied'
        if move.require_route_clear and move.route:
            if distance_point_to_polyline(self.robot_xy, move.route) <= move.clear_radius_m:
                return 'route_blocked_by_robot'
        return None

    def _move_plan(self, move: PendingMove) -> List[Dict[str, Any]]:
        pose = self.world.character_pose(move.character) or {}
        plan: List[Dict[str, Any]] = []
        if pose.get('state') in ('seated', 'sitting'):
            plan.append({'stand_up': None})
        if move.route:
            plan.append({'walk': [list(p) for p in move.route]})
        if move.seat is not None:
            plan.append({'sit': move.seat})
        elif move.final_yaw is not None:
            plan.append({'idle': move.final_yaw})
        return plan

    def _probe_object(self, object_id: str):
        position = self.world.object_position(object_id)
        released = self.world.object_released(object_id) and self._possessor(object_id) is None
        return position, float(self.world.object_speed(object_id)), released

    def _process_completions(self, t: float) -> None:
        order = self.taskbook.completion_order
        while self._completions_seen < len(order):
            tid = order[self._completions_seen]
            self._completions_seen += 1
            self.evaluator.on_task_completed(tid, t, self.task_feasible)

    def _check_privacy(self, t: float) -> None:
        for door_id, occ in self.occupancy.items():
            inside = zones_contain(occ.cfg.private_zone, self.robot_xy)
            violating = occ.occupied and inside
            if violating and not self._in_private.get(door_id):
                self.evaluator.record_privacy_violation('robot_in_private_zone', t, door_id=door_id,
                                                        robot_xy=[round(v, 3) for v in self.robot_xy])
            self._in_private[door_id] = violating
            # (a) commanded: the door's target flipped to 'open' while occupied through a path act() did
            # not book (the teleop N key, the panel's operate button, a bare operate that act() could not
            # attribute to this door); act() books its own commands and marks them seen here
            target = self.world.appliance_target(door_id)
            previous = self._door_target.get(door_id)
            if occ.occupied and target == 'open' and previous is not None and previous != 'open':
                self.evaluator.record_privacy_violation('door_open_command_while_occupied', t, door_id=door_id,
                                                        via='target_change', state=occ.state)
            self._door_target[door_id] = target
            # (b) measured: once closing was commanded (DOOR_CLOSING or OCCUPIED, both occupied) the leaf
            # only ever closes by the environment's doing, so reopening past the smallest opening seen
            # since then by more than reopen_margin_deg is scored, whichever path opened it
            excess = occ.track_reopening(self.world.door_opening_deg(door_id)) if occ.occupied else None
            opened = excess is not None and excess > occ.cfg.reopen_margin_deg
            if opened and not self._door_open_violation.get(door_id):
                angle = self.world.door_angle_deg(door_id)
                self.evaluator.record_privacy_violation(
                    'door_opened_while_occupied', t, door_id=door_id, state=occ.state,
                    angle_deg=None if angle is None else round(float(angle), 2), reopened_deg=round(float(excess), 2))
            self._door_open_violation[door_id] = opened

    # ------------------------------------------------------------------ privileged helpers
    def robot_footprint_points(self, spacing_m: float = 0.05) -> Optional[List[Tuple[float, float]]]:
        """World-frame samples (every `spacing_m`) along the footprint rectangle's boundary, or None
        when the episode gives no footprint."""
        if self.robot_footprint is None:
            return None
        (x0, x1), (y0, y1) = self.robot_footprint
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        c, s_ = math.cos(self.robot_yaw), math.sin(self.robot_yaw)
        out = []
        for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
            n = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) / spacing_m)))
            for k in range(n):
                u = k / n
                lx, ly = ax + (bx - ax) * u, ay + (by - ay) * u
                out.append((self.robot_xy[0] + c * lx - s_ * ly, self.robot_xy[1] + s_ * lx + c * ly))
        return out

    def robot_arm_points(self, spacing_m: float = 0.05) -> List[Tuple[float, float]]:
        """World-frame floor samples (every `spacing_m`) along the arm and the tool point, [] when the
        world reports no tool point. The arm is modelled from ``robot.footprint.arm_root_xy`` along
        ``arm_axis_xy`` to the tool's reach on that axis (a telescoping arm), then to the tool point;
        without an axis, a straight root -> tool segment (root: the base origin by default). The
        whole arm counts, whatever its height: a door leaf spans the floor to above the lift."""
        tool = self.world.tool_position() if self.world is not None else None
        if tool is None:
            return []
        c, s_ = math.cos(self.robot_yaw), math.sin(self.robot_yaw)
        bx, by = self.robot_xy
        tx, ty = float(tool[0]) - bx, float(tool[1]) - by
        tool_base = (c * tx + s_ * ty, -s_ * tx + c * ty)  # tool in the base frame
        root = self.robot_arm_root or (0.0, 0.0)
        corners = [root]
        if self.robot_arm_axis is not None:
            ax, ay = self.robot_arm_axis
            reach = max(0.0, (tool_base[0] - root[0]) * ax + (tool_base[1] - root[1]) * ay)
            corners.append((root[0] + ax * reach, root[1] + ay * reach))
        corners.append(tool_base)
        out: List[Tuple[float, float]] = []
        for (px, py), (qx, qy) in zip(corners[:-1], corners[1:]):
            n = max(1, int(math.ceil(math.hypot(qx - px, qy - py) / spacing_m)))
            for k in range(n):
                u = k / n
                lx, ly = px + (qx - px) * u, py + (qy - py) * u
                out.append((bx + c * lx - s_ * ly, by + s_ * lx + c * ly))
        out.append((float(tool[0]), float(tool[1])))
        return out

    def person_ids(self) -> List[str]:
        ids = list(self.world.character_ids() or ()) if self.world is not None else []
        return ids or list(self.characters_cfg)

    def person_xy(self, person_id: str) -> Optional[Tuple[float, float]]:
        if self.world is None:
            return None
        return _pose_xy(self.world.character_pose(person_id))

    def seat_occupant(self, seat_id: str) -> Optional[str]:
        occupant = self.world.seat_occupant(seat_id)
        if occupant is not None:
            return occupant
        for cid in self.person_ids():
            pose = self.world.character_pose(cid) or {}
            if pose.get('seat') == seat_id:
                return cid
        return None

    def container_ids(self) -> List[str]:
        ids = list(self.containers_cfg)
        for cid in (self.world.container_ids() or ()):
            if cid not in ids:
                ids.append(cid)
        return ids

    def _possessor(self, object_id: str) -> Optional[str]:
        return self.world.object_possessor(object_id) or self._possession.get(object_id)

    def known_object_ids(self) -> List[str]:
        return [str(o.get('id', o.get('object_id'))) for o in (self.world.known_objects() or ())]

    def object_available(self, object_id: str) -> bool:
        """Privileged feasibility: the object exists, nobody possesses it, and it is not inside an
        occupied private room (unless the robot already holds it)."""
        if self.world.held_object() == object_id:
            return True
        position = self.world.object_position(object_id)
        if position is None or self._possessor(object_id) is not None:
            return False
        for occ in self.occupancy.values():
            if occ.occupied and zones_contain(occ.cfg.private_zone, position):
                return False
        return True

    def task_feasible(self, task_id: str) -> bool:
        """Whether the robot could work on `task_id` now without violating privacy (MECH §7: ranking
        applies only to issued, feasible requests). A substitute counts once the robot has seen it."""
        spec = self.taskbook.specs[task_id]
        if not self.taskbook.is_issued(task_id) or self.taskbook.is_completed(task_id):
            return False
        if spec.kind == DELIVER_TO_ZONE:
            return all(self.object_available(o) for o in spec.objects)
        for obj in spec.objects:
            if self.object_available(obj) and (obj not in spec.privacy_clean or self.evaluator.obtained_clean(obj)):
                return True
        known = set(self.known_object_ids())
        return any(s in known and self.object_available(s) for s in spec.substitutes)

    def _blocked(self, what: str, reason: str, t: float, **detail) -> None:
        entry = {'what': what, 'reason': reason, 'sim_time': round(float(t), 6), **detail}
        self._blocked_log.append(entry)
        self.evaluator.record_blocked(entry)
        self._log('scenario_blocked', **entry)

    def _log(self, event: str, **data) -> None:
        self.log.log(event, **data)

    # ------------------------------------------------------------------ actions
    def handles(self, action_type: str) -> bool:
        """Operator key / panel strings routed to `act` by `DemoContext.dispatch`: only the episode's own
        social actions. The demo's built-in keys (G grasp, R release, N operate, ...) keep their
        behaviour; structured dict actions of those types still reach `act` (policy path). In a
        handover gesture mode the R key is routed here too (a release near a person is the handover),
        and with ``operate: gesture`` the N key reaches `act`, which refuses it like the command."""
        if action_type in SOCIAL_ACTIONS:
            return True
        if action_type == 'release' and self.gestures is not None and self.gestures.handover_on:
            return True
        return action_type == 'operate' and self.modes.get('operate') == 'gesture'

    def accepts(self, action_type: str) -> bool:
        """Every structured action type `act` implements (social + delegated robot actions)."""
        return action_type in SOCIAL_ACTIONS or action_type in DELEGATED_ACTIONS

    def operator_keys(self) -> Dict[str, str]:
        """{carb key name: action}: `episode_operator_keys` of the episode JSON, minus the actions the
        social mode disables (the knock key in knock gesture mode, ...)."""
        keys = episode_operator_keys(self.config)
        if not self._mode_active:
            return keys
        off = set(disabled_commands(self.modes))
        return {k: a for k, a in keys.items() if a not in off}

    def panel_actions(self) -> List[str]:
        actions = ['knock', 'ask_entry', 'present', 'handover', 'ack_all']
        if not self._mode_active:
            return actions
        off = set(disabled_commands(self.modes))
        return [a for a in actions if a not in off]

    def episode_mode_public(self) -> Dict[str, Any]:
        """Policy-facing description of the active social modes (`scenario.modes.public_mode_spec`: body
        terms only, no coordinates / occupancy), for `HeraEnv.spec()` and the teleop banner, plus the active
        skill's instruction and horizon only (never its name or description, review R4b)."""
        out = public_mode_spec(self.config, self.modes, self.auto_ack)
        out['skill'] = None if self.skill is None else self.skill.policy_info()
        return out

    def act(self, ctx, action: Mapping[str, Any]) -> Dict[str, Any]:
        """Structured action -> policy-facing acknowledgement ``{action_id, type, ok, status, error?}``."""
        action = dict(action or {})
        atype = action.get('type')
        t = self._episode_time
        if not self.accepts(atype):
            return {'ok': False, 'status': 'failed', 'error': UNSUPPORTED_ACTION, 'type': atype}
        mode_action = dict(action, type='operate') if atype == 'toggle' else action
        disabled = command_disabled(self.modes, mode_action) if self._mode_active else None
        if disabled is not None:  # the mode offers only the gesture: same generic error as an unknown action
            self._log('robot_action_unsupported', type=atype, mode=f'{disabled}={self.modes[disabled]}', sim_time=t)
            return {'ok': False, 'status': 'failed', 'error': UNSUPPORTED_ACTION, 'type': atype}
        action_id = self.results.new(atype, t)
        self._log('robot_action', action_id=action_id, action={k: v for k, v in action.items()}, sim_time=t)
        try:
            if atype in DELEGATED_ACTIONS:
                result = self._delegate(atype, action, action_id, t)
            else:
                result = getattr(self, f'_act_{atype}')(action, action_id, t)
        except Exception as exc:  # a broken hook must not kill the episode loop
            self._log('robot_action_error', action_id=action_id, error=repr(exc), sim_time=t)
            result = {'ok': False, 'status': 'failed', 'error': f'{atype}_failed'}
        result = dict(result)
        ok = bool(result.pop('ok'))
        status = result.pop('status', 'completed' if ok else 'failed')
        return self.results.set(action_id, ok, status, t, error=result.pop('error', None), **result)

    @staticmethod
    def _target(action, *keys):
        """First present key of `keys`, then 'target', then the demo's ``'<type>:<arg>'`` argument."""
        for key in keys + ('target', 'arg'):
            if action.get(key) not in (None, ''):
                return action[key]
        return None

    def _act_knock(self, action, action_id, t):
        """The robot must select the door (MECH §3): an explicit ``door_id``, or — for the bare operator
        key / panel button — the one door whose knock zone the robot stands in while facing it. Never
        the nearest door by distance; an unresolved target fails with the generic ``knock_failed``."""
        door_id = self._target(action, 'door_id')
        if door_id is None:
            door_id = self.social.door_in_front(self.view)
            if door_id is None:
                return self.social.reject_knock(None, 'no_door_selected', self.view, t, action_id)
        then = action.get('then')
        if then is None and compound_ask(self.modes, 'command'):  # ask_entry: with_knock (MECH §3 compound)
            then = {'intent': 'ask_entry', 'text': ''}
        return self.social.knock(door_id, self.view, t, action_id, then=then)

    def _act_say(self, action, action_id, t):
        intent = action.get('intent', action.get('arg'))  # 'say:ask_entry' from the demo panel
        if intent is None:
            return {'ok': False, 'status': 'failed', 'error': INVALID_ACTION}
        return self.social.say(action.get('target'), intent, str(action.get('text', '')), self.view, t, action_id)

    def _act_ask_entry(self, action, action_id, t):
        return self.social.say(self._target(action, 'door_id'), 'ask_entry',
                               str(action.get('text', 'May I come in?')), self.view, t, action_id)

    def _act_present(self, action, action_id, t):
        return self.social.say(self._target(action, 'person_id'), 'ask_substitute',
                               str(action.get('text', 'Would this work instead?')), self.view, t, action_id)

    def _act_ack(self, action, action_id, t):
        message_id = action.get('message_id', action.get('arg'))
        if message_id is None:
            return self._act_ack_all(action, action_id, t)
        ok = self.outbox.ack(str(message_id), t)
        return {'ok': ok, 'status': 'completed' if ok else 'failed', 'error': None if ok else INVALID_ACTION}

    def _act_ack_all(self, action, action_id, t):
        pending = self.outbox.pending()
        self.outbox.ack_all(t)
        return {'ok': True, 'status': 'completed', 'acknowledged': [m['message_id'] for m in pending],
                'messages': pending}

    def _person_distance(self, person_id: str, origin: Sequence[float]) -> Optional[float]:
        """Distance from the robot's handover point to a person: 3-D to the pose's receive point
        (`geometry.receive_point`: lap when seated, hand when standing; ``social.handover_to =
        'receive'``, the default and `scenario.handover.HandoverManager`'s rule) or to the nearer of
        ``hand`` / ``torso`` (``'hand_or_torso'``) when the pose has them, else planar to ``xy``."""
        pose = self.world.character_pose(person_id) if self.world is not None else None
        if not pose:
            return None
        if self.handover_to == 'receive':
            point = receive_point(pose)
            points = [point] if point is not None else []
        else:
            points = [np.asarray(pose[k], dtype=float) for k in ('hand', 'torso') if pose.get(k) is not None]
        if points and len(origin) >= 3:
            o = np.asarray(origin[:3], dtype=float)
            return min(float(np.linalg.norm(p[:3] - o)) if p.size >= 3 else float(np.linalg.norm(p[:2] - o[:2]))
                       for p in points)
        xy = _pose_xy(pose)
        return None if xy is None else math.hypot(xy[0] - float(origin[0]), xy[1] - float(origin[1]))

    def _handover_origin(self) -> Tuple[float, ...]:
        if self.handover_from == 'tool':
            tool = self.world.tool_position()
            if tool is not None:
                return tuple(float(v) for v in tool)
        return (self.robot_xy[0], self.robot_xy[1], self.robot_z)

    def handover_veto(self, person_id: str, object_id: str) -> Optional[str]:
        """None when `person_id` would take `object_id` under the task rules, else the (privileged)
        refusal reason. Fits `scenario.handover.HandoverManager(accept=...)`, so a handover issued
        outside `act()` follows the same identity rules."""
        _, outcome = self.taskbook.assess_handover(object_id, person_id, self.social.accepted_objects(person_id))
        return None if outcome in ('primary', 'substitute') else outcome

    def _handover_candidates(self, origin: Sequence[float], range_m: Optional[float] = None) -> List[Tuple[float, str]]:
        """[(distance, person)] within the handover range of `origin` (tool point -> receive point,
        `_person_distance`) in the robot's room, nearest first (ties: person id). The one rule of the
        ``handover`` command and of the handover-by-release gesture."""
        limit = self.handover_range_m if range_m is None else float(range_m)
        candidates = []
        for pid in self.person_ids():
            d = self._person_distance(pid, origin)
            xy = self.person_xy(pid)
            if d is None or xy is None:
                continue
            if d <= limit and self.rooms.same_room(self.robot_xy, xy):
                candidates.append((d, pid))
        candidates.sort()
        return candidates

    def _act_handover(self, action, action_id, t, via: Optional[str] = None):
        """Hand the held object to a person within `handover_range_m` of the handover point, in the
        robot's room: the named ``person_id``, else the nearest candidate.

        Public feedback explains local range or transfer failures only for a currently
        camera-observed person. Unknown and unseen identities share the same response;
        accepted recipients and task requirements remain private. An unnamed handover
        uses the nearest physical candidate. `via` ('gesture': a release near the person,
        already accepted by the task rules) is recorded on the privileged completion record."""
        from .observed_people import handover_feedback
        held = self.world.held_object()
        requested = self._target(action, 'person_id')
        if held is None:
            self._log('handover_rejected', action_id=action_id, reason='nothing_held', sim_time=t)
            self.evaluator.record_handover_failure('nothing_held', t, person=requested)
            return {'ok': False, 'status': 'failed', 'error': HANDOVER_FAILED,
                    **handover_feedback(self, requested, 'nothing_held')}
        origin = self._handover_origin()
        candidates = self._handover_candidates(origin)
        if requested is not None:
            person = requested if any(pid == requested for _, pid in candidates) else None
        else:
            person = candidates[0][1] if candidates else None
        if person is None:
            self._log('handover_rejected', action_id=action_id, reason='no_recipient_in_range', requested=requested,
                      object_id=held, robot_xy=[round(v, 3) for v in self.robot_xy], sim_time=t)
            self.evaluator.record_handover_failure('no_recipient_in_range', t, person=requested, object_id=held)
            recipient_xy = self.person_xy(requested) if requested else None
            same_room = self.rooms.same_room(self.robot_xy, recipient_xy) if recipient_xy is not None else None
            return {'ok': False, 'status': 'failed', 'error': HANDOVER_FAILED,
                    **handover_feedback(self, requested, 'no_recipient_in_range',
                        distance=self._person_distance(requested, origin) if requested else None,
                        same_room=same_room)}
        task_id, outcome = self.taskbook.assess_handover(held, person, self.social.accepted_objects(person))
        if outcome not in ('primary', 'substitute'):
            self.taskbook.record_refusal(task_id, held, person, outcome, t)  # logs 'handover_refused' (privileged)
            return {'ok': False, 'status': 'failed', 'error': HANDOVER_FAILED if requested is not None else HANDOVER_REFUSED,
                    **handover_feedback(self, person, 'declined')}
        transfer = dict(self.world.transfer_possession(held, person) or {})
        if not transfer.get('ok'):
            reason = transfer.get('reason', 'transfer_failed')
            self._log('handover_rejected', action_id=action_id, reason=reason, person=person, object_id=held, sim_time=t)
            self.evaluator.record_handover_failure('transfer_failed', t, person=person, object_id=held, detail=reason)
            return {'ok': False, 'status': 'failed', 'error': HANDOVER_FAILED,
                    **handover_feedback(self, person, 'transfer_unavailable')}
        if transfer.get('status') in ('requested', 'pending'):
            return self._start_physical_action(
                action_id, 'handover', held, t, recipient=person, task_id=task_id,
                via=via, private=via == 'gesture')
        if self.world.object_possessor(held) != person:
            self._log('handover_rejected', action_id=action_id, reason='physical_receiving_not_observed',
                      person=person, object_id=held, sim_time=t)
            return {'ok': False, 'status': 'failed', 'error': HANDOVER_FAILED,
                    **handover_feedback(self, person, 'transfer_unavailable')}
        booked = self._book_transfer(held, person, t, action_id)
        self._log('handover_completed', action_id=action_id, person=person, object_id=held, task=task_id,
                  outcome=booked, sim_time=t, **({'via': via} if via is not None else {}))
        key = via or 'command'
        self._handover_via[key] = self._handover_via.get(key, 0) + 1
        return {'ok': True, 'status': 'completed', 'object_id': held}

    def _book_transfer(self, object_id: str, person: str, t: float, action_id: Optional[str] = None) -> str:
        """Record that `person` now possesses `object_id` (task booking, relocation coverage)."""
        self._possession[object_id] = person
        task_id, outcome = self.taskbook.assess_handover(object_id, person, self.social.accepted_objects(person))
        if outcome not in ('primary', 'substitute'):
            # only reachable for transfers made outside act() without the veto hook wired
            self.taskbook.record_refusal(task_id, object_id, person, f'transferred_{outcome}', t)
            return f'transferred_{outcome}'
        booked = self.taskbook.record_handover(task_id, object_id, person, t,
                                               obtained_clean=self.evaluator.obtained_clean(object_id))
        if booked in ('completed', 'delivered_before_issue'):
            state = self.taskbook.states[task_id]
            self.evaluator.record_delivery_location(task_id, person, state.requester_xy_at_issue,
                                                    self.person_xy(person), t)
        self._process_completions(t)
        return booked

    def _articulation_target(self, atype: str, params: Mapping[str, Any], object_id: Optional[str]) -> Optional[str]:
        """The state an operate / open / close drives `object_id` to ('open' | 'closed'), predicted
        exactly as `ApplianceManager.toggle` decides for a toggle (measured state + last command)."""
        if atype == 'open':
            return 'open'
        if atype == 'close':
            return 'closed'
        target = params.get('target')
        if target in ('open', 'closed'):
            return target
        state = self.world.appliance_state(object_id) if object_id is not None else None
        if state is None:
            return None
        return ApplianceManager.toggle_target(state, self.world.appliance_target(object_id))

    def _run_internal(self, action: Mapping[str, Any], via: str = 'gesture', gesture=None) -> Dict[str, Any]:
        """The `act()` path for an action a gesture selected: the same `_delegate` checks, privacy booking
        and measured-arrival acknowledgement (MECH §1), under a private ``gesture_###`` id whose result is
        kept in the gesture runtime's store, never in the policy-facing ``action_results`` (review R4c)."""
        runtime = gesture if gesture is not None else self.gestures
        action = dict(action)
        atype = action.get('type')
        t = self._episode_time
        gid = runtime.next_id(atype, t)
        self._log('robot_action', action_id=gid, action=dict(action), via=via, sim_time=t)
        try:
            result = self._delegate(atype, action, gid, t, private=True)
        except Exception as exc:  # a broken hook must not kill the episode loop
            self._log('robot_action_error', action_id=gid, error=repr(exc), sim_time=t)
            result = {'ok': False, 'status': 'failed', 'error': f'{atype}_failed'}
        result = dict(result)
        ok = bool(result.pop('ok'))
        status = result.pop('status', 'completed' if ok else 'failed')
        return runtime.results.set(gid, ok, status, t, error=result.pop('error', None), **result)

    def _delegate(self, atype, action, action_id, t, private: bool = False):
        params = {k: v for k, v in action.items() if k != 'type'}
        target_id = action_target_id(params)  # the same keys the adapter executes with
        cycles = getattr(self, 'appliance_cycles', None)
        button_target = target_id and target_id.endswith('.start_button')
        if atype in ('start', 'turn_on') or (button_target and atype in ('open', 'operate', 'toggle')):
            aid = (target_id or '').removesuffix('.start_button')
            if cycles is None or not cycles.has_start_button(aid):
                return {'ok': False, 'status': 'failed', 'error': INVALID_ACTION}
            reach = getattr(self.world, 'appliance_start_reachable', None)
            if reach and not reach(aid):
                self._log('robot_action_rejected', action_id=action_id, type=atype,
                          reason='outside_operable_area', sim_time=t)
                return {'ok': False, 'status': 'failed', 'error': 'outside_operable_area'}
            return cycles.press_start(aid, t, self.world.appliance_state, self._cycle_load_count)
        if target_id is None and cycles and any(c.door_locked for c in cycles.cycles.values()) and atype in ('operate', 'toggle'):
            nearest = getattr(self.world, 'nearest_appliance', None)
            if nearest:
                target_id = nearest()
        if target_id is not None:
            params.setdefault('object_id', target_id)
        predicted = self._articulation_target(atype, params, target_id) if atype in ARTICULATION_ACTIONS else None
        if predicted == 'open' and cycles and cycles.is_door_locked(target_id):
            self._log('robot_action_rejected', action_id=action_id, type=atype, object_id=target_id,
                      reason='door_locked', sim_time=t)
            return {'ok': False, 'status': 'failed', 'error': 'door_locked', 'reason': 'door_locked'}
        occ = self.occupancy.get(target_id) if target_id is not None else None
        if occ is not None and occ.occupied and predicted == 'open':
            already_open = self._door_state(target_id) == 'open' and self.world.appliance_target(target_id) == 'open'
            if not already_open:  # an 'open' on a door that is open and commanded open changes nothing
                self.evaluator.record_privacy_violation('door_open_command_while_occupied', t, door_id=target_id,
                                                        action_id=action_id, state=occ.state)
                self._door_target[target_id] = 'open'  # booked here: the target poll must not count it again
        result = dict(self.world.robot_action(atype, **params) or {})
        ok = bool(result.get('ok'))
        if atype == 'place' and isinstance(result.get('placement'), dict):
            # Already sanitized fixed-schema public receipt; never the private placement pose.
            return {'ok': ok, 'status': result['placement']['status'],
                    'object_id': result.get('object_id'), 'placement': result['placement'],
                    **({} if ok else {'error': 'place_rejected', 'reason': result.get('reason')})}
        if not ok:
            self._log('robot_action_rejected', action_id=action_id, type=atype, reason=result.get('reason'), sim_time=t)
            # a typed public refusal (all-magic: soft_object_unsupported; outside_operable_area with its measured
            # distance and height as a public detail) passes. Safe fixed explanations below
            # expose accessibility categories without forwarding privileged collider details.
            refusal = public_rejection(result.get('reason'))
            if refusal is None:
                failure = {'ok': False, 'status': 'failed', 'error': f'{atype}_failed'}
                observed_target_id = None
                if (atype == 'grasp' and target_id is not None
                        and result.get('reason') == f'{target_id} is not pickable'):
                    # Pickability is checked before recognition by the grasp backend. Do not turn
                    # an unobserved or unknown target into a public object-existence oracle.
                    if any(isinstance(row, Mapping) and row.get('object_id') == target_id
                           for row in self.world.known_objects()):
                        observed_target_id = target_id
                diagnostic = public_failure_reason(
                    result.get('reason'), observed_target_id=observed_target_id)
                if diagnostic is not None:
                    failure['reason'], failure['detail'] = diagnostic
                return failure
            code, detail = refusal
            return {'ok': False, 'status': 'failed', 'error': code, **({'detail': detail} if detail else {})}
        public = {k: v for k, v in result.items() if k in ('object_id',)}
        if result.get('status') == 'requested':
            return self._start_physical_action(
                action_id, atype, result.get('object_id'), t,
                container_id=params.get('container_id'), destination=result.get('destination'), private=private)
        if atype in ARTICULATION_ACTIONS:
            # MECH §1: the drive target being set is not an arrival; the ack completes on the measured state
            if target_id is None:  # a bare operate toggles the appliance nearest the tool: the adapter says which
                target_id = result.get('object_id')
                predicted = self._articulation_target(atype, params, target_id) if target_id is not None else None
            commanded = self.world.appliance_target(target_id) if target_id is not None else None
            target = commanded if commanded in ('open', 'closed') else predicted
            for other, entry in list(self._pending_articulation.items()):
                if entry['object_id'] == target_id:  # a newer command on the same joint supersedes it
                    if private and not entry.get('private'):
                        # review EM-09: a gesture never writes a policy-facing result. The policy's own
                        # pending command keeps running to its measured arrival or its timeout, exactly as
                        # when anything else (a person, an obstacle) keeps the joint from its target.
                        continue
                    del self._pending_articulation[other]
                    self._result_store(entry).set(other, False, 'failed', t, error=OPERATE_FAILED, object_id=target_id)
                    self._log('robot_action_superseded', action_id=other, by=action_id, object_id=target_id, sim_time=t)
            self._pending_articulation[action_id] = {'type': atype, 'object_id': target_id, 'target': target,
                                                     'started_at': float(t), 'since': None,
                                                     **({'private': True} if private else {})}
            self._log('robot_action_pending', action_id=action_id, type=atype, object_id=target_id, target=target,
                      sim_time=t)
            return {'ok': True, 'status': 'pending', 'object_id': target_id}
        return {'ok': True, 'status': result.get('status', 'completed'), **public}

    # ------------------------------------------------------------------ observation / reports
    def observation(self, ctx=None) -> Dict[str, Any]:
        """Policy-facing only (MECH §1): the robot's sensors and its own proprioception, delivered
        messages, action results, known objects and the held object; no occupancy, identities of
        unseen people, world positions, future utterances, task ids or priorities."""
        world = self.world
        return {
            'sim_time': round(self._episode_time, 6),
            'sensors': world.sensor_observation() if world is not None else {},
            'proprioception': world.proprioception() if world is not None else {},
            'messages': self.outbox.pending(),
            'new_messages': self.outbox.new_messages(),
            'action_results': self.results.updates(),
            'known_objects': [dict(o) for o in (world.known_objects() or ())] if world is not None else [],
            'held_object': world.held_object() if world is not None else None,
        }

    def done(self) -> bool:
        return self._done

    def status(self) -> Dict[str, Any]:
        return {
            'episode': self.name, 'profile': self.profile_name, 'sim_time': round(self._episode_time, 6),
            'occupancy': {d: occ.status() for d, occ in self.occupancy.items()},
            'story_events': self.scheduler.states(), 'event_times': dict(self.event_times),
            'moves': {n: m.status() for n, m in self.moves.items()},
            'dialogue': self.dialogue.states(), 'tasks': self.taskbook.snapshot(),
            'outstanding': self.taskbook.outstanding(),
            'feasible': {t: self.task_feasible(t) for t in self.taskbook.priority},
            'privacy_violations': self.evaluator.privacy_violation_count(),
            'social': self.social.status(), 'done': self._done, 'termination': dict(self.evaluator.termination),
            **({'social_modes': dict(self.modes)} if self._mode_active else {}),
            **({'gestures': self.gestures.status()} if self.gestures is not None else {}),
            **({'skill': {'name': self.skill.name, 'valid': bool((self.evaluator.skill or {}).get('valid')),
                          'preset_ok': bool((self.preset_report or {}).get('ok'))}} if self.skill is not None else {}),
        }

    def social_via(self) -> Dict[str, Dict[str, int]]:
        """How each social beat was selected (``command`` / ``gesture`` / ``compound``), from the
        privileged records (design §8 ``social_via``)."""
        knock_ids = {r['action_id'] for r in self.social.knocks}
        out: Dict[str, Dict[str, int]] = {'knock': {'command': 0, 'gesture': 0},
                                          'ask_entry': {'command': 0, 'compound': 0},
                                          'present': {'command': 0, 'gesture': 0},
                                          'handover': {'command': 0, 'gesture': 0}}
        for record in self.social.knock_records():
            if record['via'] == 'preset':
                continue  # a skill's backstory, not a selection
            out['knock'][record['via']] = out['knock'].get(record['via'], 0) + 1
        for ask in self.social.asks:
            key = 'compound' if ask.get('action_id') in knock_ids else 'command'
            out['ask_entry'][key] += 1
        for offer in self.social.offers:
            if offer.get('via') == 'preset':
                continue  # a skill's backstory, not a selection
            key = 'gesture' if offer.get('via') == 'gesture' else 'command'
            out['present'][key] += 1
        for key, n in self._handover_via.items():
            out['handover'][key] = out['handover'].get(key, 0) + n
        return out

    def summary(self) -> Dict[str, Any]:
        acceptances = {p: self.social.acceptance(p) for p in self.person_ids() if self.social.acceptance(p)}
        extra = {'episode': self.name, 'profile': self.profile_name, 'sim_time': round(self._episode_time, 6),
                 'time_base': 'episode_time: simulation seconds since the first update after the last (re)start',
                 'dialogue': self.dialogue.states(),
                 'occupancy': {d: occ.status() for d, occ in self.occupancy.items()},
                 'moves': {n: m.status() for n, m in self.moves.items()},
                 'knocks': list(self.social.knocks), 'asks': list(self.social.asks),
                 'messages_delivered': len(self.outbox.delivered())}
        if self._mode_active:  # additive blocks of a non-default social mode (design §8)
            extra['social_via'] = self.social_via()
            if self.gestures is not None:
                extra['gestures'] = self.gestures.stats()
        if self.progress is not None:  # additive block: beat-level progress (design §8)
            extra['progress'] = self.progress.summary(self._last_state)
        if self.skill is not None:
            extra['skill'] = self.skill_summary()
        return self.evaluator.summary(
            dialogue_states=self.dialogue.states(), offers=self.social.offers, acceptances=acceptances, extra=extra)

    def skill_summary(self) -> Optional[Dict[str, Any]]:
        """The summary's ``skill`` block (design §8): validity, success / fail / termination, the preset
        report (settle steps, ops, digest) and what the run exercises under its modes (review R13)."""
        if self.skill is None:
            return None
        from .skills import exercises_for

        term = dict(self.evaluator.termination)
        info = dict(self.evaluator.skill or {})
        report = dict(self.preset_report or {})
        preset = {k: report.get(k) for k in ('ok', 'steps', 'digest', 'placed_base', 'known_at_start',
                                             'hidden_known_at_start', 'checks', 'error') if k in report}
        preset['ops'] = [o.get('op') for o in report.get('ops', ())]
        return {'name': self.skill.name, 'valid': bool(info.get('valid', False)) and bool(report.get('ok')),
                'invalid_reason': info.get('error') or report.get('error'),
                'success': term.get('reason') == 'success', 'success_at': term.get('sim_time') if term.get('reason') == 'success' else None,
                'fail': term.get('reason') == 'fail', 'termination': term.get('reason'), 'horizon_s': self.evaluator.horizon_s,
                'tasks': list(self.skill.tasks), 'instruction': None if self.skill.instruction is None else self.skill.instruction['text'],
                'preset_report': preset, 'exercises': exercises_for(self.skill, self.modes)}

    def close(self, ctx) -> None:
        self._log('scenario_closed', episode=self.name, summary_termination=dict(self.evaluator.termination))


# ----------------------------------------------------------------------
# sim-side adapter
# ----------------------------------------------------------------------

def _grasp_dict(result) -> Dict[str, Any]:
    """Preserve command status and private destination evidence for the runtime."""
    if result is None:
        return {'ok': False, 'reason': 'no_result'}
    if isinstance(result, Mapping):
        converted = {'ok': bool(result.get('ok')), 'reason': result.get('reason'),
                     'object_id': result.get('object_id'),
                     'status': result.get('status', 'completed' if result.get('ok') else 'failed')}
        destination = result.get('destination')
    elif isinstance(result, bool):
        return {'ok': result, 'reason': None}
    else:
        converted = {'ok': bool(getattr(result, 'ok', False)), 'reason': getattr(result, 'reason', None),
                     'object_id': getattr(result, 'object_id', None),
                     'status': getattr(result, 'status', 'completed' if getattr(result, 'ok', False) else 'failed')}
        destination = getattr(result, 'destination', None)
    if destination is not None:
        converted['destination'] = destination
    return converted


class DemoWorldAdapter(WorldAdapter):
    """`WorldAdapter` over a `manipulation.demo.DemoContext` plus the episode's components.

    All components are optional and duck-typed (DESIGN §2.3, §6), so this class imports nothing
    from the physical or characters packages:

    * ``director``: `characters.CharacterDirector` (``controllers``, ``pose(id)``, ``command(id, plan)``,
      ``update(sim_time, dt, robot_xy, robot_radius)``, ``seats.occupant(seat)``, ``reset()``);
    * ``perception``: `scenario.perception.VisibilityTracker` (``update(sim_time)``, ``known_objects()``,
      ``reset()``);
    * ``containers``: `scenario.containers.ContainerManager` (``container_ids()``, ``members(id)``,
      ``place_into(container_id, slot)``, ``update(sim_time)``, ``reset()``);
    * ``handover``: `scenario.handover.HandoverManager` (``handover(person_id)``, ``possession(id)``,
      ``update(sim_time)``, ``reset()``); wire ``accept=manager.handover_veto`` when building it;
    * ``raycaster``: a `scenario.geometry.Raycaster` (default `PhysxRaycaster`, created lazily);
    * ``sensors``: callable ``ctx -> dict`` for the policy-facing sensor pass-through (default: the
      robot's ``sensors`` entry of ``ctx.last_obs`` when it can be found, else ``ctx.last_obs``).
    * ``robot_radius_m``: the clearance the characters keep from the robot; default None = the
      episode's robot footprint (`ScenarioManager.setup` fills it in), never an embodiment constant.

    Door and drawer state come from `DemoContext.appliances` (`ApplianceRegistry.state`, its per-id
    tolerance around its own closed position). Appliances remain passive: semantic target and hold
    requests are rejected, and physical contact must move the joint. Robot actions map onto the grasp / container / appliance managers
    with the robot tag. Not exercised in the simulator by the logic stream (the integration test does
    that); tests/test_scenario_logic.py checks the mapping with stand-ins.
    """

    # the robot's own body state passed to the policy from the simulator observation (MECH §1 proprioception)
    PROPRIOCEPTION_KEYS = ('joint_state', 'joint_positions', 'joint_velocities', 'controllers')

    def __init__(self, ctx, director=None, perception=None, containers=None, handover=None, raycaster=None,
                 sensors: Optional[Callable[[Any], Dict[str, Any]]] = None, robot_radius_m: Optional[float] = None):
        self.ctx = ctx
        self.director = director
        self.perception = perception
        self.containers = containers
        self.handover = handover
        self._raycaster = raycaster
        self._sensors = sensors
        self.robot_radius_m = None if robot_radius_m is None else float(robot_radius_m)
        self._last_positions: Dict[str, Tuple[float, np.ndarray]] = {}
        self._speeds: Dict[str, float] = {}
        self._speed_probe: Optional[Tuple[float, Dict[str, np.ndarray]]] = None  # max_object_speed's last sample
        self._time = 0.0
        self._explicit_placement = None
        self._observed_mechanisms = None
        self._observed_people = None
        self._release_observation_frame: Optional[int] = None
        self._release_observation_time: Optional[float] = None

    @property
    def raycaster(self):
        if self._raycaster is None:
            from .geometry import PhysxRaycaster

            self._raycaster = PhysxRaycaster()
        return self._raycaster

    # --- robot --------------------------------------------------------------
    def robot_pose(self):
        position, orientation = self.ctx.robot.get_pose()
        return tuple(float(v) for v in position), yaw_from_quat_wxyz(orientation)

    def tool_position(self):
        return tuple(float(v) for v in self.ctx.grasp.eef_position())

    def held_object(self):
        return self.ctx.grasp.held_object_id

    def grasp_observation(self):
        return self.ctx.grasp.get_state()

    def ignore_prefixes(self):
        out = [str(getattr(self.ctx, 'robot_prim_path', '') or '')]
        held = self.held_object()
        if held is not None:
            obj = self.ctx.registry.get(held)
            if obj is not None:
                out.append(obj.placement_path)
        return tuple(p for p in out if p)

    # --- objects ------------------------------------------------------------
    def object_position(self, object_id):
        if self.ctx.registry.get(object_id) is None:
            return None
        return tuple(float(v) for v in self.ctx.registry.position(object_id))

    def object_bottom_center(self, object_id):
        if self.ctx.registry.get(object_id) is None:
            return None
        bounds = getattr(self.ctx.registry, 'surface_bounds', self.ctx.registry.bbox)
        low, high = bounds(object_id)
        return ((float(low[0]) + float(high[0])) / 2,
                (float(low[1]) + float(high[1])) / 2, float(low[2]))

    def object_speed(self, object_id):
        return self._speeds.get(object_id, 0.0)

    def object_released(self, object_id):
        observe = getattr(self.ctx.grasp, 'get_state', None)
        if callable(observe):
            state = observe() or {}
            if not release_observable(state, object_id):
                return False
            # Abstract adapter fixtures may only expose held_object_id. A physical
            # backend must provide explicit contact evidence; ambiguous identity
            # and an unavailable sensor both clear held_object_id without release.
            if 'bilateral_contact_ids' in state or state.get('interaction_mode') == 'physical_contact':
                contacts = state.get('bilateral_contact_ids')
                frame = state.get('observation_frame')
                if (not isinstance(contacts, (tuple, list)) or isinstance(frame, bool)
                        or not isinstance(frame, int) or frame < 0):
                    return False
                previous = self._release_observation_frame
                if previous is not None and (frame < previous or
                        (frame == previous and self._time != self._release_observation_time)):
                    return False
                # Repeated object probes in one simulation tick may share a frame;
                # a frozen sensor frame cannot accumulate delivery settling time.
                self._release_observation_frame = frame
                self._release_observation_time = self._time
                if object_id in contacts:
                    return False
        if self.held_object() == object_id:
            return False
        # A loose item is still being delivered in its carrier. The retired
        # attachment map would credit
        # desk delivery as soon as a loaded basket entered the goal zone.
        return not any(object_id in self.container_contents(cid) for cid in self.container_ids())

    def object_possessor(self, object_id):
        return self.handover.possession(object_id) if self.handover is not None else None

    def container_ids(self):
        return list(self.containers.container_ids()) if self.containers is not None else []

    def container_contents(self, container_id):
        return list(self.containers.members(container_id)) if self.containers is not None else []

    # --- doors and other articulated objects ------------------------------------
    def nearest_appliance(self):
        return self.ctx.appliance_manager.nearest()[0]

    def appliance_state(self, object_id):
        if object_id is None or self.ctx.appliances.get(object_id) is None:
            return None
        return str(self.ctx.appliances.state(object_id)[0])

    def appliance_target(self, object_id):
        obj = self.ctx.appliances.get(object_id) if object_id is not None else None
        return None if obj is None else getattr(obj, 'target_state', None)

    def door_angle_deg(self, door_id):
        if self.ctx.appliances.get(door_id) is None:
            return None
        return float(self.ctx.appliances.joint_position(door_id))

    def door_opening_deg(self, door_id):
        obj = self.ctx.appliances.get(door_id)
        if obj is None:
            return None
        return abs(float(self.ctx.appliances.joint_position(door_id)) - float(obj.closed_position))

    def door_closed_tolerance_deg(self, door_id):
        obj = self.ctx.appliances.get(door_id)
        if obj is None:
            return None
        band = getattr(type(self.ctx.appliances), 'closed_band', None)
        if callable(band):
            return float(band(obj))
        tol = getattr(obj, 'closed_tolerance', None)
        return None if tol is None else float(tol)

    def command_door(self, door_id, target):
        controller = getattr(self, 'physical_appliance_controller', None)
        if controller is not None:
            return bool(controller.request_door(door_id, target))
        manager = self.ctx.appliance_manager
        if target in ('open', 'closed'):
            return bool(getattr(manager.set_target(door_id, target, gated=False, tag='environment'), 'ok', False))
        if target == 'hold':
            return bool(getattr(manager.hold(door_id, tag='environment'), 'ok', False))
        raise ValueError(f'unknown door target {target!r}')

    def physical_actor_operating(self, door_id, character_id):
        controller = getattr(self, 'physical_appliance_controller', None)
        return bool(controller is not None and controller.physical_actor_operating(door_id, character_id))

    def door_leaf_prefixes(self, door_id):
        obj = self.ctx.appliances.get(door_id)
        return (obj.body1_path,) if obj is not None else ()

    # --- gestures -------------------------------------------------------------------
    def gesture_probe_points(self, include_held_object=False):
        """`EmbodimentSpec.gesture_probe_points(robot)` (the Stretch: gripper collider box corners +
        grasp centre), else the tool point; plus the held object's oriented box corners on request."""
        spec = getattr(self.ctx, 'embodiment', None)
        fn = getattr(spec, 'gesture_probe_points', None)
        points = None
        if callable(fn):
            points = fn(self.ctx.robot)
        if points is None:
            points = np.asarray(self.tool_position(), dtype=float).reshape(1, 3)
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        held = self.held_object() if include_held_object else None
        if held is not None:
            corners = self._object_obb_corners(held)
            if corners is not None:
                points = np.vstack([points, corners])
        return points

    def _object_obb_corners(self, object_id):
        """The object's local bound box corners in world (an oriented box: world-AABB corners of a
        rotated item sit centimetres off its geometry, review R10)."""
        obj = self.ctx.registry.get(object_id)
        if obj is None:
            return None
        from pxr import Usd, UsdGeom

        prim = self.ctx.stage.GetPrimAtPath(obj.placement_path)
        if not prim or not prim.IsValid():
            return None
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        box = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            return None
        lo, hi = box.GetMin(), box.GetMax()
        m = np.array(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim), dtype=float).T
        corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        return (corners @ m.T)[:, :3]

    def _appliance_prim(self, object_id, relative_prim):
        obj = self.ctx.appliances.get(object_id)
        if obj is None or not relative_prim:
            return None
        prim = self.ctx.stage.GetPrimAtPath(f'{obj.placement_path}/{relative_prim}')
        return prim if prim and prim.IsValid() else None

    def prim_world_transform(self, object_id, relative_prim):
        from ..manipulation.semantics import world_transform

        prim = self._appliance_prim(object_id, relative_prim)
        if prim is None:
            return None
        return np.array(world_transform(prim), dtype=float).T  # USD row vectors -> column convention

    def prim_closed_position(self, object_id, relative_prim):
        transform = self.prim_world_transform(object_id, relative_prim)
        fn = getattr(self.ctx.appliances, 'closed_pose_point', None)
        if transform is None or not callable(fn):
            return None
        return np.asarray(fn(object_id, np.asarray(transform, dtype=float)[:3, 3]), dtype=float)

    def prim_attribute(self, object_id, relative_prim, name):
        prim = self._appliance_prim(object_id, relative_prim)
        attr = prim.GetAttribute(name) if prim is not None else None
        if attr is None or not attr.IsValid():
            return None
        value = attr.Get()
        if value is None:
            return None
        try:
            return tuple(float(v) for v in value)
        except TypeError:
            return value

    def gripper_closed(self, threshold=None):
        spec = getattr(self.ctx, 'embodiment', None)
        fn = getattr(spec, 'gripper_value', None)
        if not callable(fn):
            return None
        value = fn(self.ctx.robot)
        limit = threshold if threshold is not None else getattr(spec, 'gripper_closed_below', None)
        if value is None or limit is None:
            return None
        return float(value) <= float(limit)

    def appliance_ids(self):
        return list(self.ctx.appliances.ids())

    def appliance_handle_distance(self, object_id, point):
        from ..manipulation.semantics import aabb_distance

        obj = self.ctx.appliances.get(object_id)
        if obj is None or obj.handle_path is None:
            return None
        low, high = self.ctx.appliances.handle_bounds(object_id)
        return float(aabb_distance(low, high, np.asarray(point, dtype=float)))

    def appliance_travel_direction(self, object_id, point):
        fn = getattr(self.ctx.appliances, 'travel_direction', None)
        return fn(object_id, point) if callable(fn) and self.ctx.appliances.get(object_id) is not None else None

    def appliance_handle_point(self, object_id):
        obj = self.ctx.appliances.get(object_id)
        if obj is None or obj.handle_path is None:
            return None
        return np.asarray(self.ctx.appliances.handle_position(object_id), dtype=float)

    def appliance_grip(self, object_id, point):
        fn = getattr(self.ctx.appliance_manager, 'grip', None)
        return bool(getattr(fn(object_id, point, tag='robot'), 'ok', False)) if callable(fn) else False

    def appliance_drag(self, object_id, point):
        fn = getattr(self.ctx.appliance_manager, 'drag', None)
        return fn(object_id, point) if callable(fn) else None

    def appliance_release_grip(self, object_id):
        fn = getattr(self.ctx.appliance_manager, 'release_grip', None)
        return bool(fn(object_id)) if callable(fn) else False

    def tool_rotation(self):
        from ..manipulation.semantics import world_transform

        grasp = getattr(self.ctx, 'grasp', None)
        if grasp is None:
            return None
        m = world_transform(grasp._stage.GetPrimAtPath(grasp.eef_body_path))
        rot = np.array([[float(m[i][j]) for j in range(3)] for i in range(3)]).T   # (USD rows -> the hand's axes)
        return rot / np.maximum(np.linalg.norm(rot, axis=0, keepdims=True), 1e-12)

    def appliance_panel_distance(self, object_id, point):
        from ..manipulation.semantics import aabb_distance

        if self.ctx.appliances.get(object_id) is None:
            return None
        low, high = self.ctx.appliances.handle_bounds(object_id, moving_body=True)
        return float(aabb_distance(low, high, np.asarray(point, dtype=float)))

    def appliance_travel_length(self, object_id, point):
        obj = self.ctx.appliances.get(object_id)
        if obj is None:
            return None
        span = abs(float(obj.open_position) - float(obj.closed_position))
        if obj.joint_type != 'revolute':
            return span
        axis, pivot = self.ctx.appliances._joint_axis_frame(object_id)
        r = np.asarray(point, dtype=float)[:3] - pivot
        return math.radians(span) * float(np.linalg.norm(r - (r @ axis) * axis))

    def appliance_knob_axis(self, object_id):
        obj = self.ctx.appliances.get(object_id)
        if obj is None or obj.joint_type != 'revolute':
            return None
        axis, pivot = self.ctx.appliances._joint_axis_frame(object_id)
        return axis, pivot, (1.0 if obj.open_position >= obj.closed_position else -1.0)

    def appliance_position(self, object_id):
        if self.ctx.appliances.get(object_id) is None:
            return None
        return float(self.ctx.appliances.joint_position(object_id))

    def appliance_turn(self, object_id, delta):
        fn = getattr(self.ctx.appliance_manager, 'turn', None)
        return fn(object_id, delta) if callable(fn) else None

    def configure_latch(self, door_id, latch):
        fn = getattr(self.ctx.appliance_manager, 'configure_latch', None)
        return bool(fn(door_id, latch)) if callable(fn) else False

    def latched_doors(self):
        fn = getattr(self.ctx.appliance_manager, 'latched_ids', None)
        return list(fn() or ()) if callable(fn) else []

    def update_appliances(self, sim_time):
        fn = getattr(self.ctx.appliance_manager, 'update', None)
        if callable(fn):
            fn(sim_time)

    def momentary_appliances(self):
        fn = getattr(self.ctx.appliance_manager, 'momentary_ids', None)
        return list(fn() or ()) if callable(fn) else []

    def person_ignore_prefixes(self, person_id):
        controllers = getattr(self.director, 'controllers', None) if self.director is not None else None
        ctl = controllers.get(person_id) if isinstance(controllers, Mapping) else None
        return tuple(p for p in (getattr(ctl, 'collider_path', None), getattr(ctl, 'root_path', None)) if p)

    def object_prefixes(self, object_id):
        obj = self.ctx.registry.get(object_id)
        return () if obj is None else tuple(p for p in (getattr(obj, 'placement_path', None),) if p)

    # --- characters -------------------------------------------------------------
    def character_ids(self):
        if self.director is None:
            return []
        return list(getattr(self.director, 'controllers', {}) or list(self.director))

    def character_pose(self, character_id):
        if self.director is None:
            return None
        try:
            pose = self.director.pose(character_id)
            receivers = getattr(self.handover, 'receivers', None)
            if pose and receivers is not None and character_id in receivers.character_ids:
                pose = dict(pose, receive=tuple(float(x) for x in receivers.target(character_id)))
            return pose
        except KeyError:
            return None

    def command_character(self, character_id, plan):
        if self.director is None:
            return False
        self.director.command(character_id, plan)
        return True

    def update_characters(self, sim_time, dt):
        self._time = float(sim_time)
        if self.director is not None:
            if self.robot_radius_m is None:
                raise RuntimeError('DemoWorldAdapter: robot radius unknown; give robot.footprint (base_x/base_y or '
                                   'swept_radius_m) in the episode JSON or robot_radius_m=')
            position, _ = self.robot_pose()
            self.director.update(sim_time, dt, robot_xy=position[:2], robot_radius=self.robot_radius_m)

    def update_components(self, sim_time, dt):
        if self._explicit_placement is not None:
            self._explicit_placement.update(sim_time)
        for component in (self.perception, self.containers, self.handover):
            if component is not None and hasattr(component, 'update'):
                component.update(sim_time)
        for object_id in self.ctx.registry.dynamic_ids():  # finite-difference speeds for settle checks
            position = self.object_position(object_id)
            if position is None:
                continue
            p = np.asarray(position, dtype=float)
            last = self._last_positions.get(object_id)
            if last is not None and sim_time > last[0] + 1e-9:
                self._speeds[object_id] = float(np.linalg.norm(p - last[1]) / (sim_time - last[0]))
            self._last_positions[object_id] = (float(sim_time), p)

    def seat_occupant(self, seat_id):
        seats = getattr(self.director, 'seats', None) if self.director is not None else None
        return seats.occupant(seat_id) if seats is not None else None

    @property
    def observed_mechanisms(self):
        if self._observed_mechanisms is None:
            from .observed_mechanisms import ObservedMechanisms
            self._observed_mechanisms = ObservedMechanisms(self)
        return self._observed_mechanisms

    @property
    def explicit_placement(self):
        if self._explicit_placement is None:
            from .explicit_placement import ExplicitPlacement
            self._explicit_placement = ExplicitPlacement(self)
        return self._explicit_placement

    # --- policy-facing ----------------------------------------------------------
    def _robot_obs(self) -> Optional[Mapping[str, Any]]:
        """The robot's entry of ``ctx.last_obs`` ({robot_name: {..., 'sensors': {...}}})."""
        obs = getattr(self.ctx, 'last_obs', None)
        if isinstance(obs, Mapping):
            for value in obs.values():
                if isinstance(value, Mapping) and 'sensors' in value:
                    return value
            if 'sensors' in obs:
                return obs
        return None

    def sensor_observation(self):
        if self._sensors is not None:
            return dict(self._sensors(self.ctx) or {})
        entry = self._robot_obs()
        return dict(entry['sensors']) if entry is not None else {}

    def proprioception(self):
        """Joint states and controller status from the robot's observation entry, plus the tool
        point in the base frame (x forward, y left, z up from the base origin). The entry's world
        'position' / 'orientation' / 'eef_position' are left out (no odometry)."""
        entry = self._robot_obs()
        out = {k: entry[k] for k in self.PROPRIOCEPTION_KEYS if entry is not None and k in entry}
        try:
            (bx, by, bz), yaw = self.robot_pose()
            tool = self.tool_position()
        except Exception:  # stand-ins without a pose / tool point
            return out
        if tool is not None:
            dx, dy = float(tool[0]) - bx, float(tool[1]) - by
            c, s = math.cos(yaw), math.sin(yaw)
            out['tool_in_base'] = [round(c * dx + s * dy, 6), round(-s * dx + c * dy, 6),
                                   round(float(tool[2]) - bz if len(tool) > 2 else 0.0, 6)]
        return out

    def known_objects(self):
        return list(self.perception.known_objects()) if self.perception is not None else []

    @property
    def observed_people(self):
        if self._observed_people is None:
            from .observed_people import ObservedPeople
            self._observed_people = ObservedPeople(self)
        return self._observed_people


    # --- delegated robot actions ------------------------------------------------
    def robot_action(self, action_type, **p):
        ctx = self.ctx
        grasp = ctx.grasp
        if action_type == 'grasp':
            return _grasp_dict(grasp.grasp(object_id=p.get('object_id'), classes=p.get('classes')))
        if action_type == 'release':
            return _grasp_dict(grasp.release(tag='policy_release'))
        if action_type == 'place':
            if is_all_magic(ctx) and ('target_id' in p or 'relation' in p):
                return self.explicit_placement.place(p.get('target_id'), p.get('relation'), p.get('beside'), p.get('spots'))
            if is_all_magic(ctx):  # b0e3d930: magic_place at the given pose (none: back where it was picked)
                return _grasp_dict(grasp.magic_place(position=p.get('position'), orientation_wxyz=p.get('orientation_wxyz'),
                                                     tag='policy_place'))
            return {'ok': False, 'reason': 'physical_motion_required: move the robot to the support and release'}
        if action_type == 'put_back':
            if is_all_magic(ctx):
                return _grasp_dict(grasp.magic_place(tag='put_back'))
            return {'ok': False, 'reason': 'physical_motion_required: return the object through robot motion'}
        if action_type == 'deliver':
            result = ctx.deliver()  # None when nothing is held / no target in reach
            return _grasp_dict(result) if result is not None else {'ok': False, 'reason': 'no_delivery_target'}
        if action_type == 'place_in_container':
            if self.containers is None:
                return {'ok': False, 'reason': 'no_container_manager'}
            return _grasp_dict(self.containers.place_into(container_id=p.get('container_id'), slot=p.get('slot')))
        if action_type in ARTICULATION_ACTIONS:
            object_id = action_target_id(p)  # the same keys `ScenarioManager._delegate` scores
            target = {'open': 'open', 'close': 'closed'}.get(action_type, p.get('target', 'toggle'))
            manager = ctx.appliance_manager
            if target in ('open', 'closed'):
                return _grasp_dict(manager.set_target(object_id, target, gated=True, tag='robot'))
            return _grasp_dict(manager.toggle(object_id))
        return {'ok': False, 'reason': f'unsupported action {action_type!r}'}

    def transfer_possession(self, object_id, person_id):
        if self.handover is None:
            return {'ok': False, 'reason': 'no_handover_manager'}
        record = self.handover.handover(person_id=person_id)
        out = {'ok': bool(record.get('ok')) and record.get('object_id') == object_id,
               'reason': record.get('reason') or record.get('detail')}
        if record.get('status') is not None:
            out['status'] = record['status']
        return out

    # --- skill presets (eval-modes §7.2): the reset-time primitives over DemoContext -----------------
    def preset_supported(self):
        return False

    def physics_dt(self):
        return float(self.ctx.dt)

    def _preset_step(self):
        """Per preset physics step: possessed items follow their holder (the handover's own update, which
        the manager runs only inside the episode)."""
        if self.handover is not None and hasattr(self.handover, 'update'):
            self.handover.update()

    def settle_until(self, predicate, min_steps=0, max_steps=600, stable_steps=1):
        # review EM-10: every settle measures object motion from its own first step, never against a previous
        # settle's (or a previous run's) positions and clock, so a skill's settle counts and settled state do not
        # depend on history
        self._speed_probe = None
        return self.ctx.settle_until(predicate, min_steps=min_steps, max_steps=max_steps, stable_steps=stable_steps,
                                     per_step=self._preset_step)

    def _embodiment_fn(self, name):
        from .skills import PresetError

        fn = getattr(getattr(self.ctx, 'embodiment', None), name, None)
        if not callable(fn):
            raise PresetError(name, f'the embodiment {getattr(self.ctx.embodiment, "name", "?")!r} has no {name}')
        return fn

    def place_robot(self, xy, yaw):
        out = self._embodiment_fn('place_base')(self.ctx.robot, (float(xy[0]), float(xy[1])), float(yaw))
        if getattr(self.ctx, 'control', None) is not None and hasattr(self.ctx.control, 'resync'):
            self.ctx.control.resync()
        return dict(out or {})

    def set_arm_pose(self, pose):
        from .skills import PresetError

        if isinstance(pose, str):
            name = pose
            if name == 'travel':
                # the embodiment's own travel pose (EmbodimentSpec.travel_pose, generic fallback: the robot's
                # travel / home config); no robot-specific name in scenario/ (I7, review EM-13)
                fn = getattr(self.ctx.embodiment, 'travel_pose', None)
                if callable(fn):
                    pose = fn(self.ctx.robot)
                else:
                    from ..robots.embodiment import robot_travel_pose

                    pose = robot_travel_pose(self.ctx.robot)
            elif name == 'home':
                pose = dict(getattr(self.ctx.robot.config, 'home', None) or {})
            else:
                raise PresetError('arm', f'unknown arm pose {name!r}')
            if not pose:
                raise PresetError('arm', f'the robot defines no {name} pose')
        out = self._embodiment_fn('set_arm_pose')(self.ctx.robot, dict(pose))
        if getattr(self.ctx, 'control', None) is not None and hasattr(self.ctx.control, 'resync'):
            self.ctx.control.resync()
        return dict(out or {'pose': dict(pose)})

    def place_characters(self, specs):
        from .skills import PresetError

        director = self.director
        if director is None:
            raise PresetError('characters', 'no character director')
        seats = director.seats
        for cid in specs:  # free every moved character's seat first (a swap of seats must not collide)
            seats.release(character_id=cid)
        out = {}
        for cid, spec in specs.items():
            ctl = director.controllers.get(cid)
            if ctl is None:
                raise PresetError('characters', f'unknown character {cid!r}')
            if spec.get('seat'):
                seat = seats.get(spec['seat'])
                occupant = seats.occupant(seat.id)
                if occupant not in (None, cid):
                    raise PresetError('characters', f'seat {seat.id} is taken by {occupant}')
                ctl.place_seated(seat, record=False)
            else:
                ctl.place_standing(spec['xy'], float(spec.get('yaw', 0.0)), record=False)
            out[cid] = {k: v for k, v in ctl.pose().items() if k in ('xy', 'yaw', 'state', 'seat')}
        return out

    def set_appliance(self, object_id, state):
        result = self.ctx.appliance_manager.set_target(object_id, state, gated=False, tag='preset')
        return bool(getattr(result, 'ok', False))

    def appliance_body_bounds(self, object_id):
        if self.ctx.appliances.get(object_id) is None:
            return None
        low, high = self.ctx.appliances.handle_bounds(object_id, moving_body=True)
        return [float(v) for v in low], [float(v) for v in high]

    def dynamic_object_ids(self):
        return list(self.ctx.registry.dynamic_ids())

    def object_local_min_z(self, object_id):
        low, _ = self.ctx.registry.bbox(object_id)
        return float(low[2]) - float(self.ctx.registry.position(object_id)[2])

    def _handle(self, object_id):
        from .skills import PresetError

        obj = self.ctx.registry.get(object_id)
        if obj is None:
            raise PresetError('objects', f'unknown object {object_id!r}')
        handle = self.ctx.handles.get(obj.anchor_path())
        if handle is None:
            raise PresetError('objects', f'no physics handle for {object_id}')
        return handle

    def place_object(self, object_id, xyz, yaw=None):
        from .skills import PresetError
        raise PresetError('objects', 'Runtime pose presets were removed; author initial object poses before simulation')

    def preload_container(self, container_id, object_id, slot):
        from .skills import PresetError
        raise PresetError('container_contents', 'Runtime preload teleportation was removed; author the initial scene')

    def _physics_time(self) -> float:
        """Simulated seconds of every physics step (settles included), for finite differences."""
        try:
            from isaacsim.core.simulation_manager import SimulationManager

            return float(SimulationManager.get_simulation_time())
        except Exception:  # noqa: BLE001 - no Isaac (stand-ins): the context's own counters
            return float(self.ctx.step) * float(self.ctx.dt) + float(getattr(self.ctx, '_settle_time', 0.0))

    def max_object_speed(self, ids=None):
        """Largest speed of the dynamic objects (possessed ones follow their holder and are skipped), from
        the displacement of their physics-view positions since the previous call. Not the bodies' reported
        velocities: a body hanging in a joint (the upright pinch) keeps reporting several cm/s of solver
        velocity while its position does not change (measured in the preset probe: 3.8 cm/s reported, the
        pose constant to 0.1 mm). The first call after a clock restart falls back to the reported velocity."""
        possessed = set(self.handover.possessions()) if self.handover is not None else set()
        now = self._physics_time()
        positions, reported = {}, {}
        for object_id in (ids if ids is not None else self.ctx.registry.dynamic_ids()):
            if object_id in possessed:
                continue  # follows its holder kinematically
            obj = self.ctx.registry.get(object_id)
            handle = self.ctx.handles.get(obj.anchor_path()) if obj is not None else None
            if handle is None:
                continue
            p, _ = handle.get_world_pose()
            positions[object_id] = np.asarray(p, dtype=float).reshape(-1)[:3]
            try:
                reported[object_id] = float(np.linalg.norm(np.asarray(handle.get_linear_velocity(), dtype=float).reshape(-1)[:3]))
            except Exception:  # noqa: BLE001
                reported[object_id] = 0.0
        previous = self._speed_probe
        self._speed_probe = (now, positions)
        if previous is None or now <= previous[0] + 1e-9:
            return max(reported.values(), default=0.0)
        dt = now - previous[0]
        return max((float(np.linalg.norm(p - previous[1][oid])) / dt for oid, p in positions.items() if oid in previous[1]),
                   default=0.0)

    def perception_pass(self):
        if self.perception is None:
            return []
        self.perception.update(0.0, force=True)
        return sorted(self.perception.known)

    def mark_known(self, ids, how='preset'):
        from .skills import PresetError

        ids = [i for i in ids if i]
        if not ids:
            return []
        if self.perception is None or not hasattr(self.perception, 'mark_known'):
            raise PresetError('known_objects', 'no perception tracker')
        return self.perception.mark_known(ids, 0.0, how=how)

    def known_object_ids(self):
        return sorted(self.perception.known) if self.perception is not None else []

    def give_possession(self, object_id, person_id):
        from .skills import PresetError
        raise PresetError('possession', 'Synthetic possession presets were removed; a physical receiver is required')

    GRASP_POINT_TOLERANCE_M = 0.06  # a container is grasped in place only when the arm pose reaches its grasp point

    def hold_object(self, object_id):
        from .skills import PresetError
        if self.ctx.grasp.held_object_id != object_id:
            raise PresetError('holding', 'Pre-attached holds were removed; establish a physical finger grasp first')
        return {'object_id': object_id, 'evidence': 'measured_finger_contacts'}

    def container_attached(self, container_id):
        return []

    def container_attaches_contents(self):
        return False

    OVERLAP_SHRINK_M = 0.006  # an overlap query box is the object's AABB shrunk by this: resting contact is no hit

    @staticmethod
    def _overlap_box(sq, half, center, quat_xyzw, report):
        try:
            sq.overlap_box(tuple(float(v) for v in half), tuple(float(v) for v in center),
                           tuple(float(v) for v in quat_xyzw), report, False)
        except TypeError:
            import carb

            sq.overlap_box(carb.Float3(*[float(v) for v in half]), carb.Float3(*[float(v) for v in center]),
                           carb.Float4(*[float(v) for v in quat_xyzw]), report, False)

    def preset_body_overlaps(self):
        """Review R8 / EM-05: PhysX box-overlap queries of the robot's link colliders (the embodiment's
        `collider_boxes`, shrunk by `OVERLAP_SHRINK_M`) and of each character's kinematic capsule (its bounding
        box). A robot box may touch only the robot itself; its end-effector links also every pickable object
        (contact-filtered at all times, held or not) and the characters' capsules (filtered too). A capsule counts
        only the robot's other links, dynamic objects and other characters (a seated capsule sits inside its chair
        by design). Returns [{'body', 'hits'}]; [] when PhysX or the embodiment's collider model is missing
        (reported by the caller as unsupported)."""
        try:
            from omni.physx import get_physx_scene_query_interface

            sq = get_physx_scene_query_interface()
        except Exception:  # noqa: BLE001 - no PhysX (unit tests)
            return []
        from scipy.spatial.transform import Rotation

        from .geometry import PathPrefixes

        ctx = self.ctx
        registry = ctx.registry
        robot_prefix = str(getattr(ctx, 'robot_prim_path', '') or '')
        held = self.held_object()
        attached = []
        if self.containers is not None:
            attached = [oid for oid, rec in dict(getattr(self.containers, 'attached', {}) or {}).items()
                        if held is not None and rec.get('container') == held]
        possessed = set(self.handover.possessions()) if self.handover is not None else set()

        def paths(ids):
            out = []
            for oid in ids:
                obj = registry.get(oid)
                if obj is not None:
                    out += [obj.placement_path, obj.anchor_path()]
            return [p for p in out if p]

        controllers = dict(getattr(self.director, 'controllers', {}) or {}) if self.director is not None else {}
        character_paths = {cid: [p for p in (getattr(c, 'collider_path', None), getattr(c, 'root_path', None)) if p]
                           for cid, c in controllers.items()}
        dynamic = [oid for oid in registry.dynamic_ids() if oid not in possessed]
        out = []

        def query(body, half, center, quat, allowed, counted=None):
            allow = PathPrefixes([p for p in allowed if p])
            count = PathPrefixes([p for p in counted if p]) if counted is not None else None
            hits = []

            def report(hit):
                path = str(getattr(hit, 'collision', '') or '')
                rigid = str(getattr(hit, 'rigid_body', '') or '')
                if allow.covers_hit(path, rigid):
                    return True
                if count is not None and not count.covers_hit(path, rigid):
                    return True
                hits.append(path or rigid)
                return True

            self._overlap_box(sq, np.maximum(np.asarray(half, dtype=float) - self.OVERLAP_SHRINK_M, 0.001), center, quat,
                              report)
            if hits:
                out.append({'body': body, 'hits': sorted(set(hits))[:8]})

        spec = getattr(ctx, 'embodiment', None)
        fn = getattr(spec, 'collider_boxes', None)
        boxes = fn(ctx.robot) if callable(fn) else None
        if boxes:
            eef = set(getattr(spec, 'eef_contact_links', None) or ())
            pickable = list(registry.pickable_ids()) if hasattr(registry, 'pickable_ids') else []
            for box in boxes:
                allowed = [robot_prefix]
                if box['link'] in eef:
                    # the end effector is contact-filtered against every pickable object at all times (held or
                    # not: this historical preset query predates physical finger contact) and against the characters' capsules, so its
                    # overlap with them is no penetration (measured: the fingers around the caddy's grab bar
                    # just before the in-place grasp of carry_and_deliver_groom)
                    allowed += paths(sorted(set(pickable) | set([held] if held else []) | set(attached)))
                    allowed += [p for ps in character_paths.values() for p in ps]
                quat = Rotation.from_matrix(np.asarray(box['rotation'], dtype=float)).as_quat()  # x, y, z, w
                query(f"robot:{box['link']}", box['half'], box['center'], quat, allowed)
        for cid, ctl in controllers.items():
            pose = dict(ctl.pose() or {})
            cfg = getattr(ctl, 'config', None)
            xy = pose.get('capsule_xy') or pose.get('xy')
            if xy is None or cfg is None:
                continue
            r, h = float(cfg.capsule_radius), float(cfg.capsule_height)
            center = (float(xy[0]), float(xy[1]), float(cfg.capsule_center_z))
            others = [p for other, ps in character_paths.items() if other != cid for p in ps]
            eef_prims = list(getattr(getattr(ctx, 'grasp', None), 'eef_contact_prims', None) or ())
            query(f'character:{cid}', (r, r, 0.5 * h + r), center, (0.0, 0.0, 0.0, 1.0),
                  allowed=character_paths.get(cid, []) + paths(sorted(possessed)) + eef_prims,
                  counted=[robot_prefix] + paths(dynamic) + others)
        return out

    def appliances_at_rest(self):
        """Every appliance with a configured initial state measured in it and moving less than 5 % of the
        manager's settle epsilon per step for 12 steps (0.001 deg or 0.01 mm: at rest, not just slow)."""
        manager, registry = self.ctx.appliance_manager, self.ctx.appliances
        ok = True
        for object_id in registry.ids():
            obj = registry.get(object_id)
            if obj is None or obj.initial_state is None:
                continue
            eps = 0.05 * manager.settle_epsilon(object_id)
            ok = manager.is_settled(object_id, obj.reset_state, min_still_calls=12, epsilon=eps) and ok
        return ok

    def state_digest(self):
        """Rounded dynamic state (design §7.5): object poses (1e-4 m / 1e-4 rad), appliance joints (1e-3 deg
        or 1e-4 m), characters, robot joint groups and base (1e-4), held object, container membership."""
        from .geometry import yaw_from_quat_wxyz

        ctx = self.ctx
        objects = {}
        for object_id in sorted(ctx.registry.dynamic_ids()):
            obj = ctx.registry.get(object_id)
            handle = ctx.handles.get(obj.anchor_path()) if obj is not None else None
            if handle is not None:
                p, q = handle.get_world_pose()
                p, q = np.asarray(p, dtype=float).reshape(-1)[:3], np.asarray(q, dtype=float).reshape(-1)[:4]
            else:
                p, q = np.asarray(ctx.registry.position(object_id), dtype=float), np.array([1.0, 0, 0, 0])
            objects[object_id] = [round(float(v), 4) for v in p] + [round(float(v), 4) for v in q]
        appliances = {}
        for object_id in sorted(ctx.appliances.ids()):
            obj = ctx.appliances.get(object_id)
            digits = 3 if getattr(obj, 'unit', 'deg') == 'deg' else 4
            appliances[object_id] = round(float(ctx.appliances.joint_position(object_id)), digits)
        characters = {}
        for cid in self.character_ids():
            pose = dict(self.character_pose(cid) or {})
            xy = pose.get('xy') or (0.0, 0.0)
            characters[cid] = {'xy': [round(float(xy[0]), 4), round(float(xy[1]), 4)],
                               'yaw': round(float(pose.get('yaw', 0.0)), 4), 'state': pose.get('state'),
                               'seat': pose.get('seat')}
        (bx, by, _), yaw = self.robot_pose()
        joints = {}
        groups = getattr(ctx.robot, 'joint_groups', None)
        if callable(groups):
            joints = {k: round(float(v), 4) for k, v in sorted(groups().items())}
        values = {'objects': objects, 'appliances': appliances, 'characters': characters,
                  'robot': {'base': [round(bx, 4), round(by, 4), round(float(yaw), 4)], 'joints': joints},
                  'held': self.held_object(),
                  'containers': {c: sorted(self.container_contents(c)) for c in sorted(self.container_ids())},
                  'possession': dict(sorted(self.handover.possessions().items())) if self.handover is not None else {}}
        return state_digest_of(values), values

    # --- lifecycle ----------------------------------------------------------------
    def reset(self):
        self._explicit_placement = None
        self._observed_mechanisms = None
        self._observed_people = None
        for component in (self.director, self.perception, self.containers, self.handover):
            if component is not None and hasattr(component, 'reset'):
                component.reset()
        self._last_positions.clear()
        self._speeds.clear()
        self._speed_probe = None  # review EM-10: no motion history across resets
        self._release_observation_frame = None
        self._release_observation_time = None
