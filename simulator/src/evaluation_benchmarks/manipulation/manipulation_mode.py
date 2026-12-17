"""Manipulation modes of the evaluation runtime (simulator-free; safe to import anywhere).

HERA's original assisted manipulation (revision `SOURCE_REVISION`) now uses the arm's operable area
(`operable_area`) in place of the original 0.15 m tool-point radius. A command takes effect when its
target is recognised and within reach from where the robot stands, with no arm positioning.
`manipulation.all_magic` holds the runtime pieces:

* grasp: the original `legacy_joint_grasp.GraspManager.magic_grasp` (the camera recognition gate and the
  object's bounding box in the operable area; the object is attached to the hand on a fixed joint and snapped
  to the carry pose, upright objects pinched at the rim and carried level);
* release: ``magic_release``; place / put_back: ``magic_place`` (the set-down spot in the operable area);
* deliver ("V"): ``magic_place`` on the nearest applicable delivery target, its spot in the operable area, with its
  ``drop_m``;
* place_in_container: the original slot placement through ``magic_place`` (the slot in the operable area);
* operate / open / close: the original one-action `ApplianceManager` (`legacy_articulation`), the handle or
  moving panel in the operable area (`all_magic.OperableAreaApplianceManager`);
* handover: the original 'follow' possession transfer (`scenario.handover.AllMagicHandoverManager`);
* the social commands are unchanged.

Soft (deformable) objects did not exist in the original: its pillows and towel were rigid props. In this
mode they load as those original rigid props (`all_magic_props`: the library roots the base release later
converted to PhysX deformables, kept byte for byte, swapped in a run scene over the unchanged case scene), so they
are grasped, placed and delivered like any other object. A soft object without such an original has no answer
here: a grasp of one fails with the public typed error `SOFT_OBJECT_UNSUPPORTED`. A target outside the operable
area fails with the public typed error `OUTSIDE_OPERABLE_AREA`. Some object/handle refusals report
measured distance and height; target-placement refusals can disclose limits only.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .operable_area import OUTSIDE_OPERABLE_AREA, public_spec as operable_area_spec

ALL_MAGIC = 'all_magic'
MANIPULATION_MODES = (ALL_MAGIC,)

#: spec()['manipulation']['protocol'] of an all-magic server
PROTOCOL = 'hera.all-magic/v1'
#: what `held_object` means in all-magic mode: the magic joint, not measured finger contact
HOLDING_BASIS = 'legacy_magic_joint'
INTERACTION_MODE = 'all_magic_joint'
#: the last HERA revision with the original all-magic manipulation
SOURCE_REVISION = 'b0e3d930a95b72336255c4c37074da268d3c4fe8'
#: the original world joint of the held object (under /World/env_<id>/)
JOINT_NAME = 'magic_grasp_joint'
#: the original grasp / place / operate radius (demo ``--threshold``): still the original managers' construction
#: parameter (and in their logs), but not a gate in all-magic mode, where the operable area replaces it
DEFAULT_GATE_M = 0.15

#: Public, typed refusal codes that `ScenarioManager._delegate` passes to the policy unchanged
#: (every other refusal stays the generic ``<type>_failed``). A reason is the code, or ``'<code>: <detail>'``
#: with a public detail (`public_rejection`).
SOFT_OBJECT_UNSUPPORTED = 'soft_object_unsupported'
PUBLIC_REJECTIONS = frozenset({SOFT_OBJECT_UNSUPPORTED, OUTSIDE_OPERABLE_AREA})

#: b0e3d930 `scenario.containers.RECOMMENDED_CARRY_OVERRIDES`: a loaded container rides a rigid joint
RECOMMENDED_CARRY_OVERRIDES = {'container': {'pinch_torque_factor': 0.0}}
#: b0e3d930 `episodes.blueprint_case`: the grasp options of a case whose JSON gives none
DEFAULT_GRASP_OPTIONS = {'upright_attach': 'attach'}

_AREA = "in the arm's operable area (spec manipulation.reach) of where the robot stands"

#: Magic Grasp command descriptions use the
#: operable area for the original grasp radius (the ids and structured actions are `vla.adapters.COMMANDS`, unchanged).
COMMAND_DESCRIPTIONS = {
    'grasp': f'magic grasp of the nearest seen pickable object {_AREA}',
    'release': 'let go of the held object where it is',
    'place': 'place the held object on/in/near an observed target_id; bounded geometry/motion settling',
    'deliver': f'set the held object down on the nearest delivery target, if it is {_AREA}',
    'operate': f'open / close the articulated object (door, drawer) whose handle is {_AREA}',
    'handover': 'hand the held object to the person in reach',
}

#: Structured command types an all-magic server executes, with their optional parameters (published
#: in spec()['manipulation']['commands']). Strategy-neutral like the command enum (MECH §3).
STRUCTURED_COMMANDS: List[Dict[str, Any]] = [
    {'type': 'grasp', 'parameters': {'object_id': 'a recognised object; omitted: the recognised pickable object '
                                                  'nearest the arm base'},
     'description': 'magic grasp of a recognised object whose bounding box is '
                    f'{_AREA}; checks direct access, or a bounded workspace approach with a clear carry endpoint; '
                    'attaches the object without executing an arm trajectory'},
    {'type': 'release', 'parameters': {}, 'description': 'let go of the held object where it is'},
    {'type': 'place', 'parameters': {'target_id': 'required observed placement_targets ID',
                                    'relation': 'required on | in | near'},
     'description': 'assisted explicit placement; refuses before release when the selected relation has no supported reachable pose; no navigation'},
    {'type': 'put_back', 'parameters': {},
     'description': f'set the held object down back where it was picked, if that spot is {_AREA}'},
    {'type': 'deliver', 'parameters': {},
     'description': f'set the held object down on the delivery target nearest the held object, if its spot is {_AREA}'},
    {'type': 'place_in_container', 'parameters': {'container_id': 'a recognised container; omitted: the nearest',
                                                  'slot': 'optional slot name'},
     'description': f'set the held object down in a free slot of the container, if the slot is {_AREA}'},
    {'type': 'operate', 'parameters': {'object_id': "optional appliance id (an earlier operate result's object_id); "
                                                    'omitted: the one whose handle is nearest the arm base',
                                       'target': "optional 'open' | 'closed' (needs object_id); omitted: toggle"},
     'description': 'open or close a door, drawer, button or knob in one action; its handle or moving panel must be '
                    f'{_AREA}, wherever the hand is'},
    {'type': 'open', 'parameters': {'object_id': 'appliance id'}, 'description': 'operate to open'},
    {'type': 'close', 'parameters': {'object_id': 'appliance id'}, 'description': 'operate to close'},
    {'type': 'handover', 'parameters': {'person_id': 'optional; omitted: the person in reach'},
     'description': 'hand the held object to the person in reach'},
    {'type': 'knock', 'parameters': {'door_id': 'optional; omitted: the door in front'},
     'description': 'knock on the door the robot stands in front of'},
    {'type': 'say', 'parameters': {'intent': 'required, e.g. ask_entry', 'text': 'utterance', 'target': 'optional'},
     'description': 'speak (ask_entry: ask to enter)'},
    {'type': 'present', 'parameters': {'person_id': 'optional'},
     'description': 'present the held object to the person in front'},
    {'type': 'ack', 'parameters': {'message_id': 'a delivered message'}, 'description': 'mark one message read'},
    {'type': 'ack_all', 'parameters': {}, 'description': 'mark every pending message read (never scored)'},
]


def check_mode(mode: Optional[str]) -> str:
    """`mode` validated (None = all_magic)."""
    value = ALL_MAGIC if mode is None else str(mode)
    if value not in MANIPULATION_MODES:
        raise ValueError(f'manipulation_mode must be one of {MANIPULATION_MODES}, got {mode!r}')
    return value


def is_all_magic(ctx: Any) -> bool:
    """True for a `DemoContext` (or anything carrying ``manipulation_mode``) in all-magic mode."""
    return getattr(ctx, 'manipulation_mode', None) == ALL_MAGIC


def public_rejection(reason: Any) -> Optional[Tuple[str, Optional[str]]]:
    """(typed code, public detail or None) of a refusal reason the policy may see (`PUBLIC_REJECTIONS`: the code
    itself or ``'<code>: <detail>'``), else None (the refusal stays the generic ``<type>_failed``)."""
    if not isinstance(reason, str):
        return None
    code, _, detail = reason.partition(': ')
    if code not in PUBLIC_REJECTIONS:
        return None
    return code, detail.strip() or None


def public_failure_reason(reason: Any, *, observed_target_id: Optional[str] = None) -> Optional[Tuple[str, str]]:
    """Safe failure category and fixed explanation, never privileged geometry or object identities.

    Read only this command's returned reason. Access gates wrap their category as
    "<object> not accessible: <category>"; the object prefix is deliberately discarded.
    Unknown strings are not forwarded to the policy. A non-pickable refusal is disclosed
    only for the explicitly selected grasp target already admitted by public perception.
    The caller must establish that admission; matching an arbitrary backend prefix is unsafe.
    """
    if not isinstance(reason, str):
        return None
    if observed_target_id is not None and reason == f'{observed_target_id} is not pickable':
        return 'not_pickable', 'This observed object cannot be picked up.'
    code = reason.rpartition(' not accessible: ')[2] if ' not accessible: ' in reason else reason
    explanations = {
        'obstructed': 'The gripper approach or path to the object is blocked by a collider.',
        'not_observed': 'The object has not yet been recognized by the robot cameras.',
    }
    detail = explanations.get(code)
    return (code, detail) if detail is not None else None


def demo_args(mode: Optional[str]) -> List[str]:
    """`manipulation.demo` CLI arguments for `mode`."""
    return ['--manipulation-mode', check_mode(mode)]


def merged_carry_overrides(cfg: Mapping[str, Any]) -> Dict[str, dict]:
    """b0e3d930 `episodes.blueprint_case.merged_carry_overrides`: `RECOMMENDED_CARRY_OVERRIDES` with the
    episode's ``carry_overrides`` merged per class / id: an episode giving the container its grasp anchor
    keeps the rigid loaded-container hold (a whole-entry replace dropped it, and H01's loaded caddy hung on
    the pinch rated for the empty caddy)."""
    own = dict(cfg.get('carry_overrides') or {})
    keys = list(RECOMMENDED_CARRY_OVERRIDES) + [k for k in own if k not in RECOMMENDED_CARRY_OVERRIDES]
    return {k: {**dict(RECOMMENDED_CARRY_OVERRIDES.get(k) or {}), **dict(own.get(k) or {})} for k in keys}


def original_grasp_options(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """b0e3d930 `episodes.blueprint_case`: the JSON's ``grasp_options``, else ``{'upright_attach': 'attach'}``."""
    return dict(cfg.get('grasp_options') or DEFAULT_GRASP_OPTIONS)


def contract(*, bound: bool) -> Dict[str, Any]:
    """spec()['manipulation'] of an all-magic server (policy-facing: no object poses or identities)."""
    from ..scenario.explicit_placement import contract as placement_contract
    return {
        'placement': placement_contract(),
        'protocol': PROTOCOL, 'mode': ALL_MAGIC, 'all_magic': True, 'runtime_bound': bool(bound),
        'holding_basis': HOLDING_BASIS, 'contact_source': 'native_bilateral_sensor',
        'held_object': 'the object attached by the last successful grasp; released by release, place, deliver, '
                       'place_in_container or handover',
        'gripper_contact': 'physical finger sensing only; it is not the hold in this mode',
        'reach': operable_area_spec(),
        'soft_objects': ('loaded as the original rigid props where HERA had them, then grasped like any other object; '
                         f'a grasp of any other soft (deformable) object fails with error {SOFT_OBJECT_UNSUPPORTED}'),
        'refusals': {OUTSIDE_OPERABLE_AREA: 'the target is outside the operable area; some object or handle refusals '
                                            'include measured distance and height. Target-placement refusals may '
                                            'report only the limits; do not assume the selected target, its position '
                                            'or measured distance is disclosed',
                     SOFT_OBJECT_UNSUPPORTED: 'a soft object without an original rigid prop'},
        'commands': copy.deepcopy(STRUCTURED_COMMANDS),
    }
