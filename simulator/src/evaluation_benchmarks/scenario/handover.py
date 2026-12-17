"""Recipient eligibility and possession for physical and all-magic handovers.

Both managers check reach, facing, visibility, identity and episode rules before
releasing anything. Their privileged records keep the reason for each refusal.
Only the generic failure from `public_result` may be shown to a policy.

`HandoverManager` waits for sustained contact with a receiving palm.
`AllMagicHandoverManager` transfers possession when the magic joint is released.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..manipulation import legacy_joint_grasp
from ..manipulation.grasp import GraspResult
from .geometry import receive_point

HANDOVER_MODES = ('physical',)
MAGIC_HANDOVER_MODES = ('follow', 'hidden')
PARK_OFFSET = (0.0, 0.0, -50.0)
MEASURE_TO = ('receive', 'hand_or_torso')
#: Handover range (m, tool point -> receive point) when the episode JSON gives no
#: ``social.handover_range_m``: the kujiale_0228 value, calibrated so the robot must bring the item
#: to the person (the KID_dining pose puts the tool within 0.5 m of her lap and beyond 0.65 m of P1's).
DEFAULT_HANDOVER_RANGE_M = 0.6

# Only history and the event log retain these reasons. The detail field refines REFUSED.
NO_OBJECT = 'no_object_held'
NO_RECIPIENT = 'no_recipient_in_range'
OUT_OF_RANGE = 'recipient_out_of_range'
REFUSED = 'handover_refused'
#: The one policy-facing failure code (`public_result`).
HANDOVER_FAILED = 'handover_failed'
UNSUPPORTED_PHYSICAL_RECEIVER = 'unsupported_physical_receiver'


def handover_range(social_cfg=None, default: float = DEFAULT_HANDOVER_RANGE_M) -> float:
    """The episode's handover range: ``social.handover_range_m`` when given, else the default."""
    value = dict(social_cfg or {}).get('handover_range_m')
    value = float(default) if value is None else float(value)
    if not math.isfinite(value) or not value > 0:
        raise ValueError(f'social.handover_range_m must be finite and > 0, got {value!r}')
    return float(value)


def public_result(record: Optional[dict]) -> dict:
    """Policy-facing view of a `HandoverManager.handover` record: ``{'ok': True, 'status':
    'requested' | 'completed', 'object_id'}`` or ``{'ok': False, 'status': 'failed', 'error': HANDOVER_FAILED}``
    for every failure (nothing held, nobody or not the named person in reach, refused, vetoed), so
    naming a person reveals nothing about where they are."""
    if record and record.get('ok'):
        return {'ok': True, 'status': record.get('status', 'completed'), 'object_id': record.get('object_id')}
    return {'ok': False, 'status': 'failed', 'error': HANDOVER_FAILED}


def _xyz(value, default_z: float) -> Optional[np.ndarray]:
    if value is None:
        return None
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size == 2:
        return np.array([arr[0], arr[1], default_z])
    return arr[:3]


class _Handover(ABC):
    """Eligibility checks and bookkeeping shared by both handover mechanisms.

    `registry` / `grasp`: the episode's `ObjectRegistry` / `GraspManager`; `provider`:
    ``character_id -> pose dict``; `character_ids`: who can receive. `range_m` bounds the 3-D
    distance from the tool point to the person's receive point (`measure_to='receive'`), or to
    the nearer of hand and torso (`measure_to='hand_or_torso'`).
    `require_facing` adds a check that the person faces the tool within `facing_tolerance_deg`.
    `visible(character_id) -> bool` (optional) a visibility requirement; `accept(character_id,
    object_id) -> None | reason` (optional) an episode veto. `seat_provider() -> {seat_id: {'xy',
    'occupant'}}` (optional) lets a refused handover near an empty seat be recorded as
    'abandoned_seat'. `clock()` gives the simulation time for records.
    """

    modes: tuple[str, ...]
    receivers = None

    def __init__(self, stage, registry, grasp, provider, character_ids, range_m, mode, event_log,
                 expected_recipients, wrong_recipient, require_facing, facing_tolerance_deg, visible,
                 accept, seat_provider, seat_radius_m, clock, measure_to):
        if mode not in self.modes:
            raise ValueError(f'mode must be one of {self.modes}, got {mode!r}')
        if measure_to not in MEASURE_TO:
            raise ValueError(f'measure_to must be one of {MEASURE_TO}, got {measure_to!r}')
        self.measure_to = measure_to
        if wrong_recipient not in ('refuse', 'accept'):
            raise ValueError("wrong_recipient must be 'refuse' or 'accept'")
        self._stage = stage
        self.registry = registry
        self.grasp = grasp
        self.provider = provider
        self.character_ids = list(character_ids)
        self.range_m = handover_range({'handover_range_m': range_m})
        self.mode = mode
        self.event_log = event_log
        self.expected_recipients = dict(expected_recipients or {})
        self.wrong_recipient = wrong_recipient
        self.require_facing = bool(require_facing)
        self.facing_tolerance_deg = float(facing_tolerance_deg)
        self.visible = visible
        self.accept = accept
        self.seat_provider = seat_provider
        self.seat_radius_m = float(seat_radius_m)
        self.clock = clock
        self._time = 0.0
        self.possessed: Dict[str, dict] = {}
        self.history: List[dict] = []  # privileged: every handover attempt

    # ------------------------------------------------------------------
    # queries
    # ------------------------------------------------------------------

    def _now(self) -> float:
        return float(self.clock()) if self.clock is not None else self._time

    def possession(self, object_id: str) -> Optional[str]:
        record = self.possessed.get(object_id)
        return record['recipient'] if record else None

    def possessions(self) -> Dict[str, str]:
        return {k: v['recipient'] for k, v in self.possessed.items()}

    def reference_points(self, pose: dict) -> Dict[str, np.ndarray]:
        """Hand / torso / hold / receive points of a pose dict (with fallbacks)."""
        torso = _xyz(pose.get('torso'), 1.0)
        if torso is None:
            torso = _xyz(pose.get('xy'), 1.0)
        hand = _xyz(pose.get('hand'), float(torso[2]) if torso is not None else 1.0)
        if hand is None:
            hand = torso
        hold = hand
        if pose.get('state') == 'seated' and pose.get('lap') is not None:
            hold = _xyz(pose.get('lap'), float(hand[2]) if hand is not None else 1.0)
        receive = receive_point(pose)
        receive = hold if receive is None else _xyz(receive, float(hold[2]) if hold is not None else 1.0)
        return {'hand': hand, 'torso': torso, 'hold': hold, 'receive': receive}

    def candidates(self, tool) -> List[dict]:
        """Every character with its current distance to `tool` (nearest first)."""
        tool = np.asarray(tool, dtype=float)
        out = []
        for character_id in self.character_ids:
            pose = self.provider(character_id)
            if not pose:
                continue
            points = self.reference_points(pose)
            if self.receivers is not None and character_id in self.receivers.character_ids:
                points['receive'] = np.asarray(self.receivers.target(character_id), dtype=float)
            keys = ('receive',) if self.measure_to == 'receive' else ('hand', 'torso')
            distances = [float(np.linalg.norm(points[k] - tool)) for k in keys if points[k] is not None]
            if not distances:
                continue
            out.append({'character_id': character_id, 'distance': min(distances), 'pose': pose, 'points': points})
        return sorted(out, key=lambda c: (c['distance'], c['character_id']))

    def _facing_ok(self, candidate: dict, tool) -> bool:
        if not self.require_facing:
            return True
        pose = candidate['pose']
        xy = _xyz(pose.get('xy'), 0.0) if pose.get('xy') is not None else candidate['points']['torso']
        if xy is None:
            return False
        bearing = math.atan2(float(tool[1]) - xy[1], float(tool[0]) - xy[0])
        error = abs(math.atan2(math.sin(bearing - float(pose.get('yaw', 0.0))), math.cos(bearing - float(pose.get('yaw', 0.0)))))
        return math.degrees(error) <= self.facing_tolerance_deg

    def _abandoned_seat(self, tool) -> Optional[dict]:
        if self.seat_provider is None:
            return None
        best = None
        for seat_id, seat in (self.seat_provider() or {}).items():
            xy = seat.get('xy')
            if xy is None or seat.get('occupant'):
                continue
            d = float(math.hypot(float(tool[0]) - float(xy[0]), float(tool[1]) - float(xy[1])))
            if d <= self.seat_radius_m and (best is None or d < best['distance']):
                best = {'seat': seat_id, 'distance': round(d, 3), 'last_occupant': seat.get('last_occupant')}
        return best

    # ------------------------------------------------------------------
    # the action
    # ------------------------------------------------------------------

    def _record(self, ok: bool, reason: Optional[str], **data) -> dict:
        record = {'ok': ok, 'reason': reason, 'sim_time_s': round(self._now(), 4), **data}
        self.history.append(record)
        if self.event_log is not None:
            self.event_log.log('handover', **record)
        return record

    def handover(self, person_id: Optional[str] = None, tag: str = 'handover') -> dict:
        """Check the named or nearest recipient and return a private record."""
        held = self.grasp.held_object_id if self.grasp is not None else None
        if held is None:
            return self._record(False, NO_OBJECT, object_id=None, recipient=None, requested=person_id)
        tool = np.asarray(self.grasp.eef_position(), dtype=float)
        candidates = self.candidates(tool)
        in_range = [c for c in candidates if c['distance'] <= self.range_m]
        nearest = {c['character_id']: round(c['distance'], 3) for c in candidates}
        if person_id is not None:
            chosen = next((c for c in in_range if c['character_id'] == person_id), None)
            if chosen is None:
                return self._record(False, OUT_OF_RANGE, object_id=held, recipient=None, requested=person_id,
                                    distances=nearest, detail={'abandoned_seat': self._abandoned_seat(tool)})
        else:
            if not in_range:
                return self._record(False, NO_RECIPIENT, object_id=held, recipient=None, requested=None,
                                    distances=nearest, detail={'abandoned_seat': self._abandoned_seat(tool)})
            chosen = in_range[0]
        recipient = chosen['character_id']
        pose = chosen['pose']
        torso = chosen['points']['torso']
        recipient_xy = pose.get('xy')
        if recipient_xy is None and torso is not None:
            recipient_xy = torso[:2]
        base = dict(object_id=held, recipient=recipient, requested=person_id, distance_m=round(chosen['distance'], 3),
                    recipient_state=pose.get('state'), recipient_seat=pose.get('seat'),
                    recipient_xy=None if recipient_xy is None else [round(float(v), 3) for v in np.asarray(recipient_xy, dtype=float)[:2]],
                    distances=nearest)
        if not self._facing_ok(chosen, tool):
            return self._record(False, REFUSED, detail='not_facing', **base)
        if self.visible is not None and not self.visible(recipient):
            return self._record(False, REFUSED, detail='not_visible', **base)
        expected = self.expected_recipients.get(held)
        correct = None if expected is None else expected == recipient
        if correct is False:
            if self.event_log is not None:
                self.event_log.log('handover_wrong_recipient', object_id=held, recipient=recipient, expected=expected)
            if self.wrong_recipient == 'refuse':
                return self._record(False, REFUSED, detail='wrong_recipient', expected=expected, correct=False, **base)
        if self.accept is not None:
            veto = self.accept(recipient, held)
            if veto:
                return self._record(False, REFUSED, detail=str(veto), expected=expected, correct=correct, **base)
        return self._transfer(chosen, tag, expected, correct, base)

    @abstractmethod
    def _transfer(self, chosen, tag, expected, correct, base) -> dict:
        """Release the held object to a recipient who passed all eligibility checks."""

    def handover_public(self, person_id: Optional[str] = None, tag: str = 'handover') -> dict:
        """Report only the public status and the object ID on success."""
        return public_result(self.handover(person_id=person_id, tag=tag))


class HandoverManager(_Handover):
    """Only a ready palm can initiate a release. Contact confirms possession."""

    modes = HANDOVER_MODES

    def __init__(self, stage, registry, grasp, provider: Callable[[str], dict], character_ids: Sequence[str],
                 range_m: float = DEFAULT_HANDOVER_RANGE_M, mode: str = 'physical', rigid_body_lookup=None, event_log=None,
                 expected_recipients: Optional[Dict[str, str]] = None, wrong_recipient: str = 'refuse',
                 require_facing: bool = False, facing_tolerance_deg: float = 90.0,
                 visible: Optional[Callable[[str], bool]] = None,
                 accept: Optional[Callable[[str, str], Optional[str]]] = None,
                 seat_provider: Optional[Callable[[], Dict[str, dict]]] = None, seat_radius_m: float = 0.8,
                 clock: Optional[Callable[[], float]] = None, measure_to: str = 'receive', receivers=None):
        super().__init__(stage, registry, grasp, provider, character_ids, range_m, mode, event_log,
                         expected_recipients, wrong_recipient, require_facing, facing_tolerance_deg,
                         visible, accept, seat_provider, seat_radius_m, clock, measure_to)
        self.receivers = receivers
        self.pending: Dict[str, dict] = {}

    def _record(self, ok: bool, reason: Optional[str], **data) -> dict:
        data.setdefault('status', 'completed' if ok else 'failed')
        return super()._record(ok, reason, **data)

    def _transfer(self, chosen, tag, expected, correct, base) -> dict:
        held, recipient = base['object_id'], base['recipient']
        if self.receivers is None or recipient not in self.receivers.character_ids:
            return self._record(False, UNSUPPORTED_PHYSICAL_RECEIVER, mode='physical',
                                detail='recipient has no implemented physical receiving support and contact verification',
                                expected=expected, correct=correct, **base)
        ready, detail = self.receivers.readiness(recipient, held)
        if not ready:
            return self._record(False, REFUSED, detail=detail, **base)
        result = self.grasp.release(tag=tag)
        if not result.ok:
            return self._record(False, REFUSED, detail=result.reason, **base)
        record = self._record(True, None, status='requested', detail='awaiting_physical_receiving_contact',
                              expected=expected, correct=correct, **base)
        self.pending[held] = dict(record)
        return record

    def update(self, sim_time: Optional[float] = None) -> None:
        """Observe physical support; never move a prop with a character."""
        if sim_time is not None:
            value = float(sim_time)
            if not math.isfinite(value):
                raise ValueError('simulation time must be finite')
            self._time = value
        if self.receivers is None:
            return
        observation = self.receivers.observe()
        observed = dict(observation.get('possessions', {})) if observation.get('valid') else {}
        self.possessed = {oid: {'recipient': cid, 'basis': 'sustained_physical_palm_contact'}
                          for oid, cid in observed.items()}
        for oid, record in list(self.pending.items()):
            if observed.get(oid) == record['recipient']:
                self._record(True, None, status='completed', object_id=oid, recipient=record['recipient'],
                             detail='sustained_physical_palm_contact')
                del self.pending[oid]
            elif self._now()-record['sim_time_s'] >= 5.:
                self._record(False, 'physical_receiving_not_observed', object_id=oid, recipient=record['recipient'])
                del self.pending[oid]

    def access_check(self, object_id: str) -> Optional[GraspResult]:
        """Objects remain physically accessible; semantic identity adds no constraint."""
        return None

    def status(self) -> dict:
        return {'mode': 'physical', 'supported': self.receivers is not None,
                'reason': None if self.receivers is not None else UNSUPPORTED_PHYSICAL_RECEIVER,
                'possessions': self.possessions(), 'pending': sorted(self.pending), 'attempts': len(self.history)}

    def reset(self) -> None:
        """Clear observations only; leave poses, velocities, colliders and visibility intact."""
        self.possessed.clear()
        self.pending.clear()
        if self.receivers is not None:
            self.receivers.reset_observations()
        self.history.clear()
        if self.event_log is not None:
            self.event_log.log('handover_reset')


class AllMagicHandoverManager(_Handover):
    """Give a prop to a character, disabling its colliders until reset.

    A `follow` prop tracks the holder's hand or seated lap with their yaw.
    A `hidden` prop is parked out of view. Both are unavailable to the robot.
    """

    modes = MAGIC_HANDOVER_MODES

    def __init__(self, stage, registry, grasp, provider: Callable[[str], dict], character_ids: Sequence[str],
                 range_m: float = DEFAULT_HANDOVER_RANGE_M, mode: str = 'follow', rigid_body_lookup=None, event_log=None,
                 expected_recipients: Optional[Dict[str, str]] = None, wrong_recipient: str = 'refuse',
                 require_facing: bool = False, facing_tolerance_deg: float = 90.0,
                 visible: Optional[Callable[[str], bool]] = None,
                 accept: Optional[Callable[[str, str], Optional[str]]] = None,
                 seat_provider: Optional[Callable[[], Dict[str, dict]]] = None, seat_radius_m: float = 0.8,
                 clock: Optional[Callable[[], float]] = None, park_offset=PARK_OFFSET, measure_to: str = 'receive'):
        super().__init__(stage, registry, grasp, provider, character_ids, range_m, mode, event_log,
                         expected_recipients, wrong_recipient, require_facing, facing_tolerance_deg,
                         visible, accept, seat_provider, seat_radius_m, clock, measure_to)
        self.rigid_body_lookup = (rigid_body_lookup if rigid_body_lookup is not None
                                  else getattr(grasp, 'rigid_body_lookup', {}))
        self.park_offset = tuple(float(v) for v in park_offset)

    def _transfer(self, chosen, tag, expected, correct, base) -> dict:
        held, recipient = base['object_id'], base['recipient']
        release = self.grasp.magic_release(tag=f'{tag}:{recipient}')
        if not release.ok:
            return self._record(False, REFUSED, detail=f'release failed: {release.reason}', **base)
        self._take(held, recipient, chosen)
        return self._record(True, None, mode=self.mode, expected=expected, correct=correct, **base)

    def _handle(self, object_id: str):
        return self.rigid_body_lookup.get(self.registry.get(object_id).anchor_path())

    def _take(self, object_id: str, recipient: str, candidate: dict) -> None:
        from pxr import Gf, UsdGeom
        from scipy.spatial.transform import Rotation

        from ..manipulation.semantics import world_transform

        obj = self.registry.get(object_id)
        record = {'recipient': recipient, 'sim_time': round(self._now(), 4), 'mode': self.mode, 'hidden_path': None}
        with legacy_joint_grasp._session_edits(self._stage):
            record['disabled_colliders'] = legacy_joint_grasp.set_colliders_enabled(self._stage, obj.anchor_path(), False)
            if self.mode == 'hidden':
                prim = self._stage.GetPrimAtPath(obj.anchor_path())
                UsdGeom.Imageable(prim).MakeInvisible()
                record['hidden_path'] = obj.anchor_path()
        # Preserve the prop's heading relative to its holder and its centre offset in the object frame.
        transform = Gf.Transform(world_transform(self._stage.GetPrimAtPath(obj.anchor_path())))
        quat = transform.GetRotation().GetQuat()
        rotation = Rotation.from_quat([quat.GetReal(), *quat.GetImaginary()], scalar_first=True)
        origin = np.array(transform.GetTranslation(), dtype=float)
        low, high = self.registry.bbox(object_id)
        centre = (np.asarray(low, dtype=float) + np.asarray(high, dtype=float)) / 2.0
        yaw_person = float(candidate['pose'].get('yaw', 0.0))
        record['centre_offset'] = rotation.inv().apply(centre - origin).tolist()
        relative_rotation = Rotation.from_euler('z', yaw_person).inv() * rotation
        record['relative_rotation'] = relative_rotation.as_quat(scalar_first=True).tolist()
        self.possessed[object_id] = record
        self.registry.set_present(object_id, False)
        handle = self._handle(object_id)
        if handle is not None:
            if self.mode == 'hidden':
                handle.set_world_pose(origin + np.asarray(self.park_offset), rotation.as_quat(scalar_first=True))
                legacy_joint_grasp.zero_velocities(handle)
            else:
                self._follow(object_id, candidate['pose'])

    def _follow(self, object_id: str, pose: dict) -> None:
        from scipy.spatial.transform import Rotation

        record = self.possessed[object_id]
        handle = self._handle(object_id)
        if handle is None or not pose:
            return
        hold = self.reference_points(pose)['hold']
        rotation = (Rotation.from_euler('z', float(pose.get('yaw', 0.0)))
                    * Rotation.from_quat(record['relative_rotation'], scalar_first=True))
        origin = np.asarray(hold, dtype=float) - rotation.apply(record['centre_offset'])
        handle.set_world_pose(origin, rotation.as_quat(scalar_first=True))
        legacy_joint_grasp.zero_velocities(handle)
        record['last_hold'] = [round(float(v), 4) for v in hold]

    def give(self, object_id: str, person_id: str, tag: str = 'preset') -> dict:
        """Give a character a prop during reset, before the episode starts scoring."""
        if self.registry.get(object_id) is None:
            raise KeyError(f'unknown object {object_id}')
        if self.grasp is not None and self.grasp.held_object_id == object_id:
            raise ValueError(f'{object_id} is held by the robot')
        if object_id in self.possessed:
            raise ValueError(f'{object_id} is already possessed by {self.possessed[object_id]["recipient"]}')
        pose = self.provider(person_id)
        self._take(object_id, person_id, {'pose': pose})
        return self._record(True, None, person=person_id, object_id=object_id, tag=tag, preset=True)

    def update(self, sim_time: Optional[float] = None) -> None:
        """Per control step: possessed objects follow their holder (mode 'follow')."""
        if sim_time is not None:
            self._time = float(sim_time)
        if self.mode != 'follow':
            return
        for object_id, record in self.possessed.items():
            self._follow(object_id, self.provider(record['recipient']))

    def access_check(self, object_id: str) -> Optional[legacy_joint_grasp.GraspResult]:
        """`GraspManager.access_check` hook: a person's object is not the robot's to take."""
        if object_id in self.possessed:
            return legacy_joint_grasp.GraspResult(False, 'possessed', object_id)
        return None

    def status(self) -> dict:
        return {'mode': self.mode, 'possessions': self.possessions(), 'attempts': len(self.history)}

    def reset(self) -> None:
        """Undo every possession: colliders back on, visible again, present in the registry."""
        from pxr import UsdGeom

        with legacy_joint_grasp._session_edits(self._stage):
            for object_id, record in self.possessed.items():
                legacy_joint_grasp.set_colliders_enabled(self._stage, '', True, record['disabled_colliders'])
                if record.get('hidden_path'):
                    UsdGeom.Imageable(self._stage.GetPrimAtPath(record['hidden_path'])).MakeVisible()
        for object_id in list(self.possessed):
            if self.registry.get(object_id) is not None:
                self.registry.set_present(object_id, True)
        self.possessed = {}
        self.history = []
        if self.event_log is not None:
            self.event_log.log('handover_reset')
