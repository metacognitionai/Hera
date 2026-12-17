"""Container placement and transport in all-magic mode (``manipulation_mode='all_magic'``).

`AllMagicContainerManager` is the runtime's `ContainerManager` (membership stays the observed, settled
geometry the scorer already reads) with the two magic mechanisms of b0e3d930 `scenario/containers.py`:

* ``place_into``: the held item is set down on a container slot through ``GraspManager.magic_place``
  (same reach gate; an item held over the interior may drop in, up to the container's depth). Its
  membership is booked when the runtime observes it settled there, as for any other placement;
* ``supported_contents`` transport (the episode's authored ``transport_mode``): when the robot picks a
  container up, every item placed in it and resting on its floor is fixed to it with a session-layer joint at
  its current relative pose, filtered against the robot; setting the container down detaches them first and a
  ``magic_place`` of the container takes them along. An attached item cannot be grasped on its own.

The attach / detach code is the original's, unchanged apart from names.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional

import numpy as np

from ..manipulation.legacy_joint_grasp import GraspResult, _session_edits, zero_velocities
from .containers import ContainerManager

SUPPORTED_CONTENTS = 'supported_contents'


def _rotation_from_wxyz(wxyz):
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat([float(v) for v in wxyz], scalar_first=True)


def _scipy_pose_of(stage, path):
    """(translation (3,), scipy Rotation, full Gf world matrix) of a prim, scale removed."""
    from pxr import Gf

    from ..manipulation.semantics import world_transform

    matrix = world_transform(stage.GetPrimAtPath(path))
    transform = Gf.Transform(matrix)
    quat = transform.GetRotation().GetQuat()
    rotation = _rotation_from_wxyz([quat.GetReal(), *quat.GetImaginary()])
    return np.array(transform.GetTranslation(), dtype=float), rotation, matrix


class AllMagicContainerManager(ContainerManager):
    """`ContainerManager` with magic slot placement and supported-contents transport (module docstring)."""

    def __init__(self, stage, registry, grasp, *, supported_contents: bool, joint_root: Optional[str] = None,
                 rigid_body_lookup=None, **kwargs):
        self.supported_contents = bool(supported_contents)
        self.attached: Dict[str, dict] = {}  # item id -> {'container', 'joint_path', 'relative'}
        self._snapshot: Optional[dict] = None  # members of a container about to be grasped
        self._placing: Optional[str] = None  # item being placed through place_into
        self._released_relatives: Dict[str, dict] = {}  # members detached by the release in progress
        self._release_filters: Dict[str, str] = {}  # item -> container whose hand-clearance grace it shares
        super().__init__(stage, registry, grasp, rigid_body_lookup=rigid_body_lookup, **kwargs)
        self.rigid_body_lookup = (rigid_body_lookup if rigid_body_lookup is not None
                                  else getattr(grasp, 'rigid_body_lookup', {}))
        parent = getattr(grasp, 'joint_path', '/magic_grasp_joint').rsplit('/', 1)[0]
        self.joint_root = joint_root or f'{parent}/hera_container_joints'
        self._log('container_all_magic', transport=SUPPORTED_CONTENTS if self.supported_contents else 'physical',
                  placement='magic_place', containers=self.container_ids())

    # ------------------------------------------------------------------
    # placement (b0e3d930 ContainerManager.place_into)
    # ------------------------------------------------------------------

    def slot_pose(self, container_id: str, object_id: str, slot: Optional[str] = None,
                  orientation: str = 'auto', near=None) -> dict:
        # A fitting stack is safer than forcing a wide object into the last free edge slot.
        return super().slot_pose(container_id, object_id, slot, orientation, allow_occupied=True, near=near)

    def place_into(self, container_id: Optional[str] = None, slot: Optional[str] = None, orientation: str = 'auto',
                   tag: str = 'container_place', over_margin: float = 0.02, direct_state: bool = False,
                   pose=None) -> GraspResult:
        """Set the held item down in a container slot (nearest container / nearest free slot by
        default) through `GraspManager.magic_place` (same reach gate). An item held over the interior
        (`is_over` with `over_margin`) drops in when let go: the gate does not count its fall, up to the
        container's depth (rim above the slot floor). Membership follows the observed settling."""
        held = self.grasp.held_object_id
        if held is None:
            return GraspResult(False, 'no object held')
        if self.is_container(held):
            return GraspResult(False, 'the held object is a container', held)
        if container_id is None:
            container_id = self.nearest_container(self.registry.position(held))
            if container_id is None:
                return GraspResult(False, 'no container found', held)
        if not self.is_container(container_id):
            return GraspResult(False, f'{container_id} is not a container', held)
        try:
            # `pose` is the endpoint the placement was already solved for (`direct_placement.solve`):
            # that one is carried out, not a second answer to the same question.
            target = pose if pose is not None else self.slot_pose(container_id, held, slot, orientation)
        except (ValueError, KeyError) as exc:
            return GraspResult(False, str(exc).strip("'"), held)
        drop = 0.0
        if self.is_over(container_id, held, margin=over_margin):
            drop = max(0.0, float(self._object_local_points(container_id)[:, 2].max()) - self.interior(container_id)['floor_z'])
        self._placing = held
        try:
            result = self.grasp.magic_place(position=target['position'], orientation_wxyz=target['orientation_wxyz'],
                                            tag=tag, drop_m=drop, container=container_id, slot=target['slot'],
                                            **({'execution_mode': 'magic_direct_state'} if direct_state else {}))
        finally:
            self._placing = None
        if result.ok:
            # the runtime books membership once the item is observed settled in the container (`update`)
            self._pending_release[held] = {'container': container_id, 'slot': target['slot'],
                                           'requested_at': self._now(), 'status': 'requested'}
            self._settling.pop(held, None)
            self._log('container_magic_placed', object_id=held, container=container_id, slot=target['slot'],
                      drop_m=round(drop, 4))
        return result

    # ------------------------------------------------------------------
    # supported-contents transport (b0e3d930 ContainerManager attach / detach)
    # ------------------------------------------------------------------

    def _relative(self, container_id: str, object_id: str) -> dict:
        from pxr import Gf

        ct, cr, cmatrix = _scipy_pose_of(self._stage, self._body_path(container_id))
        mt, mr, _ = _scipy_pose_of(self._stage, self._body_path(object_id))
        rel_rotation = cr.inv() * mr
        return {'position': cr.inv().apply(mt - ct).tolist(),  # container frame, metres
                'orientation_wxyz': rel_rotation.as_quat(scalar_first=True).tolist(),
                # joint frame 0 is in the container's local *pre-scale* coordinates (PhysX scales it)
                'local_pos0': [float(v) for v in cmatrix.GetInverse().Transform(Gf.Vec3d(*mt))]}

    def _joint_path(self, container_id: str, object_id: str) -> str:
        clean = lambda text: re.sub(r'[^A-Za-z0-9_]', '_', text)  # noqa: E731
        return f'{self.joint_root}/{clean(container_id)}__{clean(object_id)}'

    def _handle(self, object_id: str):
        return self.rigid_body_lookup.get(self._body_path(object_id))

    def _filter_robot(self, object_id: str, carried: bool) -> None:
        """An attached item is part of the carried load: filter its contacts with the robot exactly
        like the held container's (`GraspManager` sets the held body's filtered pairs to the robot
        root), and restore the idle end-effector filter when it is detached. Session layer, value
        change only: every pickable body got its FilteredPairsAPI at boot (`GraspManager.prepare_bodies`).
        Call inside `_session_edits`."""
        grasp = self.grasp
        robot = getattr(grasp, 'robot_prim_path', None) if grasp is not None else None
        if not robot:
            return
        from pxr import UsdPhysics

        prim = self._stage.GetPrimAtPath(self._body_path(object_id))
        if not prim or not prim.IsValid():
            return
        idle = list(grasp.idle_contact_targets()) if hasattr(grasp, 'idle_contact_targets') else []
        UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets([robot] if carried else idle)

    def _move_members(self, container_pose, relatives: Dict[str, dict]) -> List[str]:
        """Teleport members to `container_pose` (position, wxyz) composed with their relative poses."""
        position, wxyz = container_pose
        rotation = _rotation_from_wxyz(wxyz)
        moved = []
        for item, rel in relatives.items():
            handle = self._handle(item)
            if handle is None:
                continue
            world_position = np.asarray(position, dtype=float) + rotation.apply(rel['position'])
            world_rotation = rotation * _rotation_from_wxyz(rel['orientation_wxyz'])
            handle.set_world_pose(world_position, world_rotation.as_quat(scalar_first=True))
            zero_velocities(handle)
            moved.append(item)
        return moved

    def _attach(self, container_id: str, relatives: Dict[str, dict], teleported_pose=None) -> List[str]:
        from pxr import Gf, UsdPhysics

        moved = self._move_members(teleported_pose, relatives) if teleported_pose is not None else []
        attached = []
        with _session_edits(self._stage):
            for item, rel in relatives.items():
                path = self._joint_path(container_id, item)
                joint = UsdPhysics.FixedJoint.Define(self._stage, path)
                joint.CreateBody0Rel().SetTargets([self._body_path(container_id)])
                joint.CreateBody1Rel().SetTargets([self._body_path(item)])
                joint.CreateExcludeFromArticulationAttr().Set(True)
                w, x, y, z = rel['orientation_wxyz']
                joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*rel['local_pos0']))
                joint.CreateLocalRot0Attr().Set(Gf.Quatf(float(w), float(x), float(y), float(z)))
                joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
                joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0))
                joint.CreateJointEnabledAttr().Set(True)
                self._release_filters.pop(item, None)
                self._filter_robot(item, True)
                self.attached[item] = {'container': container_id, 'joint_path': path, 'relative': rel}
                attached.append(item)
        self._log('container_contents_attached', container=container_id, items=attached,
                  relative_positions={i: [round(v, 4) for v in relatives[i]['position']] for i in attached},
                  moved_with_levelling=moved, transport_mode=SUPPORTED_CONTENTS)
        return attached

    def _detach(self, container_id: str, zero_velocity: bool, reason: str) -> Dict[str, dict]:
        items = {i: r for i, r in self.attached.items() if r['container'] == container_id}
        if not items:
            return {}
        with _session_edits(self._stage):
            for item, record in items.items():
                self._stage.RemovePrim(record['joint_path'])
                if reason == 'place':
                    # Contents share the box's release grace: the hand may still overlap the load.
                    self._release_filters[item] = container_id
                else:
                    self._filter_robot(item, False)
        for item in items:
            self.attached.pop(item, None)
            if zero_velocity:
                handle = self._handle(item)
                if handle is not None:
                    zero_velocities(handle)
        self._log('container_contents_detached', container=container_id, items=sorted(items), reason=reason)
        return items

    def _on_grasp_event(self, event: str, object_id: Optional[str], **info) -> None:
        super()._on_grasp_event(event, object_id, **info)
        if object_id is None or not self.is_container(object_id):
            return
        if event == 'before_grasp':
            from ..manipulation.all_magic import soft_object

            members = self.members(object_id) if self.supported_contents else []
            soft = [m for m in members if soft_object(self.registry, m)]
            if soft:  # no joint to a deformable body: soft contents ride physically
                self._log('container_contents_not_attached', container=object_id, items=soft, reason='soft_object')
                members = [m for m in members if m not in soft]
            self._snapshot = {'container': object_id, 'members': members,
                              'relatives': {m: self._relative(object_id, m) for m in members}}
        elif event == 'grasped':
            snapshot = self._snapshot if self._snapshot and self._snapshot['container'] == object_id else \
                {'container': object_id, 'members': [], 'relatives': {}}
            self._snapshot = None
            if self.supported_contents and snapshot['relatives']:
                self._attach(object_id, snapshot['relatives'], info.get('teleported_pose'))
        elif event == 'before_release':
            items = self._detach(object_id, zero_velocity=bool(info.get('zero_velocity')), reason=info.get('mode', 'release'))
            self._released_relatives = {i: r['relative'] for i, r in items.items()}
        elif event == 'released':
            relatives = self._released_relatives
            self._released_relatives = {}
            if info.get('mode') == 'place' and info.get('target') is not None and relatives:
                moved = self._move_members(info['target'], relatives)
                self._log('container_contents_moved', container=object_id, items=moved, tag=info.get('tag'))

    # ------------------------------------------------------------------
    # per-step update, access, reset
    # ------------------------------------------------------------------

    def update(self, sim_time: Optional[float] = None) -> None:
        """Detach contents whose container is no longer held (a release that bypassed the listener),
        then observe membership from geometry."""
        if sim_time is not None and math.isfinite(float(sim_time)):
            self._time = float(sim_time)
        held = self.grasp.held_object_id if self.grasp is not None else None
        grace = getattr(self.grasp, '_release_grace', None) or {}
        for item, container in list(self._release_filters.items()):
            if held == item:
                self._release_filters.pop(item)  # The new grasp now owns this contact filter.
                continue
            if grace.get('object_id') != container:
                with _session_edits(self._stage):
                    self._filter_robot(item, False)
                self._release_filters.pop(item)
        for container_id in {r['container'] for r in self.attached.values()}:
            if held != container_id:
                self._detach(container_id, zero_velocity=False, reason='container_not_held')
        super().update(sim_time)

    def access_check(self, object_id: str) -> Optional[GraspResult]:
        """An item fixed to a carried container cannot be taken out individually."""
        record = self.attached.get(object_id)
        if record is not None:
            return GraspResult(False, f'attached to {record["container"]}', object_id)
        return super().access_check(object_id)

    def status(self) -> dict:
        out = super().status()
        out['all_magic'] = {'transport': SUPPORTED_CONTENTS if self.supported_contents else 'physical',
                            'attached': {i: r['container'] for i, r in sorted(self.attached.items())}}
        return out

    def reset(self) -> None:
        """Remove every attachment joint, then forget observations (episode reset)."""
        if self.attached:
            with _session_edits(self._stage):
                for item, record in self.attached.items():
                    self._stage.RemovePrim(record['joint_path'])
                    self._filter_robot(item, False)
        self.attached = {}
        with _session_edits(self._stage):
            for item in self._release_filters:
                self._filter_robot(item, False)
        self._release_filters = {}
        self._snapshot = None
        self._placing = None
        self._released_relatives = {}
        super().reset()
