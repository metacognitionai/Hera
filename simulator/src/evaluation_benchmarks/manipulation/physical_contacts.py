"""Measured PhysX finger contacts and robot-only self-collision setup.

No object poses, joints, collision flags, gravity or velocities are changed here.
Contact impulses come from PhysX's contact-report subscription, projected onto the
contact normal and divided by the actual physics timestep. Call ``begin_step``
before one physics step and ``observe`` after it; repeated reads do not create
new evidence and a step with no contacts returns an empty frame.
"""
from __future__ import annotations

import math
from collections import defaultdict


def _under(path, root):
    return path == root or path.startswith(root + '/')


def normal_force(impulse, normal, dt):
    """Normal impulse / elapsed physics seconds (SI: N), excluding friction."""
    if not math.isfinite(float(dt)) or dt <= 0:
        raise ValueError('physics dt must be finite and positive')
    # [:] reads a carb.Float3 in one call. Iterating it walks __getitem__ until a C++-thrown IndexError,
    # which costs tens of microseconds inside Kit and dominated many-cell contact capture.
    impulse, normal = tuple(map(float, impulse[:])), tuple(map(float, normal[:]))
    if len(impulse) != 3 or len(normal) != 3 or not all(math.isfinite(x) for x in (*impulse, *normal)):
        raise ValueError('contact impulse and normal must be finite 3-vectors')
    length = math.sqrt(sum(x*x for x in normal))
    if length <= 0:
        raise ValueError('contact normal must be nonzero')
    return abs(sum(a*b for a, b in zip(impulse, normal))) / (length * dt)


def author_gripper_force_drives(stage, root_path, efforts):
    """Author finite *force* (not acceleration) drives before physics parses them."""
    from pxr import Usd, UsdPhysics

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for name, effort in efforts.items():
            effort = float(effort)
            if not math.isfinite(effort) or effort <= 0:
                raise ValueError(f'finger {name} requires a positive finite maximum effort')
            matches = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root_path))
                       if p.GetName() == name and p.IsA(UsdPhysics.Joint)]
            if len(matches) != 1:
                raise ValueError(f'expected one physical finger joint {name}, found {len(matches)}')
            prim = matches[0]
            axis = 'linear' if prim.IsA(UsdPhysics.PrismaticJoint) else 'angular'
            drive = UsdPhysics.DriveAPI.Apply(prim, axis)
            drive.CreateTypeAttr().Set('force')
            drive.CreateMaxForceAttr().Set(effort)


def enable_robot_self_collisions(stage, root_path, exempt_pairs=()):
    """Enable PhysX self-collision with explicit robot-body pair exceptions.

    Exceptions are joint neighbours, members of the same welded assembly and
    caller-specified overlapping mechanical slides. Preserve the asset's current
    exclusions and add only internal robot pairs, never robot–object exclusions.
    """
    from pxr import PhysxSchema, Sdf, Usd, UsdPhysics

    prims = list(Usd.PrimRange(stage.GetPrimAtPath(root_path)))
    bodies = {str(p.GetPath()): p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    parents = {p: p for p in bodies}

    def find(p):
        while parents[p] != p:
            parents[p] = parents[parents[p]]
            p = parents[p]
        return p

    joints = []
    for prim in prims:
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        a, b = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if len(a) == len(b) == 1 and str(a[0]) in bodies and str(b[0]) in bodies:
            a, b = str(a[0]), str(b[0])
            joints.append((a, b))
            if prim.IsA(UsdPhysics.FixedJoint):
                parents[find(a)] = find(b)
    groups = defaultdict(set)
    for path in bodies:
        groups[find(path)].add(path)
    pairs = set()

    def add(a, b):
        if a not in bodies or b not in bodies or not _under(a, root_path) or not _under(b, root_path):
            raise ValueError(f'self-collision exemption must name two robot rigid bodies: {a}, {b}')
        if a != b:
            pairs.add(tuple(sorted((a, b))))

    for group in groups.values():
        for a in group:
            for b in group:
                add(a, b)
    for a, b in joints:
        for aa in groups[find(a)]:
            for bb in groups[find(b)]:
                add(aa, bb)
    for a, b in exempt_pairs:
        add(str(a), str(b))
    targets = defaultdict(list)
    for a, b in sorted(pairs):
        targets[a].append(Sdf.Path(b))
    roots = []
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for prim in prims:
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateEnabledSelfCollisionsAttr().Set(True)
                roots.append(str(prim.GetPath()))
        for path, peers in targets.items():
            relation = UsdPhysics.FilteredPairsAPI.Apply(bodies[path]).CreateFilteredPairsRel()
            existing = set(relation.GetTargets())
            for peer in peers:
                if peer not in existing:
                    relation.AddTarget(peer)
    if not roots:
        raise ValueError(f'no articulation root below {root_path}')
    return {'enabled': True, 'articulation_roots': roots, 'filtered_body_pairs': sorted(pairs)}


class PhysicalContactObserver:
    """Two-sided finger/object force observations for ``GraspManager``.

    ``prepare`` must run before physics parses the contact schemas (or inside a
    runner physics-edit setup transaction); ``initialize`` subscribes afterwards.
    The robot supplies ``gripper_contact_groups() -> {'left': [body], 'right': [body]}``.
    """

    def __init__(self, stage, registry, robot, dt):
        if not math.isfinite(float(dt)) or dt <= 0:
            raise ValueError('physics dt must be finite and positive')
        self.stage, self.registry, self.robot, self.dt = stage, registry, robot, float(dt)
        self.groups = {}
        self._subscription = None
        self._pending = defaultdict(float)
        self._frame_id = 0
        self._last_counter = self._begin_counter = None
        self._cached = None
        self.error = None

    def prepare(self):
        from pxr import PhysxSchema, Usd, UsdPhysics

        requested = self.robot.gripper_contact_groups()
        if set(requested) != {'left', 'right'} or any(not paths for paths in requested.values()):
            raise ValueError('gripper must define left and right finger contact bodies')
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for group, paths in requested.items():
                for path in paths:
                    path = str(path)
                    prim = self.stage.GetPrimAtPath(path)
                    if not prim.IsValid() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        raise ValueError(f'finger contact body is not a rigid body: {path}')
                    if path in self.groups and self.groups[path] != group:
                        raise ValueError('one body cannot be both finger contact groups')
                    self.groups[path] = group
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
        return dict(self.groups)

    @staticmethod
    def _counter():
        from isaacsim.core.simulation_manager import SimulationManager

        return int(SimulationManager.get_num_physics_steps())

    def initialize(self):
        from omni.physx import get_physx_simulation_interface

        if not self.groups:
            raise RuntimeError('prepare contact reports before initialize')
        self.close()
        api = get_physx_simulation_interface()
        self._subscription = api.subscribe_contact_report_events(self._on_contacts)
        self._last_counter = self._counter()
        self.begin_step()

    def begin_step(self):
        """Clear evidence before exactly one physics step, including no-contact steps."""
        self._pending.clear()
        self.error = None
        self._begin_counter = self._counter()

    def _object_id(self, actor_path, collider_path):
        # Resolve only registered bodies, never a broad scene placement containing
        # several independent objects. The deepest matching body wins.
        matches = [(len(obj.anchor_path()), object_id) for object_id, obj in self.registry.objects.items()
                   if obj.present and obj.body_path and
                   (_under(actor_path, obj.body_path) or _under(collider_path, obj.body_path))]
        return max(matches)[1] if matches else None

    def _on_contacts(self, headers, data):
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools
        from isaacsim.core.simulation_manager import SimulationManager

        try:
            dt = float(SimulationManager.get_physics_dt())
            if not math.isclose(dt, self.dt, rel_tol=0, abs_tol=1e-9):
                raise RuntimeError(f'contact timestep changed: {self.dt} -> {dt}')
            touch = (ContactEventType.CONTACT_FOUND, ContactEventType.CONTACT_PERSIST)
            # Path ids are SdfPath pool handles, which can be reused once a prim is gone, so the
            # cache lives for this one report only, while every reported actor and shape exists.
            paths = {}

            def path(handle):
                if handle not in paths:
                    paths[handle] = str(PhysicsSchemaTools.intToSdfPath(handle))
                return paths[handle]

            for header in headers:
                if header.type not in touch:
                    continue
                a, b = path(header.actor0), path(header.actor1)
                if a in self.groups and b not in self.groups:
                    group, other, shape = self.groups[a], b, path(header.collider1)
                elif b in self.groups and a not in self.groups:
                    group, other, shape = self.groups[b], a, path(header.collider0)
                else:
                    continue
                offset, count = int(header.contact_data_offset), int(header.num_contact_data)
                force = sum(normal_force(data[i].impulse, data[i].normal, dt)
                            for i in range(offset, offset + count))
                object_id = self._object_id(other, shape)
                if object_id is not None:
                    self._pending[object_id, group] += force
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
            self._pending.clear()

    def observe(self):
        from .grasp import ContactFrame, ContactObservation

        if self._subscription is None or self.error:
            return None
        current = self._counter()
        if current == self._last_counter:
            return self._cached
        self._last_counter = current
        self._frame_id += 1
        # A missing begin_step or a multi-step jump cannot establish which step
        # generated the accumulated reports. Fail closed instead of reusing them.
        if self._begin_counter is None or current != self._begin_counter + 1:
            self.error = 'contact observation requires begin_step followed by exactly one physics step'
            self._cached = None
            return None
        contacts = tuple(ContactObservation(object_id, group, force)
                         for (object_id, group), force in sorted(self._pending.items()))
        # Actors without rigid contact reports cannot be treated as measured zero.
        unknown = tuple(oid for oid, obj in getattr(self.registry, 'objects', {}).items()
                        if getattr(obj, 'deformable_enabled', False) and obj.present)
        self._cached = ContactFrame(self._frame_id, contacts, unknown)
        return self._cached

    def close(self):
        self._subscription = None
        self._cached = None
        self._pending.clear()
