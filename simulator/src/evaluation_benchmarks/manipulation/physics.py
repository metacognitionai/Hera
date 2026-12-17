"""Rigid body measurements and physics settings for movable benchmark objects."""

from .grasp import _session_edits
from .semantics import applied_schemas


def physics_clock(ctx):
    """Read both step counters without advancing the simulator."""
    from isaacsim.core.simulation_manager import SimulationManager

    return int(ctx.step), int(SimulationManager.get_num_physics_steps())


def rigid_motion(handle):
    """Snapshot one live body. Keep the raw quaternion precision for USD comparisons."""
    import numpy as np

    position, orientation = (np.array(value) for value in handle.get_world_pose())
    velocity = np.array([handle.get_linear_velocity(), handle.get_angular_velocity()], dtype=float)
    if (position.shape != (3,) or orientation.shape != (4,) or velocity.shape != (2, 3)
            or not np.isfinite(position).all() or not np.isfinite(velocity).all()
            or not .999 <= np.linalg.norm(orientation) <= 1.001):
        raise ValueError('invalid rigid body pose or velocity')
    return position, orientation, velocity


def validate_physical_objects(stage, registry):
    """Check rigid bodies and colliders without modifying the composed USD.

    All-magic replaces known soft props before loading. Other soft props remain
    in the registry for typed refusals and must never acquire rigid handles.
    """
    from pxr import Usd, UsdPhysics

    bodies, colliders = [], []
    for obj in registry.objects.values():
        path = obj.anchor_path()
        body = stage.GetPrimAtPath(path)
        if obj.deformable_path:
            if any(prim.HasAPI(UsdPhysics.RigidBodyAPI) for prim in Usd.PrimRange(body)):
                raise ValueError(f'{path}: rigid body nested in deformable target')
            continue
        if obj.pickable_class:
            # Reject legacy soft schemas hiding under a rigid wrapper.
            for prim in Usd.PrimRange(body):
                if any('deformable' in name.lower() or 'particlecloth' in name.lower()
                       for name in applied_schemas(prim)):
                    raise ValueError(f'{prim.GetPath()}: unsupported deformable schema')
        if not obj.dynamic:
            continue
        if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f'{path}: expected an authored rigid body for contact observation')
        shapes = [str(prim.GetPath()) for prim in Usd.PrimRange(body)
                  if prim.HasAPI(UsdPhysics.CollisionAPI)
                  and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False]
        if not shapes:
            raise ValueError(f'{path}: physical interaction needs an enabled authored collider')
        bodies.append(str(path))
        colliders.extend(shapes)
    return {'mode': 'authored', 'bodies': bodies, 'colliders': colliders}


def enable_object_ccd(stage, body_paths, physics_scene_paths):
    """Enable swept continuous collision detection for selected dynamic bodies.

    Thin utensils can cross a floor surface between discrete physics samples.
    PhysX requires CCD on both the scene and each participating body. Configure
    it before stepping. In a live environment use ``runner.physics_edit()``.
    All opinions are session-local. Colliders, poses and release velocities are
    unchanged. Callers select bodies/scenes so this also works with other object
    registries and vector environments. This profile requires CPU PhysX.
    """
    from pxr import PhysxSchema, UsdPhysics

    bodies = [stage.GetPrimAtPath(path) for path in dict.fromkeys(body_paths)]
    scenes = [stage.GetPrimAtPath(path) for path in dict.fromkeys(physics_scene_paths)]
    if not scenes:
        raise ValueError('Object CCD requires at least one physics scene')
    # Validate the whole request before authoring any changes.
    for scene in scenes:
        if not scene or not scene.IsA(UsdPhysics.Scene):
            raise ValueError(f'Invalid physics scene: {scene}')
        if PhysxSchema.PhysxSceneAPI(scene).GetEnableGPUDynamicsAttr().Get():
            raise ValueError(f'Object CCD requires CPU PhysX: {scene.GetPath()}')
    for body in bodies:
        if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f'Invalid rigid body: {body}')
        api = UsdPhysics.RigidBodyAPI(body)
        if not api.GetRigidBodyEnabledAttr().Get() or api.GetKinematicEnabledAttr().Get():
            raise ValueError(f'Object CCD requires a dynamic body: {body.GetPath()}')
    with _session_edits(stage):
        for scene in scenes:
            PhysxSchema.PhysxSceneAPI.Apply(scene).CreateEnableCCDAttr().Set(True)
        for body in bodies:
            PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateEnableCCDAttr().Set(True)
    return {'physics_scenes': [str(p.GetPath()) for p in scenes],
            'bodies': [str(p.GetPath()) for p in bodies]}


# Defaults tuned on the room-4 vase (0.3 kg, rounded base) and the room-3 utensils, 2026-09-19.
STABILISE_DEFAULTS = {
    'linear_damping': 0.05,      # 1/s: kills residual sliding without visibly slowing a fall
    'angular_damping': 0.8,      # 1/s: a rocked vase stops instead of tumbling for minutes
    'max_depenetration_velocity': 1.0,  # m/s: an overlap resolves without flinging the object
    'sleep_threshold': 0.005,    # m^2/s^2 (mass-normalised KE): lets a settled prop fall asleep
    'stabilization_threshold': 0.0005,
}


def stabilize_dynamic_bodies(stage, body_paths, **overrides):
    """Damping, depenetration and sleep settings for the benchmark's movable props.

    Kujiale props are convex hulls with rounded bases and the assets carry no damping, so a prop
    that is nudged rocks like a tumbler for minutes: PhysX never reaches its sleep threshold. The
    same settings bound how hard an overlap is resolved, which is what makes a mis-grasp push an
    object aside instead of flinging it. Session-layer only. In a live environment call inside
    ``runner.physics_edit()``. Values in `STABILISE_DEFAULTS`, overridable per call.
    """
    from pxr import PhysxSchema, UsdPhysics

    settings = {**STABILISE_DEFAULTS, **overrides}
    unknown = set(settings) - set(STABILISE_DEFAULTS)
    if unknown:
        raise ValueError(f'unknown stabilisation settings: {sorted(unknown)}')
    bodies = [stage.GetPrimAtPath(path) for path in dict.fromkeys(body_paths)]
    for body in bodies:
        if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f'Invalid rigid body: {body}')
    with _session_edits(stage):
        for body in bodies:
            api = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
            api.CreateLinearDampingAttr().Set(float(settings['linear_damping']))
            api.CreateAngularDampingAttr().Set(float(settings['angular_damping']))
            api.CreateMaxDepenetrationVelocityAttr().Set(float(settings['max_depenetration_velocity']))
            api.CreateSleepThresholdAttr().Set(float(settings['sleep_threshold']))
            api.CreateStabilizationThresholdAttr().Set(float(settings['stabilization_threshold']))
    return {'bodies': [str(p.GetPath()) for p in bodies], **settings}
