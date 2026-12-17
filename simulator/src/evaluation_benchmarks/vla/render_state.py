"""Publish post-step edits to policy and navigation cameras without a physics tick.

A magic action can move a sleeping rigid body after PhysX last wrote its pose
to USD. Only that stale render transform may be updated. The simulation clocks,
live bodies and character collider targets must stay fixed through rendering.
"""
from __future__ import annotations

import time

import numpy as np

from ..manipulation.physics import physics_clock, rigid_motion


def _actors(ctx):
    result = {}
    for oid, obj in ctx.registry.objects.items():
        path = getattr(obj, 'body_path', None)
        if not path or getattr(obj, 'deformable_enabled', False):
            continue
        handle = ctx.handles.get(path)
        if handle is None:
            if getattr(obj, 'dynamic', False):
                raise RuntimeError(f'Missing camera capture body {path}')
            continue  # fixed furniture
        try:
            position, orientation, velocity = rigid_motion(handle)
        except ValueError as exc:
            raise RuntimeError(f'Invalid camera capture body state at {path}') from exc
        result[str(path)] = dict(object_id=str(oid), position=position.tolist(),
                                 orientation=orientation.tolist(), velocity=velocity.tolist(),
                                 float_orientation=orientation.dtype == np.float32)
    return result


def _character_targets(ctx):
    from pxr import UsdGeom

    world = getattr(getattr(ctx, 'runtime', None), 'world', None)
    controllers = getattr(getattr(world, 'director', None), 'controllers', None) or {}
    cache = UsdGeom.XformCache()
    targets = {}
    for name, controller in controllers.items():
        path = getattr(controller, 'collider_path', None)
        if not path:
            continue
        prim = ctx.stage.GetPrimAtPath(path)
        if not prim:
            raise RuntimeError(f'Missing character collider at {path}')
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
        flags = [prim.GetAttribute('physics:' + key).Get()
                 for key in ('kinematicEnabled', 'rigidBodyEnabled', 'collisionEnabled')]
        if not np.isfinite(matrix).all() or flags[0] is not True or not all(type(v) is bool for v in flags):
            raise RuntimeError(f'Invalid character collider at {path}')
        targets[str(name)] = (str(path), matrix.tolist(), flags)
    return targets


def _unit(q):
    q = np.asarray(q, float)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or not .999 <= norm <= 1.001:
        raise RuntimeError('Invalid camera capture rotation')
    return q / norm


def _angle(a, b):
    # Equivalent quaternion signs describe the same rotation.
    return 2 * np.arccos(min(1., abs(float(_unit(a) @ _unit(b)))))


def _local_pose(prim, actor, cache):
    """Convert a world pose to the body's parent frame, preserving its authored scale."""
    from pxr import Gf

    parent = cache.GetParentToWorldTransform(prim)
    linear = parent.ExtractRotationMatrix()
    scale = np.cbrt(linear.GetDeterminant())
    if (scale <= 0 or not np.allclose(np.asarray(parent)[:, 3], [0, 0, 0, 1], atol=1e-12, rtol=0)
            or not np.allclose(np.asarray(linear * linear.GetTranspose()) / scale**2,
                               np.eye(3), atol=1e-9, rtol=0)):
        raise RuntimeError(f'Unsupported parent scale or shear at {prim.GetPath()}')
    world_rotation = Gf.Matrix3d(Gf.Quatd(*_unit(actor['orientation']).tolist()))
    rotation = world_rotation * (linear.GetTranspose() * (1 / scale))
    translation = parent.GetInverse().Transform(Gf.Vec3d(*actor['position']))
    return Gf.Matrix4d(rotation, translation)


def _pose_ops(prim):
    from pxr import UsdGeom

    xform = UsdGeom.Xformable(prim)
    ops = xform.GetOrderedXformOps()
    kind = UsdGeom.XformOp
    types = [op.GetOpType() for op in ops]
    pose_ops = types[:2] == [kind.TypeTranslate, kind.TypeOrient] and all(t == kind.TypeScale for t in types[2:])
    if (xform.GetResetXformStack() or any(op.IsInverseOp() or op.GetAttr().GetNumTimeSamples() for op in ops)
            or (types != [kind.TypeTransform] and not pose_ops)):
        raise RuntimeError(f'Unsupported rigid transform at {prim.GetPath()}')
    return ops


def _aligned(prim, actor, cache):
    from pxr import Gf, UsdGeom

    matrix = cache.GetLocalToWorldTransform(prim)
    if not np.isfinite(np.asarray(matrix)).all():
        raise RuntimeError(f'Invalid render transform at {prim.GetPath()}')
    if not np.allclose(matrix.ExtractTranslation(), actor['position'], atol=1e-4, rtol=0):
        return False
    q = Gf.Transform(matrix).GetRotation().GetQuat()
    if _angle(actor['orientation'], [q.GetReal(), *q.GetImaginary()]) <= 1e-4:
        return True
    # Near identity, the scalar of a float USD quaternion can round to one,
    # losing the small angle in its composed matrix. Accept only an exact
    # match to the stored local quaternion, including PhysX's float writeback.
    ops = _pose_ops(prim)
    if len(ops) < 2 or ops[1].GetPrecision() != UsdGeom.XformOp.PrecisionFloat:
        return False
    for op in ops[2:]:
        scale = op.Get()
        if not scale[0] > 0 or not scale[0] == scale[1] == scale[2]:
            return False
    parent = prim.GetParent()
    while parent and not parent.IsPseudoRoot():
        frame = UsdGeom.Xformable(parent)
        if frame and (frame.GetResetXformStack() or any(
                op.IsInverseOp() or op.GetAttr().GetNumTimeSamples() or op.GetOpType() == UsdGeom.XformOp.TypeTransform
                for op in frame.GetOrderedXformOps())):
            return False
        parent = parent.GetParent()
    authored = ops[1].Get()
    local = Gf.Quatf(_local_pose(prim, actor, cache).ExtractRotationQuat())
    if authored in (local, -local):
        return True
    if actor['float_orientation'] and cache.GetParentToWorldTransform(prim).ExtractRotationMatrix() == Gf.Matrix3d(1):
        raw = Gf.Matrix4d().SetRotate(Gf.Quatd(*actor['orientation']))
        encoded = Gf.Quatf(raw.ExtractRotationQuat())
        return authored in (encoded, -encoded)
    return False


def _publish_sleeping_body(prim, actor, cache):
    """Write only existing pose ops, in the local layers PhysX will update next."""
    from pxr import Gf, Usd, UsdGeom

    stage = prim.GetStage()
    ops = _pose_ops(prim)
    local = _local_pose(prim, actor, cache)
    if len(ops) == 1:
        old = ops[0].Get()
        stretch = old.ExtractRotationMatrix() * old.RemoveScaleShear().ExtractRotationMatrix().GetTranspose()
        values = [Gf.Matrix4d(stretch * local.ExtractRotationMatrix(), local.ExtractTranslation())]
    else:
        values = [local.ExtractTranslation(), local.ExtractRotationQuat()]
    edits = []
    for op, value in zip(ops, values):
        attr = op.GetAttr()
        stack = attr.GetPropertyStack(Usd.TimeCode.Default())
        layer = stack[0].layer if stack else stage.GetEditTarget().GetLayer()
        if not stage.HasLocalLayer(layer) or op.GetPrecision() == UsdGeom.XformOp.PrecisionHalf:
            raise RuntimeError(f'Cannot publish rigid pose to {attr.GetPath()}')
        if op.GetPrecision() == UsdGeom.XformOp.PrecisionFloat:
            value = Gf.Vec3f(value) if op.GetOpType() == UsdGeom.XformOp.TypeTranslate else Gf.Quatf(value)
        edits.append((attr, value, layer))
    for attr, value, layer in edits:
        with Usd.EditContext(stage, Usd.EditTarget(layer)):
            attr.Set(value)
    cache.Clear()


def _check(ctx, receipt, *, publish=False):
    from pxr import UsdGeom

    clock = (receipt['episode_step'], receipt['native_physics_step'])
    if physics_clock(ctx) != clock:
        raise RuntimeError('Physics advanced during camera capture')
    if _character_targets(ctx) != receipt['character_targets']:
        raise RuntimeError('Character collider target changed during camera capture')
    actors = _actors(ctx)
    if actors.keys() != receipt['actors'].keys():
        raise RuntimeError('Registered bodies changed during camera capture')
    for path, actor in actors.items():
        before = receipt['actors'][path]
        if (before['object_id'] != actor['object_id']
                or not np.allclose(before['position'], actor['position'], atol=1e-10, rtol=0)
                or not np.allclose(before['velocity'], actor['velocity'], atol=1e-10, rtol=0)
                or _angle(before['orientation'], actor['orientation']) > 1e-7):
            raise RuntimeError(f'Body state changed during camera capture at {path}')

    # Check every live handle before repairing any stale USD transform.
    cache = UsdGeom.XformCache()
    for path, actor in actors.items():
        prim = ctx.stage.GetPrimAtPath(path)
        if not prim:
            raise RuntimeError(f'Missing render body at {path}')
        if _aligned(prim, actor, cache):
            continue
        if publish:
            _publish_sleeping_body(prim, actor, cache)
            if _aligned(prim, actor, cache):
                receipt['mirrored_actors'].append(path)
                continue
        raise RuntimeError(f'Render pose differs from live pose at {path}')
    if physics_clock(ctx) != clock:
        raise RuntimeError('Physics advanced during camera capture')


def synchronize_render_state(ctx):
    """Publish a verified render frame shared by policy, exterior and navigation cameras."""
    from isaacsim.core.simulation_manager import SimulationManager
    from omni.physx import get_physx_interface

    step, physics_step = physics_clock(ctx)
    receipt = dict(episode_step=step, native_physics_step=physics_step, actors=_actors(ctx),
                   character_targets=_character_targets(ctx), mirrored_actors=[])
    get_physx_interface().update_transformations(False, True, False, False)
    _check(ctx, receipt, publish=True)
    if receipt['mirrored_actors']:
        _check(ctx, receipt)
    if SimulationManager.is_fabric_enabled():
        from omni.physxfabric import get_physx_fabric_interface

        get_physx_fabric_interface().force_update(float(ctx.dt), float(SimulationManager.get_simulation_time()))
        _check(ctx, receipt)
    receipt['verified'] = True
    return receipt


def verify_render_state(ctx, receipt):
    """Recheck the same live bodies and clocks after rendering without writing any state."""
    started = time.perf_counter()
    if not isinstance(receipt, dict) or receipt.get('verified') is not True:
        raise RuntimeError('Missing verified camera capture state')
    _check(ctx, receipt)
    return dict(verified=True, elapsed_ms=(time.perf_counter() - started) * 1000)
