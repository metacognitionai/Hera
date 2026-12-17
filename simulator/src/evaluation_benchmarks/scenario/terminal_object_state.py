"""Private zero-tick terminal measurements; never policy input or a success verdict."""
from __future__ import annotations

import math
import numpy as np


def _clock(runtime):
    ctx = getattr(runtime.world, 'ctx', None)
    return dict(episode_time_s=float(runtime._episode_time),
                physics_step=getattr(ctx, 'step', None))


def _finite(value, shape=None):
    a = np.asarray(value, dtype=float)
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError('unavailable numeric measurement')
    return a.tolist()


def snapshot(runtime):
    world = runtime.world
    before = _clock(runtime)
    objects = {}
    errors = []
    if not isinstance(before['physics_step'], int) or isinstance(before['physics_step'], bool):
        errors.append('physics_clock')
    try:
        ids = list(world.object_ids())
    except Exception:
        ids = []
        errors.append('object_ids')
    for oid in ids:
        row = dict(measurement_status='unavailable', present=None, held=None, position=None,
                   corners=None, world_transform=None, speed_m_s=None,
                   linear_velocity=None, angular_velocity=None, orientation_wxyz=None,
                   body_position=None, on_floor=None, containment=None,
                   support_surface=None, support_status='unavailable', pending_release=None,
                   unavailable=[])
        def read(name, getter):
            try:
                row[name] = getter()
            except Exception:
                row['unavailable'].append(name)
        read('present', lambda: bool(world.object_present(oid)))
        read('held', lambda: world.held_object() == oid)
        read('on_floor', lambda: oid in runtime.floor.on_floor)
        read('containment', lambda: [vid for vid, members in runtime.containment.snapshot().items()
                                     if oid in members])
        def pending():
            monitor = runtime.deliveries
            containers = getattr(world, 'containers', None)
            placement = getattr(world, '_explicit_placement', None)
            receipt = getattr(placement, 'receipt', None) or {}
            active = receipt.get('object_id') == oid and receipt.get('release_processing', {}).get('status') == 'pending'
            return bool(oid in monitor.pending or active or
                        containers is not None and oid in getattr(containers, '_pending_release', {}))
        read('pending_release', pending)
        if row['present']:
            read('corners', lambda: _finite(world.object_corners(oid), (8, 3)))
            if row['corners'] is not None:
                # Same centre convention as case-log release.at and initial object positions.
                row['position'] = np.asarray(row['corners']).mean(axis=0).tolist()
                read('support_surface', lambda: runtime.deliveries.surface_of(np.asarray(row['corners'])))
                if 'support_surface' not in row['unavailable']:
                    row['support_status'] = 'measured'
            else:
                row['unavailable'].append('position')
            read('world_transform', lambda: _finite(world.frame_matrix({'object': oid}), (4, 4)))
            def speed():
                value = float(world.object_speed(oid))
                if not math.isfinite(value):
                    raise ValueError('speed unavailable')
                return value
            read('speed_m_s', speed)
            try:
                obj = world.ctx.registry.get(oid)
                handle = world.ctx.grasp.rigid_body_lookup.get(obj.anchor_path())
            except Exception:
                handle = None
            read('linear_velocity', lambda: _finite(handle.get_linear_velocity(), (3,)))
            read('angular_velocity', lambda: _finite(handle.get_angular_velocity(), (3,)))
            read('body_position', lambda: _finite(handle.get_world_pose()[0], (3,)))
            read('orientation_wxyz', lambda: _finite(handle.get_world_pose()[1], (4,)))
        else:
            row['unavailable'].extend(['position', 'corners', 'world_transform', 'speed_m_s',
                                       'linear_velocity', 'angular_velocity', 'body_position', 'orientation_wxyz'])
        if row['present'] is not None and row['held'] is not None and (not row['present'] or row['position'] is not None):
            row['measurement_status'] = 'available'
        objects[str(oid)] = row
    after = _clock(runtime)
    return dict(schema='hera.terminal-object-state/v1', clock_before=before, clock_after=after,
                objects=objects, unavailable=errors,
                measurement_status='available' if before == after and not errors else 'unavailable')
