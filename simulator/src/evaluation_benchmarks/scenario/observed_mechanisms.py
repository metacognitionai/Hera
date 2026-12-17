"""Camera-observed legal mechanism identities, separate from graspable objects."""
from copy import deepcopy
import numpy as np


class ObservedMechanisms:
    def __init__(self, world):
        self.world = world
        self._known = {}

    def reset(self):
        self._known.clear()

    def observation(self):
        return deepcopy([self._known[key] for key in sorted(self._known)])

    def observe(self, valid_camera_names):
        tracker = getattr(self.world, 'perception', None)
        if tracker is None:
            return
        cameras = [camera for camera in tracker.cameras
                   if camera.name in valid_camera_names]
        if not cameras:
            return
        ctx = self.world.ctx
        from pxr import UsdGeom
        from ..manipulation.semantics import world_bbox

        now = float(getattr(ctx.runtime, '_episode_time', 0.))
        if not np.isfinite(now):
            return
        members = {obj.body_path: oid for oid, obj in ctx.registry.objects.items()
                   if obj.body_path}
        for oid, app in ctx.appliances.objects.items():
            path = app.body1_path
            prim = ctx.stage.GetPrimAtPath(path) if path else None
            if not prim or not prim.IsValid() or not prim.IsActive():
                continue
            imageable = UsdGeom.Imageable(prim)
            if imageable and imageable.ComputeVisibility() == 'invisible':
                continue
            try:
                low, high = (np.asarray(v, float) for v in world_bbox(prim))
                if not np.isfinite([low, high]).all() or np.any(high < low):
                    continue
                center = (low + high) / 2
                member = members.get(path)
                if member is not None:
                    points = tracker.samples(member)
                else:
                    half = (high-low) * .45
                    corners = np.array([[x,y,z] for x in (-1,1)
                                        for y in (-1,1) for z in (-1,1)]) * half
                    faces = np.vstack([np.eye(3), -np.eye(3)]) * half
                    points = np.vstack([center[None], center+faces, center+corners])
                # A visible sibling must not reveal this mechanism's legal ID.
                result = tracker.points_visibility(points, [path], center=center, cameras=cameras)
            except (KeyError, ValueError, RuntimeError):
                continue
            if result.get('visible') is not True:
                from .appliance_access import visible_fixed_interior
                if not visible_fixed_interior(self.world, oid, valid_camera_names):
                    continue
            previous = self._known.get(oid)
            self._known[oid] = {
                'appliance_id': oid, 'class': app.semantic_class,
                'controls': ['open', 'closed'],
                'first_seen': previous['first_seen'] if previous else now,
                'last_seen': now,
            }
