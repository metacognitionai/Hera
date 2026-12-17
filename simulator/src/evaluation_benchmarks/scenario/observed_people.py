"""Visible legal person identities and local, non-goal handover feedback."""
from copy import deepcopy
import math
import numpy as np


class ObservedPeople:
    def __init__(self, world):
        self.world = world
        self._known = {}
        self.visible_now = set()
        self.visible_bounds = {}

    def reset(self):
        self._known.clear()
        self.visible_now.clear()
        self.visible_bounds.clear()

    def observation(self):
        rows = []
        for key in sorted(self._known):
            row = dict(deepcopy(self._known[key]), visible=key in self.visible_now)
            if not row['visible']:
                row.pop('image_region', None)
            rows.append(row)
        return rows

    def observe(self, valid_camera_names):
        self.visible_now.clear()
        self.visible_bounds.clear()
        tracker = getattr(self.world, 'perception', None)
        if tracker is None:
            return
        cameras = [c for c in tracker.cameras if c.name in valid_camera_names]
        if not cameras:
            return
        from pxr import Usd, UsdGeom
        ctx = self.world.ctx
        now = float(getattr(ctx.runtime, '_episode_time', 0.))
        if not math.isfinite(now):
            return
        controllers = getattr(self.world.director, 'controllers', {}) or {}
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default','render','guide'])
        for person, controller in controllers.items():
            root = getattr(controller, 'root_path', None)
            collider = getattr(controller, 'collider_path', None)
            prim = ctx.stage.GetPrimAtPath(root) if root else None
            if not prim or not prim.IsValid() or not prim.IsActive():
                continue
            if UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible':
                continue
            sample = ctx.stage.GetPrimAtPath(collider) if collider else prim
            if not sample or not sample.IsValid():
                continue
            box = cache.ComputeWorldBound(sample).ComputeAlignedRange()
            if box.IsEmpty():
                continue
            low, high = np.asarray(box.GetMin()), np.asarray(box.GetMax())
            if not np.isfinite([low,high]).all() or np.any(high<=low):
                continue
            center, half = (low+high)/2, (high-low)*.45
            corners = np.array([[x,y,z] for x in (-1,1)
                               for y in (-1,1) for z in (-1,1)])*half
            points = np.vstack([center[None], center+np.vstack([np.eye(3),-np.eye(3)])*half,
                                center+corners])
            result = tracker.points_visibility(points, [p for p in (root,collider) if p],
                                               center=center, cameras=cameras)
            if result.get('visible') is not True:
                continue
            camera = next((c for c in cameras if c.name == result.get('camera')), None)
            if camera is None:
                continue
            projected = camera.project(points)
            projected = projected[np.isfinite(projected).all(axis=1)]
            if not len(projected):
                continue
            normalized = projected / np.asarray(camera.resolution, float)
            box = np.clip(np.r_[normalized.min(0), normalized.max(0)], 0., 1.)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            self.visible_now.add(person)
            self.visible_bounds[person] = (low.copy(), high.copy())
            old = self._known.get(person)
            self._known[person] = dict(person_id=person,
                first_seen=old['first_seen'] if old else now, last_seen=now,
                image_region=dict(camera=camera.name, xyxy=[round(float(x),6) for x in box]))


def handover_feedback(manager, person, reason, *, distance=None, same_room=None):
    """Only local geometry for a currently observed chosen person; no recipient oracle."""
    people = getattr(manager.world, 'observed_people', None)
    if people is None:
        return {}
    if reason == 'nothing_held':
        return dict(reason='nothing_held', recovery='Grasp an object before handing it over.')
    if person is None or person not in people.visible_now:
        return dict(reason='recipient_not_currently_observed',
                    recovery='Look toward the intended person and use an observed person_id.')
    if reason == 'no_recipient_in_range':
        finite_distance = distance is not None and math.isfinite(distance)
        limit = float(manager.handover_range_m)
        if finite_distance and distance > limit:
            code, recovery = ('recipient_outside_handover_range',
                              'Bring the held object closer to the observed person.')
        elif finite_distance and same_room is False:
            code, recovery = ('recipient_not_in_robot_room',
                              'Move into the same room as the observed person before handing over.')
        else:
            code, recovery = ('transfer_unavailable',
                              'Adjust the held object toward the person and inspect the next observation.')
        out = dict(reason=code, max_distance_m=limit, recovery=recovery)
        if finite_distance:
            out['distance_m'] = round(float(distance), 4)
        return out
    if reason == 'declined':
        return dict(reason='recipient_declined',
                    recovery='Use the public request or ask the person what they will accept.')
    return dict(reason='transfer_unavailable',
                recovery='Adjust the held object toward the person and inspect the next observation.')
