"""Bounded ALL_MAGIC access assistance; no navigation, arm dispatch or task knowledge.

The original hand-ray test stays first. A blocked ray may instead use a fixed, finite
workspace-to-top-entry corridor. This is a geometric accessibility witness, not an
articulated motion planner. Only the fallback additionally verifies the exact legacy
carry pose against native colliders before any attachment or object mutation.
"""
from __future__ import annotations

import os
import copy
from numbers import Integral

import numpy as np

from ..manipulation.grasp import GraspResult
from ..manipulation.operable_area import HEIGHT_M, HORIZONTAL_M
from .geometry import PathPrefixes

# An 8 cm wide access corridor, bounded to the same published arm workspace.
# This is an abstract access volume, not a claim to simulate the whole arm.
APPROACH_HALF_M = 0.04
MAX_ROUTES = 3
MAX_BLOCKERS = 12


def transformed_bounds(low, high, old_position, old_rotation, new_position, new_rotation):
    """Conservative world bounds after the exact rigid attachment transform."""
    from scipy.spatial.transform import Rotation
    corners = np.array([[x, y, z] for x in (low[0], high[0])
                        for y in (low[1], high[1]) for z in (low[2], high[2])])
    old = Rotation.from_quat(old_rotation, scalar_first=True)
    new = Rotation.from_quat(new_rotation, scalar_first=True)
    points = new.apply(old.inv().apply(corners - old_position)) + new_position
    if not np.isfinite(points).all():
        raise ValueError('nonfinite carry bounds')
    return points.min(0), points.max(0)


class MagicWorkspaceAccess:
    def __init__(self, tracker, grasp, *, event_log=None, carried_ids=None):
        self.tracker, self.grasp = tracker, grasp
        self.event_log = event_log
        self.carried_ids = carried_ids or (lambda oid: [oid])
        self.last_decision = None
        #: The planning interface sets this: `() -> [(low, high), ...]`, the cavities whose door or
        #: drawer is shut. The assisted grasp then does not model the arm at all: a recognised
        #: object within reach is taken unless it lies in one of them.
        self.shut_regions = None

    def begin_command(self):
        self.last_decision = None

    def used_assistance(self, object_id):
        d = self.last_decision or {}
        return d.get('object_id') == object_id and d.get('route_kind') == 'workspace_top_entry' and d.get('allowed') is True

    def _box_clear(self, low, high, ignored):
        """Native full overlap query, fail closed on missing or incomplete results."""
        low, high = np.asarray(low, float), np.asarray(high, float)
        if low.shape != (3,) or high.shape != (3,) or not np.isfinite(np.r_[low, high]).all() or np.any(high <= low):
            raise ValueError('invalid access volume')
        # Outward rounding covers the original double-precision box in float32 PhysX.
        center = np.float32((low + high) / 2).astype(float)
        half = np.nextafter(np.float32(np.maximum(center - low, high - center)), np.float32(np.inf))
        query = self.tracker.raycaster.scene_query
        prefixes = PathPrefixes(ignored)
        count_seen, blockers, malformed = 0, [], False

        def report(hit):
            nonlocal count_seen, malformed
            count_seen += 1
            path, body = str(getattr(hit, 'collision', '')), str(getattr(hit, 'rigid_body', ''))
            if not path.startswith('/'):
                malformed = True
            elif not prefixes.covers_hit(path, body) and len(blockers) < MAX_BLOCKERS:
                blockers.append({'collider': path, 'body': body})
            return True  # prove complete callback/count coverage even after a blocker

        try:
            count = query.overlap_box(tuple(map(float, half)), tuple(map(float, center)), (0., 0., 0., 1.), report, False)
        except TypeError:
            if count_seen:
                raise  # never retry a query that has already delivered partial callbacks
            import carb
            count = query.overlap_box(carb.Float3(*map(float, half)), carb.Float3(*map(float, center)),
                                      carb.Float4(0., 0., 0., 1.), report, False)
        if malformed or not isinstance(count, Integral) or isinstance(count, (bool, np.bool_)) or int(count) != count_seen:
            raise ValueError('incomplete native overlap receipt')
        return not blockers, blockers

    def _route(self, arm, floor, low, high):
        top = np.array([(low[0]+high[0])/2, (low[1]+high[1])/2, high[2]+APPROACH_HALF_M])
        if (np.linalg.norm(top[:2] - arm[:2]) + np.sqrt(2.) * APPROACH_HALF_M > HORIZONTAL_M
                or not floor + HEIGHT_M[0] + APPROACH_HALF_M <= arm[2] <= floor + HEIGHT_M[1] - APPROACH_HALF_M):
            return []
        ceiling = floor + HEIGHT_M[1] - APPROACH_HALF_M
        heights = [top[2], max(top[2], floor+.85), max(top[2], floor+1.25)]
        routes = []
        for z in dict.fromkeys(float(x) for x in heights):
            if z > ceiling or z < floor + HEIGHT_M[0] + APPROACH_HALF_M:
                continue
            routes.append([arm.copy(), np.array([arm[0], arm[1], z]),
                           np.array([top[0], top[1], z]), top.copy()])
        return routes[:MAX_ROUTES]

    def access_check(self, object_id):
        result = self.tracker.access_check(object_id)
        direct = copy.deepcopy(self.tracker.last_access)
        self.last_decision = dict(object_id=object_id, route_kind='direct', allowed=result is None,
                                  direct=direct, routes=[])
        if result is None or result.reason != 'obstructed':
            return result
        # Recognition and measured reach are mandatory; no geometry work for unknown targets.
        if object_id not in self.tracker.known or not self.grasp.object_reach(object_id).ok:
            return result
        d = self.last_decision
        if self.shut_regions is not None:
            centre = np.mean(np.asarray(self.tracker.objects.bbox(object_id), float), axis=0)
            shut = any(np.all(np.asarray(lo, float) <= centre) and np.all(centre <= np.asarray(hi, float))
                       for lo, hi in self.shut_regions())
            d.update(route_kind='shut_cavities_only', allowed=not shut)
            return result if shut else None
        try:
            arm, floor = self.grasp.arm_base()
            arm = np.asarray(arm, float)
            low, high = (np.asarray(x, float) for x in self.tracker.objects.bbox(object_id))
            if arm.shape != (3,) or not np.isfinite(np.r_[arm, floor, low, high]).all():
                raise ValueError('invalid workspace geometry')
            ignored = tuple(self.tracker.ignore_prefixes) + tuple(self.tracker._paths(object_id))
            if os.environ.get('HERA_ACCESS_PAST_OBJECTS') == '1':
                # The planning interface: an arm coming down from above reaches past other loose
                # objects (the basket an orange lies in, the box that holds a razor). Fixed
                # furniture and appliance panels still block, so a closed door still hides its contents.
                ignored += tuple(path for other in getattr(self.tracker.objects, 'objects', {})
                                 for path in self.tracker._paths(other))
            for route in self._route(arm, float(floor), low, high):
                detail = {'points': [x.tolist() for x in route], 'half_width_m': APPROACH_HALF_M, 'blockers': []}
                d['routes'].append(detail)
                clear = True
                for a, b in zip(route[:-1], route[1:]):
                    ok, blockers = self._box_clear(np.minimum(a, b)-APPROACH_HALF_M,
                                                   np.maximum(a, b)+APPROACH_HALF_M, ignored)
                    if not ok:
                        detail['blockers'] = blockers
                        clear = False
                        break
                detail['clear'] = clear
                if clear:
                    d.update(route_kind='workspace_top_entry', allowed=True, selected_route=len(d['routes'])-1,
                             source_bounds=[low.tolist(), high.tolist()], arm_base=arm.tolist(),
                             source_paths=list(self.tracker._paths(object_id)), floor_z=float(floor))
                    return None
        except Exception as exc:
            d['query_error'] = type(exc).__name__ + ': ' + str(exc)[:240]
        return result

    def check_carry_endpoint(self, object_id):
        """Check the chosen fallback and exact final pose before legacy mutation."""
        if not self.used_assistance(object_id) or self.grasp.grasp_active or object_id not in self.tracker.known:
            return False
        d = self.last_decision
        try:
            from ..manipulation.semantics import world_transform
            from ..manipulation.legacy_joint_grasp import _orthonormal_pose
            obj = self.tracker.objects.get(object_id)
            arm, floor = self.grasp.arm_base()
            if (not self.grasp.object_reach(object_id).ok
                    or not np.array_equal(self.tracker.objects.bbox(object_id), d['source_bounds'])
                    or not np.array_equal(arm, d['arm_base']) or float(floor) != d['floor_z']
                    or list(self.tracker._paths(object_id)) != d['source_paths']):
                raise ValueError('stale workspace access decision')
            old_p, old_q = _orthonormal_pose(world_transform(self.grasp._stage.GetPrimAtPath(obj.anchor_path())))
            old_p = np.asarray(old_p, float)
            old_q = np.array([old_q.GetReal(), *old_q.GetImaginary()])
            new_p, new_q = self.grasp.preview_carry_pose(object_id)
            members = list(dict.fromkeys(self.carried_ids(object_id)))
            if not members or members[0] != object_id or len(members) > 64:
                raise ValueError('invalid carried-object set')
            ignored = tuple(self.tracker.ignore_prefixes) + tuple(p for oid in members for p in self.tracker._paths(oid))
            endpoint = d['carry_endpoint'] = {'position': np.asarray(new_p).tolist(),
                                              'orientation_wxyz': np.asarray(new_q).tolist(), 'objects': []}
            for oid in members:
                low, high = transformed_bounds(*self.tracker.objects.bbox(oid), old_p, old_q, new_p, new_q)
                ok, blockers = self._box_clear(low, high, ignored)
                endpoint['objects'].append({'object_id': oid, 'bounds': [low.tolist(), high.tolist()],
                                             'clear': ok, 'blockers': blockers})
                if not ok:
                    endpoint['clear'] = False
                    return False
            endpoint['clear'] = True
            return True
        except Exception as exc:
            d['endpoint_error'] = type(exc).__name__ + ': ' + str(exc)[:240]
            return False

    def log_explicit(self, object_id, result):
        d = self.last_decision
        if self.event_log is not None and d is not None and d.get('object_id') == object_id and object_id in self.tracker.known:
            self.event_log.log('magic_grasp_access_decision', object_id=object_id,
                               ok=bool(result is not None and result.ok),
                               final_reason=None if result is None else str(result.reason), decision=copy.deepcopy(d))
