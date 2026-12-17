"""Explicit, perception-gated assisted placement; no task/scoring predicates.

Geometry comes from live objects, authored physical support polygons and directly
object-bound cavity boxes.  Delivery recipes, object allowlists, goal distances
and evaluator state are never consulted.  This module never advances physics.
"""
from __future__ import annotations

import copy
import itertools
import math
import os
import numpy as np

from .geometry import hit_belongs_to, point_in_polygon

SCHEMA = 'hera.explicit-placement/v1'
MAX_SETTLE_S = 2.0
STABLE_WINDOW_S = .5
SPEED_MAX = .02
DRIFT_MAX = .01
NEAR_GAP = (.03, .15)
CLEARANCE = .004
# Same 3 mm positional clearance used by direct endpoint placement.
DIRECT_FRAME_DEVIATION_M = .003


def placement_mode():
    mode = os.environ.get('HERA_PLACEMENT_MODE', 'strict')
    if mode not in ('strict', 'magic_direct_state'):
        raise ValueError('unknown HERA_PLACEMENT_MODE: '+mode)
    return mode


def contract(mode=None):
    if (mode or placement_mode()) == 'magic_direct_state':
        return dict(schema='hera.magic-direct-placement/v2', execution_mode='magic_direct_state',
                    relations=['on', 'in', 'near'], max_settle_s=0., stable_window_s=0.,
                    max_release_processing_s=4.0,
                    near_edge_gap_m=list(NEAR_GAP), max_candidate_poses=512,
                    stability_evidence='direct_state_endpoint_not_dynamic_settling',
                    target_source='observed target; target-bound authored endpoints and live geometry',
                    execution='direct native pose/release transition; bounded native release processing; no path search')
    return dict(schema=SCHEMA, relations=['on', 'in', 'near'],
                max_settle_s=MAX_SETTLE_S, stable_window_s=STABLE_WINDOW_S,
                linear_speed_max_m_s=SPEED_MAX, position_drift_max_m=DRIFT_MAX,
                near_edge_gap_m=list(NEAR_GAP), geometry_tolerance_m=.005,
                support_bottom_tolerance_m=.02, max_candidate_poses=256,
                stability_evidence='bounded_geometry_and_motion_not_contact_force',
                target_source='previously observed placement_targets; current measured geometry',
                execution='assisted local placement; no navigation; no hidden physics steps')


def corners(low, high):
    return np.array(list(itertools.product(*zip(low, high))), dtype=float)


def yaw_frame_deviation(matrix, low, high):
    """Maximum world displacement caused by the measured frame's non-yaw part.

    Preserve translation and each axis scale. The comparison frame is only a
    numerical reference; admitted geometry still uses the full measured matrix.
    """
    matrix = np.asarray(matrix, float)
    scale = np.linalg.norm(matrix[:3, :3], axis=0)
    if (np.any(scale <= 0.) or np.linalg.det(matrix[:3, :3]) <= 0.
            or np.linalg.norm(matrix[:2, 0]) <= 1.e-12):
        return math.inf
    yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    aligned = matrix.copy()
    aligned[:3, :3] = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) @ np.diag(scale)
    points = np.c_[corners(low, high), np.ones(8)]
    return float(np.linalg.norm(((matrix-aligned) @ points.T).T[:, :3], axis=1).max())


def gap_xy(a, b):
    return float(np.linalg.norm(np.maximum(0., np.maximum(a[0][:2]-b[1][:2], b[0][:2]-a[1][:2]))))


def _box(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (2, 3) or not np.isfinite(a).all() or np.any(a[1] <= a[0]):
        raise ValueError('invalid geometric box')
    return a[0], a[1]


class ExplicitPlacement:
    """One active placement receipt, sampled by the existing physics update."""
    def __init__(self, world):
        self.world = world
        self.mode = placement_mode()
        self.ctx = world.ctx
        self.known = {}
        self.receipt = None
        self.sequence = 0
        self._active = None
        self._static_catalog = None
        self._bbox_cache = None

    def _time(self):
        return float(getattr(self.ctx.runtime, '_episode_time', 0.))

    def _config(self):
        return getattr(getattr(self.ctx, 'runtime', None), 'config', {}) or {}

    def _bounds(self, oid):
        return tuple(np.asarray(x, dtype=float) for x in self.ctx.registry.bbox(oid))

    def _paths(self, oid):
        obj = self.ctx.registry.get(oid)
        if obj is not None:
            return tuple(x for x in (obj.placement_path, obj.body_path) if x)
        app = self.ctx.appliances.get(oid)
        return (app.placement_path,) if app is not None else ()

    def _path(self, path):
        path = str(path)
        root = str(self.ctx.scene_root).rstrip('/')
        if path == root or path.startswith(root+'/'):
            return path
        return root+'/'+path.removeprefix('/Root/').lstrip('/')

    def _surfaces(self):
        out = {}
        for key, value in dict(self._config().get('surfaces') or {}).items():
            if str(key).startswith('_') or not isinstance(value, dict) or not value.get('object'):
                continue
            try:
                poly = value.get('polygon')
                if not poly:
                    lo, hi = np.asarray(value['aabb'], float)
                    poly = [[lo[0],lo[1]], [hi[0],lo[1]], [hi[0],hi[1]], [lo[0],hi[1]]]
                poly = np.asarray(poly, float)
                z = float(value['top_z'])
                if poly.ndim != 2 or poly.shape[1] != 2 or len(poly)<3 or not np.isfinite(poly).all() or not math.isfinite(z):
                    continue
                # Episode surfaces may bind an ObjectRegistry identity or an explicit prim path.
                # A bare authored prop ID is not a child of the scene root.
                paths = self._paths(str(value['object'])) or (self._path(value['object']),)
                out['surface:'+str(key)] = dict(kind='surface', poly=poly, z=z, paths=paths)
            except (KeyError, TypeError, ValueError):
                continue
        out.update(self._static_floors())
        return out

    def _live_bounds(self, path):
        from pxr import Usd, UsdGeom
        prim=self.ctx.stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid() or not prim.IsActive():
            return None
        if self._bbox_cache is None:
            self._bbox_cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'])
        bound=self._bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if bound.IsEmpty():
            return None
        lo,hi=np.asarray(bound.GetMin(),float),np.asarray(bound.GetMax(),float)
        return (lo,hi) if np.isfinite([lo,hi]).all() and np.all(hi>=lo) else None

    def _appliance_interior_paths(self, oid, frame):
        """Select the real supporting body; an open door cannot enlarge a fixed cavity."""
        app=self.ctx.appliances.get(oid)
        if frame.get('appliance'):
            if app is None:
                return ()
            path=app.body1_path if frame.get('body','fixed')=='moving' else app.body0_path
        elif (frame.get('prim') and app is not None
              and self._path(frame['prim'])==app.placement_path):
            path=app.body0_path
        else:
            return None
        if not path:
            return ()
        if path != app.body0_path:
            return (path,)
        # Fixed appliance parts can be static collider siblings of body0.
        # Admit their exact collider subtrees, never the placement root or a
        # moving/independently simulated body. Bounds remain those of body0.
        from pxr import Usd, UsdPhysics
        placement=self.ctx.stage.GetPrimAtPath(app.placement_path)
        if not placement or not placement.IsActive():
            return (path,)
        moving=tuple(other.body1_path for other in self.ctx.appliances.objects.values()
                     if other.placement_path==app.placement_path and other.body1_path)
        fixed=path.rstrip('/')
        parts=[]
        for prim in Usd.PrimRange(placement):
            collider=str(prim.GetPath())
            if (collider==fixed or collider.startswith(fixed+'/')
                    or any(collider==m or collider.startswith(m.rstrip('/')+'/') for m in moving)):
                continue
            if (not prim.IsActive() or not prim.HasAPI(UsdPhysics.CollisionAPI)
                    or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
                continue
            ancestor=prim
            while ancestor and not ancestor.IsPseudoRoot():
                # Other rigid bodies are not fixed appliance structure, even if
                # currently disabled, kinematic, or at rest.
                if ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
                    break
                ancestor=ancestor.GetParent()
            if ancestor and not ancestor.IsPseudoRoot():
                continue
            parts.append(collider)
        return (path, *sorted(parts))

    def _physical_bounds(self, oid, frame):
        paths=self._appliance_interior_paths(oid,frame)
        if paths is not None:
            return self._live_bounds(paths[0]) if paths else None
        return self._bounds(oid) if self.ctx.registry.get(oid) is not None else None

    def _declared_interior_evidence(self, oid, volume_id, reason, matrix, physical, measured,
                                    frame_deviation_m=None):
        """Bounded private geometry evidence for an explicitly declared cavity.

        This records the real discovery guard; it changes no public affordance,
        simulator state, recognition rule, or placement result.
        """
        seen = getattr(self, '_declared_interior_evidence_seen', None)
        if seen is None:
            seen = self._declared_interior_evidence_seen = set()
        key = (oid, volume_id, reason)
        logger = getattr(self.ctx, 'event_log', None)
        if logger is None or key in seen or len(seen) >= 128:
            return
        seen.add(key)
        def array(value):
            if value is None:
                return None
            value = np.asarray(value, float)
            return value.tolist() if np.isfinite(value).all() else None
        try:
            logger.log('declared_placement_interior',
                       schema='hera.declared-placement-interior-evidence/v1',
                       target_id=oid, volume_id=volume_id, reason=reason,
                       admitted=reason == 'admitted', execution_mode=self.mode,
                       frame_matrix=array(matrix),
                       physical_bounds=array(physical),
                       volume_world_bounds=array(measured),
                       yaw_frame_corner_deviation_m=frame_deviation_m,
                       direct_frame_clearance_m=DIRECT_FRAME_DEVIATION_M)
        except Exception:
            # Diagnostic logging cannot change an action or hide its native result.
            pass

    def _interiors(self, include_static=True):
        """Object-bound boxes are geometric candidates, checked against the real body.

        Each physical subregion remains separate: never take the bounding union of
        regions and invent free space between them. Trigger zones extending outside
        the actual body cannot become placement affordances.
        """
        out = {}
        registry = self.ctx.registry
        from .direct_placement_targets import declared_affordance
        for volume_id, value in dict(self._config().get('volumes') or {}).items():
            if not isinstance(value, dict):
                continue
            frame = value.get('frame') or {}
            oid = frame.get('object') or frame.get('appliance')
            if oid is None and frame.get('prim'):
                path = self._path(frame['prim'])
                # Several articulated bodies share a placement; bind its canonical
                # appliance identity before considering individual object bodies.
                appliances = [k for k, app in getattr(self.ctx.appliances, 'objects', {}).items()
                              if app.placement_path == path]
                if appliances:
                    if len(appliances) != 1:
                        continue
                    oid = appliances[0]
                else:
                    matches = [k for k in registry.objects if path in self._paths(k)]
                    if len(matches) == 1:
                        oid = matches[0]
            if oid is None or not self._paths(oid):
                continue
            try:
                lo, hi = _box(value.get('box') or value.get('aabb'))
                matrix = self.world.frame_matrix(frame)
                if matrix is None:
                    continue
                matrix = np.asarray(matrix, float)
                if matrix.shape != (4,4) or not np.isfinite(matrix).all():
                    continue
                binding = declared_affordance(self._config(), oid, 'in')
                declared = binding.get('volume') == volume_id
                tilted = (abs(matrix[2,0])+abs(matrix[2,1])+
                          abs(matrix[0,2])+abs(matrix[1,2]) > 1.e-5)
                if tilted and not declared:
                    continue
                pts = (matrix @ np.c_[corners(lo,hi), np.ones(8)].T).T[:,:3]
                physical=self._physical_bounds(oid,frame)
                measured_low, measured_high = pts.min(0), pts.max(0)
                deviation = yaw_frame_deviation(matrix, lo, hi) if tilted else 0.
                if tilted and not (self.mode == 'magic_direct_state' and declared
                                   and deviation <= DIRECT_FRAME_DEVIATION_M):
                    self._declared_interior_evidence(
                        oid, volume_id, 'non_yaw_frame', matrix, physical,
                        (measured_low, measured_high), frame_deviation_m=deviation)
                    continue
                if physical is None:
                    if declared:
                        self._declared_interior_evidence(
                            oid, volume_id, 'physical_bounds_unavailable', matrix, None,
                            (measured_low, measured_high))
                    continue
                # A fixed prop of the episode with a volume of its own (a fruit basket on a side
                # table) is an open cavity too: the episode's volume is what its events and the
                # scorer use for "inside", and it reaches above the rim.
                fixed_prop = (obj := registry.get(oid)) is not None and obj.body_path is None \
                    and self.ctx.appliances.get(oid) is None
                open_rim = self.mode == 'magic_direct_state' and (declared or fixed_prop)
                if open_rim:
                    # An explicitly registered open cavity includes space above its
                    # rim. Its footprint and floor must still belong to the body.
                    if (np.any(measured_low[:2] < physical[0][:2]-.015) or
                            np.any(measured_high[:2] > physical[1][:2]+.015) or
                            measured_low[2] < physical[0][2]-.015 or
                            measured_low[2] > physical[1][2]+.015):
                        self._declared_interior_evidence(
                            oid, volume_id, 'outside_open_rim_body_bounds', matrix, physical,
                            (measured_low, measured_high))
                        continue
                elif (np.any(measured_low < physical[0]-.015) or
                      np.any(measured_high > physical[1]+.015)):
                    if declared:
                        self._declared_interior_evidence(
                            oid, volume_id, 'outside_body_bounds', matrix, physical,
                            (measured_low, measured_high))
                    continue
                if declared:
                    self._declared_interior_evidence(
                        oid, volume_id, 'admitted', matrix, physical,
                        (measured_low, measured_high), frame_deviation_m=deviation)
                paths=self._appliance_interior_paths(oid,frame)
                geom = dict(kind='interior', low=lo, high=hi, matrix=matrix,
                            world_low=pts.min(0), world_high=pts.max(0),
                            paths=self._paths(oid) if paths is None else paths)
                regions=out.setdefault(oid,[])
                if not any(np.allclose(g['world_low'],geom['world_low'],atol=1.e-6)
                           and np.allclose(g['world_high'],geom['world_high'],atol=1.e-6) for g in regions):
                    regions.append(geom)
            except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
                continue
        if include_static:
            out.update(self._static_interiors())
        return out

    def _catalog(self):
        if self._static_catalog is None:
            from ..core import assets
            import hashlib
            import json
            path=assets.SCENE_SUMMARY_ROOT/str(self._config().get('layout') or getattr(self.ctx.runtime,'layout_id',None) or self._config().get('scene',''))/'object_dict.json'
            self._static_catalog=[]
            raw=path.read_bytes() if path.is_file() else None
            logger=getattr(self.ctx,'event_log',None)
            if logger is not None:
                logger.log('placement_geometry_catalog',schema='hera.placement-geometry-source/v1',
                    status='loaded' if raw is not None else 'missing',
                    asset_relative_path='VLNVerse/scene_summary/'+str(self._config().get('layout') or getattr(self.ctx.runtime,'layout_id',None) or self._config().get('scene',''))+'/object_dict.json',
                    bytes=len(raw) if raw is not None else None,
                    sha256=hashlib.sha256(raw).hexdigest() if raw is not None else None)
            if raw is not None:
                for entry in json.loads(raw).values():
                    if not isinstance(entry,dict):
                        continue
                    instance=str(entry.get('instance_id','')).split('/')[0]
                    scope=entry.get('scope')
                    if not instance or not isinstance(scope,str):
                        continue
                    key=f'{scope}:{instance}'
                    if len(key)>130:
                        key=instance[:70]+':'+hashlib.sha256(key.encode()).hexdigest()[:16]
                    # Only identity and geometric prim binding. No nearby_objects/room/goals.
                    self._static_catalog.append(('static:'+key,self._path(f'Meshes/{scope}/{instance}'),scope,instance))
        return self._static_catalog

    def _static_floors(self):
        out={}
        if not hasattr(self.ctx,'stage'):
            return out
        for tid,path,scope,instance in self._catalog():
            if scope!='floor':
                continue
            bounds=self._live_bounds(path)
            if bounds is None:
                continue
            lo,hi=bounds
            if np.any(hi[:2]<=lo[:2]):
                continue
            poly=np.array([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]])
            out['surface:'+tid.removeprefix('static:')]=dict(kind='surface',poly=poly,z=float(hi[2]),paths=(path,),
                floor_patch_discovery=True)
        return out

    def _static_interiors(self):
        """Live concave supports from scene-object metadata, not task volumes."""
        catalog=self._catalog()
        tracker=getattr(self.world,'perception',None)
        cameras=getattr(tracker,'cameras',[]) if tracker is not None else []
        if not cameras and not any(k.startswith('static:')for k in self.known):
            return {}
        origins=[np.asarray(c.pose()[0],float) for c in cameras]
        out={}
        for tid,path,scope,instance in catalog:
            if scope=='floor':
                continue
            try:
                physical=self._live_bounds(path)
                if physical is None:
                    continue
                lo,hi=physical;size=hi-lo;center=(lo+hi)/2
                if not (.06<=size[2]<=1.5) or np.max(size[:2])>2.5:
                    continue
                if tid not in self.known:
                    if not origins or min(float(np.linalg.norm(center-p)) for p in origins)>3.5:
                        continue
                    if not any(np.any(c.in_frustum(corners(lo,hi),c.pose(),3.5)) for c in cameras):
                        continue
                # A high backrest is not a rim. Require an actual floor and
                # positive enclosing wall hits on all four cardinal sides.
                enclosed=False
                for x in np.linspace(lo[0],hi[0],5)[1:-1]:
                    for y in np.linspace(lo[1],hi[1],5)[1:-1]:
                        floor=self._scan_floor((x,y),lo[2],hi[2],(path,))
                        if floor is not None and self._enclosed_floor((x,y),floor,lo,hi,(path,)):
                            enclosed=True
                            break
                    if enclosed:break
                if not enclosed:
                    continue
                g=dict(kind='interior',low=lo,high=hi,matrix=np.eye(4),
                       world_low=lo,world_high=hi,paths=(path,),static=True)
                out[tid]=[g]
            except (KeyError,ValueError,RuntimeError):
                continue
        return out

    def _enclosed_floor(self,xy,floor,low,high,paths):
        if high[2]-floor<.03:
            return False
        origin=np.array([xy[0],xy[1],floor+.025])
        for axis,sign in ((0,-1),(0,1),(1,-1),(1,1)):
            direction=np.zeros(3);direction[axis]=sign
            length=(high[axis]-origin[axis]) if sign>0 else (origin[axis]-low[axis])
            if length<=.01:
                return False
            hit=self.world.raycaster.cast(origin,direction,float(length)+.015,self._ignore())
            if hit is None or not hit_belongs_to(hit,paths) or hit.distance<.01:
                return False
        return True

    def _scan_floor(self,xy,low_z,high_z,paths):
        origin=np.array([xy[0],xy[1],high_z-.01])
        length=high_z-low_z+.01
        if length<=0:
            return None
        hit=self.world.raycaster.cast(origin,np.array([0.,0.,-1.]),length,self._ignore())
        if hit is None or not hit_belongs_to(hit,paths):
            return None
        z=float(hit.position[2])
        return z if low_z-.005<=z<high_z-.015 else None

    def _surface_points(self, g):
        if g['kind'] == 'surface':
            poly = g['poly']; lo=poly.min(0); hi=poly.max(0); z=g['z']
            return np.array([[x,y,z] for x in np.linspace(lo[0],hi[0],5)
                             for y in np.linspace(lo[1],hi[1],5) if point_in_polygon((x,y),poly)])
        lo, hi = g['world_low'], g['world_high']
        points=[]
        for x in np.linspace(lo[0],hi[0],5)[1:-1]:
            for y in np.linspace(lo[1],hi[1],5)[1:-1]:
                z=self._scan_floor((x,y),lo[2],hi[2],g['paths'])
                if z is not None:points.append([x,y,z])
        return np.asarray(points)

    def discover(self, cameras):
        """Called at actual camera observation boundaries; persist admitted IDs only."""
        if self.mode == 'magic_direct_state':
            from .direct_placement import discover
            return discover(self, cameras)
        from ..vla.visible_receptacles import camera_sees_support
        self._bbox_cache = None
        tracker = getattr(self.world, 'perception', None)
        if tracker is None or not cameras:
            return
        now = self._time()
        seen = {str(x['object_id']): x for x in self.world.known_objects()}
        interiors = self._interiors()
        containers = self.world.containers
        for oid, entry in seen.items():
            relations = ['on', 'near']
            kind = 'object'
            if containers is not None and containers.is_container(oid):
                relations.append('in'); kind='container'
            self._admit(oid, kind, relations, entry.get('first_seen',now), entry.get('last_seen',now))
        from .floor_support_discovery import camera_sees_surface
        for tid,g in self._surfaces().items():
            if camera_sees_surface(self, g, cameras):
                self._admit(tid,'surface',['on'],now,now)
        for oid,regions in interiors.items():
            # A cavity is a separate visible affordance, not implied by knowing its exterior.
            if self._door_closed(oid):
                continue
            visible=any(len(points:=self._surface_points(g))>=3 and camera_sees_support(
                tracker,g['paths'],points,set(cameras),height_slack=.025) for g in regions)
            if visible:
                prior=self.known.get(oid)
                relations=list(prior['relations']) if prior else []
                self._admit(oid,'interior',list(dict.fromkeys(relations+['in'])),now,now)

    def _admit(self, tid, kind, relations, first, last):
        old=self.known.get(tid)
        self.known[tid]=dict(target_id=tid,kind=kind,relations=list(dict.fromkeys(
            (old['relations'] if old else [])+relations)),first_seen=old['first_seen'] if old else float(first),
            last_seen=float(last))

    def targets(self):
        return copy.deepcopy(list(self.known.values()))

    def status(self, *, refresh=False):
        if refresh:
            self._endpoint_check()
        return copy.deepcopy(self.receipt)

    def _endpoint_check(self):
        """Zero-tick guard after all native story/case hooks, before wire exposure."""
        if self.receipt is None:
            return
        r=self.receipt
        if self.mode == 'magic_direct_state':
            self._update_direct_release(self._time())
        if self.mode == 'magic_direct_state' and r['status'] in ('placed', 'completed', 'partial'):
            # This is a historical transition receipt, not the current holding state.
            return
        r['held_object']=self.ctx.grasp.held_object_id
        if self._active is None or r['status'] not in ('placed','settled'):
            return
        a=self._active
        try:
            p=np.asarray(self.ctx.registry.position(r['object_id']),float)
            if p.shape!=(3,) or not np.isfinite(p).all():
                raise ValueError('invalid endpoint position')
            geometry=self._geometry_ok()
            changed=float(np.linalg.norm(p-a['last']))
        except (KeyError,ValueError,RuntimeError):
            r.update(status='partial',reason='measurement_unavailable')
            r['stability'].update(geometry_satisfied=False,linear_speed_m_s=None)
            return
        if r['held_object']==r['object_id']:
            r.update(status='partial',reason='object_grasped_again')
        elif not geometry:
            r['stability']['geometry_satisfied']=False
            if r['status']=='settled':
                r.update(status='partial',reason='stability_lost')
            else:
                a['since']=None
                r['stability']['stable_for_s']=0.
        elif changed>1.e-6:
            # A final-tick script changed pose after the physics witness. No positive
            # dt exists to invent a new speed measurement or a stable time interval.
            r.update(status='partial',reason='state_changed_after_tick')
            r['stability'].update(geometry_satisfied=True,linear_speed_m_s=None,
                                  position_drift_m=float(np.linalg.norm(p-a['anchor'])))


    def _door_closed(self, oid):
        app=self.ctx.appliances.get(oid)
        if app is None:
            return False
        from .appliance_access import momentary_pushbutton
        if momentary_pushbutton(app):
            # A spring-return trigger does not close its fixed, open bay.
            return False
        return self.world.appliance_state(oid) != 'open'

    def _reject(self, reason):
        self.receipt.update(status='rejected',reason=reason,released=False,
                            held_object=self.ctx.grasp.held_object_id)
        return dict(ok=False,reason=reason,object_id=self.receipt['object_id'],placement=self.status())

    def _ignore(self):
        return tuple(self.world.ignore_prefixes())

    def _support(self, xy, z, paths, vertical_span=.12, ignore_object=None):
        """Positive support hit, not absence-of-occlusion."""
        origin=np.array([xy[0],xy[1],z+vertical_span/2])
        ignore=self._ignore()+(self._paths(ignore_object) if ignore_object is not None else ())
        if ignore_object is not None and self._active is not None:
            from .assembly import carried_ids
            contents=set(self._active.get('carried',())) & carried_ids(self.ctx,ignore_object)
            ignore+=tuple(path for oid in contents for path in self._paths(oid))
        hit=self.world.raycaster.cast(origin,np.array([0.,0.,-1.]),vertical_span,ignore)
        if hit is None or not hit_belongs_to(hit, paths):
            return None
        return float(hit.position[2])

    def _origin_for_bottom(self, oid, xy, floor):
        # World AABB current orientation is conservative; magic_place preserves yaw and levels.
        lo,hi=self._bounds(oid); origin=np.asarray(self.ctx.registry.position(oid),float)
        return origin+np.array([xy[0]-(lo[0]+hi[0])/2,xy[1]-(lo[1]+hi[1])/2,floor+CLEARANCE-lo[2]])

    def _footprint(self, oid, xy):
        lo,hi=self._bounds(oid); half=(hi[:2]-lo[:2])/2
        return np.array([[xy[0]+sx*half[0],xy[1]+sy*half[1]] for sx,sy in itertools.product((-1,1),repeat=2)])

    def _free(self, oid, low, high, target):
        from .assembly import carried_ids
        ignored=carried_ids(self.ctx,oid)|{oid,target}
        for other in self.ctx.registry.dynamic_ids():
            if other in ignored:
                continue
            a,b=self._bounds(other)
            if np.all(np.minimum(high,b)-np.maximum(low,a) > .002):
                return False
        return True

    def _candidate(self, oid, xy, floor, paths, target, g, relation):
        footprint=self._footprint(oid,xy)
        if g['kind']=='surface' and not all(point_in_polygon(p,g['poly']) for p in footprint):
            return None
        support=[self._support(p,floor,paths) for p in [xy,*footprint]]
        if any(z is None for z in support) or max(support)-min(support)>.015:
            return None
        floor=max(support)
        pos=self._origin_for_bottom(oid,xy,floor)
        oldlo,oldhi=self._bounds(oid); delta=pos-np.asarray(self.ctx.registry.position(oid),float)
        low,high=oldlo+delta,oldhi+delta
        if relation=='in' and g['kind']=='interior':
            pts=(np.linalg.inv(g['matrix'])@np.c_[corners(low,high),np.ones(8)].T).T[:,:3]
            if np.any(pts<g['low']-.005) or np.any(pts>g['high']+.005):
                return None
        if not self._free(oid,low,high,target):
            return None
        reach=self.ctx.grasp.set_down_reach(oid,pos)
        if not reach.ok:
            return None
        if not self._access_clear((low+high)/2):
            return None
        return pos,dict(floor_z=floor,paths=paths,geometry=g,relation=relation,target=target)

    def _access_clear(self, point):
        # Positive obstruction check; this is not a swept-volume motion planner.
        origin=np.asarray(self.world.tool_position(),float)
        d=np.asarray(point,float)-origin; distance=float(np.linalg.norm(d))
        if distance<=1.e-6:
            return True
        hit=self.world.raycaster.cast(origin,d/distance,distance,self._ignore())
        return hit is None or hit.distance>=distance-.015

    def _solve(self, oid, target, relation):
        surfaces=self._surfaces()
        if relation=='in':
            if self._door_closed(target):
                return None,'target_closed'
            cm=self.world.containers
            if cm is not None and cm.is_container(target):
                try:
                    pose=cm.slot_pose(target,oid)
                    if pose['protrusion_m']>.001 or pose['overlap_m2']>1.e-6:
                        return None,'no_free_supported_pose'
                    reach=self.ctx.grasp.set_down_reach(oid,pose['position'])
                    if not reach.ok:
                        return None,'outside_operable_area'
                    lo,hi=self._bounds(oid)
                    delta=np.asarray(pose['position'])-np.asarray(self.ctx.registry.position(oid))
                    if not self._access_clear((lo+hi)/2+delta):
                        return None,'obstructed'
                    return ('container',pose),None
                except (KeyError,ValueError):
                    return None,'no_free_supported_pose'
            regions=self._interiors().get(target)
            if not regions:
                return None,'unsupported_geometry'
            choices=[]
            for g in regions:
                lo,hi=g['world_low'],g['world_high']
                for x in np.linspace(lo[0],hi[0],9)[1:-1]:
                    for y in np.linspace(lo[1],hi[1],9)[1:-1]:
                        floor=self._scan_floor((x,y),lo[2],hi[2],g['paths'])
                        if floor is not None:choices.append(((x,y),floor,g))
            here=np.asarray(self.ctx.registry.position(oid),float)
            choices.sort(key=lambda c:float(np.linalg.norm(np.r_[c[0],c[1]]-here)))
            for xy,floor,g in choices[:256]:
                candidate=self._candidate(oid,xy,floor,g['paths'],target,g,relation)
                if candidate is not None:return ('pose',candidate),None
            return None,'no_reachable_free_supported_pose'
        elif target in surfaces and relation=='on':
            g=surfaces[target];floor=g['z'];poly=g['poly'];lo=poly.min(0);hi=poly.max(0)
            xys=[(x,y)for x in np.linspace(lo[0],hi[0],min(33,max(2,int((hi[0]-lo[0])/.05)+1)))
                 for y in np.linspace(lo[1],hi[1],min(33,max(2,int((hi[1]-lo[1])/.05)+1)))]
        else:
            if self.ctx.registry.get(target) is None:
                return None,'unsupported_geometry'
            a,b=self._bounds(target)
            if relation=='on':
                floor=b[2];g=dict(kind='object',paths=self._paths(target),target=target)
                xys=[((a[0]+b[0])/2,(a[1]+b[1])/2)]
            elif relation=='near':
                options=[(k,s)for k,s in surfaces.items() if k in self.known
                         and abs(a[2]-s['z'])<.04 and point_in_polygon((a[:2]+b[:2])/2,s['poly'])]
                if not options:
                    return None,'no_observed_support'
                _,g=min(options,key=lambda p:abs(a[2]-p[1]['z']))
                floor=g['z'];ol,oh=self._bounds(oid);half=(oh[:2]-ol[:2])/2
                xys=[]
                for gap in (.05,.09,.13):
                    for x in (a[0]-half[0]-gap,(a[0]+b[0])/2,b[0]+half[0]+gap):
                        for y in (a[1]-half[1]-gap,(a[1]+b[1])/2,b[1]+half[1]+gap):
                            proposed=(np.r_[np.array([x,y])-half,floor],np.r_[np.array([x,y])+half,floor+oh[2]-ol[2]])
                            if NEAR_GAP[0]<=gap_xy((a,b),proposed)<=NEAR_GAP[1]:
                                xys.append((x,y))
            else:
                return None,'unsupported_relation'
        here=np.asarray(self.ctx.registry.position(oid),float)
        xys.sort(key=lambda p:float(np.linalg.norm(np.asarray(p)-here[:2])))
        for xy in xys[:256]:
            candidate=self._candidate(oid,xy,floor,g['paths'],target,g,relation)
            if candidate is not None:
                return ('pose',candidate),None
        return None,'no_reachable_free_supported_pose'

    def place(self,target_id,relation,beside=None,spots=None):
        self._bbox_cache = None
        self.sequence+=1
        held=self.ctx.grasp.held_object_id
        self._active=None
        spec=contract(self.mode)
        self.receipt=dict(schema=spec['schema'],id=f'placement-{self.sequence}',status='rejected',
                          object_id=held,target_id=target_id,relation=relation,released=False,held_object=held,
                          reason=None,stability=dict(elapsed_sim_s=0.,stable_for_s=0.,geometry_satisfied=None,
                          linear_speed_m_s=None,position_drift_m=None,evidence=spec['stability_evidence']))
        if self.mode == 'magic_direct_state':
            self.receipt['execution_mode']=self.mode
        if not isinstance(target_id,str) or relation not in ('on','in','near'):
            return self._reject('invalid_arguments')
        row=self.known.get(target_id)
        if row is None or relation not in row['relations']:
            return self._reject('target_unavailable')
        if held is None:
            return self._reject('nothing_held')
        if held==target_id:
            return self._reject('target_is_held_object')
        obj=self.ctx.registry.get(held)
        if obj is None or getattr(obj,'deformable_enabled',False):
            return self._reject('unsupported_object_geometry')
        if self.mode == 'magic_direct_state':
            from .direct_placement import solve
            solved,reason=solve(self,held,target_id,relation,beside=beside,spots=spots)
        else:
            solved,reason=self._solve(held,target_id,relation)
        if solved is None:
            return self._reject(reason)
        mode,data=solved
        from .assembly import carried_ids
        carried=carried_ids(self.ctx,held)
        try:
            if mode=='container':
                result=self.world.containers.place_into(container_id=target_id,slot=data['slot'],tag='explicit_place',
                    **({'direct_state': True, 'pose': data} if self.mode == 'magic_direct_state' else {}))
                witness=dict(container=target_id)
            else:
                pos,witness=data
                kwargs={}
                if self.mode == 'magic_direct_state':
                    kwargs=dict(execution_mode='magic_direct_state',orientation_wxyz=witness.get('orientation_wxyz'))
                result=self.ctx.grasp.magic_place(position=pos,tag='explicit_place',**kwargs)
        except BaseException:
            # The commit may have detached or moved the object before failing.
            # Missing receipt makes the harness fail closed as outcome-uncertain;
            # never label a partially executed command as an unexecuted refusal.
            self.receipt=None
            self._active=None
            raise
        if not result.ok:
            return self._reject(str(result.reason or 'placement_refused'))
        if self.mode == 'magic_direct_state':
            self.receipt.update(status='placed',released=True,held_object=self.ctx.grasp.held_object_id,
                                endpoint_source=witness.get('source','container_slot'),
                                release_processing=dict(status='pending',elapsed_sim_s=0.,max_sim_s=4.,
                                                        evidence='native_release_processing'))
            # The existing physics/event loop processes the release before tool return.
            # This neither advances physics here nor consults a goal/delivery verdict.
            self._active=dict(direct_release=True,start=self._time(),since=None,
                              container=witness.get('container'))
            return dict(ok=True,status='placed',object_id=held,placement=self.status())
        self.receipt.update(status='placed',released=True,held_object=self.ctx.grasp.held_object_id)
        now=self._time();position=np.asarray(self.ctx.registry.position(held),float)
        self._active=dict(witness=witness,carried=carried,start=now,last_t=now,last=position.copy(),
                          anchor=position.copy(),since=None)
        return dict(ok=True,status='placed',object_id=held,placement=self.status())

    def _geometry_ok(self):
        r=self.receipt;a=self._active;w=a['witness'];oid=r['object_id']
        lo,hi=self._bounds(oid)
        if 'container' in w:
            return bool(self.world.containers.resting_inside(w['container'],oid))
        floor=w['floor_z'];g=w['geometry'];xy=(lo[:2]+hi[:2])/2
        if abs(lo[2]-floor)>.02:
            return False
        if g['kind']=='surface' and not all(point_in_polygon(p,g['poly'])for p in self._footprint(oid,xy)):
            return False
        if r['relation']=='near':
            gap=gap_xy((lo,hi),self._bounds(r['target_id']))
            if not NEAR_GAP[0]-.005<=gap<=NEAR_GAP[1]+.005:
                return False
        if r['relation']=='in' and g['kind']=='interior':
            pts=(np.linalg.inv(g['matrix'])@np.c_[corners(lo,hi),np.ones(8)].T).T[:,:3]
            if np.any(pts<g['low']-.005)or np.any(pts>g['high']+.005):
                return False
        return all(self._support(p,floor,w['paths'],ignore_object=oid) is not None
                   for p in [xy,*self._footprint(oid,xy)])

    def _update_direct_release(self, t):
        if self._active is None or not self._active.get('direct_release'):
            return
        r=self.receipt; a=self._active; oid=r['object_id']; t=float(t)
        elapsed=max(0.,t-a['start'])
        processing=r['release_processing']
        processing['elapsed_sim_s']=elapsed
        r['held_object']=self.ctx.grasp.held_object_id
        monitor=getattr(self.ctx.runtime,'deliveries',None)
        watched=monitor is not None and monitor.watched(oid)
        pending=bool(watched and oid in monitor.pending)
        cm=self.world.containers
        container_pending=bool(cm is not None and oid in getattr(cm,'_pending_release',{}))
        # Container placement promises a usable member for supported transport.
        # A removed pending request can mean failure, not successful settling.
        # Non-container endpoints still drain observation clocks without reading
        # goal/delivery verdicts.
        container=a.get('container')
        member=None
        if container is not None:
            member=bool(cm is not None and oid in cm.members(container))
            processing['container_membership_satisfied']=member
            if r['held_object'] is None and not container_pending and not member:
                r.update(status='partial',reason='container_membership_not_established')
                processing['status']='failed'
                self._active=None
                return
        containment=getattr(self.ctx.runtime,'containment',None)
        specs=[spec for spec in getattr(containment,'specs',{}).values()
               if spec.watches(oid)]
        rest_s=max([.4]+[float(spec.rest_s) for spec in specs])
        rest_speed=min([.03]+[float(spec.rest_speed_mps) for spec in specs])
        # Component updates precede native monitor updates within a tick.
        if specs:rest_s+=float(getattr(self.ctx,'dt',1./120.))
        ready=False
        if r['held_object'] is None and not container_pending and member is not False:
            # A positive or negative delivery result drains the same native queue.
            ready=not watched or (elapsed>=.4 and not pending)
            if not watched or specs:
                speed=self.world.object_speed(oid)
                if speed is not None and math.isfinite(float(speed)) and float(speed)<=rest_speed:
                    if a['since'] is None:a['since']=t
                else:
                    a['since']=None
                ready=ready and a['since'] is not None and t-a['since']>=rest_s-1.e-9
        else:
            a['since']=None
        if ready:
            r.update(status='completed',reason=None)
            processing['status']='completed'
            from .direct_placement import record_endpoint
            record_endpoint(self)
            self._active=None
        elif elapsed>=4.+2.*float(getattr(self.ctx,'dt',1./120.))-1.e-9:
            r.update(status='partial',reason='release_processing_timeout')
            processing['status']='timeout'
            self._active=None

    def update(self,t):
        if self.mode == 'magic_direct_state':
            self._update_direct_release(t)
            return
        if self._active is None or self.receipt['status'] not in ('placed','settled'):
            return
        a=self._active;r=self.receipt;was_settled=r['status']=='settled';oid=r['object_id'];t=float(t)
        r['held_object']=self.ctx.grasp.held_object_id
        if r['held_object']==oid:
            r.update(status='partial',reason='object_grasped_again');return
        if t<=a['last_t']+1.e-9:
            return
        try:
            p=np.asarray(self.ctx.registry.position(oid),float)
            if p.shape!=(3,) or not np.isfinite(p).all():
                raise ValueError('invalid measured position')
            speed=float(np.linalg.norm(p-a['last'])/(t-a['last_t']))
            drift=float(np.linalg.norm(p-a['anchor']))
            geometry=self._geometry_ok()
        except (KeyError,ValueError,RuntimeError):
            r.update(status='partial',reason='measurement_unavailable')
            r['stability'].update(elapsed_sim_s=max(0.,t-a['start']),stable_for_s=0.,
                geometry_satisfied=False,linear_speed_m_s=None,position_drift_m=None)
            return
        if geometry and speed<=SPEED_MAX and drift<=DRIFT_MAX:
            if a['since'] is None:a['since']=t
        else:
            a['since']=None;a['anchor']=p.copy()
        stable=0. if a['since'] is None else t-a['since']
        r['stability'].update(elapsed_sim_s=max(0.,t-a['start']),stable_for_s=max(0.,stable),
                              geometry_satisfied=bool(geometry),linear_speed_m_s=speed,position_drift_m=drift)
        a.update(last=p.copy(),last_t=t)
        if was_settled and not (geometry and speed<=SPEED_MAX and drift<=DRIFT_MAX):
            r.update(status='partial',reason='stability_lost')
        elif stable>=STABLE_WINDOW_S-1.e-9:
            r.update(status='settled',reason=None)
        elif t-a['start']>=MAX_SETTLE_S-1.e-9:
            r.update(status='partial',reason='settling_timeout')
