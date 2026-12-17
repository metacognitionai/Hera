"""Map builders. Unknown space is blocked; all maps carry source provenance."""
from .grid import OccupancyGrid

def _field(hit, name, default=None):
    """A field of a native query hit. Isaac returns hit objects with attributes; tests use dicts."""
    value = getattr(hit, name, None)
    if value is None and hasattr(hit, "get"):
        value = hit.get(name)
    return default if value is None else value


def from_stage(stage, bounds, resolution, robot_radius, *, floor_z, body_height, exclude_paths=()):
    """Conservative collision-AABB map for an already composed USD stage.

    No simulation, rendering or asset mutation. Bounds are world metres.
    This represents a fixed-height circular footprint, not a navmesh or the
    full moving arm envelope. Rebuild after door/furniture state changes.
    """
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    if body_height<=0:raise ValueError("body height must be positive")
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy])
    metres=float(UsdGeom.GetStageMetersPerUnit(stage))
    obstacles=[];paths=[]
    for prim in stage.Traverse():
        name=str(prim.GetPath())
        if any(name==p or name.startswith(p+"/") for p in exclude_paths):continue
        if not prim.IsActive() or not prim.HasAPI(UsdPhysics.CollisionAPI):continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():continue
        box=cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():continue
        lo,hi=box.GetMin()*metres,box.GetMax()*metres
        if hi[2]<=floor_z+.03 or lo[2]>=floor_z+body_height:continue
        obstacles.append([lo[0],lo[1],hi[0],hi[1]]);paths.append(name)
    return OccupancyGrid.from_boxes(bounds,obstacles,resolution,robot_radius,
        {"builder":"usd_collision_aabb_conservative","stage":str(stage.GetRootLayer().identifier),
         "meters_per_unit":metres,"floor_z":floor_z,"body_height":body_height,
         "excluded_paths":list(exclude_paths),"collision_prims":paths,
         "limits":"AABB conservative floor slice; not a full articulated-body reachability proof"})

def sampled_grid(bounds, resolution, robot_radius, is_free, provenance):
    """Native/navmesh adapter: caller certifies clearance/support at each XY.

    is_free must test the supplied footprint radius, support floor, and body
    height in its native backend. Such a grid is already footprint-inflated.
    """
    import math
    x0,y0,x1,y1=map(float,bounds)
    if x1<=x0 or y1<=y0 or resolution<=0:raise ValueError("invalid map bounds/resolution")
    w,h=math.ceil((x1-x0)/resolution),math.ceil((y1-y0)/resolution)
    blocked=[[not is_free(x0+(x+.5)*resolution,y0+(y+.5)*resolution,robot_radius)
              for x in range(w)] for y in range(h)]
    return OccupancyGrid(blocked,resolution,(x0,y0),robot_radius,provenance,True)

def from_physx(query, bounds, resolution, robot_radius, *, floor_z, body_height,
               exclude_paths=(), vector=tuple, quaternion=tuple, support_tolerance=.03, ground_clearance=.03,
               support_fallback=None):
    """Native query-only map: supported floor plus a conservative square body envelope.

    For Isaac bindings pass vector=lambda v: carb.Float3(*v) and
    quaternion=lambda q: carb.Float4(*q). Call on the simulator thread.
    No render, teleport, physics step, or geometry mutation is performed.
    """
    import math
    import numbers
    if robot_radius<=0 or body_height<=.06:raise ValueError("positive body envelope required")
    def excluded(path):
        return any(path==p or path.startswith(p+"/") for p in exclude_paths)
    def is_free(x,y,r):
        supports=[];ray_calls=0;errors=[]
        def floor_hit(hit):
            nonlocal ray_calls
            ray_calls+=1
            path=str(_field(hit,"collision") or _field(hit,"rigidBody") or "")
            if not path:
                errors.append("missing support collider identity");return True
            pos=_field(hit,"position");normal=_field(hit,"normal")
            if pos is None or normal is None:
                errors.append("incomplete support hit");return True
            if not excluded(path) and abs(float(pos[2])-floor_z)<=support_tolerance and float(normal[2])>=.9:
                supports.append(path)
            return True
        hit=query.raycast_all(vector((x,y,floor_z+.15)),vector((0.,0.,-1.)),.3,floor_hit)
        if errors or not isinstance(hit,(bool,)) or hit!=(ray_calls>0):
            raise ValueError("incomplete native support callbacks")
        if not supports and not (support_fallback is not None and support_fallback(x, y)):return False
        blockers=[];calls=0
        def overlap_hit(hit):
            nonlocal calls
            calls+=1
            path=str(_field(hit,"collision") or _field(hit,"rigidBody") or "")
            if not path:
                errors.append("missing overlap collider identity");return True
            if not excluded(path):blockers.append(path)
            return True
        # Cover the entire map cell, not just its centre.
        half=r+resolution/2
        # support_tolerance / ground_clearance: defaults are the navigation benchmark's; the planning
        # interface passes larger ones so that a rug or a door threshold is floor, not an obstacle.
        count=query.overlap_box(vector((half,half,(body_height-ground_clearance-.03)/2)),
                               vector((x,y,floor_z+ground_clearance+(body_height-ground_clearance-.03)/2)),
                               quaternion((0.,0.,0.,1.)),overlap_hit,False)
        if errors or isinstance(count,bool) or not isinstance(count,numbers.Integral) or count!=calls:
            raise ValueError("incomplete native overlap callbacks")
        return not blockers
    return sampled_grid(bounds,resolution,robot_radius,is_free,
        {"builder":"native_physx_supported_box_envelope","floor_z":floor_z,
         "body_height":body_height,"footprint":"conservative_square",
         "excluded_paths":list(exclude_paths),"geometry_support_fallback":support_fallback is not None,
         "dynamic_state":"snapshot; rebuild after scene changes"})
