"""InternNav/VLNVerse episode manifests and shortest-path reference generation."""
import gzip
import json
from pathlib import Path
from .grid import xy

def read_json(path):
    p=Path(path)
    with (gzip.open(p,"rt") if p.suffix==".gz" else p.open()) as f:return json.load(f)

def load_episodes(path):
    data=read_json(path)
    rows=data.get("episodes",[data]) if isinstance(data,dict) else data
    if not isinstance(rows,list):raise ValueError("manifest must be an episode list")
    seen=set()
    for row in rows:
        key=(row.get("scene_id"),row.get("episode_id"))
        if row.get("episode_id") is None or key in seen:raise ValueError("missing or duplicate episode ID")
        seen.add(key)
    return rows

def prepare(episode, grid):
    result=dict(episode)
    reference=episode.get("reference_path") or []
    goals=episode.get("goals") or []
    goal=episode.get("goal_position")
    if goal is None and goals:goal=goals[0].get("position") if isinstance(goals[0],dict) else goals[0]
    if goal is None and reference:goal=reference[-1]
    if goal is None:raise ValueError("cannot build shortest path without an evaluator-side goal")
    start=episode.get("start_position")
    if start is None and reference:start=reference[0]
    if start is None:raise ValueError("episode needs start_position")
    route=grid.shortest_path(start,goal)
    result["success_distance"]=float(episode.get("success_distance",1.))
    result["start_position"]=list(xy(start));result["goal_position"]=list(xy(goal))
    result["shortest_path"]=route["path"]
    result["info"]={**episode.get("info",{}),"geodesic_distance":route["distance"],
                    "distance_model":route["distance_model"],"map_sha256":grid.fingerprint}
    if not reference:
        result["reference_path"]=route["path"]
        result["reference_source"]="generated_grid_shortest_path; not an authored instruction-following trajectory"
    else:result["reference_source"]="supplied_authored_trajectory"
    return result

def relative_waypoints(path, measured_pose, max_distance=2.):
    """Convert a private baseline route to bounded public local XY/yaw targets.

    Recompute against measured pose after EACH executed waypoint. Do not send
    oracle route information to the autonomous model baseline.
    """
    import math
    ox,oy,yaw=map(float,measured_pose)
    for point in path:
        dx,dy=xy(point)[0]-ox,xy(point)[1]-oy
        distance=math.hypot(dx,dy)
        if distance<1e-6:continue
        scale=min(1.,max_distance/distance)
        c,s=math.cos(yaw),math.sin(yaw)
        yield {"x":scale*(c*dx+s*dy),"y":scale*(-s*dx+c*dy),"theta":0.}
        # The next command must be recomputed from a fresh measured pose.
        return
