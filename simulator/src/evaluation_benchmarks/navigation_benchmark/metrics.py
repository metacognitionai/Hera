"""VLN metric contract with explicit upstream compatibility and standard DTW.

InternNav/VLNVerse Isaac's 'ndtw' is a nearest-reference Gaussian average,
not dynamic time warping. Preserve it as upstream_ndtw; nDTW below uses DTW.
Ground-truth-free splits remain unscored, never zeros or fabricated shortest paths.
"""
import math
from .grid import xy

def length(path):
    return sum(math.dist(xy(a),xy(b)) for a,b in zip(path,path[1:]))

def resample(path, spacing=.1):
    if not math.isfinite(spacing) or spacing <= 0: raise ValueError("invalid path spacing")
    points=[xy(p) for p in path]
    if not points: return []
    result=[points[0]]; travelled=0.; next_at=spacing
    for a,b in zip(points,points[1:]):
        segment=math.dist(a,b)
        if segment<1e-12:continue
        while next_at <= travelled+segment+1e-12:
            t=min(1.,max(0.,(next_at-travelled)/segment))
            result.append((a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t))
            next_at+=spacing
        travelled+=segment
    if math.dist(result[-1],points[-1])>1e-9:result.append(points[-1])
    return result

def dtw(a,b):
    if not a or not b: return math.inf
    prev=[0.]+[math.inf]*len(b)
    for p in a:
        row=[math.inf]
        for j,q in enumerate(b,1):
            row.append(math.dist(xy(p),xy(q))+min(prev[j],row[-1],prev[j-1]))
        prev=row
    return prev[-1]

def evaluate(episode, samples, grid=None, *, stop_called=False, fail_reason="", require_stop=True, spacing=.1):
    if not samples: raise ValueError("trajectory must include its measured initial pose")
    path=[xy(s["position"] if isinstance(s,dict) else s) for s in samples]
    radius=float(episode.get("success_distance",1.))
    if not math.isfinite(radius) or radius<=0: raise ValueError("success_distance must be positive metres")
    result=dict(episode_id=episode.get("episode_id"),trajectory_id=episode.get("trajectory_id"),
                scene_id=episode.get("scene_id"),split=episode.get("split","unspecified"),
                TL=length(path),steps=len(path)-1,pred_path=[list(p) for p in path],
                success_distance=radius,stop_called=bool(stop_called),require_stop=require_stop,
                fail_reason=fail_reason,validity="valid",issues=[],reference_path=episode.get("reference_path",[]))
    if isinstance(samples[0],dict):
        ts=[float(s["sim_time"]) for s in samples]
        if any(not math.isfinite(t) for t in ts) or any(b<a for a,b in zip(ts,ts[1:])):
            raise ValueError("trajectory simulation time must be finite and monotonic")
        result["sim_duration_s"]=ts[-1]-ts[0]
        if all("collision" in s for s in samples):
            result["collision_samples"]=sum(bool(s["collision"]) for s in samples)
        else: result["collision_samples"]=None
    reference=episode.get("reference_path") or []
    goals=episode.get("goals") or []
    goal=episode.get("goal_position")
    if goal is None and goals: goal=goals[0].get("position") if isinstance(goals[0],dict) else goals[0]
    if goal is None and reference: goal=reference[-1]
    if goal is None:
        result.update(validity="unscored",issues=["goal unavailable in held-out split"])
        result.update({k:None for k in ("NE","OSR","SR","SPL","SoftSPL","nDTW","sDTW","CLS","upstream_ndtw","shortest_path_length")})
        return result
    goal=xy(goal)
    start=xy(episode.get("start_position",path[0]))
    if math.dist(start,path[0])>1e-5:
        result["validity"]="invalid";result["issues"].append("measured start does not match episode start")
    euclidean=[math.dist(p,goal) for p in path]
    distance_model="supplied_geodesic"
    if grid is not None:
        shortest=grid.distance(start,goal)
        distances=[grid.distance(p,goal) for p in path]
        distance_model="footprint_grid_8_connected"
        result["map_sha256"]=grid.fingerprint
        if any(not grid.segment_free(a,b) for a,b in zip(path,path[1:])) or not grid.free(grid.cell(path[0])):
            result["validity"]="invalid";result["issues"].append("measured trajectory crosses nonnavigable map cells")
    else:
        shortest=(episode.get("info") or {}).get("geodesic_distance")
        distances=euclidean
        result["issues"].append("NE/OSR use Euclidean distance without a supplied map")
    if shortest is None or not math.isfinite(float(shortest)) or float(shortest)<0:
        result["validity"]="invalid";result["issues"].append("missing or unreachable shortest-path distance")
        shortest=None
    result["distance_model"]=distance_model
    result["shortest_path_length"]=shortest
    result["NE"]=distances[-1] if math.isfinite(distances[-1]) else None
    result["Euclidean_NE"]=euclidean[-1]
    success=distances[-1]<radius and (bool(stop_called) or not require_stop)
    result["SR"]=float(success);result["OSR"]=float(min(distances)<radius)
    result["upstream_success"]=float(euclidean[-1]<radius)
    result["upstream_osr"]=float(min(euclidean)<radius)
    if shortest is not None:
        denom=max(shortest,result["TL"])
        efficiency=shortest/denom if denom>0 else 1.
        result["SPL"]=float(success)*efficiency
        progress=max(0.,1.-distances[-1]/shortest) if shortest>0 else float(distances[-1]<radius)
        result["SoftSPL"]=progress*efficiency
    else:result["SPL"]=result["SoftSPL"]=None
    if reference:
        pred,ref=resample(path,spacing),resample(reference,spacing)
        result["nDTW"]=math.exp(-dtw(pred,ref)/(len(ref)*radius))
        result["sDTW"]=float(success)*result["nDTW"]
        coverage=sum(math.exp(-min(math.dist(r,p) for p in pred)/radius) for r in ref)/len(ref)
        expected=coverage*length(reference)
        result["CLS"]=coverage*(expected/(expected+abs(expected-result["TL"])) if expected>0 else float(result["TL"]==0))
        result["upstream_ndtw"]=sum(math.exp(-min(math.dist(p,xy(r)) for r in reference)**2/(2*radius**2)) for p in path)/len(path)
        result["dtw_sampling_m"]=spacing
    else:result.update(nDTW=None,sDTW=None,CLS=None,upstream_ndtw=None)
    # Missing/invalid reference evidence must never produce a headline success.
    if result["validity"]!="valid":
        for k in ("SR","OSR","SPL","SoftSPL","nDTW","sDTW","CLS"):result[k]=None
    return result

def aggregate(results):
    rows=list(results);valid=[r for r in rows if r["validity"]=="valid"]
    out={"planned":len(rows),"valid":len(valid),"invalid":sum(r["validity"]=="invalid" for r in rows),
         "unscored":sum(r["validity"]=="unscored" for r in rows),"metrics":{},"by_split":{}}
    for k in ("NE","Euclidean_NE","TL","SR","OSR","SPL","SoftSPL","nDTW","sDTW","CLS","upstream_ndtw"):
        values=[r[k] for r in valid if r.get(k) is not None]
        out["metrics"][k]={"mean":sum(values)/len(values) if values else None,"count":len(values)}
    out["FR"]=sum(r.get("fail_reason")=="fall" for r in valid)/len(valid) if valid else None
    out["StR"]=sum(r.get("fail_reason")=="stuck" for r in valid)/len(valid) if valid else None
    out["failure_reasons"]={}
    for r in rows:
        key=r.get("fail_reason") or ("success" if r.get("SR")==1 else r["validity"])
        out["failure_reasons"][key]=out["failure_reasons"].get(key,0)+1
    for key in sorted({r.get("split","unspecified") for r in rows}):
        group=[r for r in valid if r.get("split","unspecified")==key]
        out["by_split"][key]={"count":len(group),"SR":sum(r["SR"] for r in group)/len(group) if group else None}
    return out
