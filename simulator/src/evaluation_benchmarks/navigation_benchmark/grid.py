"""Metric eight-neighbour shortest paths on a footprint-inflated occupancy grid.

Uses InternNav/VLNVerse's grid planning convention, with geometric edge cost
only for the evaluation denominator. No clearance/heading heuristic cost is
included in SPL. Diagonal corner cutting and disconnected fallback are refused.
"""
from dataclasses import dataclass, field
import hashlib
import heapq
import json
import math

def xy(value):
    p = tuple(float(x) for x in value[:2])
    if len(p) != 2 or not all(math.isfinite(x) for x in p):
        raise ValueError("expected finite world XY")
    return p

@dataclass
class OccupancyGrid:
    blocked: list
    resolution: float
    origin: tuple = (0., 0.)
    robot_radius: float = 0.
    provenance: dict = field(default_factory=dict)
    inflated: bool = False

    def __post_init__(self):
        self.resolution = float(self.resolution)
        self.robot_radius = float(self.robot_radius)
        self.origin = xy(self.origin)
        if not math.isfinite(self.resolution) or self.resolution <= 0:
            raise ValueError("resolution must be positive metres")
        if not math.isfinite(self.robot_radius) or self.robot_radius < 0:
            raise ValueError("robot radius must be nonnegative")
        if not self.blocked or not self.blocked[0]:
            raise ValueError("empty occupancy grid")
        self.height, self.width = len(self.blocked), len(self.blocked[0])
        if any(len(r) != self.width for r in self.blocked):
            raise ValueError("ragged occupancy grid")
        if any(v not in (0, 1, False, True) for r in self.blocked for v in r):
            raise ValueError("blocked uses 0=free, 1=blocked; convert upstream pixels explicitly")
        self.blocked = [[bool(v) for v in r] for r in self.blocked]
        if not self.inflated and self.robot_radius:
            # Conservative cell-area clearance, including map boundaries.
            source = self.blocked
            r = self.robot_radius / self.resolution
            n = math.ceil(r + .5)
            offsets = [(dx, dy) for dy in range(-n,n+1) for dx in range(-n,n+1)
                       if math.hypot(max(abs(dx)-.5,0), max(abs(dy)-.5,0)) <= r]
            self.blocked = [[any(not (0 <= x+dx < self.width and 0 <= y+dy < self.height)
                                     or source[y+dy][x+dx] for dx,dy in offsets)
                             for x in range(self.width)] for y in range(self.height)]
        self.inflated = True

    @classmethod
    def from_dict(cls, data):
        return cls(**{k:data[k] for k in ("blocked","resolution","origin","robot_radius","provenance","inflated") if k in data})

    @classmethod
    def from_upstream(cls, pixels, resolution, origin, robot_radius, free_values=(2,), **kwargs):
        # Upstream: 255 obstacle, 2 navigable, 0 unknown; unknown stays blocked.
        return cls([[0 if v in free_values else 1 for v in row] for row in pixels],
                   resolution, origin, robot_radius, **kwargs)

    def to_dict(self):
        return dict(blocked=[[int(v) for v in r] for r in self.blocked],
                    resolution=self.resolution, origin=list(self.origin),
                    robot_radius=self.robot_radius, inflated=True, provenance=self.provenance)

    @property
    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.to_dict(),sort_keys=True).encode()).hexdigest()

    def cell(self, position):
        x,y = xy(position)
        return math.floor((x-self.origin[0])/self.resolution), math.floor((y-self.origin[1])/self.resolution)

    def world(self, cell):
        x,y = cell
        return (self.origin[0]+(x+.5)*self.resolution,self.origin[1]+(y+.5)*self.resolution)

    def free(self, cell):
        x,y = cell
        return 0 <= x < self.width and 0 <= y < self.height and not self.blocked[y][x]

    def neighbours(self, cell):
        x,y = cell
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            q=(x+dx,y+dy)
            if self.free(q) and (not dx or not dy or (self.free((x+dx,y)) and self.free((x,y+dy)))):
                yield q, self.resolution*math.hypot(dx,dy)

    def segment_free(self, start, end):
        # Dense sampling plus cell transition checks prohibit diagonal squeezing.
        a,b=xy(start),xy(end)
        n=max(1,math.ceil(math.dist(a,b)/(self.resolution*.25)))
        cells=[self.cell((a[0]+(b[0]-a[0])*i/n,a[1]+(b[1]-a[1])*i/n)) for i in range(n+1)]
        for c in cells:
            if not self.free(c): return False
        for p,q in zip(cells,cells[1:]):
            if p[0]!=q[0] and p[1]!=q[1] and (not self.free((p[0],q[1])) or not self.free((q[0],p[1]))):
                return False
        return True

    def shortest_path(self, start, goal):
        a,b=self.cell(start),self.cell(goal)
        if not self.free(a): raise ValueError("start outside navigable footprint space")
        if not self.free(b): raise ValueError("goal outside navigable footprint space")
        costs={a:0.}; parents={}; opened=[(math.dist(a,b)*self.resolution,0.,a)]
        while opened:
            _,g,p=heapq.heappop(opened)
            if g > costs[p]+1e-12: continue
            if p==b:
                path=[p]
                while p in parents: p=parents[p];path.append(p)
                path.reverse()
                points=[xy(start)]+[self.world(c) for c in path]+[xy(goal)]
                result=[]
                for q in points:
                    if not result or q!=result[-1]: result.append(q)
                if a==b and self.segment_free(start,goal): result=[xy(start),xy(goal)]
                return {"path":[list(p) for p in result],
                        "distance":sum(math.dist(p,q) for p,q in zip(result,result[1:])),
                        "distance_model":"footprint_grid_8_connected",
                        "map_sha256":self.fingerprint}
            for q,edge in self.neighbours(p):
                new=g+edge
                if new < costs.get(q,math.inf):
                    costs[q]=new;parents[q]=p
                    heapq.heappush(opened,(new+math.dist(q,b)*self.resolution,new,q))
        raise ValueError("disconnected start and goal; no shortest path")

    def distance(self, start, goal):
        a,b=self.cell(start),self.cell(goal)
        if not self.free(a) or not self.free(b): return math.inf
        if a==b and self.segment_free(start,goal): return math.dist(xy(start),xy(goal))
        # One reverse distance field per goal, shared by dense trajectory samples.
        key=xy(goal)
        cache=getattr(self,"_distance_cache",{})
        if key not in cache:
            costs={b:0.};queue=[(0.,b)]
            while queue:
                cost,p=heapq.heappop(queue)
                if cost>costs[p]+1e-12:continue
                for q,edge in self.neighbours(p):
                    new=cost+edge
                    if new<costs.get(q,math.inf):costs[q]=new;heapq.heappush(queue,(new,q))
            if len(cache)>=8:cache.clear()
            cache[key]=costs;self._distance_cache=cache
        return (cache[key].get(a,math.inf)+math.dist(xy(start),self.world(a))
                +math.dist(xy(goal),self.world(b)))

    @classmethod
    def from_boxes(cls, bounds, boxes, resolution, robot_radius, provenance=None):
        """Rasterize XY obstacles at a declared floor/height slice, then inflate."""
        x0,y0,x1,y1=map(float,bounds)
        if not all(math.isfinite(v) for v in (x0,y0,x1,y1)) or x1<=x0 or y1<=y0:
            raise ValueError("invalid map bounds")
        w,h=math.ceil((x1-x0)/resolution),math.ceil((y1-y0)/resolution)
        grid=[[0]*w for _ in range(h)]
        for box in boxes:
            a,b,c,d=map(float,box)
            if not all(math.isfinite(v) for v in (a,b,c,d)) or c<a or d<b: raise ValueError("invalid obstacle box")
            for y in range(max(0,math.floor((b-y0)/resolution)),min(h,math.ceil((d-y0)/resolution))):
                for x in range(max(0,math.floor((a-x0)/resolution)),min(w,math.ceil((c-x0)/resolution))):
                    grid[y][x]=1
        return cls(grid,resolution,(x0,y0),robot_radius,provenance or {})
