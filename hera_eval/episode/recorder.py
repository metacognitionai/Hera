"""Record an episode as video while it runs: a room view that follows the robot, and the robot's head camera.

Set HERA_RECORD_VIDEO=1 to record a reference replay or an agent's episode.

The recorder only watches. It adds two render-only cameras, renders and reads them every few physics
steps (a render never steps physics), and logs what happened when; it never steps physics, moves an object or changes a tool's
result. Written to <episode folder>/video/:

    room.mp4        the room view: a camera a little behind and above the robot, moved clear of walls
    head.mp4        the robot's own head camera
    frames.jsonl    for every frame: its number, the physics step and the simulated time
    timeline.jsonl  what happened, in simulated time: every tool call (start, end, arguments, result)
                    and everything people said
    meta.json       frame rate, sizes, counts

Both videos have one frame per `1 / fps` of simulated time, so they play at the speed things
happened in the simulation.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from hera_eval.episode.ffmpeg import ffmpeg_executable

ROOM_SIZE = (1280, 720)
HEAD_SIZE = (640, 360)
FPS = 30
LOOK_AT_HEIGHT_M = 0.85             # the room camera looks at this height above the base ...
LOOK_AT_HAND = 0.55                 # ... drawn this far towards the hand, so that what the arm does is in view
# Where the room camera would like to stand, in the robot's frame (forward, left, up), best first:
# a little behind and to one side at about chest height, near enough for the robot to fill half the picture.
EYES_LOCAL = ((-1.75, 1.05, 1.5), (-1.75, -1.05, 1.5), (-0.3, 2.05, 1.5), (-0.3, -2.05, 1.5), (1.6, 1.3, 1.5), (1.6, -1.3, 1.5))
MIN_EYE_M = 0.9                     # never nearer the robot than this
WALL_MARGIN_M = 0.25                # the eye stays this far in front of whatever blocks the view
KEEP_VIEW_FRACTION = 0.72           # the current side is kept while at least this much of its distance is free
EYE_SMOOTHING = 0.05                # share of the way the eye moves to its goal per frame
TARGET_SMOOTHING = 0.08             # the same for the point it looks at
YAW_SMOOTHING = 0.03
BLOCKED_SHARE = 0.4                 # the room view is blocked when this share of it is black
AVOID_FRAMES = 240                  # a side that showed a blocked view is not returned to for this long (8 s)
SIDE_HOLD_FRAMES = 75              # after a change of side the camera stays there at least this long (2.5 s)
FOCAL_MM, APERTURE_MM = 17.0, (24.0, 13.5)


class Encoder:
    """Raw RGB frames in, an H.264 file out."""
    def __init__(self, path: Path, size: Tuple[int, int], fps: int) -> None:
        import subprocess

        self.log = open(str(path) + ".log", "wb")
        self.process = subprocess.Popen(
            [ffmpeg_executable(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "veryfast", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE, stdout=self.log, stderr=self.log)

    def write(self, image: np.ndarray) -> None:
        self.process.stdin.write(image.tobytes())

    @staticmethod
    def _blocked(image: np.ndarray) -> bool:
        """Mostly black: the eye is inside or behind something."""
        small = image[::8, ::8, :3].astype(np.int32).sum(axis=2)
        return float((small < 36).mean()) > BLOCKED_SHARE

    def _jump_side(self) -> None:
        """Cut to the next side that is not being avoided, as near as its line to the robot allows."""
        position, wxyz = self.ctx.robot.get_pose()
        base = np.asarray(position, dtype=float).reshape(-1)[:3]
        avoid = getattr(self, "avoid", {})
        order = [(self.side + k) % len(EYES_LOCAL) for k in range(1, len(EYES_LOCAL))]
        side = next((s for s in order if avoid.get(s, -1) < self.frames), order[0])
        fx, fy, fz = EYES_LOCAL[side]
        eye = base + np.array([math.cos(self.yaw) * fx - math.sin(self.yaw) * fy, math.sin(self.yaw) * fx + math.cos(self.yaw) * fy, fz])
        centre = base + np.array([0.0, 0.0, LOOK_AT_HEIGHT_M])
        ray = eye - centre
        length = float(np.linalg.norm(ray))
        try:
            hit = self._free(centre, ray / length, length)
        except Exception:
            hit = None
        if hit is not None:
            eye = centre + ray / length * max(0.55, float(hit) - WALL_MARGIN_M)
        self.side, self.eye, self.since_switch = side, eye, 0
        self.jumps = getattr(self, "jumps", 0) + 1
        self.room_xform.Set(self._Gf.Matrix4d(*[v for row in look_at(self.eye, self.target) for v in row]))

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait(timeout=300)
        self.log.close()


def look_at(eye: np.ndarray, target: np.ndarray) -> List[List[float]]:
    """The 4x4 USD transform (row vectors) of a camera at `eye` looking at `target`, +Z up."""
    forward = target - eye
    forward = forward / max(float(np.linalg.norm(forward)), 1e-9)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right = right / float(np.linalg.norm(right))
    up = np.cross(right, forward)
    return [[*right, 0.0], [*up, 0.0], [*(-forward), 0.0], [*eye, 1.0]]


def yaw_of(wxyz) -> float:
    w, x, y, z = (float(v) for v in wxyz)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def choose_eye(base: np.ndarray, yaw: float, free, current: int) -> Tuple[int, np.ndarray]:
    """Which of EYES_LOCAL to stand at, and where exactly. `free(origin, direction, length)` is the
    distance to the first thing in the way, or None. The current side is kept while it is mostly clear."""
    target = base + np.array([0.0, 0.0, LOOK_AT_HEIGHT_M])
    c, s = math.cos(yaw), math.sin(yaw)
    best = None
    for index in [current] + [i for i in range(len(EYES_LOCAL)) if i != current]:
        fx, fy, fz = EYES_LOCAL[index]
        eye = base + np.array([c * fx - s * fy, s * fx + c * fy, fz])
        ray = eye - target
        length = float(np.linalg.norm(ray)); direction = ray / length
        hit = free(target, direction, length)
        clear = length if hit is None else max(MIN_EYE_M, float(hit) - WALL_MARGIN_M)
        fraction = min(1.0, clear / length)
        placed = target + direction * (length * fraction)
        if index == current and fraction >= KEEP_VIEW_FRACTION:
            return index, placed
        if best is None or fraction > best[0] + 0.05:
            best = (fraction, index, placed)
    return best[1], best[2]


class Recorder:
    """`ctx` is the simulator's episode context (its `tick` is one physics step). `render()` draws one frame
    without a physics step; `clock()` is the simulated time of the episode in seconds."""
    def __init__(self, ctx: Any, out: Path, render: Callable[[], None], clock: Callable[[], float], fps: int = FPS,
                 watch_ticks: bool = True) -> None:
        import omni.replicator.core as rep
        from pxr import Gf, Usd, UsdGeom

        self.ctx, self.render, self.clock = ctx, render, clock
        self.out = Path(out); self.out.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.dt = float(self.ctx.dt)
        self.period = max(1, int(round(1.0 / (self.fps * self.dt))))        # physics steps per frame
        self.start_step: Optional[int] = None
        self.frames = 0
        self.closed = False
        self.side, self.eye, self.yaw = 0, None, None
        self.renders = max(1, int(os.environ.get("HERA_VIDEO_RENDERS", "2")))      # renders per frame: the second clears most of the renderer's noise
        self.robot_path = str(self.ctx.robot.config.prim_path)
        stage = self.ctx.stage
        self._Gf = Gf
        self.room_path = "/World/hera_video_room_camera"
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            camera = UsdGeom.Camera.Define(stage, self.room_path)
            camera.CreateFocalLengthAttr(FOCAL_MM)
            camera.CreateHorizontalApertureAttr(APERTURE_MM[0])
            camera.CreateVerticalApertureAttr(APERTURE_MM[1])
            camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
            self.room_xform = camera.AddTransformOp()
        heads = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(self.robot_path))
                 if p.IsA(UsdGeom.Camera) and "head" in p.GetName().lower()]
        self.products, self.annotators, self.writers = {}, {}, {}
        for name, path, size in (("room", self.room_path, ROOM_SIZE),) + ((("head", heads[0], HEAD_SIZE),) if heads else ()):
            product = rep.create.render_product(path, size)
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach(product)
            writer = Encoder(self.out / f"{name}.mp4", size, self.fps)
            self.products[name], self.annotators[name], self.writers[name] = product, annotator, writer
        self.sizes = {"room": ROOM_SIZE, **({"head": HEAD_SIZE} if heads else {})}
        self.frame_log = (self.out / "frames.jsonl").open("w", buffering=1)
        self.timeline = (self.out / "timeline.jsonl").open("w", buffering=1)
        self._place_camera(first=True)
        self.ticks = 0                      # physics steps seen
        self.not_ready: Dict[str, Any] = {}  # captures dropped because a view had no image yet, with the shape it had
        for _ in range(4):                  # the new cameras need a few renders before they hold an image
            self.render()
        self._original_tick = None
        if watch_ticks:                     # otherwise the caller calls `capture` for every frame itself
            self._watch_ticks()

    @classmethod
    def for_env(cls, env: Any, session: Any, out: Path) -> "Recorder":
        """On a `HeraEnv` with a `PlanningSession`: also logs the session's tool calls and what people said."""
        recorder = cls(env.ctx, out, render=lambda: env.backend._plain_render(env.ctx), clock=lambda: float(env.elapsed_s))
        recorder.watch_session(session)
        return recorder

    # ---- time -----------------------------------------------------------------------------------

    def now(self) -> float:
        return float(self.clock())

    def note(self, **row) -> None:
        """Add a row to the timeline (the caller says what happened; `at` is filled in when absent)."""
        row.setdefault("at", self.now())
        self.timeline.write(json.dumps(row, default=str) + "\n")

    def _watch_ticks(self) -> None:
        ctx, original = self.ctx, self.ctx.tick
        self._original_tick = original

        def tick(*args, **kwargs):
            before = int(ctx.step)
            ok = original(*args, **kwargs)
            step = int(ctx.step)
            if step != before and not self.closed:
                self.ticks += 1
                if self.start_step is None:
                    self.start_step = step
                if (step - self.start_step) % self.period == 0:
                    self.capture(step)
            return ok
        ctx.tick = tick

    # ---- what happened ----------------------------------------------------------------------------

    def watch_session(self, session: Any) -> None:
        from hera_eval.interface.results import ACTIONS

        for name in tuple(ACTIONS) + ("drive", "move_hand"):
            method = getattr(session, name, None)
            if not callable(method):
                continue

            def call(*args, _method=method, _name=name, **kwargs):
                started = self.now()
                result = _method(*args, **kwargs)
                row = {"kind": "tool", "tool": _name, "args": list(args), "kwargs": kwargs, "start": started, "end": self.now()}
                if isinstance(result, dict):
                    row.update(ok=result.get("ok"), reason=result.get("reason"), holding=result.get("holding"))
                self.timeline.write(json.dumps(row, default=str) + "\n")
                return result
            setattr(session, name, call)
        take = session.take_messages

        def take_messages(*args, **kwargs):
            messages = take(*args, **kwargs)
            acknowledged = kwargs.get("acknowledge", args[0] if args else True)
            if acknowledged:
                for message in messages:
                    self.timeline.write(json.dumps({"kind": "said", "speaker": message.get("speaker"), "text": message.get("text"),
                                                    "time": message.get("time"), "heard": self.now()}, default=str) + "\n")
            return messages
        session.take_messages = take_messages

    # ---- the room camera --------------------------------------------------------------------------

    def _free(self, origin, direction, length):
        """Distance to the first collider in the way that is not the robot, or None."""
        import omni.physx

        nearest: List[float] = []

        def report(hit) -> bool:
            path = str(getattr(hit, "collision", "") or "")
            if not path.startswith(self.robot_path) and "/characters" not in path:
                nearest.append(float(hit.distance))
            return True
        omni.physx.get_physx_scene_query_interface().raycast_all(
            tuple(float(v) for v in origin), tuple(float(v) for v in direction), float(length), report)
        return min(nearest) if nearest else None

    def _place_camera(self, first: bool = False) -> None:
        position, wxyz = self.ctx.robot.get_pose()
        base = np.asarray(position, dtype=float).reshape(-1)[:3]
        yaw = yaw_of(np.asarray(wxyz, dtype=float).reshape(-1)[:4])
        if first or self.yaw is None:
            self.yaw = yaw
        else:
            self.yaw += YAW_SMOOTHING * math.atan2(math.sin(yaw - self.yaw), math.cos(yaw - self.yaw))
        before = self.side
        try:
            side, goal = choose_eye(base, self.yaw, self._free, self.side)
        except Exception:                               # a scene query that fails must not stop the episode
            side = self.side
            fx, fy, fz = EYES_LOCAL[side]
            goal = base + np.array([math.cos(self.yaw) * fx - math.sin(self.yaw) * fy, math.sin(self.yaw) * fx + math.cos(self.yaw) * fy, fz])
        self.since_switch = getattr(self, "since_switch", 10 ** 6) + 1
        avoid = getattr(self, "avoid", {})
        if avoid.get(side, -1) >= self.frames and side != before:
            side = before                               # that side showed a blocked picture a moment ago
            fx, fy, fz = EYES_LOCAL[side]
            goal = base + np.array([math.cos(self.yaw) * fx - math.sin(self.yaw) * fy, math.sin(self.yaw) * fx + math.cos(self.yaw) * fy, fz])
        if side != before and self.since_switch < SIDE_HOLD_FRAMES and not first:
            # too soon after the last change of side: stay, as near as this side allows
            side = before
            fx, fy, fz = EYES_LOCAL[side]
            goal = base + np.array([math.cos(self.yaw) * fx - math.sin(self.yaw) * fy, math.sin(self.yaw) * fx + math.cos(self.yaw) * fy, fz])
        self.side = side
        if first or self.eye is None or side != before:
            self.eye = goal                             # a change of side is a cut: gliding there would pass through what is between
            self.since_switch = 0
        else:
            self.eye = self.eye + EYE_SMOOTHING * (goal - self.eye)
        # Wherever the eye is, nothing may stand between it and the robot: come nearer until the line is clear.
        centre = base + np.array([0.0, 0.0, LOOK_AT_HEIGHT_M])
        ray = self.eye - centre
        length = float(np.linalg.norm(ray))
        if length > 1e-6:
            try:
                hit = self._free(centre, ray / length, length)
            except Exception:
                hit = None
            if hit is not None:
                self.eye = centre + ray / length * max(0.55, float(hit) - WALL_MARGIN_M)
        aim = base + np.array([0.0, 0.0, LOOK_AT_HEIGHT_M])
        try:                                            # towards the hand, so that a grasp is in the picture
            hand = np.asarray(self.ctx.robot.tool_pose()[0], dtype=float).reshape(-1)[:3]
            if np.isfinite(hand).all() and float(np.linalg.norm(hand - base)) < 2.0:
                aim = aim + LOOK_AT_HAND * (hand - aim)
        except Exception:
            pass
        self.target = aim if first or getattr(self, "target", None) is None else self.target + TARGET_SMOOTHING * (aim - self.target)
        self.room_xform.Set(self._Gf.Matrix4d(*[v for row in look_at(self.eye, self.target) for v in row]))

    # ---- frames -----------------------------------------------------------------------------------

    def capture(self, step: int, extra: Optional[Dict[str, Any]] = None) -> None:
        self._place_camera()
        # The episode itself renders only when a tool returns an observation, about once a second. Every
        # frame of the video is rendered here, without a physics step, so that motion is continuous.
        for _ in range(self.renders):
            self.render()
        # Some things in a home have no collision shape (a door leaf, a curtain), so the scene queries cannot keep the
        # eye out of them. The picture can: when the room view comes back mostly black, the eye is inside or behind
        # something. Move to the next side at once, render again, and stay away from that side for a while.
        for _ in range(len(EYES_LOCAL) - 1):
            data = np.asarray(self.annotators["room"].get_data())
            if data.ndim != 3 or data.size == 0 or not self._blocked(data):
                break
            self.avoid = {**getattr(self, "avoid", {}), self.side: self.frames + AVOID_FRAMES}
            self._jump_side()
            for _ in range(self.renders + 1):
                self.render()
        images = {}
        for name, annotator in self.annotators.items():
            data = np.asarray(annotator.get_data())
            width, height = self.sizes[name]
            if data.ndim != 3 or data.shape[0] != height or data.shape[1] != width:
                self.not_ready = {"view": name, "shape": list(data.shape), "count": self.not_ready.get("count", 0) + 1}
                return                                  # the renderer has not produced this view yet
            images[name] = np.ascontiguousarray(data[..., :3], dtype=np.uint8)
        for name, image in images.items():
            self.writers[name].write(image)
        self.frame_log.write(json.dumps({"frame": self.frames, "step": step, "time": round(self.now(), 4), **(extra or {})}) + "\n")
        self.frames += 1

    @staticmethod
    def _blocked(image: np.ndarray) -> bool:
        """Mostly black: the eye is inside or behind something."""
        small = image[::8, ::8, :3].astype(np.int32).sum(axis=2)
        return float((small < 36).mean()) > BLOCKED_SHARE

    def _jump_side(self) -> None:
        """Cut to the next side that is not being avoided, as near as its line to the robot allows."""
        position, wxyz = self.ctx.robot.get_pose()
        base = np.asarray(position, dtype=float).reshape(-1)[:3]
        avoid = getattr(self, "avoid", {})
        order = [(self.side + k) % len(EYES_LOCAL) for k in range(1, len(EYES_LOCAL))]
        side = next((s for s in order if avoid.get(s, -1) < self.frames), order[0])
        fx, fy, fz = EYES_LOCAL[side]
        eye = base + np.array([math.cos(self.yaw) * fx - math.sin(self.yaw) * fy, math.sin(self.yaw) * fx + math.cos(self.yaw) * fy, fz])
        centre = base + np.array([0.0, 0.0, LOOK_AT_HEIGHT_M])
        ray = eye - centre
        length = float(np.linalg.norm(ray))
        try:
            hit = self._free(centre, ray / length, length)
        except Exception:
            hit = None
        if hit is not None:
            eye = centre + ray / length * max(0.55, float(hit) - WALL_MARGIN_M)
        self.side, self.eye, self.since_switch = side, eye, 0
        self.jumps = getattr(self, "jumps", 0) + 1
        self.room_xform.Set(self._Gf.Matrix4d(*[v for row in look_at(self.eye, self.target) for v in row]))

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self._original_tick is not None:
            self.ctx.tick = self._original_tick
        for writer in self.writers.values():
            try:
                writer.close()
            except Exception:
                pass
        for name, annotator in self.annotators.items():
            try:
                annotator.detach(self.products[name]); self.products[name].destroy()
            except Exception:
                pass
        self.frame_log.close(); self.timeline.close()
        (self.out / "meta.json").write_text(json.dumps({
            "fps": self.fps, "physics_dt": self.dt, "physics_steps_per_frame": self.period, "frames": self.frames,
            "physics_steps_seen": self.ticks, "captures_without_image": self.not_ready,
            "cuts_away_from_a_blocked_view": getattr(self, "jumps", 0),
            "duration_s": round(self.frames / self.fps, 3), "videos": {k: {"file": f"{k}.mp4", "size": list(v)} for k, v in self.sizes.items()},
            "room_camera": {"focal_mm": FOCAL_MM, "aperture_mm": list(APERTURE_MM), "eyes_local_m": [list(e) for e in EYES_LOCAL]},
        }, indent=1) + "\n")
