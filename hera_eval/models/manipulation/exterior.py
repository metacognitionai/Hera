"""The two exterior cameras of a DROID robot station, for the manipulation models (HERA_MANIPULATOR_CAMERAS=droid).

A DROID station has a wrist camera and two third-person cameras on stands left and right of the
workspace, looking at it from the robot's side of the table (ZED 2, 1280 x 720). DROID has no fixed
extrinsics: the stands were moved from scene to scene, and every episode records its own. Here one
pair is used for every model and every call, fixed to the robot's base so that it travels with it:

    left   EYE_M = ( 0.10,  0.55, 0.90)    in the frame of the arm base (panda_link0: x ahead, y to the
    right  EYE_M = ( 0.10, -0.55, 0.90)    left, z up), metres
    both look at LOOK_AT_M = (0.55, 0.0, 0.45), image up = world up: about 0.85 m from that point,
    32 degrees below level, 51 degrees to the side of straight ahead

    horizontal field of view FOV_DEG = 100.8 (a ZED 2 at 720p: focal length about 530 of 1280 pixels), 16:9

The height is chosen for this robot, not copied from a table-top station: its arm base is 0.33 m above
the floor and it works on surfaces from the floor to counter height (0.9 m), so the cameras are 1.23 m
above the floor and aim 0.78 m above it, where a station's cameras stand above its table. The cameras
are outside `robot.sensors` and every perception registry: nothing but the manipulation model sees
through them. They render only while an attempt runs.

A robot that stands against furniture or a wall can have one of these places inside it, and a camera
there renders black. One rule, applied at the start of every attempt (`pull_in`): while a 5 cm ball at
the camera's centre overlaps a collider that is not the robot or what it holds, the centre is moved
5 cm towards the arm base along the straight line to it (at most 80 % of the way); the camera still
looks at LOOK_AT_M. How far each camera was pulled is in the attempt's row (`exterior_pulled_m`). A
camera in the hollow of a piece of furniture, touching none of its walls, is not detected.
"""
from __future__ import annotations

import contextlib
import math
from typing import Any, Callable, Dict, Iterator, List, Sequence, Tuple

VIEWS = ("left", "right")
EYE_M = {"left": (0.10, 0.55, 0.90), "right": (0.10, -0.55, 0.90)}
LOOK_AT_M = (0.55, 0.0, 0.45)
FOV_DEG = math.degrees(2 * math.atan(640 / 530))
CLEAR_M = 0.05                  # the ball at a camera's centre that must be free, and the step it is pulled in by
PULL_MOST = 0.8                 # the furthest a camera is pulled in, as a fraction of the way to the arm base
WARM_UP_RENDERS = 4             # newly switched-on render products need this many renders before their buffers are current


def pull_in(eye: Sequence[float], base: Sequence[float], free: Callable[[Sequence[float]], bool],
            step_m: float = CLEAR_M, most: float = PULL_MOST) -> float:
    """How far along the line from `eye` to `base` (a fraction, 0: not at all) a camera is pulled so
    that its centre is free: the first of eye, eye + one step, ... for which `free(point)` holds;
    `most` when none is."""
    length = math.dist(eye, base)
    steps = int(most * length / step_m) if length > 0 else 0
    for i in range(steps + 1):
        f = i * step_m / length if length > 0 else 0.0
        if free([e + f * (b - e) for e, b in zip(eye, base)]):
            return f
    return most


def live_free(env: Any) -> Callable[[Sequence[float]], bool]:
    """Whether a CLEAR_M ball at a world point overlaps no collider but the robot and what it holds."""
    import carb
    import omni.physx
    from evaluation_benchmarks.navigation_benchmark.maps import _field
    from hera_eval.primitives.navigation import ROBOT_ROOT, carried_paths
    query, skip = omni.physx.get_physx_scene_query_interface(), [ROBOT_ROOT, *[p for p in carried_paths(env) if p]]

    def free(point: Sequence[float]) -> bool:
        hits: List[str] = []

        def hit(h: Any) -> bool:
            path = str(_field(h, "collision") or _field(h, "rigid_body") or _field(h, "rigidBody") or "")
            if path and not any(path == p or path.startswith(p + "/") for p in skip):
                hits.append(path)
            return True
        query.overlap_sphere(CLEAR_M, carb.Float3(*(float(v) for v in point)), hit, False)
        return not hits
    return free


class ExteriorCameras:
    """Lazy cameras attached to the base link, at fixed poses in the arm base's frame."""
    def __init__(self, size: Tuple[int, int] = (640, 360), name: str = "droid_exterior") -> None:
        self.size, self.name = tuple(size), name
        self.cameras: List[Any] = []
        self.warm = False
        self.pulled: Dict[str, Any] = {}        # per view: how far (m) the last attempt pulled it in, or why not

    def _create(self, env: Any) -> None:
        from pxr import Gf, UsdGeom
        from evaluation_benchmarks.isaac_runtime.sensors import ICamera
        from evaluation_benchmarks.manipulation.grasp import _session_edits
        from evaluation_benchmarks.manipulation.operable_area import ARM_BASE_IN_BASE_M

        robot, stage = env.ctx.robot, env.ctx.stage
        parent = robot.path(robot.config.base_link)
        mount = Gf.Vec3d(*ARM_BASE_IN_BASE_M)       # the arm base in the base link's frame (x ahead, z up)
        for view in VIEWS[len(self.cameras):]:      # a failed construction is completed at the next attempt
            path = f"{parent}/{self.name}_{view}"
            with _session_edits(stage):
                cam = UsdGeom.Camera.Define(stage, path)
                xf = UsdGeom.Xformable(cam)
                xf.ClearXformOpOrder()
                pose = Gf.Matrix4d().SetLookAt(mount + Gf.Vec3d(*EYE_M[view]), mount + Gf.Vec3d(*LOOK_AT_M),
                                               Gf.Vec3d(0, 0, 1)).GetInverse()
                xf.AddTranslateOp().Set(pose.ExtractTranslation())
                xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(pose.ExtractRotationQuat())
                cam.CreateFocalLengthAttr(10.0)
                aperture = 20 * math.tan(math.radians(FOV_DEG / 2))             # the horizontal field of view
                cam.CreateHorizontalApertureAttr(aperture)
                cam.CreateVerticalApertureAttr(aperture * self.size[1] / self.size[0])
                cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
            camera = ICamera.create(name=f"{self.name}_{view}", prim_path=path, rgba=True,
                                    distance_to_image_plane=False, camera_params=False, resolution=self.size)
            camera.rp.hydra_texture.set_updates_enabled(False)
            self.cameras.append(camera)

    @contextlib.contextmanager
    def on(self, env: Any) -> Iterator[None]:
        """The cameras render while this is open (an attempt), and not otherwise."""
        self._create(env)
        self._place(env)
        for camera in self.cameras:
            camera.rp.hydra_texture.set_updates_enabled(True)
        self.warm = False
        try:
            yield
        finally:
            for camera in self.cameras:
                camera.rp.hydra_texture.set_updates_enabled(False)

    def _place(self, env: Any) -> None:
        """Put each camera at its place for this attempt: EYE_M, pulled in where that is inside something."""
        from pxr import Gf, UsdGeom
        from evaluation_benchmarks.manipulation.grasp import _session_edits
        from evaluation_benchmarks.manipulation.operable_area import ARM_BASE_IN_BASE_M, robot_arm_base
        robot, stage = env.ctx.robot, env.ctx.stage
        mount = Gf.Vec3d(*ARM_BASE_IN_BASE_M)
        for view in VIEWS:
            f = 0.0
            try:
                base = [float(v) for v in robot_arm_base(robot)[0]]
                yaw = float(env._base_pose()[2])
                c, s = math.cos(yaw), math.sin(yaw)
                x, y, z = EYE_M[view]
                f = pull_in([base[0] + c * x - s * y, base[1] + s * x + c * y, base[2] + z], base, live_free(env))
                self.pulled[view] = round(f * math.dist(EYE_M[view], (0.0, 0.0, 0.0)), 3)
            except Exception as failure:            # no query: the camera stays at its place, and the row says why
                self.pulled[view] = f"{type(failure).__name__}: {failure}"
            eye = mount + Gf.Vec3d(*((1 - f) * v for v in EYE_M[view]))
            pose = Gf.Matrix4d().SetLookAt(eye, mount + Gf.Vec3d(*LOOK_AT_M), Gf.Vec3d(0, 0, 1)).GetInverse()
            with _session_edits(stage):
                ops = UsdGeom.Xformable(stage.GetPrimAtPath(f"{robot.path(robot.config.base_link)}/{self.name}_{view}")).GetOrderedXformOps()
                ops[0].Set(pose.ExtractTranslation())
                ops[1].Set(pose.ExtractRotationQuat())

    def capture(self, env: Any) -> List[Any]:
        """[left, right] as RGB arrays of the current state. Physics is never advanced for pixels."""
        import numpy as np
        receipt = env.backend.synchronize_render_state(env.ctx)
        shape, frames, valid = (self.size[1], self.size[0], 4), [], False
        for attempt in range(32):
            env.backend.render(env.ctx, env.config)
            frames = [np.asarray(camera.get_rgba()) for camera in self.cameras]
            valid = len(frames) == len(VIEWS) and all(frame.shape == shape for frame in frames)
            if valid and (self.warm or attempt + 1 >= WARM_UP_RENDERS):
                break
        env.backend.verify_render_state(env.ctx, receipt)
        if not valid:
            raise RuntimeError(f"exterior cameras invalid after 32 renders: {[frame.shape for frame in frames]}")
        self.warm = True
        return [frame[..., :3].copy() for frame in frames]
