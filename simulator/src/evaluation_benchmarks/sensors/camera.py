"""`HeraCamera`: a link-mounted `UsdGeom.Camera` read through the runtime's `ICamera` (Replicator).

Camera behaviour in Isaac Sim 6
* a camera without an authored `clippingRange` has near = 1.0 m in Isaac 6, so everything closer than
  a metre vanishes from RGB and depth: this sensor always authors the clipping range;
* the first two rendered frames after `env.reset()` are empty arrays; `VLNCamera` replaces them with
  random noise. `HeraCamera` returns zero arrays of the configured shape and `valid = False`;
* RGB-D cameras such as a RealSense report 0 outside their working range: `depth_range` masks the
  simulated depth the same way (the near clip stays small so the RGB image keeps near objects).

Camera buffers refresh only on rendered steps; on physics-only steps `get_data()` returns the last
frame again (`frame` is the count of distinct valid reads, `fresh` says whether this one is new).

`mono=True` models a monochrome imager (e.g. a RealSense IR camera): `get_data()` returns `mono`
(uint8, H x W, ITU-R BT.601 luma of the rendered frame) instead of `rgba`. The image is the visible-
light RTX render, so there is no active-IR illumination or projector dot pattern in it.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Optional, Tuple

import numpy as np

from evaluation_benchmarks.isaac_runtime.config import SensorCfg
from evaluation_benchmarks.isaac_runtime.sensors import BaseSensor

from .common import resolve_robot_prim


def mono_from_rgba(rgba) -> np.ndarray:
    """uint8 luma (ITU-R BT.601: 0.299 R + 0.587 G + 0.114 B) of an H x W x 3/4 image."""
    rgb = np.asarray(rgba)[..., :3].astype(np.float32)
    return np.clip(np.rint(rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)), 0, 255).astype(np.uint8)


class HeraCameraCfg(SensorCfg):
    type: str = 'HeraCamera'
    prim_path: str                                         # camera prim: robot-relative path or unique prim name
    resolution: Tuple[int, int] = (640, 480)               # (width, height)
    hfov_deg: Optional[float] = None                       # author focal length / apertures when given
    clipping: Tuple[float, float] = (0.01, 50.0)           # always authored (Isaac default near = 1 m)
    depth: bool = True
    depth_range: Optional[Tuple[float, float]] = None      # outside -> 0 (RealSense 'no data'); None = raw
    camera_params: bool = True
    semantic_segmentation: bool = False                    # privileged (evaluator), not for policies
    instance_segmentation: bool = False                    # privileged: ids -> prim paths
    mono: bool = False                                     # monochrome imager: 'mono' (uint8 luma) instead of 'rgba'
    create: bool = False                                   # define the camera if missing (under its parent)
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0)          # used with create
    orientation: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # wxyz, USD camera (-Z view, +Y up)


@BaseSensor.register('HeraCamera')
class HeraCamera(BaseSensor):
    def __init__(self, config: HeraCameraCfg, robot, scene):
        super().__init__(config, robot, scene)
        from pxr import Gf, UsdGeom
        from evaluation_benchmarks.manipulation.grasp import _session_edits

        stage = scene.stage
        robot_path = robot.config.prim_path
        try:
            self.path = resolve_robot_prim(stage, robot_path, config.prim_path)
        except KeyError:
            if not config.create:
                raise
            self.path = config.prim_path if config.prim_path.startswith('/') else f'{robot_path}/{config.prim_path}'
        width, height = (int(v) for v in config.resolution)
        if width <= 0 or height <= 0:
            raise ValueError('camera resolution must be positive (width, height)')
        with _session_edits(stage):
            prim = stage.GetPrimAtPath(self.path)
            if not prim.IsValid():
                cam = UsdGeom.Camera.Define(stage, self.path)
                xf = UsdGeom.Xformable(cam)
                xf.ClearXformOpOrder()
                xf.AddTranslateOp().Set(Gf.Vec3d(*config.translation))
                xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*config.orientation))
            cam = UsdGeom.Camera(stage.GetPrimAtPath(self.path))
            if not cam:
                raise TypeError(f'{self.path} is not a UsdGeom.Camera')
            if config.hfov_deg is not None:
                focal = float(cam.GetFocalLengthAttr().Get() or 1.93)
                aperture = 2 * focal * np.tan(np.deg2rad(config.hfov_deg) / 2)
                cam.CreateHorizontalApertureAttr(float(aperture))
                cam.CreateVerticalApertureAttr(float(aperture * height / width))
            cam.CreateClippingRangeAttr(Gf.Vec2f(*config.clipping))
        focal = float(cam.GetFocalLengthAttr().Get())
        h_ap = float(cam.GetHorizontalApertureAttr().Get())
        v_ap = float(cam.GetVerticalApertureAttr().Get())
        # Pinhole intrinsics with the principal point at image centre.
        self.intrinsics = np.array([[width * focal / h_ap, 0.0, width / 2], [0.0, height * focal / v_ap, height / 2],
                                    [0.0, 0.0, 1.0]])
        self.hfov_deg = float(np.rad2deg(2 * np.arctan(h_ap / (2 * focal))))
        self.vfov_deg = float(np.rad2deg(2 * np.arctan(v_ap / (2 * focal))))
        self._camera = None
        self._extra = {}
        self._frames = 0
        self._last_checksum = None

    # ------------------------------------------------------------------

    def post_reset(self):
        """Create the render product once; later calls (physics re-init, Stop/Play) keep it."""
        if self._camera is not None:
            return
        import omni.replicator.core as rep
        from evaluation_benchmarks.isaac_runtime.sensors import ICamera

        cfg = self.config
        self._camera = ICamera.create(name=self.name, prim_path=self.path, rgba=True,
                                      distance_to_image_plane=cfg.depth, camera_params=cfg.camera_params,
                                      resolution=tuple(int(v) for v in cfg.resolution))
        self._extra = {}
        if cfg.semantic_segmentation:
            a = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', init_params={'colorize': False})
            a.attach(self._camera.rp)
            self._extra['semantic_segmentation'] = a
        if cfg.instance_segmentation:
            a = rep.AnnotatorRegistry.get_annotator('instance_id_segmentation_fast')
            a.attach(self._camera.rp)
            self._extra['instance_id_segmentation_fast'] = a

    @property
    def render_product(self):
        return None if self._camera is None else self._camera.rp

    def get_data(self) -> OrderedDict:
        width, height = (int(v) for v in self.config.resolution)
        out = OrderedDict()
        rgba = self._camera.get_rgba() if self._camera is not None else None
        valid = rgba is not None and getattr(rgba, 'ndim', 0) == 3 and tuple(rgba.shape[:2]) == (height, width)
        image = np.asarray(rgba) if valid else np.zeros((height, width, 4), dtype=np.uint8)
        if self.config.mono:
            out['mono'] = mono_from_rgba(image)
        else:
            out['rgba'] = image
        fresh = False
        if valid:
            checksum = int(image[::17, ::13].astype(np.int64).sum())
            fresh = checksum != self._last_checksum
            self._last_checksum = checksum
            self._frames += int(fresh)
        if self.config.depth:
            depth = self._camera.get_distance_to_image_plane() if self._camera is not None else None
            depth_ok = depth is not None and getattr(depth, 'ndim', 0) >= 2 and tuple(depth.shape[:2]) == (height, width)
            depth = np.asarray(depth, dtype=np.float32).reshape(height, width) if depth_ok else np.zeros((height, width), np.float32)
            depth = np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)
            if self.config.depth_range is not None:
                lo, hi = self.config.depth_range
                depth[(depth < lo) | (depth > hi)] = 0.0
            out['depth'] = depth
            valid = valid and depth_ok
        if self.config.camera_params:
            out['camera_params'] = self._camera.get_camera_params() if (self._camera is not None and valid) else None
        for name, annotator in self._extra.items():
            out[name] = annotator.get_data() if valid else None
        out['intrinsics'] = self.intrinsics
        out['valid'] = bool(valid)
        out['fresh'] = bool(fresh)
        out['frame'] = self._frames
        return out

    def cleanup(self):
        if self._camera is not None:
            for annotator in self._extra.values():
                try:
                    annotator.detach()
                except Exception:
                    pass
            self._camera.cleanup()
        self._camera = None
        self._extra = {}
