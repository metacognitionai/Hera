"""Set-of-Mark labels for the head camera. Projection runs only on the evaluator side."""
from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

_COLORS = {"object": (38, 235, 255), "appliance": (255, 163, 48)}
_FURNITURE = (164, 255, 76)
_CORNERS = np.array(list(product((-1, 1), repeat=3)))
_FACES = np.vstack((np.eye(3), -np.eye(3), np.zeros(3)))


def annotate_frame(image: np.ndarray, annotations: list[dict[str, Any]]) -> np.ndarray:
    """Draw pixel-space boxes and legible opaque labels on a copy of an RGB(A) frame."""
    if not isinstance(image, np.ndarray) or not annotations:
        return image
    canvas = Image.fromarray(image[..., :3]).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    labels = []
    for mark in annotations:
        x1, y1, x2, y2 = mark["bbox"]
        box = (max(0, int(x1)), max(0, int(y1)), min(width - 1, int(x2)), min(height - 1, int(y2)))
        if box[0] > box[2] or box[1] > box[3]:
            continue
        color = _COLORS.get(mark["kind"], _FURNITURE)
        draw.rectangle(box, outline=color, width=2)
        labels.append((mark["id"], color, box[0], box[1]))

    occupied = []
    for label, color, x, y in labels:
        left, top, right, bottom = draw.textbbox((0, 0), label)
        w, h = min(width, right - left + 6), min(height, bottom - top + 4)
        x, y = min(x, width - w), min(y, height - h)
        # A badge can sit flush above or below any horizontally overlapping badge.
        neighbors = [(top, bottom) for left, top, right, bottom in occupied if x < right and x + w > left]
        candidates = [y, *(bottom for _, bottom in neighbors), *(top - h for top, _ in neighbors)]
        available = [at for at in candidates if 0 <= at <= height - h
                     and all(at + h <= top or at >= bottom for top, bottom in neighbors)]
        at = min(available, key=lambda at: abs(at - y), default=y)
        occupied.append((x, at, x + w, at + h))
        draw.rounded_rectangle((x, at, x + w - 1, at + h - 1), radius=3, fill=color)
        draw.text((x + 3 - left, at + 2 - top), label, fill=(0, 0, 0))
    return np.array(canvas)


def perception(env):
    ctx = getattr(env, "ctx", None)
    for owner in (ctx, getattr(ctx, "runtime", None)):
        tracker = getattr(getattr(owner, "world", None), "perception", None)
        if tracker is not None:
            return tracker
    return None


def _camera(ctx, tracker, resolution):
    cameras = getattr(tracker, "cameras", ())
    if cameras:
        return next((cam for cam in cameras if "head" in getattr(cam, "name", "").lower()), cameras[0])
    sensors = getattr(getattr(ctx, "robot", None), "sensors", {})
    path = getattr(sensors.get("head_rgbd"), "path", None) or getattr(ctx, "head_camera_prim_path", None)
    if path and getattr(ctx, "stage", None) is not None:
        from evaluation_benchmarks.scenario.perception import CameraModel
        return CameraModel.from_usd(ctx.stage, path, resolution=resolution)
    return None


def _geometry(ctx, episode, internal):
    """World bounds and the collider paths that count as a hit on this entity."""
    registry = getattr(ctx, "registry", None)
    obj = registry.get(internal) if hasattr(registry, "get") else None
    if obj is not None and not getattr(obj, "present", True):
        return None, ()
    app = getattr(getattr(ctx, "appliances", None), "objects", {}).get(internal)
    body = getattr(app, "body0_path", None)
    # A sibling drawer may share the carcass. Bind a part to its own moving link.
    part = getattr(app, "body1_path", None)
    path = part if "." in internal and part else body
    # A placement can contain several bodies. Its other bodies are occluders.
    object_path = getattr(obj, "body_path", None) or getattr(obj, "placement_path", None)
    paths = tuple(p for p in (object_path, path, part) if p)
    if registry is not None and hasattr(registry, "bbox"):
        try:
            bounds = registry.bbox(internal)
            if bounds is not None and np.isfinite(bounds).all():
                return bounds, paths
        except (KeyError, ValueError, RuntimeError):
            pass
    if internal.startswith("static:") and getattr(ctx, "scene_root", None):
        scope, sep, instance = internal[7:].partition(":")
        if sep:
            path = f"{ctx.scene_root}/Meshes/{scope}/{instance}"
            paths = (path,)
    if path and getattr(ctx, "stage", None) is not None:
        from evaluation_benchmarks.manipulation.semantics import world_bbox
        return world_bbox(ctx.stage.GetPrimAtPath(path)), paths
    if internal.startswith("seat:"):
        seat = (episode.get("seats") or {}).get(internal[5:], {})
        if "xy" in seat:
            if seat.get("prim") and getattr(ctx, "scene_root", None):
                paths = (f"{ctx.scene_root}/{seat['prim'].removeprefix('/Root/')}",)
            x, y = seat["xy"]
            return ((x - .25, y - .25, 0.), (x + .25, y + .25, .8)), paths
    for key, surface in (episode.get("surfaces") or {}).items():
        if isinstance(surface, dict) and (surface.get("object") == internal or internal == f"surface:{key}"):
            polygon = np.asarray(surface.get("polygon") or surface.get("aabb"), dtype=float)
            if polygon.ndim == 2 and "top_z" in surface:
                z = surface["top_z"]
                return (np.r_[polygon.min(axis=0)[:2], z], np.r_[polygon.max(axis=0)[:2], z]), paths
    return None, ()


class HeadView:
    """Camera pose, image transform and occlusion evidence from one capture."""

    @classmethod
    def from_capture(cls, env, obs, image_shape):
        ctx = getattr(env, "ctx", None)
        tracker = perception(env)
        if (obs.get("camera_valid") or {}).get("head_rgbd") is False:
            return None
        try:
            cam = _camera(ctx, tracker, image_shape[::-1])
            if cam is not None:
                return cls(env, tracker, cam, obs, image_shape)
        except (AttributeError, ImportError, ValueError, RuntimeError):
            pass
        return None

    def __init__(self, env, tracker, cam, obs, image_shape):
        self.ctx = env.ctx
        self.tracker = tracker
        self.cam = cam
        self.pose = cam.pose()
        self.height, self.width = image_shape
        self.raycaster = getattr(tracker, "raycaster", None)
        self.depth = (obs.get("depths") or obs.get("depth") or {}).get("head_rgbd")
        cfg = getattr(env, "config", None)
        self.turns = cfg.camera_rotation("head_rgbd") // 90 if hasattr(cfg, "camera_rotation") else 0
        w, h = cam.resolution
        if self.turns % 2:
            w, h = h, w
        self.offset = (0, 0)
        out_h, out_w = image_shape
        if hasattr(cfg, "camera_resize") and cfg.camera_resize("head_rgbd") == "pad":
            from evaluation_benchmarks.vla.imaging import pad_geometry
            out_h, out_w, top, left = pad_geometry((h, w), image_shape)
            self.offset = (left, top)
        self.scale = (out_w / w, out_h / h)

    def _pixels(self, points):
        uv = self.cam.project(points, self.pose)
        w, h = self.cam.resolution
        for _ in range(self.turns):
            uv = np.column_stack((uv[:, 1], w - 1 - uv[:, 0]))
            w, h = h, w
        return uv * self.scale + self.offset

    def _depth_at(self, points):
        depth = np.asarray(self.depth)
        if depth.ndim == 3 and depth.shape[2] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2 or not depth.size:
            return np.full(len(points), np.nan)
        h, w = depth.shape
        uv = self._pixels(points) * (w / self.width, h / self.height)
        x, y = np.clip(uv.astype(int), (0, 0), (w - 1, h - 1)).T
        return depth[y, x]

    def _clear(self, points, paths):
        eye, rotation = self.pose
        eps = getattr(self.tracker, "hit_epsilon", .02)
        optical = -((points - eye) @ rotation[:, 2])
        measured = self._depth_at(points)
        valid = np.isfinite(measured) & (measured > 0)
        if self.raycaster is None:
            return bool(np.any(valid & (measured >= optical - eps)))

        from evaluation_benchmarks.scenario.geometry import hit_belongs_to
        ignore = getattr(self.tracker, "ignore_prefixes", ())
        for i, point in enumerate(points):
            delta = point - eye
            dist = np.linalg.norm(delta)
            if dist <= 0:
                continue
            hit = self.raycaster.cast(eye, delta / dist, dist + eps, ignore)
            front = optical[i]
            if hit is not None and hit.distance < dist - eps:
                if not paths or not hit_belongs_to(hit, paths):
                    continue
                front *= hit.distance / dist  # The object's own near face is visible.
            # Rendered surfaces can occlude a ray without having a PhysX collider.
            if not valid[i] or measured[i] >= front - eps:
                return True
        return False

    def bbox(self, episode, internal, kind):
        """Clipped pixel bounds, only with positive line-of-sight evidence."""
        try:
            bounds, paths = _geometry(self.ctx, episode, internal)
            if bounds is not None:
                return self._project_bounds(internal, kind, bounds, paths)
        except (AttributeError, ImportError, IndexError, KeyError, TypeError, ValueError, RuntimeError):
            # Missing/removed prim, unavailable sensor or failed scene query.
            pass
        return None

    def _project_bounds(self, internal, kind, bounds, paths):
        low, high = np.asarray(bounds, dtype=float)
        center, half = (low + high) / 2, (high - low) / 2
        limit = 3.5 if kind == "object" else 5.
        if not np.isfinite(bounds).all() or np.any(half < 0) or np.linalg.norm(center - self.pose[0]) > limit:
            return None
        corners = center + _CORNERS * half
        samples = np.vstack((corners, center + _FACES * half))
        if hasattr(self.tracker, "samples") and getattr(self.ctx, "registry", None) is not None:
            try:
                measured = self.tracker.samples(internal)
                if measured is not None and len(measured):
                    samples = np.asarray(measured, dtype=float)
            except (KeyError, ValueError, RuntimeError):
                pass
        in_view = samples[self.cam.in_frustum(samples, self.pose, limit)]
        if not len(in_view) or not self._clear(in_view, paths):
            return None
        pixels = self._pixels(corners)
        pixels = pixels[np.isfinite(pixels).all(axis=1)]
        if not len(pixels):
            return None
        end = (self.width - 1, self.height - 1)
        x1, y1 = np.clip(np.floor(pixels.min(axis=0)), 0, end).astype(int)
        x2, y2 = np.clip(np.ceil(pixels.max(axis=0)), 0, end).astype(int)
        w, h = x2 - x1 + 1, y2 - y1 + 1
        if max(w, h) < 6 or w * h > .95 * self.width * self.height:
            return None
        return (int(x1), int(y1), int(x2), int(y2))


def visible_annotations(env, session, image_shape, *, view=None) -> list[dict[str, Any]]:
    """Project perceived entities using this capture's head pose and occlusion evidence."""
    if view is None:
        view = HeadView.from_capture(env, session._obs, image_shape)
    if view is None:
        return []
    held = session._held()
    marks = []
    for internal, entity in session.registry._by_internal.items():
        if internal in ("floor", held):
            continue
        bbox = view.bbox(session.episode, internal, entity.kind)
        if bbox is not None:
            marks.append({"id": entity.name, "kind": entity.kind, "bbox": bbox})

    def draw_order(mark):
        x1, y1, x2, y2 = mark["bbox"]
        return mark["kind"] == "object", -(x2 - x1 + 1) * (y2 - y1 + 1), mark["id"]

    return sorted(marks, key=draw_order)
