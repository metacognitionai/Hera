"""Image resizing / rotation shared by `vla.env` (observation images) and `vla.policy_client` (the
ObsActionMapping), with the pinhole intrinsics that go with them. Pure numpy + PIL (OpenCV or plain
numpy as fallbacks); no gymnasium, websockets or Isaac imports.

* `resize_image(image, size, mode)`: ``size = (H, W)``; ``'pad'`` = OpenPI's
  ``openpi_client.image_tools.resize_with_pad`` (aspect kept, centred, zero padding, PIL bilinear; the
  bridge tests compare it pixel for pixel), ``'stretch'`` = a plain resize, ``'none'`` = unchanged.
  ``nearest=True`` (depth) resamples nearest-neighbour.
* `pad_geometry(src_hw, dst_hw)`: the (inner H, inner W, top, left) of a 'pad' resize.
* `rotate_image(image, degrees)`: counter-clockwise by a multiple of 90 degrees (``np.rot90``).
* `rotate_intrinsics` / `resize_intrinsics`: the 3 x 3 camera matrix of the rotated / resized image.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

RESIZE_MODES = ('pad', 'stretch', 'none')


def _resize_backend(image: np.ndarray, width: int, height: int, nearest: bool) -> np.ndarray:
    """Plain resize to (height, width): PIL (OpenPI's choice), else OpenCV, else numpy nearest."""
    try:
        from PIL import Image

        if image.dtype == np.uint8:
            if image.ndim == 3 and image.shape[2] == 1:
                return _resize_backend(image[..., 0], width, height, nearest)[..., None]
            pil = Image.fromarray(image)
            method = Image.NEAREST if nearest else Image.BILINEAR
            return np.asarray(pil.resize((int(width), int(height)), resample=method))
        if image.ndim == 2:
            pil = Image.fromarray(image.astype(np.float32), mode='F')
            method = Image.NEAREST if nearest else Image.BILINEAR
            return np.asarray(pil.resize((int(width), int(height)), resample=method)).astype(image.dtype)
    except ImportError:  # pragma: no cover - PIL ships with Isaac Sim and most model envs
        pass
    try:
        import cv2

        interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
        out = cv2.resize(np.ascontiguousarray(image), (int(width), int(height)), interpolation=interp)
        return out.reshape((int(height), int(width)) + image.shape[2:])
    except ImportError:  # pragma: no cover
        rows = np.clip(((np.arange(height) + 0.5) * image.shape[0] / height).astype(int), 0, image.shape[0] - 1)
        cols = np.clip(((np.arange(width) + 0.5) * image.shape[1] / width).astype(int), 0, image.shape[1] - 1)
        return image[rows][:, cols]


def pad_geometry(src_hw: Sequence[int], dst_hw: Sequence[int]) -> Tuple[int, int, int, int]:
    """(inner_h, inner_w, top, left) of a letterbox resize, exactly OpenPI's ``resize_with_pad``."""
    cur_height, cur_width = int(src_hw[0]), int(src_hw[1])
    height, width = int(dst_hw[0]), int(dst_hw[1])
    ratio = max(cur_width / width, cur_height / height)
    new_height, new_width = max(1, int(cur_height / ratio)), max(1, int(cur_width / ratio))
    top, left = max(0, int((height - new_height) / 2)), max(0, int((width - new_width) / 2))
    return new_height, new_width, top, left


def resize_image(image: np.ndarray, size: Optional[Sequence[int]], mode: str = 'pad',
                 nearest: bool = False) -> np.ndarray:
    """Resize an H x W [x C] image to ``size = (H, W)`` (module docstring)."""
    if size is None or mode in (None, 'none'):
        return image
    height, width = int(size[0]), int(size[1])
    if image.shape[:2] == (height, width):
        return image
    if mode == 'stretch':
        return _resize_backend(image, width, height, nearest)
    if mode != 'pad':
        raise ValueError(f"resize must be one of {RESIZE_MODES}, got {mode!r}")
    new_height, new_width, top, left = pad_geometry(image.shape[:2], (height, width))
    resized = _resize_backend(image, new_width, new_height, nearest)
    out = np.zeros((height, width) + image.shape[2:], dtype=image.dtype)
    out[top:top + new_height, left:left + new_width] = resized[:height - top, :width - left]
    return out


def check_rotation(degrees) -> int:
    """`degrees` as 0 / 90 / 180 / 270 (ValueError otherwise)."""
    value = int(round(float(degrees))) % 360
    if value not in (0, 90, 180, 270) or abs(float(degrees) - round(float(degrees))) > 1e-9:
        raise ValueError(f'image rotation must be a multiple of 90 degrees, got {degrees!r}')
    return value


def rotate_image(image: np.ndarray, degrees) -> np.ndarray:
    """Rotate counter-clockwise by `degrees` (a multiple of 90; ``np.rot90`` convention)."""
    k = check_rotation(degrees) // 90
    return image if k == 0 else np.ascontiguousarray(np.rot90(image, k))


def rotated_hw(hw: Sequence[int], degrees) -> Tuple[int, int]:
    h, w = int(hw[0]), int(hw[1])
    return (w, h) if check_rotation(degrees) in (90, 270) else (h, w)


def rotate_intrinsics(k: Sequence[Sequence[float]], hw: Sequence[int], degrees) -> List[List[float]]:
    """Camera matrix of the image rotated counter-clockwise by `degrees` (`rotate_image`), for an image of
    `hw` = (H, W) before the rotation. The camera frame turns with the image about the optical axis, so
    the principal point moves and fx / fy swap for 90 / 270 degrees."""
    fx, fy, cx, cy = float(k[0][0]), float(k[1][1]), float(k[0][2]), float(k[1][2])
    h, w = float(hw[0]), float(hw[1])
    deg = check_rotation(degrees)
    if deg == 90:      # u' = v, v' = W - u
        fx, fy, cx, cy = fy, fx, cy, w - cx
    elif deg == 180:   # u' = W - u, v' = H - v
        cx, cy = w - cx, h - cy
    elif deg == 270:   # u' = H - v, v' = u
        fx, fy, cx, cy = fy, fx, h - cy, cx
    return [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]


def resize_intrinsics(k: Sequence[Sequence[float]], src_hw: Sequence[int], dst_hw: Optional[Sequence[int]],
                      mode: str = 'pad') -> List[List[float]]:
    """Camera matrix after `resize_image(image of src_hw, dst_hw, mode)`."""
    fx, fy, cx, cy = float(k[0][0]), float(k[1][1]), float(k[0][2]), float(k[1][2])
    if dst_hw is not None and mode not in (None, 'none') and tuple(int(v) for v in src_hw) != tuple(int(v) for v in dst_hw):
        h, w = int(src_hw[0]), int(src_hw[1])
        if mode == 'pad':
            inner_h, inner_w, top, left = pad_geometry((h, w), dst_hw)
            sx, sy = inner_w / w, inner_h / h
            fx, fy, cx, cy = fx * sx, fy * sy, cx * sx + left, cy * sy + top
        else:
            sx, sy = int(dst_hw[1]) / w, int(dst_hw[0]) / h
            fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
    return [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]


def pinhole_intrinsics(width: int, height: int, hfov_deg: float) -> List[List[float]]:
    """Square-pixel camera matrix from the horizontal field of view (across `width`)."""
    fx = float(width) / (2.0 * math.tan(math.radians(float(hfov_deg)) / 2.0))
    return [[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]]
