"""Baked character clips and the pose maths the controller needs at runtime (numpy only).

A baked clip (``clips/baked/<ID>/<name>.npz``, written by ``scripts/build_kujiale0228_characters.py``)
holds, per frame at 30 fps, the local joint ``translations`` (F, J, 3) and ``rotations_xyzw`` (F, J, 4)
of the character's RL skeleton in *skeleton space* (before the wrapper's scale, e.g. KID x0.75), a
planar ``root_track`` (F, 3) = (forward, left, dyaw) in world metres/radians relative to the clip's
reference root (sit clips: the seated root), and ``markers`` (F, M, 3) = world-scaled positions of a few
joints in the character root frame (for tests and offline checks).

Quaternions are stored **(x, y, z, w)** because that is the memory layout ``Vt.QuatfArray.FromNumpy``
expects (research/characters.md section 3), so a pose goes to USD without reordering.

Runtime pose operations are cheap on purpose (the controller runs every physics step for three
characters): frame interpolation (lerp + hemisphere-aligned nlerp), crossfades, a two-bone leg IK that
raises the pelvis onto a seat while keeping the feet planted (seat-height adaptation, so one sit clip
serves a 0.43 m sofa and a 0.46 m dining chair for a 1.26 m child and a 1.73 m adult), and partial
forward kinematics for a handful of joints (torso/hand points reported to the scenario).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

CLIP_NAMES = ('walk', 'idle', 'sit_sofa', 'sit_chair')


# ----------------------------------------------------------------------
# quaternion helpers, (x, y, z, w) layout
# ----------------------------------------------------------------------

def _qmul1(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def _qrot1(q, v):
    x, y, z, w = q
    vx, vy, vz = v
    tx, ty, tz = 2.0 * (y * vz - z * vy), 2.0 * (z * vx - x * vz), 2.0 * (x * vy - y * vx)
    return np.array([vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx)])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product, (x, y, z, w) layout; single quaternions take a fast scalar path."""
    if np.ndim(a) == 1 and np.ndim(b) == 1:
        return _qmul1(a, b)
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def quat_conj(q: np.ndarray) -> np.ndarray:
    out = np.array(q, dtype=np.float64, copy=True)
    out[..., :3] *= -1
    return out


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector(s) v by unit quaternion(s) q (xyzw)."""
    if np.ndim(q) == 1 and np.ndim(v) == 1:
        return _qrot1(q, v)
    u = q[..., :3]
    w = q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_from_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest-arc rotation (xyzw) taking direction a to direction b (scalar maths: 3-vectors)."""
    ax, ay, az = (float(v) for v in a)
    bx, by, bz = (float(v) for v in b)
    na = math.sqrt(ax * ax + ay * ay + az * az) or 1e-12
    nb = math.sqrt(bx * bx + by * by + bz * bz) or 1e-12
    ax, ay, az, bx, by, bz = ax / na, ay / na, az / na, bx / nb, by / nb, bz / nb
    d = ax * bx + ay * by + az * bz
    if d < -0.999999:
        cx, cy, cz = 0.0, az, -ay  # a x (1, 0, 0)
        if cy * cy + cz * cz < 1e-12:
            cx, cy, cz = -az, 0.0, ax  # a x (0, 1, 0)
        n = math.sqrt(cx * cx + cy * cy + cz * cz)
        return np.array([cx / n, cy / n, cz / n, 0.0])
    cx, cy, cz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
    w = 1.0 + d
    n = math.sqrt(cx * cx + cy * cy + cz * cz + w * w)
    return np.array([cx / n, cy / n, cz / n, w / n])


def nlerp(q0: np.ndarray, q1: np.ndarray, w) -> np.ndarray:
    """Normalised lerp with hemisphere alignment; `w` scalar or broadcastable (..., 1)."""
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    q = (1.0 - w) * q0 + w * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


# ----------------------------------------------------------------------
# poses and clips
# ----------------------------------------------------------------------

@dataclass
class Pose:
    """Local joint transforms of one skeleton pose (skeleton space)."""

    translations: np.ndarray  # (J, 3) float64
    rotations: np.ndarray  # (J, 4) xyzw float64

    def copy(self) -> 'Pose':
        return Pose(self.translations.copy(), self.rotations.copy())


def blend(a: Pose, b: Pose, w: float) -> Pose:
    """(1 - w) * a + w * b (translations lerp, rotations nlerp)."""
    if w <= 0.0:
        return a.copy()
    if w >= 1.0:
        return b.copy()
    return Pose((1.0 - w) * a.translations + w * b.translations, nlerp(a.rotations, b.rotations, w))


@dataclass
class Clip:
    name: str
    translations: np.ndarray
    rotations: np.ndarray
    root_track: np.ndarray
    markers: np.ndarray
    fps: float
    loop: bool
    meta: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def frames(self) -> int:
        return len(self.translations)

    @property
    def duration(self) -> float:
        return (self.frames if self.loop else self.frames - 1) / self.fps

    def _frame(self, frame: float) -> Tuple[int, int, float]:
        n = self.frames
        if self.loop:
            frame = frame % n
            i0 = int(math.floor(frame))
            return i0 % n, (i0 + 1) % n, frame - i0
        frame = min(max(frame, 0.0), n - 1.0)
        i0 = min(int(math.floor(frame)), n - 2) if n > 1 else 0
        return i0, min(i0 + 1, n - 1), frame - i0

    def sample(self, frame: float) -> Pose:
        i0, i1, a = self._frame(frame)
        t = (1.0 - a) * self.translations[i0] + a * self.translations[i1]
        return Pose(t.astype(np.float64), nlerp(self.rotations[i0].astype(np.float64), self.rotations[i1].astype(np.float64), a))

    def track(self, frame: float) -> np.ndarray:
        """Interpolated (forward, left, dyaw) at `frame` (dyaw interpolated without wrapping)."""
        i0, i1, a = self._frame(frame)
        t0, t1 = self.root_track[i0].astype(np.float64), self.root_track[i1].astype(np.float64)
        dyaw = t0[2] + a * math.atan2(math.sin(t1[2] - t0[2]), math.cos(t1[2] - t0[2]))
        return np.array([(1 - a) * t0[0] + a * t1[0], (1 - a) * t0[1] + a * t1[1], dyaw])

    def value(self, key: str, frame: float) -> float:
        """Linear interpolation of a per-frame meta array (e.g. 'seatedness')."""
        i0, i1, a = self._frame(frame)
        arr = self.meta[key]
        return float((1 - a) * arr[i0] + a * arr[i1])

    def marks(self, key: str) -> Tuple[int, int]:
        lo, hi = self.meta[key]
        return int(lo), int(hi)


def load_clip(path, name: Optional[str] = None) -> Clip:
    data = np.load(str(path), allow_pickle=False)
    rot = data['rotations_xyzw'].astype(np.float64)
    rot /= np.linalg.norm(rot, axis=-1, keepdims=True)
    known = {'translations', 'rotations_xyzw', 'root_track', 'markers', 'fps', 'loop'}
    meta = {k: data[k] for k in data.files if k not in known}
    return Clip(name or Path(path).stem, data['translations'].astype(np.float64), rot,
                data['root_track'].astype(np.float64), data['markers'].astype(np.float64),
                float(data['fps']), bool(data['loop']), meta)


class ClipLibrary:
    """The baked clips of one character plus its skeleton topology."""

    def __init__(self, clips: Dict[str, Clip]):
        missing = [n for n in ('walk', 'idle') if n not in clips]
        if missing:
            raise ValueError(f'clip library lacks {missing}')
        self.clips = clips
        any_clip = clips['walk']
        self.joints: List[str] = [str(j) for j in any_clip.meta['joints']]
        self.short = [j.split('/')[-1] for j in self.joints]
        index = {j: i for i, j in enumerate(self.joints)}
        self.parents = [index[j.rsplit('/', 1)[0]] if '/' in j else -1 for j in self.joints]
        self.world_scale = float(any_clip.meta.get('world_scale', 1.0))
        self.marker_joints = [str(m) for m in any_clip.meta.get('marker_joints', [])]
        self._legs = {side: [self.short.index(n) for n in (f'{side}_Thigh', f'{side}_Calf', f'{side}_Foot')]
                      for side in ('L', 'R')}
        self.hip = self.short.index('Hip')
        self.last_rigid = 0.0
        # shoe-sole points attached to the foot joints (baked from the skinned idle pose); fallback:
        # the foot joints themselves against their flat-foot heights
        idle = clips['idle']
        if 'sole_joints' in idle.meta:
            self._sole_joints = [int(j) for j in idle.meta['sole_joints']]
            self._sole_local = idle.meta['sole_local'].astype(np.float64)
            self._sole_rest = 0.0
        else:
            self._sole_joints = [self.short.index(n) for n in ('L_Foot', 'R_Foot', 'L_ToeBase', 'R_ToeBase')]
            self._sole_local = np.zeros((4, 3))
            flat = self.world_of(idle.sample(0.0), self._sole_joints)
            self._sole_rest = np.array([flat[j][0][2] for j in self._sole_joints])

    @classmethod
    def load(cls, folder) -> 'ClipLibrary':
        folder = Path(folder)
        clips = {n: load_clip(folder / f'{n}.npz', n) for n in CLIP_NAMES if (folder / f'{n}.npz').exists()}
        return cls(clips)

    def __getitem__(self, name: str) -> Clip:
        return self.clips[name]

    def __contains__(self, name: str) -> bool:
        return name in self.clips

    def joint(self, short_name: str) -> int:
        return self.short.index(short_name)

    def sit_clip(self, kind: str) -> Clip:
        name = f'sit_{kind}'
        if name in self.clips:
            return self.clips[name]
        return self.clips['sit_chair'] if 'sit_chair' in self.clips else self.clips['sit_sofa']

    # -- forward kinematics of a few joints -------------------------------
    def chain(self, joint: int) -> List[int]:
        out = []
        while joint >= 0:
            out.append(joint)
            joint = self.parents[joint]
        return out[::-1]

    def world_of(self, pose: Pose, joints: Sequence[int]) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """Skeleton-space (position, rotation xyzw) of `joints` (and their ancestors)."""
        cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for j in joints:
            for k in self.chain(j):
                if k in cache:
                    continue
                p = self.parents[k]
                if p < 0:
                    cache[k] = (pose.translations[k].copy(), pose.rotations[k].copy())
                else:
                    pp, pr = cache[p]
                    cache[k] = (pp + quat_rotate(pr, pose.translations[k]), quat_mul(pr, pose.rotations[k]))
        return cache

    def point(self, pose: Pose, short_name: str) -> np.ndarray:
        j = self.joint(short_name)
        return self.world_of(pose, [j])[j][0]

    def floor_lift(self, pose: Pose) -> float:
        """How far (skeleton units) the pose must be raised so no foot goes below the floor.

        Blending the idle and walk clips at intermediate weights (starts, stops, in-place turns) can
        push a stance foot up to 6 cm under the floor (measured with CPU skinning); the sole is
        represented by the baked `sole_local` points riding on the foot joints."""
        world = self.world_of(pose, sorted(set(self._sole_joints)))
        pos = np.array([world[j][0] for j in self._sole_joints])
        rot = np.array([world[j][1] for j in self._sole_joints])
        z = (pos + quat_rotate(rot, self._sole_local))[:, 2] - self._sole_rest
        return float(max(0.0, -z.min()))

    # -- seat-height adaptation ------------------------------------------
    def raise_pelvis(self, pose: Pose, dz_skel: float, knee_min_z: Optional[float] = None, iterations: int = 4,
                     tuck_skel: float = 0.0, rigid_start: float = 0.0) -> Pose:
        """Raise the Hip by `dz_skel` (skeleton units) onto a seat.

        The feet stay planted (two-bone analytic IK per leg in the plane of the original knee bend)
        as long as the knees stay at least `knee_min_z` high (seat top + thigh thickness, skeleton
        units); where the lower legs are too short for that (the 1.26 m child on a 0.46 m chair) the
        missing height is lifted rigidly, so the feet dangle instead of the thighs sinking into the
        seat. Why: the baked sit clips put the buttocks at 0.33 m (adults) / 0.27 m (KID) while the
        kujiale seats are 0.43-0.46 m, and simply lifting the character would float adult feet.
        `tuck_skel` moves both ankle targets backward (toward the seat) by that distance, e.g. to keep
        the feet off a table's trestle foot.
        `rigid_start` warm-starts the rigid part (the controller passes last step's value, so a held
        seated pose converges in one IK solve); the rigid part used is left in `self.last_rigid`.
        """
        if abs(dz_skel) < 1e-6 and abs(tuck_skel) < 1e-6:
            self.last_rigid = 0.0
            return pose
        rigid = min(max(rigid_start, 0.0), max(dz_skel, 0.0)) if knee_min_z is not None else 0.0
        out = pose
        for _ in range(max(iterations, 1)):
            # dangling feet (rigid lift) hang freely: tucking them back would push the calves into the seat front
            tuck = tuck_skel * max(0.0, 1.0 - rigid / 0.02)
            out = self._raise_ik(pose, dz_skel - rigid, rigid, tuck)
            if knee_min_z is None:
                break
            knees = self.world_of(out, [self._legs['L'][1], self._legs['R'][1]])
            knee_z = min(knees[self._legs['L'][1]][0][2], knees[self._legs['R'][1]][0][2])
            if knee_z >= knee_min_z - 1e-4 or rigid >= dz_skel:
                break
            rigid = min(dz_skel, rigid + (knee_min_z - knee_z))
        self.last_rigid = rigid
        return out

    def _raise_ik(self, pose: Pose, dz_ik: float, dz_rigid: float, tuck: float = 0.0) -> Pose:
        legs = [j for side in self._legs.values() for j in side]
        before = self.world_of(pose, legs)
        out = pose.copy()
        out.translations[self.hip, 2] += dz_ik + dz_rigid
        up = np.array([0.0, 0.0, dz_ik + dz_rigid])
        lift = np.array([0.0, tuck, dz_rigid])  # skeleton +Y is backward (the asset faces -Y)
        for thigh, calf, foot in self._legs.values():
            t0, rt0 = before[thigh]
            k0, rc0 = before[calf]
            a0, rf0 = before[foot]
            t1 = t0 + up  # the hip chain above the thigh only translates
            k1 = k0 + up
            target = a0 + lift
            l1 = np.linalg.norm(k0 - t0)
            l2 = np.linalg.norm(a0 - k0)
            d_vec = target - t1
            d = float(np.clip(np.linalg.norm(d_vec), abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4))
            u = d_vec / max(np.linalg.norm(d_vec), 1e-9)
            pole = (k1 - t1) - np.dot(k1 - t1, u) * u
            v = pole / max(np.linalg.norm(pole), 1e-9)
            a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
            h = math.sqrt(max(l1 * l1 - a * a, 0.0))
            knee = t1 + a * u + h * v
            r_thigh = quat_from_to(k1 - t1, knee - t1)
            q_thigh = quat_mul(r_thigh, rt0)
            calf_dir = quat_rotate(r_thigh, a0 - k0)
            q_calf = quat_mul(quat_from_to(calf_dir, t1 + u * d - knee), quat_mul(r_thigh, rc0))
            # locals: the thigh's parent (Pelvis) keeps its rotation (only the Hip translated)
            parent_rot = self.world_of(out, [self.parents[thigh]])[self.parents[thigh]][1]
            out.rotations[thigh] = quat_mul(quat_conj(parent_rot), q_thigh)
            out.rotations[calf] = quat_mul(quat_conj(q_thigh), q_calf)
            out.rotations[foot] = quat_mul(quat_conj(q_calf), rf0)
        return out
