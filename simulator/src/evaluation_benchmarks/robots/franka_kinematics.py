"""Franka Panda kinematics without a simulator: the URDF chain, forward kinematics, a damped-least-squares IK with
joint limits and a posture preference, and the collision-sphere model of Lula's robot descriptor.

Used by Rfranka's offline planner (reach checks, joint waypoints for the scripted rollout) where Isaac's own
pinocchio / PINK are not importable. The URDF and descriptor are the ones the runtime PINK IK uses (copied next to
the Rfranka asset by scripts/build_rfranka_asset.py), so link frames and sphere centres agree with the simulator.

Frames: ``panda_link0`` is the arm base (Rfranka mounts it on the deck; `ArmModel.base` is link0's pose in the robot's
``base_link`` frame); the tool point is ``panda_hand`` + ``tool_offset`` along the hand's z (HERA's fingertip point).
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import run_control

ARM_JOINTS = tuple(f'panda_joint{i}' for i in range(1, 8))
CHAIN_LINKS = ('panda_link0', 'panda_link1', 'panda_link2', 'panda_link3', 'panda_link4', 'panda_link5', 'panda_link6',
               'panda_link7', 'panda_link8', 'panda_hand')


def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def transform(xyz=(0.0, 0.0, 0.0), rot: Optional[np.ndarray] = None) -> np.ndarray:
    m = np.eye(4)
    if rot is not None:
        m[:3, :3] = rot
    m[:3, 3] = xyz
    return m


def axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, float) / max(np.linalg.norm(axis), 1e-12)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def rotation_error(r_cur: np.ndarray, r_goal: np.ndarray) -> np.ndarray:
    """Axis * angle (3,) rotating r_cur onto r_goal, in the world frame."""
    r = r_goal @ r_cur.T
    cos = max(-1.0, min(1.0, (np.trace(r) - 1) / 2))
    angle = math.acos(cos)
    if angle < 1e-9:
        return np.zeros(3)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    s = math.sin(angle)
    if abs(s) < 1e-6:   # ~180 deg: fall back to the symmetric part
        w, vecs = np.linalg.eigh((r + r.T) / 2)
        return vecs[:, int(np.argmax(w))] * angle
    return v / (2 * s) * angle


def pose_residual(tool, position, rotation=None, axis=None):
    """Position/orientation residual at an explicitly evaluated FK pose."""
    tool=np.asarray(tool,float);position=np.asarray(position,float)
    if not np.isfinite(np.r_[tool.ravel(),position.ravel()]).all():
        return math.inf,math.inf
    pe=float(np.linalg.norm(tool[:3,3]-position))
    if axis is not None:
        axis=np.asarray(axis,float)
        length=float(np.linalg.norm(axis))
        if not math.isfinite(length) or length<1e-12:return pe,math.inf
        axis=axis/length;current=tool[:3,2]
        re=math.atan2(float(np.linalg.norm(np.cross(current,axis))),float(current@axis))
    elif rotation is not None:
        rotation=np.asarray(rotation,float)
        if not np.isfinite(rotation).all():return pe,math.inf
        re=float(np.linalg.norm(rotation_error(tool[:3,:3],rotation)))
    else:re=0.
    return pe,re


@dataclass
class Joint:
    name: str
    origin: np.ndarray          # 4x4 in the parent link frame
    axis: Optional[np.ndarray]  # None for fixed joints
    lower: float = -math.inf
    upper: float = math.inf


def _rotate_z(m: np.ndarray, angle: float) -> np.ndarray:
    """m @ Rz(angle) for a 4x4 `m` (all the Franka's joint axes are their link's z)."""
    c, s = math.cos(angle), math.sin(angle)
    out = m.copy()
    out[:, 0] = c * m[:, 0] + s * m[:, 1]
    out[:, 1] = -s * m[:, 0] + c * m[:, 1]
    return out


@dataclass
class ArmModel:
    """The Franka chain link0 -> hand, with the descriptor's collision spheres."""
    joints: List[Joint]                                         # in chain order (revolute + fixed)
    spheres: Dict[str, List[Tuple[np.ndarray, float]]]          # link -> [(centre in link frame, radius)]
    tool_offset: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.10335]))
    base: np.ndarray = field(default_factory=lambda: np.eye(4))  # link0 in the robot base frame

    def __post_init__(self):
        self._tool = transform(self.tool_offset)
        self._sph = {link: (np.array([c for c, _ in items]), np.array([r for _, r in items]))
                     for link, items in self.spheres.items() if items}

    @property
    def lower(self) -> np.ndarray:
        return np.array([j.lower for j in self.joints if j.axis is not None])

    @property
    def upper(self) -> np.ndarray:
        return np.array([j.upper for j in self.joints if j.axis is not None])

    # ---- forward kinematics
    def _chain(self, q: Sequence[float], base: Optional[np.ndarray] = None):
        """Link frames, and each revolute joint's (axis, origin) in the world (or `base`) frame."""
        m = (self.base if base is None else base).copy()
        frames = {'panda_link0': m}
        axes = []
        qi = 0
        for joint, child in zip(self.joints, CHAIN_LINKS[1:]):
            m = m @ joint.origin
            if joint.axis is not None:
                if joint.axis[2] > 0.999:
                    axes.append((m[:3, 2].copy(), m[:3, 3].copy()))
                    m = _rotate_z(m, float(q[qi]))
                else:
                    axes.append(((m[:3, :3] @ joint.axis), m[:3, 3].copy()))
                    m = m @ transform(rot=axis_angle(joint.axis, float(q[qi])))
                qi += 1
            frames[child] = m
        return frames, axes

    def link_frames(self, q: Sequence[float], base: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """World (or `base`) frames of panda_link0 .. panda_hand for joint vector `q` (7,)."""
        return self._chain(q, base)[0]

    def tool_frame(self, q: Sequence[float], base: Optional[np.ndarray] = None) -> np.ndarray:
        return self.link_frames(q, base)['panda_hand'] @ self._tool

    def sphere_centres(self, q: Sequence[float], base: Optional[np.ndarray] = None,
                       links: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """(N, 3) world centres, (N,) radii and the link of each sphere."""
        frames = self.link_frames(q, base)
        centres, radii, owners = [], [], []
        for link, (c, r) in self._sph.items():
            if (links is not None and link not in links) or link not in frames:
                continue
            f = frames[link]
            centres.append(c @ f[:3, :3].T + f[:3, 3])
            radii.append(r)
            owners += [link] * len(r)
        if not centres:
            return np.zeros((0, 3)), np.zeros(0), []
        return np.concatenate(centres), np.concatenate(radii), owners

    # ---- inverse kinematics
    def jacobian(self, q: np.ndarray, base: Optional[np.ndarray] = None) -> np.ndarray:
        """(6, 7) geometric Jacobian of the tool point [linear; angular] (world frame)."""
        return self._jacobian(q, base)[0]

    def _jacobian(self, q, base=None):
        frames, axes = self._chain(q, base)
        tool = frames['panda_hand'] @ self._tool
        p = tool[:3, 3]
        jac = np.zeros((6, len(axes)))
        # NumPy's cross dispatch/axis normalization dominated this tiny kernel
        # in actual full-stroke planning. Batch independent joint columns;
        # each float64 multiply/subtract remains np.cross's original operation.
        ordinary = (type(p) is np.ndarray and p.dtype == np.dtype(float) and
                    all(type(z) is np.ndarray and type(o) is np.ndarray and
                        z.dtype == o.dtype == np.dtype(float) and z.shape == o.shape == (3,)
                        for z, o in axes))
        if axes and ordinary:
            z = np.asarray([z for z, _ in axes])
            o = np.asarray([o for _, o in axes])
            jac[:3] = np.cross(z, p - o).T
            jac[3:] = z.T
        else:
            for i, (z, o) in enumerate(axes):
                jac[:3, i] = np.cross(z, p - o)
                jac[3:, i] = z
        return jac, tool

    def ik(self, position: Sequence[float], rotation: Optional[np.ndarray] = None, q0: Optional[Sequence[float]] = None,
           base: Optional[np.ndarray] = None, posture: Optional[Sequence[float]] = None, rot_weight: float = 0.5,
           tol_pos: float = 0.003, tol_rot: float = 0.03, iterations: int = 150, damping: float = 0.03,
           posture_gain: float = 0.02, axis: Optional[Sequence[float]] = None,
           stall: int = 20) -> Tuple[np.ndarray, bool, float, float]:
        """(q, ok, position error m, rotation error rad) putting the tool on `position` (world, or `base` frame)
        with the hand `rotation` (3x3), or only the hand's z along `axis` (the approach direction; the roll about it
        is free), or neither (position only). Damped least squares with joint-limit clamping and a null-space pull
        toward `posture` (default: the start); gives up after `stall` iterations without progress."""
        run_control.ik_call()      # search progress lines, an opt-in search budget, a release interrupt (gpud)
        native = getattr(self, '_planning_native_solver', None)
        if native is not None and rotation is not None and axis is None:
            stats = self._planning_native_stats
            stats['queries'] += 1
            before = native.native_calls
            try:
                proposal = native.solve(position, rotation, q0, base, tol_pos, tol_rot)
            except (ValueError, TypeError, RuntimeError):
                proposal = None
            finally:
                stats['native_calls'] += native.native_calls - before
            if proposal is not None and proposal[1]:
                return proposal
            # The native proposal is a speed path, never the last word: when it misses the residual (a single CCD
            # descent stopped just outside a tight 1 mrad lift tolerance, E06@kujiale_0110 loaded lift), solve with
            # the exact damped least squares below, as the Mac-era qualifying runs did for every query.
            stats['fallback_calls'] += 1
        return self._ik_dls(position, rotation, q0, base, posture, rot_weight, tol_pos, tol_rot,
                            iterations, damping, posture_gain, axis, stall)

    def ik_dls(self, position, rotation=None, q0=None, base=None, posture=None, rot_weight=.5,
               tol_pos=.003, tol_rot=.03, iterations=150, damping=.03, posture_gain=.02,
               axis=None, stall=20):
        """Exact analytic-chain DLS, without a native proposal or search wrapper. A direct call (the precision
        fallbacks) is one IK call for run_control, like `ik`."""
        run_control.ik_call()
        return self._ik_dls(position, rotation, q0, base, posture, rot_weight, tol_pos, tol_rot,
                            iterations, damping, posture_gain, axis, stall)

    def _ik_dls(self, position, rotation=None, q0=None, base=None, posture=None, rot_weight=.5,
                tol_pos=.003, tol_rot=.03, iterations=150, damping=.03, posture_gain=.02,
                axis=None, stall=20):
        lo, hi = self.lower + 1e-3, self.upper - 1e-3
        q = np.clip(np.array(q0 if q0 is not None else (lo + hi) / 2, float), lo, hi)
        post = np.array(posture if posture is not None else q, float)
        goal_p = np.asarray(position, float)
        goal_a = None if axis is None else np.asarray(axis, float) / np.linalg.norm(axis)
        pe = re = math.inf
        best, since = math.inf, 0
        eye = np.eye(len(q))
        for _ in range(iterations):
            jac, t = self._jacobian(q, base)
            e_p = goal_p - t[:3, 3]
            if goal_a is not None:
                z = t[:3, 2]
                c = np.cross(z, goal_a)
                sn, cs = float(np.linalg.norm(c)), float(np.dot(z, goal_a))
                ang = math.atan2(sn, cs)
                if sn > 1e-9:
                    e_r = c / sn * ang
                else:
                    e_r = np.zeros(3) if cs > 0 else np.cross(z, t[:3, 0]) * math.pi
                j_r = (np.eye(3) - np.outer(z, z)) @ jac[3:]
            elif rotation is not None:
                e_r, j_r = rotation_error(t[:3, :3], rotation), jac[3:]
            else:
                e_r, j_r = None, None
            pe, re = float(np.linalg.norm(e_p)), (float(np.linalg.norm(e_r)) if e_r is not None else 0.0)
            if pe < tol_pos and re < tol_rot:
                return q, True, pe, re
            err = pe + 0.2 * re
            if err < best - 1e-4:
                best, since = err, 0
            else:
                since += 1
                if since > stall:
                    break
            if e_r is None:
                j, e = jac[:3], e_p
            else:
                j, e = np.vstack([jac[:3], rot_weight * j_r]), np.concatenate([e_p, rot_weight * e_r])
            jjt = j @ j.T + (damping ** 2) * np.eye(j.shape[0])
            dq = j.T @ np.linalg.solve(jjt, e)
            null = eye - np.linalg.pinv(j, rcond=1e-4) @ j
            dq += null @ (posture_gain * (post - q))
            step = float(np.linalg.norm(dq))
            if step > 0.3:
                dq *= 0.3 / step
            q = np.clip(q + dq, lo, hi)
        # The final iteration may have updated q after computing its residual.
        # Never return an old error alongside a different joint configuration.
        pe,re=pose_residual(self.tool_frame(q,base),goal_p,rotation,goal_a)
        return q,pe<tol_pos and re<tol_rot,pe,re


def _origin(el) -> np.ndarray:
    if el is None:
        return np.eye(4)
    xyz = [float(v) for v in (el.get('xyz') or '0 0 0').split()]
    rpy = [float(v) for v in (el.get('rpy') or '0 0 0').split()]
    return transform(xyz, rpy_matrix(*rpy))


def load_arm_model(urdf: Path, descriptor: Optional[Path] = None, tool_offset=(0.0, 0.0, 0.10335),
                   base: Optional[np.ndarray] = None) -> ArmModel:
    """The chain panda_link0 -> panda_hand from `urdf`, spheres from Lula's `descriptor` (collision_spheres)."""
    root = ET.parse(str(urdf)).getroot()
    by_child = {j.find('child').get('link'): j for j in root.findall('joint')}
    joints = []
    for child in CHAIN_LINKS[1:]:
        el = by_child[child]
        jtype = el.get('type')
        axis = None
        lower, upper = -math.inf, math.inf
        if jtype in ('revolute', 'continuous'):
            axis = np.array([float(v) for v in el.find('axis').get('xyz').split()])
            lim = el.find('limit')
            if lim is not None and jtype == 'revolute':
                lower, upper = float(lim.get('lower')), float(lim.get('upper'))
        joints.append(Joint(el.get('name'), _origin(el.find('origin')), axis, lower, upper))
    spheres: Dict[str, List[Tuple[np.ndarray, float]]] = {}
    if descriptor is not None:
        import yaml

        data = yaml.safe_load(Path(descriptor).read_text())
        for entry in data.get('collision_spheres') or []:
            for link, items in entry.items():
                spheres.setdefault(link, [])
                for it in items:
                    spheres[link].append((np.asarray(it['center'], float), float(it['radius'])))
    return ArmModel(joints=joints, spheres=spheres, tool_offset=np.asarray(tool_offset, float),
                    base=np.eye(4) if base is None else np.asarray(base, float))


def rfranka_arm_model(config: Optional[dict] = None) -> ArmModel:
    """The Franka of Rfranka: link0 at (arm_mount_x, 0, deck height) in base_link, its URDF / descriptor next to the
    asset, the HERA tool offset."""
    from evaluation_benchmarks.robots import rfranka_paths

    config = config or rfranka_paths.load_config()
    urdf, descriptor = rfranka_paths.ik_files(config)
    deck = 0.28 * float(config['chassis'].get('scale_z', 1.0))
    base = transform((float(config['arm_mount_x']), 0.0, deck))
    arm = load_arm_model(urdf, descriptor, tuple(config['links']['tool_offset']), base)
    # Versioned proposal strategy for this exact registered model; every
    # returned target still passes independent FK and the existing path guards.
    from .planning_ik import enable_native_backend
    enable_native_backend(arm, urdf, descriptor)
    return arm
