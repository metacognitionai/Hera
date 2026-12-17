"""Versioned CPU-only compiled full-pose IK, independently admitted by HERA FK.

This proposes joint targets only. Existing full-path, self/scene collision,
support/contact and execution checks remain the authority. No simulator starts.
"""
from contextlib import contextmanager
import hashlib
import importlib
from pathlib import Path
import sys
import sysconfig

import numpy as np

from .exact_ik_cache import exact_ik_cache, _geometry
from .franka_kinematics import ArmModel, load_arm_model, pose_residual

BACKEND = 'native_lula_full_pose_v1'
URDF_SHA256 = 'e9024642e7952cbcaec0ae14425bf1cd19d674d3c98eeef3793913f63a8101b6'
DESCRIPTOR_SHA256 = 'e4e1125a73be58093f5b496ceca843abd0a752701ff276e5661b8cb54cdc3355'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class NativeLula:
    def __init__(self, arm, urdf, descriptor, native=None):
        if type(arm) is not ArmModel:
            raise ValueError('Native Lula requires the ordinary registered ArmModel')
        if _sha(urdf) != URDF_SHA256 or _sha(descriptor) != DESCRIPTOR_SHA256:
            raise ValueError('Native Lula source model is not the registered robot')
        reference = load_arm_model(urdf, tool_offset=arm.tool_offset, base=arm.base)
        self.geometry = _geometry(arm)
        if self.geometry != _geometry(reference):
            raise ValueError('Analytic chain differs from the registered native Lula chain')
        if native is None:
            try:
                native = importlib.import_module('lula')
            except ImportError:
                bundle = Path(sysconfig.get_paths()['purelib']) / 'isaacsim/extsDeprecated/isaacsim.robot_motion.lula/pip_prebundle'
                if not bundle.is_dir():
                    raise ValueError('Installed native Lula bundle is unavailable')
                sys.path.insert(0, str(bundle))
                native = importlib.import_module('lula')
        self.native, self.arm = native, arm
        self.native_calls = 0
        self.seed_admissions = 0
        self.robot = native.load_robot(str(descriptor), str(urdf))
        self.kin = self.robot.kinematics()
        names = [self.kin.c_space_coord_name(i) for i in range(self.kin.num_c_space_coords())]
        if names != [joint.name for joint in arm.joints if joint.axis is not None]:
            raise ValueError('Native Lula joint order differs from the analytic chain')
        pose = self.kin.pose(self.robot.default_c_space_configuration(), 'panda_link0')
        self.root_from_link0 = np.eye(4)
        self.root_from_link0[:3, :3] = np.asarray(pose.rotation.matrix())
        self.root_from_link0[:3, 3] = np.asarray(pose.translation).reshape(3)
        self.identity = {'backend': BACKEND, 'urdf_sha256': URDF_SHA256,
                         'descriptor_sha256': DESCRIPTOR_SHA256,
                         'native_module_sha256': _sha(native.__file__),
                         'native_frame': 'panda_hand', 'joint_names': names,
                         'admission': 'Independent HERA analytic FK, radian pose residual and inner joint limits; full path/contact guards still required.'}

    def solve(self, position, rotation, q0, base, tol_pos, tol_rot):
        position, rotation = np.asarray(position, float), np.asarray(rotation, float)
        if position.shape != (3,) or rotation.shape != (3, 3) or not np.isfinite(position).all() or not np.isfinite(rotation).all():
            raise ValueError('Native Lula needs an ordinary finite full pose')
        if not np.isfinite([tol_pos, tol_rot]).all() or tol_pos <= 0 or tol_rot <= 0:
            raise ValueError('Native Lula needs positive finite pose tolerances')
        lo, hi = self.arm.lower + .001, self.arm.upper - .001
        seed = np.clip(np.asarray(q0 if q0 is not None else (lo+hi)/2, float), lo, hi)
        if seed.shape != (7,) or not np.isfinite(seed).all():
            raise ValueError('Native Lula needs seven finite seed coordinates')
        pe, re = pose_residual(self.arm.tool_frame(seed, base=base), position, rotation)
        if np.isfinite([pe, re]).all() and pe < tol_pos and re < tol_rot:
            self.seed_admissions += 1
            return seed.copy(), True, pe, re
        if _geometry(self.arm) != self.geometry:
            raise ValueError('Registered IK geometry changed during search')
        world_from_link0 = self.arm.base if base is None else np.asarray(base, float)
        target = np.eye(4)
        target[:3, :3], target[:3, 3] = rotation, position
        hand = self.root_from_link0 @ np.linalg.inv(world_from_link0) @ target @ np.linalg.inv(self.arm._tool)
        config = self.native.CyclicCoordDescentIkConfig()
        config.position_tolerance = float(tol_pos)
        # Lula measures paired rotation-column chord distance, not radians.
        config.orientation_tolerance = float(2*np.sin(tol_rot/2))
        config.max_num_descents = 1
        config.sampling_seed = 44721
        config.cspace_seeds = [seed]
        self.native_calls += 1
        result = self.native.compute_ik_ccd(self.kin,
            self.native.Pose3(self.native.Rotation3(hand[:3, :3]), hand[:3, 3]), 'panda_hand', config)
        q = np.asarray(result.cspace_position, float)
        if q.shape != (7,) or not np.isfinite(q).all():
            return seed.copy(), False, float('inf'), float('inf')
        # Same inset limits as the original DLS solver. Clamping is followed by
        # independent FK; the native solver's success flag never admits a pose.
        q = np.clip(q, lo, hi)
        pe, re = pose_residual(self.arm.tool_frame(q, base=base), position, rotation)
        ok = bool(np.isfinite([pe, re]).all() and pe < tol_pos and re < tol_rot)
        return q, ok, pe, re


# The whole-episode strategy for every RFranka model built in this process (episode_session --planning-ik).
WHOLE_EPISODE_BACKEND = BACKEND
WHOLE_EPISODE_CHOICES = (BACKEND, 'python_dls_v1')


from . import run_control


def select_whole_episode_backend(name):
    """Choose before the first arm model is built; models already built keep their backend."""
    global WHOLE_EPISODE_BACKEND
    if name not in WHOLE_EPISODE_CHOICES:
        raise ValueError(f'unknown whole-episode IK backend {name!r}')
    WHOLE_EPISODE_BACKEND = name


def enable_native_backend(arm, urdf, descriptor):
    """Bind the registered solver to a new RFranka model, never a live process."""
    if WHOLE_EPISODE_BACKEND == 'python_dls_v1':
        identity = {'backend': 'python_dls_v1', 'selected_by': '--planning-ik python_dls_v1'}
        arm._planning_backend_identity = identity
        from .planning_progress import phase
        with phase('planning_solver_initialized', dict(backend='python_dls_v1', backend_identity=identity,
                                                      queries=0, solver_calls=0, native_calls=0)):
            pass
        return identity
    try:
        solver = NativeLula(arm, urdf, descriptor)
    except (ImportError, OSError, ValueError, AttributeError) as error:
        identity = {'backend': 'python_dls_v1', 'native_unavailable_reason': str(error)[:240]}
        arm._planning_backend_identity = identity
        return identity
    arm._planning_native_solver = solver
    arm._planning_native_stats = dict(queries=0, native_calls=0, fallback_calls=0)
    arm._planning_backend_identity = solver.identity
    arm._planning_backend_token = tuple(solver.identity[k] for k in
        ('backend', 'urdf_sha256', 'descriptor_sha256', 'native_module_sha256'))
    # One bounded local provenance record. No native clock/scene read or render.
    from .planning_progress import phase
    with phase('planning_solver_initialized', dict(backend=BACKEND, backend_identity=solver.identity,
                                                  queries=0, solver_calls=0, native_calls=0)):
        pass
    return solver.identity


@contextmanager
def planning_ik(arm, *, strategy=BACKEND, source_files=None):
    """One search-local strategy; unsupported models retain exact original IK."""
    identity = vars(arm).get('_planning_backend_identity') if arm is not None and hasattr(arm, '__dict__') else None
    if (source_files is None and type(identity) is dict
            and identity.get('selected_by') == '--planning-ik python_dls_v1'):
        # A model built under --planning-ik python_dls_v1 plans every search (the mechanism stand search included)
        # with the exact damped least squares alone, as the Mac-era runs did: no native proposal, no cache.
        yield dict(backend='python_dls_v1', backend_identity=identity, queries=0, solver_calls=0,
                   cache_hits=0, native_calls=0, fallback_calls=0, caching_supported=False)
        return
    if strategy == 'exact_dls_cache_v1' or type(arm) is not ArmModel:
        with exact_ik_cache(arm) as stats:
            stats['backend'] = 'exact_dls_cache_v1'
            yield stats
        return
    if strategy != BACKEND:
        raise ValueError('Unknown versioned planning IK strategy')
    prior = vars(arm).get('ik')
    had_prior = 'ik' in vars(arm)
    original = arm.ik
    try:
        if had_prior:
            raise ValueError('Existing mathematical solver override is preserved')
        existing = vars(arm).get('_planning_native_solver') if source_files is None else None
        if existing is not None and type(existing) is not NativeLula:
            existing = None
        if source_files is None and existing is None:
            from .rfranka_paths import ik_files
            source_files = ik_files()
        solver = existing if existing is not None else NativeLula(arm, *source_files)
    except (ImportError, OSError, ValueError, AttributeError) as error:
        with exact_ik_cache(arm) as stats:
            stats.update(backend='exact_dls_cache_v1', native_unavailable_reason=str(error)[:240])
            yield stats
        return
    stats = dict(backend=BACKEND, backend_identity=solver.identity, queries=0, solver_calls=0,
                 cache_hits=0, native_calls=0, fallback_calls=0, caching_supported=False)
    def ik(position, rotation=None, q0=None, base=None, posture=None, rot_weight=.5,
           tol_pos=.003, tol_rot=.03, iterations=150, damping=.03, posture_gain=.02, axis=None, stall=20):
        # One run_control count per solve (search progress, the opt-in --search-budget, release interrupts): the
        # native path never reached ArmModel.ik's own count, so a budget saw 1 query of 254,829 (M10@0189, cx-m10s).
        run_control.ik_call()
        stats['queries'] += 1
        stats['solver_calls'] += 1
        if rotation is not None:
            before = solver.native_calls
            try:
                return solver.solve(position, rotation, q0, base, tol_pos, tol_rot)
            except (ValueError, TypeError, RuntimeError):
                stats['fallback_calls'] += 1
            finally:
                stats['native_calls'] += solver.native_calls - before
        else:
            stats['fallback_calls'] += 1
        with run_control.counted_solve():
            return original(position, rotation, q0, base, posture, rot_weight, tol_pos, tol_rot,
                            iterations, damping, posture_gain, axis, stall)
    arm.ik = ik
    try:
        yield stats
    finally:
        if had_prior:
            vars(arm)['ik'] = prior
        else:
            vars(arm).pop('ik', None)
