"""Public hand configuration and read-only evidence from the parsed hand."""
from pathlib import Path
import hashlib
import numpy as np

SOURCE = 'source_independent_v1'
COUPLED = 'panda_native_mimic_v1'
HAND_PROFILES = (SOURCE, COUPLED)
ROBOT_FILES = {
    'rfranka/rfranka.usda': 'd477c97ba61e36ed1b9a4cc04226218833a02b5cc3ec6699d8d1d272b7bc1fdc',
    'rfranka/kinematics/lula_franka_gen.urdf': 'e9024642e7952cbcaec0ae14425bf1cd19d674d3c98eeef3793913f63a8101b6',
    'ridgeback_franka/ridgeback_franka.usd': 'ef780a6f5aa031566c4d9abcb643aa04e9238671987fc6d2e8ca8c7531ba2e5a',
    'ridgeback_franka/configuration/ridgeback_franka_robot_schema.usd': 'e1d0d73a238e15c8655ec33b7614e1ae6c9bbb8ae7652ed43f51a8455cdc7af3',
}

def require_profile(profile, embodiment):
    if profile not in HAND_PROFILES or (profile==COUPLED and embodiment not in (None,'rfranka')):
        raise ValueError(f'unknown or incompatible hand_profile: {profile!r} for {embodiment!r}')
    return profile

def public_hand_profile(ctx, configured, embodiment):
    """Provisional before boot; after reset advertise only the checked live hand."""
    if embodiment!='rfranka':return None
    if ctx is None:return require_profile(configured,embodiment)
    receipt=getattr(ctx,'hand_profile_receipt',None)
    if not isinstance(receipt,dict) or not receipt.get('applicable'):return None
    return require_profile(receipt['profile'],embodiment)

def source_identity(robot_usd):
    path=Path(robot_usd)
    if path.parts[-2:]!=('rfranka','rfranka.usda'):
        raise ValueError('Coupled profile requires the reviewed original RFranka asset')
    root=path.parent.parent
    values={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ROBOT_FILES}
    if values!=ROBOT_FILES:
        raise ValueError('Coupled profile source robot or kinematic dependency changed')
    return values

def native_readback(robot, profile):
    """Reads actual parsed tensor DOFs, including each finger independently."""
    names=tuple(robot.config.finger_joint_names)
    if names!=('panda_finger_joint1','panda_finger_joint2'):
        raise ValueError('Missing original Panda finger DOFs')
    art=robot.articulation;ix=[int(art.get_dof_index(n)) for n in names]
    if min(ix)<0 or len(set(ix))!=2:raise ValueError('Ambiguous native finger indices')
    native=art.unwrap();lo,hi=native.get_dof_limits()
    limits=np.stack([lo.numpy()[0,ix],hi.numpy()[0,ix]],axis=-1)
    efforts=native.get_dof_max_efforts().numpy()[0,ix]
    speeds=native.get_dof_max_velocities().numpy()[0,ix]
    q=np.asarray(art.get_joint_positions(ix),float).reshape(-1)
    if (q.shape!=(2,) or not np.isfinite(np.r_[q,limits.ravel(),efforts,speeds]).all()
        or not np.allclose(limits,[[0.,.04]]*2,rtol=0,atol=1e-7)
        or not np.allclose(efforts,[20,20],rtol=0,atol=1e-5)
        or not np.allclose(speeds,[.1,.1],rtol=0,atol=1e-6)
        or np.any(q<limits[:,0]-.0002) or np.any(q>limits[:,1]+.0002)):
        raise ValueError('Native finger state or limits differ from calibrated RFranka')
    residual=float(abs(q[0]-q[1]))
    if profile==COUPLED and residual>.0002:
        raise ValueError(f'Native reciprocal finger coordinates differ by {residual:.6f} m')
    return dict(native_joint_names=list(names),native_joint_indices=ix,native_joint_limits_m=limits.tolist(),
                native_effort_limit_n=efforts.tolist(),native_speed_limit_mps=speeds.tolist(),
                native_q_m=q.tolist(),native_abs_coordinate_difference_m=residual)

def verify_relation(stage,receipt):
    if not receipt.get('applicable',True):return
    from pxr import PhysxSchema,UsdPhysics
    paths=receipt['original_joint_paths'];joints=[stage.GetPrimAtPath(p) for p in paths]
    if len(joints)!=2 or not all(p and p.IsA(UsdPhysics.PrismaticJoint) for p in joints):
        raise ValueError('Missing original parsed Panda joint')
    schemata=[[str(s) for s in p.GetAppliedSchemas() if 'mimic' in str(s).lower()] for p in joints]
    if receipt['profile']==SOURCE:
        if any(schemata):raise ValueError('Source-independent profile unexpectedly contains coupling')
        return
    if schemata!=[[],['PhysxMimicJointAPI:rotX']]:
        raise ValueError('Expected exactly the calibrated native mimic joint')
    api=PhysxSchema.PhysxMimicJointAPI(joints[1],UsdPhysics.Tokens.rotX)
    if ([str(p) for p in api.GetReferenceJointRel().GetTargets()]!=paths[:1]
        or api.GetGearingAttr().Get()!=-1. or api.GetOffsetAttr().Get()!=0.):
        raise ValueError('Panda mimic relation no longer binds the two original fingers')

def capture_hand_profile(robot,stage,embodiment,profile):
    require_profile(profile,embodiment)
    if embodiment!='rfranka':return {'profile':None,'applicable':False,'embodiment':embodiment}
    source=robot.hand_source_receipt
    if source['profile']!=profile:raise ValueError('Requested and parsed hand profiles disagree')
    verify_relation(stage,source)
    coupling_source=Path(__file__).with_name('franka_hand_coupling.py')
    return dict(source,version=1,applicable=True,embodiment=embodiment,
                coupling_module_sha256=hashlib.sha256(coupling_source.read_bytes()).hexdigest(),
                source_robot_sha256=source_identity(robot.config.usd_path) if profile==COUPLED else None,
                relation_evidence='Composed native joint relationship plus measured joint coordinates at this read; '
                                  'continuous per-step reciprocity and calibration evidence are evaluated separately.',
                **native_readback(robot,profile))
