"""Versioned optical centre for the existing head RGB-D render product, in metres.

The review camera, robot sensor names, controller frames and physical USD are
unchanged. Only the opt-in RFranka camera's translate attribute is authored, in
the anonymous session layer. The measured source matrix is recorded first.
"""

SOURCE = 'source'
UP35 = 'rfranka_head_up35_v1'
HEAD_OPTICS = (SOURCE, UP35)
REVIEWED_ROBOT_SHA256 = 'd477c97ba61e36ed1b9a4cc04226218833a02b5cc3ec6699d8d1d272b7bc1fdc'


def _matrix(cam):
    import numpy as np
    # USD uses row vectors. Publish standard column-vector parent_from_camera.
    m=np.asarray(cam.GetLocalTransformation(),float).T
    if m.shape!=(4,4) or not np.isfinite(m).all():
        raise ValueError('Invalid local head camera matrix')
    return m


def _intrinsics(cam):
    return {'focal_length':float(cam.GetFocalLengthAttr().Get()),
            'horizontal_aperture':float(cam.GetHorizontalApertureAttr().Get()),
            'vertical_aperture':float(cam.GetVerticalApertureAttr().Get()),
            'horizontal_aperture_offset':float(cam.GetHorizontalApertureOffsetAttr().Get()),
            'vertical_aperture_offset':float(cam.GetVerticalApertureOffsetAttr().Get()),
            'projection':str(cam.GetProjectionAttr().Get()),
            'near_far_stage_units':list(map(float,cam.GetClippingRangeAttr().Get()))}


def apply_head_optics(stage, path, embodiment, profile):
    """Set once between normal sensor initialization and the first episode observation."""
    if profile not in HEAD_OPTICS:raise ValueError(f'unknown head optics: {profile}')
    receipt={'profile':profile,'version':1,'sensor':'head_rgbd','embodiment':embodiment,
             'camera_prim':path,'edited_properties':[],
             'matrix_convention':'column vector, parent_from_camera; metres; camera forward -Z, image up +Y'}
    if profile==UP35 and embodiment!='rfranka':
        raise ValueError(f'{profile} is reviewed only for RFranka')
    if not path:
        if profile!=SOURCE:raise ValueError('reviewed head optics needs an existing head_rgbd')
        return {**receipt,'sensor_available':False}
    import hashlib
    from pathlib import Path
    import numpy as np
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    cam=UsdGeom.Camera.Get(stage,path)
    if not cam:raise ValueError(f'Invalid head_rgbd path: {path}')
    prim=cam.GetPrim();m=_matrix(cam);meters=float(UsdGeom.GetStageMetersPerUnit(stage))
    if not np.isfinite(meters) or meters<=0:raise ValueError('Invalid stage scale for head optics')
    def metric(x):
        x=x.copy();x[:3,3]*=meters;return x.tolist()
    receipt.update(sensor_available=True,m_per_stage_unit=meters,parent_frame=prim.GetParent().GetName(),
                   source_parent_from_camera_m=metric(m),source_projection_parameters=_intrinsics(cam))
    if profile==UP35:
        if (not str(path).endswith('/head_tilt_link/head_rgbd') or abs(meters-1.)>1e-9
              or any(prim.HasAPI(a) for a in (UsdPhysics.RigidBodyAPI,UsdPhysics.CollisionAPI,UsdPhysics.MassAPI))):
            raise ValueError('up35 requires the source metre-scale, optical-only RFranka camera')
        ops=cam.GetOrderedXformOps()
        names=tuple(str(x.GetOpName()) for x in ops)
        # Isaac's Xform wrapper can append an identity scale to the authored
        # translate/orient pair on sensor initialization. Preserve that slot.
        # Reject non-unit or animated scale, pivots, inverse ops and resets.
        only_source=names==('xformOp:translate','xformOp:orient')
        unit_scale=(names==('xformOp:translate','xformOp:orient','xformOp:scale')
                    and np.array_equal(np.asarray(ops[-1].Get(),float),np.ones(3)))
        receipt['composed_source_xform_ops']=list(names)
        if (not (only_source or unit_scale) or cam.GetResetXformStack()
                or any(op.IsInverseOp() or op.GetAttr().GetNumTimeSamples() for op in ops)):
            raise ValueError(f'unreviewed source optical operations: {names}; parent frame {m.tolist()}')
        attr=ops[0].GetAttr();source=next((Path(spec.layer.realPath) for spec in attr.GetPropertyStack()
              if spec.layer.realPath and Path(spec.layer.realPath).name=='rfranka.usda'),None)
        if source is None or not source.is_file():raise ValueError('source RFranka camera layer not available')
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        basis=np.array([[0,0,-1],[-1,0,0],[0,1,0]])
        # On attachment Isaac reconstructs transforms through single-precision
        # native poses. Compare to the *exact* pinned original bytes, allowing
        # only micrometre/microradian scene-coordinate roundoff. Preserve this
        # existing composed translation/orientation rather than replacing it.
        translation_error=float(np.linalg.norm(m[:3,3]-[.035,0,0]))
        basis_error=float(np.linalg.norm(m[:3,:3]-basis,ord=2))
        receipt['runtime_vs_reviewed_source']={
            'translation_error_m':translation_error,'basis_operator_norm_error':basis_error,
            'maximum_translation_error_m':2e-6,'maximum_basis_operator_norm_error':2e-6}
        if digest!=REVIEWED_ROBOT_SHA256 or translation_error>2e-6 or basis_error>2e-6:
            raise ValueError('head optics differs from the reviewed source asset and local frame: '
                             f'source={source}, sha256={digest}, ops={names}, '
                             f'translation error={translation_error}, basis error={basis_error}, matrix={m.tolist()}')
        session=stage.GetSessionLayer()
        if not session or not session.anonymous:raise ValueError('head optics requires an anonymous session layer')
        with Usd.EditContext(stage,session):
            if not attr.Set(attr.Get()+Gf.Vec3d(0.,0.,.035)):raise ValueError('head optical translation write failed')
        receipt.update(reviewed_robot_sha256=digest,edited_properties=[str(attr.GetPath())],
                       offset_in_parent_m=[0.,0.,.035])
    else:
        receipt['offset_in_parent_m']=[0.,0.,0.]
    actual=_matrix(cam);expected=m.copy();expected[:3,3]+=np.array(receipt['offset_in_parent_m'])/meters
    if not np.allclose(actual,expected,atol=1e-9,rtol=0):raise ValueError('head optical change did not match requested transform')
    receipt['active_parent_from_camera_m']=metric(actual)
    verify_head_optics(stage,receipt)
    return receipt


def verify_head_optics(stage, receipt):
    """Fail closed if sensor reset changes the active native optical transform."""
    if not receipt.get('sensor_available'):return
    import numpy as np
    from pxr import UsdGeom
    cam=UsdGeom.Camera.Get(stage,receipt['camera_prim'])
    m=_matrix(cam).copy();m[:3,3]*=float(UsdGeom.GetStageMetersPerUnit(stage))
    if not np.allclose(m,receipt['active_parent_from_camera_m'],rtol=0,atol=1e-8) or _intrinsics(cam)!=receipt['source_projection_parameters']:
        raise ValueError('normal sensor reset changed head optical extrinsics or projection')


def policy_camera_mount(receipt):
    """Public fixed sensor calibration; omit world/scene data and source file paths."""
    return {k:receipt[k] for k in ('profile','version','sensor','sensor_available','parent_frame',
            'matrix_convention','active_parent_from_camera_m','offset_in_parent_m') if k in receipt}
