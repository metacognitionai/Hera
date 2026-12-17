"""Privileged pinhole calibration for a saved camera frame. Never part of policy observations."""
import numpy as np


def _matrix(value, shape):
    x=np.asarray(value,dtype=float)
    if x.size!=int(np.prod(shape)) or not np.isfinite(x).all():raise ValueError('missing or nonfinite calibration matrix')
    return x.reshape(shape).copy()


def project_measured_point(calibration,world_m,depth=None):
    """Pixel location and existing native depth at a world point, not object recognition."""
    if not calibration.get('valid'):return dict(status='unverified_camera')
    point=_matrix(world_m,(3,));unit=calibration['meters_per_scene_unit']
    local=np.r_[point/unit,1.]@calibration['render_view_row'];z=-local[2]*unit
    result={'world_m':point,'optical_depth_m':float(z)}
    if z<=0:return dict(result,status='behind_camera')
    near,far=unit*np.asarray(calibration['near_far_scene_units'])
    if not near<=z<=far:return dict(result,status='outside_clip_range')
    w,h=calibration['resolution_px']
    clip=local@calibration['render_projection_row']
    uv=(clip[:2]/clip[3]*[.5,-.5]+.5)*[w,h];result['pixel_uv']=uv
    if not (0<=uv[0]<w and 0<=uv[1]<h):return dict(result,status='outside_image')
    # Edge-origin pixel convention: floor(u,v) identifies the pixel footprint.
    ix,iy=np.floor(uv).astype(int);result.update(status='in_image',sample_xy_px=[int(ix),int(iy)])
    depth=np.asarray(depth) if depth is not None else None
    value=float(depth[iy,ix]) if depth is not None and depth.shape==(h,w) else None
    if value is not None and np.isfinite(value) and value>0:
        result.update(rendered_depth_m=value,surface_minus_point_depth_m=value-float(z))
    return result


def frame_calibration(sensor_data, image_shape, prim_path, usd_pose):
    """Read the same render's Replicator camera_params and compare with independent USD landmarks.

    Replicator stores row-vector view/projection matrices. Its translated-camera
    example has -100 in view row 4 for an eye at +100. Conversion to column-vector
    ROS coordinates requires transposing that view.
    Raw matrices are preserved on a convention mismatch; no guessed fallback.
    """
    result=dict(valid=False,source='Replicator CameraParams on the captured render product',
                camera_prim=str(prim_path),probe='read-only USD lens frame and sensor intrinsics; no marker in the scene')
    try:
        if not prim_path:raise ValueError('missing runtime camera prim path')
        params=sensor_data.get('camera_params')
        if not isinstance(params,dict):raise ValueError('render CameraParams unavailable')
        model=str(params['cameraModel'])
        result['model']=model
        if model.lower()!='pinhole':raise ValueError('only pinhole projections are calibrated')
        w,h=map(int,params['renderProductResolution'])
        if (h,w)!=tuple(image_shape[:2]) or min(w,h)<=0:raise ValueError('render product and RGB size differ')
        view=_matrix(params['cameraViewTransform'],(4,4));projection=_matrix(params['cameraProjection'],(4,4))
        k=_matrix(sensor_data['intrinsics'],(3,3));clip=_matrix(params['cameraNearFar'],(2,))
        unit=float(params['metersPerSceneUnit'])
        if not np.isfinite(unit) or unit<=0 or not 0<clip[0]<clip[1]:raise ValueError('invalid camera units or clip planes')
        if not np.allclose(view[:,3],[0,0,0,1],atol=2e-5) or abs(np.linalg.det(view[:3,:3])-1.)>.001:
            raise ValueError('nonrigid/unsupported row-vector camera view')
        result.update(resolution_px=[w,h],meters_per_scene_unit=unit,near_far_scene_units=clip,
                      render_view_row=view,render_projection_row=projection,sensor_intrinsics_px=k)
        if not np.allclose(k[2],[0,0,1]) or k[0,0]<=0 or k[1,1]<=0:raise ValueError('invalid calibrated sensor intrinsics')
        inv=np.linalg.inv(view)
        result['camera_position_world_m']=inv[3,:3]*unit
        result['camera_to_world_rotation_columns']=inv[:3,:3].T
        # USD optical basis is +X right, +Y up, -Z forward. Three independent
        # material-free world landmarks, two deliberately off-axis, distinguish
        # inverse/transposed transforms and either pixel-axis sign convention.
        eye,orientation=usd_pose()
        eye=_matrix(eye,(3,));rotation=_matrix(orientation,(3,3))
        if abs(np.linalg.det(rotation)-1)>.001:raise ValueError('nonrigid USD camera')
        local_m=np.array([[0,0,-1.],[.18,.11,-.8],[-.13,-.09,-1.2]])
        world=eye+(local_m/unit)@rotation.T
        homog=np.column_stack((world,np.ones(len(world))))
        uvclip=homog@view@projection
        if not np.isfinite(uvclip).all() or np.any(uvclip[:,3]<=0):raise ValueError('known forward landmarks projected behind camera')
        ndc=uvclip[:,:2]/uvclip[:,3,None]
        uv=(ndc*[.5,-.5]+.5)*[w,h]
        pin=np.column_stack((local_m[:,0],-local_m[:,1],-local_m[:,2]))@k.T
        expected=pin[:,:2]/pin[:,2,None]
        errors=np.linalg.norm(uv-expected,axis=1)
        result.update(usd_probe_world_m=world*unit,projected_uv_px=uv,usd_expected_uv_px=expected,
                      maximum_probe_error_px=float(errors.max()),usd_eye_error_m=float(np.linalg.norm(inv[3,:3]-eye)*unit))
        if np.any(errors>.5):raise ValueError('native projections disagree with reference USD pinhole by >0.5 pixels')
        result['valid']=True
    except (KeyError,ValueError,TypeError,IndexError,RuntimeError,np.linalg.LinAlgError) as error:
        result['error']=f'{type(error).__name__}: {error}'
    return result
