"""Camera recognition for static authored placement interiors."""
from __future__ import annotations

def static_interior_visible(service, target_id, valid_camera_names):
    """Recognize a static target with the normal object-visibility criteria.

    The caller supplies only targets already bound to authored interior geometry.
    This does not add global scene identities, alter recognition thresholds, or
    bypass the placement operation's separate reach check.
    """
    tracker = getattr(service.world, 'perception', None)
    obj = service.ctx.registry.get(target_id)
    if (tracker is None or obj is None or obj.body_path is not None
            or getattr(obj, 'deformable_enabled', False)
            or getattr(obj, 'articulated', False)):
        return False
    cameras = [camera for camera in tracker.cameras
               if camera.name in valid_camera_names]
    if not cameras:
        return False
    try:
        from pxr import UsdGeom

        prim = service.ctx.stage.GetPrimAtPath(obj.placement_path)
        if not prim or not prim.IsValid() or not prim.IsActive():
            return False
        imageable = UsdGeom.Imageable(prim)
        if imageable and imageable.ComputeVisibility() == 'invisible':
            return False
        return tracker.visibility(target_id, cameras=cameras).get('visible') is True
    except (KeyError, ValueError, RuntimeError):
        return False
