"""Physical access classification for authored appliance controls."""
import math
import numpy as np


def momentary_pushbutton(app):
    """Positive typed button metadata; missing or malformed metadata stays gated."""
    hold = getattr(app, "momentary_hold_s", None)
    return (getattr(app, "joint_type", None) == "prismatic"
            and getattr(app, "drive_type", None) == "linear"
            and type(hold) in (int, float) and math.isfinite(hold) and hold > 0
            and getattr(app, "latch", None) is None)


def visible_fixed_interior(world, appliance_id, valid_camera_names):
    """Recognize a button appliance from its visible, physically bound open bay.

    This uses the existing support camera/ray criteria, fixed body identity and
    interior geometry admission. It does not expose unobserved sibling controls,
    a global appliance list, target coordinates, or private task semantics.
    """
    app = world.ctx.appliances.get(appliance_id)
    if not momentary_pushbutton(app) or not valid_camera_names:
        return False
    service = getattr(world, "explicit_placement", None)
    tracker = getattr(world, "perception", None)
    if service is None or tracker is None:
        return False
    from pxr import UsdGeom
    from ..vla.visible_receptacles import camera_sees_support
    fixed = app.body0_path
    prim = world.ctx.stage.GetPrimAtPath(fixed) if fixed else None
    if not prim or not prim.IsValid() or not prim.IsActive():
        return False
    imageable = UsdGeom.Imageable(prim)
    if imageable and imageable.ComputeVisibility() == "invisible":
        return False
    try:
        for region in service._interiors(include_static=False).get(appliance_id, []):
            paths = region["paths"]
            if not paths or not all(p == fixed or p.startswith(fixed.rstrip("/") + "/") for p in paths):
                continue
            points = service._surface_points(region)
            if (points.ndim == 2 and points.shape[1] == 3 and len(points) >= 3
                    and np.isfinite(points).all()
                    and camera_sees_support(tracker, paths, points, valid_camera_names)):
                return True
    except (KeyError, ValueError, RuntimeError):
        return False
    return False
