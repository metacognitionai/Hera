"""Fill lighting for reviewed rooms and appliance cavities.

Room lights can be baked during scene generation or added to the session layer.
Appliance lights are authored in the running episode's session layer.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping

import numpy as np

from .assets import REPO_ROOT

REVIEW_SCENES = frozenset('0152 0156 0072 0124_fix 0110 0122 0117 0021 0189 0026 0188 0193 0179 0169 0100 0101 0127_fix 0211 0109 0176 0198 0177'.split())
LIGHT_ROOT = '/Root/Rendering/HERAInteriorLighting'
ROOM_LIGHT_ROOT = '/World/env_0/HERAInteriorLighting'
APPLIANCE_LIGHT_ROOT = '/World/env_0/HERAApplianceInteriorLights'
INTENSITY = 30000.0


def inside(point, polygon):
    x, y = point
    result = False
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        if (a[1] > y) != (b[1] > y) and x < (b[0]-a[0]) * (y-a[1]) / (b[1]-a[1]) + a[0]:
            result = not result
    return result


def wall_distance(point, polygon):
    p = np.asarray(point)
    a = polygon
    d = np.roll(a, -1, axis=0)-a
    t = np.clip(np.sum((p-a)*d, axis=1) / np.maximum(np.sum(d*d, axis=1), 1e-12), 0, 1)
    return float(np.min(np.linalg.norm(p-a-t[:, None]*d, axis=1)))


def fill_points(polygon, spacing=3.8):
    """One inset point per occupied grid cell, including narrow/concave rooms."""
    p = np.asarray(polygon, float)
    lo, hi = p.min(axis=0), p.max(axis=0)
    counts = np.maximum(1, np.ceil((hi-lo)/spacing).astype(int))
    result = []
    for ix in range(counts[0]):
        for iy in range(counts[1]):
            cell_lo = lo+(hi-lo)*np.array([ix, iy])/counts
            cell_hi = lo+(hi-lo)*np.array([ix+1, iy+1])/counts
            center = (cell_lo+cell_hi)/2
            candidates = [center] + [np.array([x,y]) for x in np.linspace(cell_lo[0],cell_hi[0],9)
                                    for y in np.linspace(cell_lo[1],cell_hi[1],9)]
            candidates = [q for q in candidates if inside(q,p) and wall_distance(q,p) >= .32]
            if not candidates:
                continue
            q = min(candidates, key=lambda q: np.linalg.norm(q-center)-.2*min(wall_distance(q,p),1.0))
            if all(np.linalg.norm(q-r) > 1.5 for r in result):
                result.append(q)
    return result


def ceiling_height(triangles, xy):
    if len(triangles):
        a = triangles[:,0,:2]; b = triangles[:,1,:2]-a; c = triangles[:,2,:2]-a; q = xy-a
        det = b[:,0]*c[:,1]-b[:,1]*c[:,0]
        good = np.abs(det)>1e-10
        v = np.zeros(len(a)); w = v.copy()
        v[good]=(q[good,0]*c[good,1]-q[good,1]*c[good,0])/det[good]
        w[good]=(b[good,0]*q[good,1]-b[good,1]*q[good,0])/det[good]
        z=triangles[:,0,2]+v*(triangles[:,1,2]-triangles[:,0,2])+w*(triangles[:,2,2]-triangles[:,0,2])
        good &= (v>=-1e-6)&(w>=-1e-6)&(v+w<=1+1e-6)&(z>1.95)&(z<4.5)
        if good.any():
            return float(np.min(z[good])-.04)
    return 2.45


def repair_interior_lighting(stage, scene_id, repo_root=None):
    """Idempotently author the reviewed room fills in the caller's edit target."""
    if scene_id.removeprefix('kujiale_') not in REVIEW_SCENES:
        return {'applied': False, 'reason': 'not a reviewed dark scene'}
    repo_root = Path(repo_root or REPO_ROOT)
    episodes = sorted((repo_root/'scenes'/scene_id/'episodes').glob('*.json'))
    if not episodes:
        raise ValueError(f'{scene_id}: no room polygons')
    rooms = json.loads(episodes[0].read_text())['zones']['rooms']
    return {**_author_room_lights(stage, rooms, '/Root', LIGHT_ROOT),
            'room_source': str(episodes[0].relative_to(repo_root))}


def _author_room_lights(stage, rooms, scene_root, light_root):
    from pxr import Gf, Sdf, UsdGeom, UsdLux
    from .scene_build import extract_world_triangles

    extracted = extract_world_triangles(stage, roots=[f'{scene_root}/Meshes/ceiling'], honor_disabled_colliders=False)
    groups = list(extracted['groups'].values())
    triangles = np.concatenate(groups) if groups else np.empty((0,3,3))
    stage.RemovePrim(light_root)
    root = UsdGeom.Scope.Define(stage,light_root).GetPrim()
    root.SetCustomDataByKey('hera:visualRepair','2026-10-28 room lighting review')
    rows=[]
    for name, room in rooms.items():
        if not re.search(r'_\d+$',name) or room.get('type') in {'balcony','outdoor'} or 'polygon' not in room:
            continue
        for i, xy in enumerate(fill_points(room['polygon'])):
            xyz = [round(float(xy[0]),5),round(float(xy[1]),5),round(ceiling_height(triangles,xy),5)]
            light=UsdLux.RectLight.Define(stage, f'{light_root}/{re.sub(r"[^A-Za-z0-9_]","_",name)}_{i}')
            light.CreateWidthAttr(.8); light.CreateHeightAttr(.8)
            light.CreateIntensityAttr(INTENSITY); light.CreateNormalizeAttr(False)
            light.CreateColorAttr(Gf.Vec3f(1,.94,.87))
            xform = UsdGeom.Xformable(light)
            if light_root == ROOM_LIGHT_ROOT:
                xform.SetResetXformStack(True)
            xform.AddTranslateOp().Set(Gf.Vec3d(*xyz))
            light.GetPrim().CreateAttribute('visibleInPrimaryRay',Sdf.ValueTypeNames.Bool).Set(False)
            rows.append({'room':name,'xyz':xyz,'intensity':INTENSITY})
    return {'applied':True,'lights':rows,'count':len(rows)}


def _session_layer(stage):
    layer = stage.GetSessionLayer()
    if layer is None or not layer.anonymous:
        raise ValueError('interior lighting requires an anonymous USD session layer')
    return layer


def install_missing_room_lighting(stage, episode_spec, scene_root) -> Dict[str, Any]:
    """Fill the rooms of an already built scene when the baked lighting is absent."""
    from pxr import Usd

    baked_path = LIGHT_ROOT.replace('/Root', scene_root, 1)
    with Usd.EditContext(stage, _session_layer(stage)):
        if stage.GetPrimAtPath(baked_path):
            stage.RemovePrim(ROOM_LIGHT_ROOT)
            return {'applied': False, 'reason': 'room lights already present in the scene'}
        return _author_room_lights(stage, episode_spec['zones']['rooms'], scene_root, ROOM_LIGHT_ROOT)


def _cavity_kind(*labels):
    label = ' '.join(str(value).lower() for value in labels)
    if 'microwave' in label:
        return 'microwave'
    if any(word in label for word in ('fridge', 'refrigerator', 'freezer')):
        return 'fridge'
    return None


def _cavity_bounds(spec):
    for low_key, high_key in (('world_low', 'world_high'), ('low', 'high'), ('min', 'max')):
        if low_key in spec and high_key in spec:
            return spec[low_key], spec[high_key]
    for key in ('box', 'aabb'):
        if key in spec:
            return spec[key]
    if 'center' in spec and 'extents' in spec:
        center, size = spec['center'], spec['extents']
        return ([c - s / 2 for c, s in zip(center, size)], [c + s / 2 for c, s in zip(center, size)])
    return None


def _cavity_sources(episode_spec):
    """Yield the named volumes, with a fallback source for each uncovered appliance."""
    placements = episode_spec.get('placements') or {}
    appliances = episode_spec.get('appliances') or {}
    devices = {}
    for entries in (placements, appliances):
        for name, spec in entries.items():
            device = name.split('.', 1)[0]
            kind = _cavity_kind(name, spec.get('class'), spec.get('asset'))
            if kind and (device not in devices or _cavity_bounds(spec) is not None):
                devices[device] = kind, name, spec
    covered = set()
    for name, volume in (episode_spec.get('volumes') or {}).items():
        frame = volume.get('frame') or {}
        owner = (frame.get('appliance') or frame.get('object') or
                 str(frame.get('prim', '')).rsplit('/', 1)[-1] or volume.get('appliance'))
        kind = _cavity_kind(name, owner)
        if not owner:
            owner = next((device for device in devices if name.lower().startswith(device.lower() + '_')), name)
            matches = [device for device, (device_kind, _, _) in devices.items() if device_kind == kind]
            if owner == name and name not in devices and len(matches) == 1:
                owner = matches[0]
        device = owner.split('.', 1)[0]
        kind = kind or (devices[device][0] if device in devices else None)
        if kind:
            covered.add(device)
            yield name, kind, owner, volume
    for device, (kind, owner, spec) in devices.items():
        if device not in covered:
            yield device, kind, owner, spec


def _cavity_light(name, kind, bounds):
    if bounds is None:
        return None
    a, b = (tuple(map(float, corner)) for corner in bounds)
    if len(a) != 3 or len(b) != 3 or not all(math.isfinite(value) for value in (*a, *b)):
        return None
    low, high = tuple(map(min, a, b)), tuple(map(max, a, b))
    radius = min(0.03, *(0.5 * (hi - lo) for lo, hi in zip(low, high)))
    if radius <= 0:
        return None
    xyz = [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, high[2] - radius]
    return {'name': name, 'kind': kind, 'xyz': xyz, 'intensity': 1500.0 if kind == 'fridge' else 1200.0,
            'radius': radius}


def _local_frame(spec):
    frame = spec.get('frame') or {}
    return frame if frame and not frame.get('world') and not {'world_low', 'world_high'} <= spec.keys() else None


def cavity_light_specs(episode_spec: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Describe cavity fills in world metres using explicit bounds or a placement pose."""
    lights = {}
    placements = episode_spec.get('placements') or {}
    for name, kind, owner, spec in _cavity_sources(episode_spec):
        light = _cavity_light(name, kind, _cavity_bounds(spec))
        if light is None:
            continue
        frame = _local_frame(spec)
        if frame:
            placement = placements.get(owner)
            if str(frame.get('prim', '')).strip('/') != f'HERA/Objects/{owner}' or not placement or 'xyz' not in placement:
                continue
            # The episode places the holder with local scale, extrinsic roll/pitch/yaw and translation.
            scale = placement.get('scale')
            scale = 1.0 if scale is None else scale
            scales = scale if isinstance(scale, (list, tuple)) else [scale] * 3
            point = [v * s for v, s in zip(light['xyz'], scales)]
            angles = placement.get('rpy_deg') or (0, 0, placement.get('yaw_deg', 0))
            for (i, j), angle in zip(((1, 2), (2, 0), (0, 1)), angles):
                c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
                point[i], point[j] = c * point[i] - s * point[j], s * point[i] + c * point[j]
            light['xyz'] = [float(p + t) for p, t in zip(point, placement['xyz'])]
        lights.setdefault(name, light)
    return list(lights.values())


def _fridge_shelf_light(prim, name):
    """Use the authored main food shelf cavity below the fridge's opaque upper shelves."""
    from pxr import Gf
    from ..manipulation.semantics import world_transform

    if not prim:
        return None
    cabinet = prim.GetChild('cabinet') or prim
    for marker_name in ('Interior_shelf_main', 'Interior_fridge_shelf'):
        marker = cabinet.GetChild(marker_name)
        if marker:
            low = marker.GetAttribute('hera:interior:min').Get()
            high = marker.GetAttribute('hera:interior:max').Get()
            if low is not None and high is not None:
                light = _cavity_light(name, 'fridge', (low, high))
                if light is not None:
                    light['xyz'] = list(world_transform(marker).Transform(Gf.Vec3d(*light['xyz'])))
                    return light
    return None


def install_appliance_interior_lights(stage, episode_spec, env=None) -> Dict[str, Any]:
    """Resolve the live cavity frames and install render-only sphere lights."""
    from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdLux
    from ..manipulation.semantics import world_bbox, world_transform

    lights = {light['name']: light for light in cavity_light_specs(episode_spec)}
    ctx = getattr(env, 'ctx', None)
    scene_root = getattr(ctx, 'scene_root', '/World/env_0/scene')
    registry = getattr(ctx, 'appliances', None)
    appliances = getattr(registry, 'objects', {})
    world = getattr(getattr(ctx, 'runtime', None), 'world', None)
    frame_matrix = getattr(world, 'frame_matrix', None)
    for name, kind, owner, spec in _cavity_sources(episode_spec):
        frame = _local_frame(spec)
        if frame is None and name in lights:
            continue
        app = registry.get(owner) if registry is not None else None
        if app is None:
            app = next((value for key, value in appliances.items() if key.split('.', 1)[0] == owner), None)
        fixed_path = (getattr(app, 'body0_path', None) or getattr(app, 'placement_path', None)
                      or f'{scene_root}/HERA/Objects/{owner.split(".", 1)[0]}')
        fixed_prim = stage.GetPrimAtPath(fixed_path)
        if kind == 'fridge' and (frame or {}).get('body') != 'moving':
            light = _fridge_shelf_light(fixed_prim, name)
            if light is not None:
                lights[name] = light
                continue
        if frame:
            light = _cavity_light(name, kind, _cavity_bounds(spec))
            if light is not None:
                matrix = frame_matrix(frame) if frame_matrix is not None else None
                if matrix is not None:
                    light['xyz'] = (matrix @ [*light['xyz'], 1.0])[:3].tolist()
                    lights[name] = light
                    continue
                path = fixed_path
                if frame.get('prim'):
                    path = str(frame['prim'])
                    if not path.startswith('/World/'):
                        path = f'{scene_root}/{path.lstrip("/")}'
                elif frame.get('body') == 'moving':
                    path = getattr(app, 'body1_path', None)
                prim = stage.GetPrimAtPath(path) if path else None
                if prim and (frame.get('prim') or frame.get('appliance')):
                    light['xyz'] = list(world_transform(prim).Transform(Gf.Vec3d(*light['xyz'])))
                    lights[name] = light
                    continue
        if name not in lights and fixed_prim:
            low, high = world_bbox(fixed_prim)
            if all(lo < hi for lo, hi in zip(low, high)):
                light = _cavity_light(name, kind, (low, high))
                if light is not None:
                    lights[name] = light

    with Usd.EditContext(stage, _session_layer(stage)):
        stage.RemovePrim(APPLIANCE_LIGHT_ROOT)
        if lights:
            UsdGeom.Scope.Define(stage, APPLIANCE_LIGHT_ROOT)
        for index, spec in enumerate(lights.values()):
            name = Tf.MakeValidIdentifier(spec['name'])
            light = UsdLux.SphereLight.Define(stage, f'{APPLIANCE_LIGHT_ROOT}/{name}_{index}')
            light.CreateRadiusAttr(spec['radius'])
            light.CreateIntensityAttr(spec['intensity'])
            light.CreateNormalizeAttr(False)
            light.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.94))
            light.GetPrim().CreateAttribute('visibleInPrimaryRay', Sdf.ValueTypeNames.Bool).Set(False)
            xform = UsdGeom.Xformable(light)
            xform.SetResetXformStack(True)
            xform.AddTranslateOp().Set(Gf.Vec3d(*spec['xyz']))
    return {'applied': bool(lights), 'count': len(lights), 'lights': list(lights.values())}
