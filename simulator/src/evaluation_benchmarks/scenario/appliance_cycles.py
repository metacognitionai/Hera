"""Measured-door appliance cycles and optional session-layer status decals."""
from __future__ import annotations

import os
import re
from pathlib import Path
import tempfile
from typing import Any

STATES = ('IDLE', 'IN USE', 'DONE')


class MicrowaveCycle:
    """Start on measured closure after opening, even if the initial cavity was loaded."""

    door_locked = False

    def __init__(self, cycle_duration_s: float = 60.0):
        self.cycle_duration_s = cycle_duration_s
        self.reset()

    def reset(self):
        self.state = 'IDLE'
        self.started_at = None
        self.has_been_opened = False
        self.prev_door_state = 'closed'

    def update(self, sim_time: float, door_state: str | None, load_count: int) -> None:
        if door_state == 'open':
            self.has_been_opened = True
        if self.state == 'IN USE':
            if door_state != 'closed':
                self.state = 'IDLE'
                self.started_at = None
            elif sim_time - self.started_at >= self.cycle_duration_s:
                self.state = 'DONE'
                self.started_at = None
        elif self.state == 'DONE':
            if door_state == 'open' and load_count == 0:
                self.state = 'IDLE'
        elif (self.has_been_opened and self.prev_door_state in ('open', 'ajar')
              and door_state == 'closed' and load_count > 0):
            self.state = 'IN USE'
            self.started_at = sim_time
        # An unavailable reading is not a measured opening or closing edge.
        if door_state in ('open', 'ajar', 'closed'):
            self.prev_door_state = door_state


class WashingMachineCycle:
    """A START press is the only way to start a wash and lock the door."""

    def __init__(self, cycle_duration_s: float = 60.0):
        self.cycle_duration_s = cycle_duration_s
        self.reset()

    def reset(self):
        self.state = 'IDLE'
        self.started_at = None

    @property
    def door_locked(self) -> bool:
        return self.state == 'IN USE'

    def press_start(self, sim_time: float, door_state: str | None, load_count: int) -> bool:
        if self.state != 'IDLE' or door_state != 'closed' or load_count <= 0:
            return False
        self.started_at = sim_time
        self.state = 'IN USE'
        return True

    def update(self, sim_time: float, door_state: str | None, load_count: int) -> None:
        if self.state == 'IN USE' and sim_time - self.started_at >= self.cycle_duration_s:
            self.state = 'DONE'
            self.started_at = None
        elif self.state == 'DONE' and door_state == 'open' and load_count == 0:
            self.state = 'IDLE'


def _cycle_type(name):
    name = name.lower()
    if 'microwave' in name:
        return MicrowaveCycle
    if 'washing_machine' in name or ('washer' in name and 'dishwasher' not in name):
        return WashingMachineCycle
    return None


class ApplianceCycleManager:
    def __init__(self, cycles, volumes, case_log=None):
        self.cycles = cycles
        self.volumes = volumes
        self.case_log = case_log
        self.set_door_lock = None
        self.overlay = None

    @classmethod
    def from_episode(cls, cfg, case_log=None):
        cycles = {}
        appliances = cfg.get('appliances') or {}
        for aid, spec in appliances.items():
            if aid.startswith('_'):
                continue
            kind = _cycle_type(aid) or _cycle_type((spec or {}).get('semantic_class') or '')
            if kind:
                cycles[aid] = kind()

        volumes = {}
        for vid, spec in (cfg.get('volumes') or {}).items():
            if vid.startswith('_'):
                continue
            frame = spec.get('frame') or {}
            owner = frame.get('appliance') or str(frame.get('prim', '')).rstrip('/').split('/')[-1]
            if owner:
                kind = _cycle_type(owner)
                if kind and owner not in cycles:
                    cycles[owner] = kind()
                if owner in cycles:
                    volumes.setdefault(owner, []).append(vid)
                continue
            # Unframed volumes may use an appliance id or the short cavity/drum spelling.
            named = [aid for aid in appliances
                     if re.search(r'(?:^|\W|_)' + re.escape(aid) + r'(?:$|\W|_)', vid, re.I)]
            if named:
                owner = max(named, key=len)
                if owner in cycles:
                    volumes.setdefault(owner, []).append(vid)
                continue
            name = vid.lower()
            if 'drum' in name:
                kind, default_id = WashingMachineCycle, 'washing_machine'
            elif 'cavity' in name:
                kind, default_id = MicrowaveCycle, 'microwave'
            else:
                continue
            peers = [aid for aid, cycle in cycles.items() if isinstance(cycle, kind)]
            if not peers and (_cycle_type(name) is kind or name in ('wm_drum', 'mw_cavity')):
                cycles[default_id] = kind()
                peers = [default_id]
            if len(peers) == 1:
                volumes.setdefault(peers[0], []).append(vid)
        return cls(cycles, volumes, case_log)

    def reset(self):
        for aid, cycle in self.cycles.items():
            if cycle.door_locked and self.set_door_lock:
                self.set_door_lock(aid, False)
            cycle.reset()
        if self.overlay:
            self.overlay.sync_visibility()

    def load_count(self, appliance_id, containment, extra_loads):
        objects = set()
        for vid in self.volumes.get(appliance_id, [appliance_id]):
            objects.update(containment.contents(vid))
            objects.update(extra_loads.contents(vid))
        # Containment retains history for objects despawned by story actions.
        return sum(containment.world.object_present(oid) for oid in objects)

    def _changed(self, aid, sim_time):
        cycle = self.cycles[aid]
        if isinstance(cycle, WashingMachineCycle) and self.set_door_lock:
            self.set_door_lock(aid, cycle.door_locked)
        if self.case_log is not None:
            self.case_log.log('appliance_cycle_state', appliance_id=aid, state=cycle.state,
                              door_locked=cycle.door_locked, sim_time=sim_time)
        if self.overlay:
            self.overlay.sync_visibility(aid)

    def update(self, sim_time, door_state_fn, load_count_fn):
        for aid, cycle in self.cycles.items():
            before = cycle.state
            cycle.update(sim_time, door_state_fn(aid), load_count_fn(aid))
            if before != cycle.state:
                self._changed(aid, sim_time)

    def press_start(self, appliance_id, sim_time, door_state_fn, load_count_fn) -> dict[str, Any]:
        aid = (appliance_id or '').removesuffix('.start_button')
        cycle = self.cycles.get(aid)
        if not isinstance(cycle, WashingMachineCycle):
            return {'ok': False, 'status': 'failed', 'error': 'invalid_action'}
        started = cycle.press_start(sim_time, door_state_fn(aid), load_count_fn(aid))
        if self.case_log is not None:
            self.case_log.log('appliance_start_pressed', appliance_id=aid, started=started, sim_time=sim_time)
        if started:
            self._changed(aid, sim_time)
        return {'ok': True, 'status': 'completed', 'cycle_state': cycle.state, 'started': started}

    def has_start_button(self, appliance_id):
        return isinstance(self.cycles.get(appliance_id), WashingMachineCycle)

    def is_door_locked(self, appliance_id) -> bool:
        cycle = self.cycles.get(appliance_id)
        return bool(cycle and cycle.door_locked)

    def state_of(self, appliance_id) -> str | None:
        cycle = self.cycles.get(appliance_id)
        return cycle.state if cycle else None

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return {aid: {'state': cycle.state, 'door_locked': cycle.door_locked}
                for aid, cycle in self.cycles.items()}


def ensure_decal_textures(cache_dir: Path) -> dict[str, Path]:
    from PIL import Image, ImageDraw, ImageFont

    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    colors = {'IDLE': ('#263747', 'white'), 'IN USE': ('#ffb32b', '#231805'),
              'DONE': ('#08743e', 'white'), 'START': ('#006c85', 'white')}
    try:
        font = ImageFont.truetype('DejaVuSans-Bold.ttf', 53)
    except OSError:
        font = ImageFont.load_default(size=53)
    paths = {}
    for label, (background, foreground) in colors.items():
        path = cache_dir / (label.replace(' ', '_') + '.png')
        paths[label] = path
        if path.is_file():
            continue
        image = Image.new('RGB', (256, 96), background)
        draw = ImageDraw.Draw(image)
        if label == 'START':
            draw.rounded_rectangle((3, 3, 252, 92), radius=23, outline=foreground, width=4)
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        draw.text(((256-left-right)/2, (96-top-bottom)/2), label, font=font, fill=foreground)
        # Multiple simulators may share a cache. Publish only complete PNGs.
        with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as file:
            try:
                image.save(file, format='PNG')
                file.close()
                os.replace(file.name, path)
            finally:
                Path(file.name).unlink(missing_ok=True)
    return paths


class DecalOverlay:
    """Static front-panel cards, expressed in world space outside the physics hierarchy."""

    def __init__(self, stage, manager):
        self.stage = stage
        self.manager = manager
        self.cards = {}
        self.materials = {}

    def _material(self, label, texture):
        from pxr import Sdf, UsdShade

        if label in self.materials:
            return self.materials[label]
        path = '/HERA_ApplianceDecals/Looks/' + label.replace(' ', '_')
        material = UsdShade.Material.Define(self.stage, path)
        surface = UsdShade.Shader.Define(self.stage, path + '/Surface')
        surface.CreateIdAttr('UsdPreviewSurface')
        material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput('surface', Sdf.ValueTypeNames.Token))
        uv = UsdShade.Shader.Define(self.stage, path + '/UV')
        uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        sampler = UsdShade.Shader.Define(self.stage, path + '/Texture')
        sampler.CreateIdAttr('UsdUVTexture')
        sampler.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(str(texture))
        sampler.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
        sampler.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(uv.CreateOutput('result', Sdf.ValueTypeNames.Float2))
        surface.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(
            sampler.CreateOutput('rgb', Sdf.ValueTypeNames.Float3))
        self.materials[label] = material
        return material

    def bind(self, env_ctx, aid, app, textures):
        import numpy as np
        from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade

        stage = self.stage
        body = stage.GetPrimAtPath(app.body0_path)
        placement_path = getattr(app, 'placement_path', None)
        placement = stage.GetPrimAtPath(placement_path) if placement_path else body.GetParent()
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])

        def bounds(prim):
            # Group bounds can already be axis-aligned in world space. Transform
            # each visible shape before taking their union in the panel frame.
            extent = Gf.Range3d()
            for child in Usd.PrimRange(prim):
                shape = UsdGeom.Boundable(child)
                if shape and shape.ComputePurpose() == 'default' and shape.ComputeVisibility() != 'invisible':
                    extent.UnionWith(cache.ComputeRelativeBound(child, placement).ComputeAlignedRange())
            return np.array(extent.GetMin()), np.array(extent.GetMax())

        low, high = bounds(body)
        span = high - low
        if not np.isfinite(span).all() or np.any(span <= 0):
            return
        center = (low + high) / 2
        transform = UsdGeom.XformCache().GetLocalToWorldTransform(placement)
        # Work in the placement axes so turned appliances retain their actual front face.
        door_path = getattr(app, 'body1_path', None)
        door = stage.GetPrimAtPath(door_path) if door_path else None
        direction = np.zeros(2)
        if door:
            door_low, door_high = bounds(door)
            if np.all(door_high > door_low):
                direction = ((door_low + door_high) / 2 - center)[:2] / span[:2]
        if not np.isfinite(direction).all() or max(abs(direction)) < 0.05:
            robot = getattr(env_ctx, 'robot', None)
            if robot is not None:
                position, _ = robot.get_pose()
                local = transform.GetInverse().Transform(Gf.Vec3d(*position))
                direction = np.asarray(local)[:2] - center[:2]
            else:
                direction = [1, 0]
        axis = int(np.argmax(np.abs(direction)))
        normal = np.zeros(3)
        normal[axis] = 1 if direction[axis] >= 0 else -1
        right = np.cross([0, 0, 1], normal)
        width = span[1 - axis]
        washer = isinstance(self.manager.cycles[aid], WashingMachineCycle)
        panel = center.copy()
        panel[axis] += normal[axis] * span[axis] / 2
        panel[2] = low[2] + span[2] * (0.92 if washer else 0.78)
        world_normal = transform.TransformDir(Gf.Vec3d(*normal)).GetNormalized()
        offset = world_normal * (0.005 / UsdGeom.GetStageMetersPerUnit(stage))
        cards = {}
        # The microwave has a narrow control strip to the right of the door.
        # The washer's controls sit side by side above the drum.
        labels = (*STATES, 'START') if washer else STATES
        status_x = -0.15 if washer else 0.405
        half_width = width * (0.15 if washer else 0.09)
        horizontal = right * half_width
        vertical = np.array([0, 0, half_width * 96 / 256])
        for label in labels:
            lateral = 0.22 if label == 'START' else status_x
            origin = panel + right * width * lateral
            corners = [origin - horizontal - vertical, origin + horizontal - vertical,
                       origin + horizontal + vertical, origin - horizontal + vertical]
            path = f'/HERA_ApplianceDecals/{Tf.MakeValidIdentifier(aid)}/decal_{label.replace(" ", "_")}'
            mesh = UsdGeom.Mesh.Define(stage, path)
            mesh.CreatePointsAttr([transform.Transform(Gf.Vec3d(*p)) + offset for p in corners])
            mesh.CreateFaceVertexCountsAttr([4])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            mesh.CreateSubdivisionSchemeAttr('none')
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                                     'vertex').Set([(0, 0), (1, 0), (1, 1), (0, 1)])
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self._material(label, textures[label]))
            cards[label] = mesh
        self.cards[aid] = cards
        self.sync_visibility(aid)

    def sync_visibility(self, appliance_id=None):
        from pxr import Usd, UsdGeom

        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for aid in ([appliance_id] if appliance_id else self.cards):
                for label, mesh in self.cards.get(aid, {}).items():
                    visible = label in ('START', self.manager.state_of(aid))
                    mesh.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)


def bind_usd_decals(stage, env_ctx, manager):
    """Bind available bodies. Later ticks can pick up a stage or registry that arrived late."""
    if not manager.cycles or not hasattr(stage, 'GetSessionLayer') or getattr(env_ctx, 'appliances', None) is None:
        return
    from pxr import Usd

    if manager.overlay is None or manager.overlay.stage != stage:
        manager.overlay = DecalOverlay(stage, manager)
    overlay = manager.overlay
    if len(overlay.cards) == len(manager.cycles):
        return
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for aid in manager.cycles.keys() - overlay.cards.keys():
            app = env_ctx.appliances.get(aid)
            if not getattr(app, 'body0_path', None) or not stage.GetPrimAtPath(app.body0_path):
                continue
            root = Path(os.environ.get('HERA_CACHE_ROOT') or tempfile.gettempdir())
            textures = ensure_decal_textures(root / 'hera-local-textures' / 'decals')
            overlay.bind(env_ctx, aid, app, textures)
