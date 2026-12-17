"""Visual-effect layers and alarm lights: the USD side of the hazard mechanisms (no physics).

* An **fx placement** is a library asset such as ``fx_fire`` (``scripts/build_hazard_props.py``): an Xform whose
  descendants are NVIDIA Flow prims (``omni.flowusd``: ``FlowEmitter*``, ``FlowSimulate``, ``FlowOffscreen``,
  ``FlowRender``) and whose root carries ``hera:fx:states`` - a JSON object ``state -> {emitter attribute: value,
  "simulate"?: {attribute: value}}`` (``off`` disables the emitter). `apply_fx_state` writes one state's values on
  the emitter prims and, for the ``simulate`` / ``offscreen`` / ``render`` parts, on the layer prim of that type or its
  parameter children (a plain name is looked up down the subtree, ``"advection/smoke.fade"`` or
  ``"colormap.rgbaPoints"`` names the child prim and the attribute; float arrays and float4 arrays are accepted) and
  records the state on the root (``hera:fx:state``). `renumber_flow_layer` gives every Flow prim of a placement the
  same ``layer`` (one Flow layer per placed effect; the overlay builder calls it per fx placement).
* An **alarm light** is a material named ``led*`` under a placement's ``Looks`` (the ``smoke_detector`` asset): `set_led`
  switches its ``emissiveColor`` between the authored colour (kept as ``hera:alarm:emissive`` on the shader) and black.

Edits go to the stage's current edit target; the runtime wraps the calls in session-layer edits (`grasp._session_edits`),
the overlay builder writes them into the overlay. Imports of pxr are deferred (the module imports without Kit).
"""
from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Optional

FLOW_LAYER_TYPES = ('FlowSimulate', 'FlowOffscreen', 'FlowRender')   # plus every FlowEmitter* prim


def is_fx_prim(prim) -> bool:
    """Whether `prim` is the root of a placed effect (carries ``hera:fx:kind``)."""
    attr = prim.GetAttribute('hera:fx:kind') if prim and prim.IsValid() else None
    return bool(attr and attr.IsValid() and attr.Get())


def fx_states(prim) -> Dict[str, Dict[str, Any]]:
    attr = prim.GetAttribute('hera:fx:states') if prim and prim.IsValid() else None
    raw = attr.Get() if attr and attr.IsValid() else None
    return dict(json.loads(raw)) if raw else {}


def fx_state(prim) -> Optional[str]:
    attr = prim.GetAttribute('hera:fx:state') if prim and prim.IsValid() else None
    value = attr.Get() if attr and attr.IsValid() else None
    return None if value is None else str(value)


def flow_prims(prim):
    """(emitters, layer prims) under `prim`: the FlowEmitter* prims, and the simulate / offscreen / render prims."""
    from pxr import Usd

    emitters, layer_prims = [], []
    for child in Usd.PrimRange(prim):
        tn = child.GetTypeName()
        if tn.startswith('FlowEmitter'):
            emitters.append(child)
        elif tn in FLOW_LAYER_TYPES:
            layer_prims.append(child)
    return emitters, layer_prims


def _set_attr(target, name: str, value) -> bool:
    from pxr import Gf, Sdf, Vt

    attr = target.GetAttribute(name)
    if not attr or not attr.IsValid():
        return False
    type_name = attr.GetTypeName()
    if type_name == Sdf.ValueTypeNames.Float4Array:
        value = Vt.Vec4fArray([Gf.Vec4f(*[float(c) for c in v]) for v in value])
    elif type_name == Sdf.ValueTypeNames.FloatArray:
        value = Vt.FloatArray([float(v) for v in value])
    elif isinstance(value, (list, tuple)) and len(value) == 3:
        value = Gf.Vec3f(*[float(v) for v in value])
    elif type_name == Sdf.ValueTypeNames.Bool:
        value = bool(value)
    elif type_name in (Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Double):
        value = float(value)
    elif type_name in (Sdf.ValueTypeNames.Int, Sdf.ValueTypeNames.UInt):
        value = int(value)
    attr.Set(value)
    return True


def apply_fx_state(prim, state: str, params: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Switch the effect rooted at `prim` to `state`; `params` override emitter attributes (``"simulate"`` inside it
    overrides simulate attributes). Returns what was applied (``ok`` False with ``error`` when nothing could be)."""
    from pxr import Sdf, Usd

    states = fx_states(prim)
    preset = dict(states.get(state) or ({'enabled': False} if state == 'off' else {}))
    if not preset:
        return {'ok': False, 'error': f'unknown fx state {state!r} (authored: {sorted(states)})'}
    params = dict(params or {})
    layer_parts = {'simulate': 'FlowSimulate', 'offscreen': 'FlowOffscreen', 'render': 'FlowRender'}
    parts = {k: dict(preset.pop(k, {}) or {}) for k in layer_parts}
    for k in layer_parts:
        parts[k].update(dict(params.pop(k, {}) or {}))
    preset.update(params)
    emitters, layer_prims = flow_prims(prim)
    applied: Dict[str, Dict[str, Any]] = {'emitter': {}, **{k: {} for k in layer_parts}}
    for em in emitters:
        for name, value in preset.items():
            if _set_attr(em, name, value):
                applied['emitter'][name] = value
    for part, type_name in layer_parts.items():
        for root in [p for p in layer_prims if p.GetTypeName() == type_name]:
            for name, value in parts[part].items():
                if '.' in name:   # "advection/smoke.fade": the parameter prim under the layer prim, then the attribute
                    rel, attr = name.rsplit('.', 1)
                    target = root.GetStage().GetPrimAtPath(root.GetPath().AppendPath(rel))
                    if target and target.IsValid() and _set_attr(target, attr, value):
                        applied[part][name] = value
                    continue
                for target in Usd.PrimRange(root):   # the attribute lives on the prim or one of its parameter children
                    if _set_attr(target, name, value):
                        applied[part][name] = value
                        break
    prim.CreateAttribute('hera:fx:state', Sdf.ValueTypeNames.String).Set(str(state))
    return {'ok': bool(emitters), 'state': state, 'emitters': len(emitters), 'applied': applied,
            **({} if emitters else {'error': 'no Flow emitter under the placement'})}


def renumber_flow_layer(prim, layer: int) -> int:
    """Every Flow prim under `prim` on Flow layer `layer`; returns how many prims were set."""
    from pxr import Sdf

    emitters, layer_prims = flow_prims(prim)
    n = 0
    for p in emitters + layer_prims:
        if _set_attr(p, 'layer', int(layer)):
            n += 1
    prim.CreateAttribute('hera:fx:layer', Sdf.ValueTypeNames.Int).Set(int(layer))
    return n


def led_shaders(prim):
    """UsdShade shaders of the materials named ``led*`` under `prim`."""
    from pxr import Usd, UsdShade

    out = []
    for child in Usd.PrimRange(prim):
        if child.IsA(UsdShade.Shader) and child.GetParent().GetName().lower().startswith('led'):
            out.append(UsdShade.Shader(child))
    return out


def set_led(prim, lit: bool) -> bool:
    """The ``led*`` materials under `prim`: emissive on (the authored colour) or off (black)."""
    from pxr import Gf, Sdf

    found = False
    for shader in led_shaders(prim):
        emissive = shader.GetInput('emissiveColor')
        if not emissive:
            continue
        child = shader.GetPrim()
        keep = child.GetAttribute('hera:alarm:emissive')
        if not keep or not keep.IsValid():
            current = emissive.Get()
            keep = child.CreateAttribute('hera:alarm:emissive', Sdf.ValueTypeNames.Color3f)
            keep.Set(Gf.Vec3f(*current) if current is not None else Gf.Vec3f(4.0, 0.15, 0.10))
        emissive.Set(Gf.Vec3f(*keep.Get()) if lit else Gf.Vec3f(0.0, 0.0, 0.0))
        found = True
    return found


def enable_flow(settings=None) -> Dict[str, Any]:
    """Enable ``omni.flowusd`` in the running Kit app (before the scene loads) and Flow's RTX rendering settings.
    Returns what happened; safe to call twice."""
    out: Dict[str, Any] = {'enabled': False}
    try:
        import carb.settings
        import omni.kit.app

        manager = omni.kit.app.get_app().get_extension_manager()
        if not manager.is_extension_enabled('omni.flowusd'):
            manager.set_extension_enabled_immediate('omni.flowusd', True)
        out['enabled'] = bool(manager.is_extension_enabled('omni.flowusd'))
        settings = settings or carb.settings.get_settings()
        for name in ('/rtx/flow/enabled', '/rtx/flow/rayTracedReflectionsEnabled', '/rtx/flow/rayTracedTranslucencyEnabled',
                     '/rtx/flow/compositeEnabled'):
            settings.set(name, True)
        out['settings'] = True
    except Exception as exc:  # no Kit (tests), or an app without the extension
        out['error'] = f'{type(exc).__name__}: {exc}'
    return out
