"""`MagicManipulationBackend`: HERA's assisted (all-magic) manipulation behind `backend.ManipulationBackend`.

It adapts the two all-magic managers a `DemoContext` builds (`manipulation_mode` docstring):

* a grasp manager - `all_magic.AllMagicGrasp` (``grasp`` / ``release`` / ``magic_place`` / ``get_state`` /
  ``prepare_bodies`` / ``reset``);
* an appliance manager - `all_magic.OperableAreaApplianceManager` (``open`` / ``close`` / ``toggle`` /
  ``reset``);

and turns whatever they return into `backend.BackendActionResult`. Both are injected, so unit tests drive the
backend with plain fakes. `from_context` builds the real managers for a live `DemoContext` (as
`DemoContext._magic_grasp` does) and `wrap_context` adapts the ones a context already has; both import
`all_magic` lazily, so importing this module needs neither Isaac Sim nor ``omni.usd`` (nor `operable_area`,
which reads ``HERA_REACH_M`` on import: `backend` module docstring).

Importing this module registers ``'all_magic'`` and its alias ``'magic'`` in `backend.BACKENDS`.

Refusal reasons are the managers' own text (``already holding ...``, ``soft_object_unsupported``,
``outside_operable_area: ...``) except for the checks this backend makes before calling a manager, which use the
planning interface's vocabulary: ``nothing_held``, ``target_is_held_object``, ``unsupported_action: ...``.
A reason whose code the policy may see (`manipulation_mode.PUBLIC_REJECTIONS`) is also reported, split into
code and public detail, in ``details['public_rejection']``.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

from .backend import ALL_MAGIC, BACKENDS, BackendActionResult, ManipulationBackend, normalize_result

#: `manipulation_mode.SOFT_OBJECT_UNSUPPORTED` / `operable_area.OUTSIDE_OPERABLE_AREA` (repeated: see above)
SOFT_OBJECT_UNSUPPORTED = 'soft_object_unsupported'
OUTSIDE_OPERABLE_AREA = 'outside_operable_area'
PUBLIC_REJECTIONS = frozenset({SOFT_OBJECT_UNSUPPORTED, OUTSIDE_OPERABLE_AREA})

#: operate actions -> the appliance manager method that carries them out
OPERATE_ACTIONS = {'open': 'open', 'close': 'close', 'closed': 'close', 'toggle': 'toggle', 'operate': 'toggle'}

PlacementFn = Callable[..., Any]


def public_rejection(reason: Optional[str]) -> Optional[Dict[str, Optional[str]]]:
    """``{'code', 'detail'}`` of a refusal the policy may see (`manipulation_mode.public_rejection`), else None."""
    if not isinstance(reason, str):
        return None
    code, _, detail = reason.partition(': ')
    if code not in PUBLIC_REJECTIONS:
        return None
    return {'code': code, 'detail': detail.strip() or None}


class MagicManipulationBackend:
    """Assisted manipulation: an action takes effect in the call (status ``completed``) or is refused
    (``rejected``). Soft (deformable) objects are refused by the grasp manager (``soft_object_unsupported``)."""

    mode = ALL_MAGIC
    supports_soft_objects = False

    def __init__(self, grasp_manager: Any, appliance_manager: Any = None, *,
                 placement_fn: Optional[PlacementFn] = None) -> None:
        if grasp_manager is None:
            raise ValueError('MagicManipulationBackend needs a grasp manager')
        self.grasp_manager = grasp_manager
        self.appliance_manager = appliance_manager
        self.placement_fn = placement_fn
        self.last_result: Optional[BackendActionResult] = None

    # -- construction from a live DemoContext ----------------------------------------------------
    @classmethod
    def from_context(cls, ctx: Any, native_contacts: Any, tool_offset: Sequence[float],
                     eef_contact_prims: Optional[Sequence[str]] = None, *,
                     placement_fn: Optional[PlacementFn] = None) -> 'MagicManipulationBackend':
        """New all-magic managers for `ctx` with the original construction (`AllMagicGrasp.for_context`, then an
        `OperableAreaApplianceManager` gated from the grasp's live arm base, as `DemoContext` builds them)."""
        from .all_magic import AllMagicGrasp, OperableAreaApplianceManager

        grasp = AllMagicGrasp.for_context(ctx, native_contacts, tool_offset, eef_contact_prims)
        appliances = OperableAreaApplianceManager(ctx.stage, ctx.appliances, grasp.eef_position,
                                                  proximity_threshold=ctx.args.threshold,
                                                  event_log=getattr(ctx, 'event_log', None),
                                                  arm_base=grasp.arm_base)
        return cls(grasp, appliances, placement_fn=placement_fn)

    @classmethod
    def wrap_context(cls, ctx: Any, *, placement_fn: Optional[PlacementFn] = None) -> 'MagicManipulationBackend':
        """The managers `ctx` already runs (``ctx.grasp``, ``ctx.appliance_manager``), without rebuilding them."""
        grasp = getattr(ctx, 'grasp', None)
        if grasp is None:
            raise ValueError('the context has no grasp manager (is it booted?)')
        mode = getattr(grasp, 'manipulation_mode', getattr(ctx, 'manipulation_mode', ALL_MAGIC))
        if mode != ALL_MAGIC:
            raise ValueError(f'the context runs manipulation_mode={mode!r}, not {ALL_MAGIC!r}')
        return cls(grasp, getattr(ctx, 'appliance_manager', None), placement_fn=placement_fn)

    # -- helpers --------------------------------------------------------------------------------
    def _record(self, result: BackendActionResult, action: str) -> BackendActionResult:
        details = dict(result.details)
        details.setdefault('action', action)
        rejection = public_rejection(result.reason) if not result.ok else None
        if rejection is not None:
            details.setdefault('public_rejection', rejection)
        result = BackendActionResult(result.ok, result.status, result.reason, result.object_id, details)
        self.last_result = result
        return result

    @property
    def held_object(self) -> Optional[str]:
        held = getattr(self.grasp_manager, 'held_object_id', None)
        return None if held is None else str(held)

    # -- ManipulationBackend --------------------------------------------------------------------
    def prepare_bodies(self) -> List[Any]:
        prepare = getattr(self.grasp_manager, 'prepare_bodies', None)
        return list(prepare() or []) if callable(prepare) else []

    def grasp(self, object_id: Optional[str] = None, **kwargs: Any) -> BackendActionResult:
        raw = self.grasp_manager.grasp(object_id=object_id, **kwargs)
        return self._record(normalize_result(raw, object_id=object_id), 'grasp')

    def release(self, **kwargs: Any) -> BackendActionResult:
        held = self.held_object
        raw = self.grasp_manager.release(**kwargs)
        return self._record(normalize_result(raw, object_id=held), 'release')

    def place(self, target: str, position: Any = None, **kwargs: Any) -> BackendActionResult:
        """`placement_fn(target=..., position=..., **kwargs)` when one was given (e.g. the scenario's explicit
        placement), else the grasp manager's ``magic_place`` at `position` (None: back where it was picked)."""
        held = self.held_object
        if held is None:
            return self._record(BackendActionResult.rejected('nothing_held', None, target=target), 'place')
        if target == held:
            return self._record(BackendActionResult.rejected('target_is_held_object', held, target=target), 'place')
        if self.placement_fn is not None:
            raw = self.placement_fn(target=target, position=position, **kwargs)
        else:
            tag = kwargs.pop('tag', f'place:{target}')
            raw = self.grasp_manager.magic_place(position=position, tag=tag, target=target, **kwargs)
        result = normalize_result(raw, object_id=held)
        details = dict(result.details)
        details.setdefault('target', target)
        return self._record(BackendActionResult(result.ok, result.status, result.reason, result.object_id, details),
                            'place')

    def operate(self, appliance_id: str, action: str, **kwargs: Any) -> BackendActionResult:
        method = OPERATE_ACTIONS.get(str(action).lower())
        if method is None:
            return self._record(BackendActionResult.rejected(
                f'unsupported_action: {action!r} (one of {sorted(OPERATE_ACTIONS)})', appliance_id), 'operate')
        if self.appliance_manager is None:
            return self._record(BackendActionResult.failed('unknown appliance: no appliance manager', appliance_id),
                                'operate')
        if method == 'toggle':
            raw = self.appliance_manager.toggle(appliance_id, **kwargs)
        else:
            raw = getattr(self.appliance_manager, method)(appliance_id, **kwargs)
        result = normalize_result(raw, object_id=appliance_id)
        details = dict(result.details)
        details.setdefault('operate_action', method)
        return self._record(BackendActionResult(result.ok, result.status, result.reason, result.object_id, details),
                            'operate')

    def get_state(self) -> Dict[str, Any]:
        observe = getattr(self.grasp_manager, 'get_state', None)
        raw = dict(observe() or {}) if callable(observe) else {}
        held = self.held_object
        if held is None and raw.get('held_object_id') is not None:
            held = str(raw['held_object_id'])
        bilateral = raw.get('bilateral_contact_ids')
        return {
            'manipulation_mode': ALL_MAGIC,
            'backend': type(self).__name__,
            'supports_soft_objects': self.supports_soft_objects,
            'held_object': held,
            'holding': held is not None,
            'observation_valid': raw.get('observation_valid') is True,
            'observation_frame': raw.get('observation_frame'),
            # the magic joint is the grip: exactly the held object (`AllMagicGrasp.get_state`)
            'bilateral_contact_ids': list(bilateral) if bilateral is not None else ([held] if held else []),
            'holding_basis': raw.get('holding_basis'),
            'last_action': self.last_result.to_dict() if self.last_result is not None else None,
            'grasp_state': raw,
        }

    def reset(self) -> None:
        for manager in (self.grasp_manager, self.appliance_manager):
            reset = getattr(manager, 'reset', None)
            if callable(reset):
                reset()
        self.last_result = None

    def __repr__(self) -> str:
        return (f'MagicManipulationBackend(grasp_manager={type(self.grasp_manager).__name__}, '
                f'appliance_manager={type(self.appliance_manager).__name__}, held={self.held_object!r})')


def create_magic_backend(ctx: Any = None, **kwargs: Any) -> ManipulationBackend:
    """The ``'all_magic'`` factory: ``ctx=`` plus ``native_contacts=`` / ``tool_offset=`` builds new managers
    (`MagicManipulationBackend.from_context`); ``ctx=`` alone wraps the context's (`wrap_context`); otherwise the
    keyword arguments go to the constructor (``grasp_manager=``, ``appliance_manager=``, ``placement_fn=``)."""
    if ctx is None:
        return MagicManipulationBackend(**kwargs)
    if 'native_contacts' in kwargs or 'tool_offset' in kwargs:
        return MagicManipulationBackend.from_context(ctx, **kwargs)
    return MagicManipulationBackend.wrap_context(ctx, **kwargs)


def _register() -> None:
    """Register the factory, idempotently (a module reload replaces its own earlier factory) and without
    clobbering a factory someone else registered under the same name first."""
    for name in (ALL_MAGIC, 'magic'):
        if BACKENDS.is_registered(name):
            current = BACKENDS.factory(name)
            if getattr(current, '__module__', None) != __name__ or getattr(current, '__name__', None) != 'create_magic_backend':
                continue
        BACKENDS.register(name, create_magic_backend, overwrite=True)


_register()

__all__ = ['MagicManipulationBackend', 'OPERATE_ACTIONS', 'PUBLIC_REJECTIONS', 'create_magic_backend',
           'public_rejection']
