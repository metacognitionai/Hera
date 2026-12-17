"""Exact, bounded mathematical IK reuse for one synchronous search invocation.

Usage: ``with exact_ik_cache(arm) as stats: ...``. The yielded dictionary counts
queries, actual delegated solver calls, hits and LRU evictions in this context.
No scene/native/guard queries are wrapped. Unsupported values go to the solver
unchanged, and exceptions are never cached. This is not a concurrent-use API.
"""
from collections import OrderedDict
from contextlib import contextmanager
import math
import struct
import types

import numpy as np

from .franka_kinematics import ArmModel, Joint


_MISSING = object()
_MARKER = object()
_MATH_IK = ArmModel.ik


class _Unsupported(Exception):
    pass


def _exact(value, seen=None, *, allow_nonfinite=False):
    """No conversion, custom iteration, hashing or equality on caller objects."""
    kind = type(value)
    if value is None:
        return (kind,)
    if kind in (bool, int, str, bytes):
        return (kind, value)
    if kind is float:
        if not allow_nonfinite and not math.isfinite(value):
            raise _Unsupported
        return (kind, struct.pack('!d', value))
    if kind is complex:
        if not allow_nonfinite and not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise _Unsupported
        return (kind, struct.pack('!dd', value.real, value.imag))
    if kind is np.ndarray:
        if value.dtype.kind not in 'biufc' or value.dtype.metadata:
            raise _Unsupported
        if not allow_nonfinite and not np.isfinite(value).all():
            raise _Unsupported
        return (kind, value.dtype.str, value.shape, value.strides, value.tobytes(order='C'))
    # Exact NumPy built-in scalar types only, never subclasses/custom scalars.
    if kind in _NUMPY_SCALARS:
        if not allow_nonfinite and not np.isfinite(value):
            raise _Unsupported
        return (kind, value.dtype.str, value.tobytes())
    if kind in (tuple, list):
        seen = set() if seen is None else seen
        ident = id(value)
        if ident in seen:
            raise _Unsupported
        seen.add(ident)
        try:
            return (kind, tuple(_exact(v, seen, allow_nonfinite=allow_nonfinite) for v in value))
        finally:
            seen.remove(ident)
    raise _Unsupported


_NUMPY_SCALARS = frozenset(np.dtype(code).type for code in
                         ('?', 'b', 'B', 'h', 'H', 'i', 'I', 'l', 'L', 'q', 'Q', 'e', 'f', 'd', 'g', 'F', 'D', 'G'))


def _geometry(arm):
    if type(arm) is not ArmModel:
        raise _Unsupported
    state = vars(arm)
    if any(name in state for name in ('_chain', '_jacobian', 'jacobian', 'tool_frame', 'link_frames', 'lower', 'upper')):
        # Instance-level mathematical method replacements have arbitrary state.
        raise _Unsupported
    joints = state.get('joints')
    if type(joints) not in (list, tuple):
        raise _Unsupported
    snapshots = []
    for joint in joints:
        if type(joint) is not Joint:
            raise _Unsupported
        fields = vars(joint)
        snapshots.append(tuple(_exact(fields[name], allow_nonfinite=name in ('lower', 'upper'))
                               for name in ('name', 'origin', 'axis', 'lower', 'upper')))
    return (tuple(snapshots), tuple(_exact(state[name]) for name in ('base', '_tool', 'tool_offset')))


def _copyable_result(result):
    if type(result) is not tuple or len(result) != 4:
        return False
    q, ok, pe, re = result
    return (type(q) is np.ndarray and q.dtype.kind in 'biufc' and not q.dtype.metadata
            and np.isfinite(q).all() and type(ok) in (bool, np.bool_)
            and type(pe) in (float, np.float32, np.float64)
            and type(re) in (float, np.float32, np.float64)
            and np.isfinite(pe) and np.isfinite(re))


@contextmanager
def exact_ik_cache(arm, max_entries=8192):
    """Temporarily wrap ``arm.ik``; restore the exact prior instance attribute.

    Nested contexts are independent and restore the outer wrapper. Only a known
    ordinary ArmModel mathematical method (or our wrapper around it) is cached;
    custom methods/subclasses are invoked normally on every query.
    """
    if type(max_entries) is not int or max_entries < 0:
        raise ValueError('max_entries must be a nonnegative ordinary integer')
    if type(arm) is not ArmModel:
        # Do not even read subclass/custom descriptors at context entry. These
        # counters are unobserved, rather than a fabricated absence of calls.
        yield dict(queries=None, solver_calls=None, cache_hits=0, evictions=0,
                   bypasses=None, geometry_invalidations=0, caching_supported=False)
        return
    prior = vars(arm).get('ik', _MISSING)
    original = arm.ik
    nested = type(original) is types.FunctionType and getattr(original, '_exact_ik_marker', None) is _MARKER
    solver = original._exact_ik_solver if nested else original
    known = (type(arm) is ArmModel and type(solver) is types.MethodType
             and solver.__self__ is arm and solver.__func__ is _MATH_IK)
    cache = OrderedDict()
    stats = dict(queries=0, solver_calls=0, cache_hits=0, evictions=0, bypasses=0,
                 geometry_invalidations=0, caching_supported=known)
    geometry = _MISSING

    def wrapped(*args, **kwargs):
        nonlocal geometry
        stats['queries'] += 1
        key = _MISSING
        if known and max_entries:
            try:
                current = _geometry(arm)
                key = (current, _exact(vars(arm).get('_planning_backend_token')), _exact(args), tuple((_exact(k), _exact(v)) for k, v in kwargs.items()),
                       tuple(sorted(np.geterr().items())))
                if geometry is not _MISSING and geometry != current:
                    cache.clear()
                    stats['geometry_invalidations'] += 1
                geometry = current
            except Exception:
                # A key failure must not replace the solver's result/error.
                key = _MISSING
        if key is not _MISSING and key in cache:
            stats['cache_hits'] += 1
            cached = cache.pop(key)
            cache[key] = cached
            return (cached[0].copy(), *cached[1:])
        stats['solver_calls'] += 1
        if key is _MISSING:
            stats['bypasses'] += 1
        result = solver(*args, **kwargs)
        if key is not _MISSING and _copyable_result(result):
            cached = (result[0].copy(), *result[1:])
            cache[key] = cached
            if len(cache) > max_entries:
                cache.popitem(last=False)
                stats['evictions'] += 1
            return (cached[0].copy(), *cached[1:])
        return result

    wrapped._exact_ik_marker = _MARKER
    wrapped._exact_ik_solver = solver
    arm.ik = wrapped
    try:
        yield stats
    finally:
        if prior is _MISSING:
            vars(arm).pop('ik', None)
        else:
            vars(arm)['ik'] = prior
        cache.clear()
