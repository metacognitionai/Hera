"""Gymnasium spaces and JSON descriptions for `vla.env.HeraEnv` (simulator-free).

* `JsonSpace` - a structured, JSON-serialisable observation / action entry (message envelopes, action
  acknowledgements, known objects, the held object id, a command dict) that has no tensor shape. It is a
  real `gymnasium.Space`, so ``observation_space.contains(obs)`` holds for the whole observation.
* `text_space()` - the instruction / transcript string (`UnicodeText`: any Unicode text without control
  characters other than newline and tab, may be empty; CJK and emoji included).
* `box(...)`, `describe_space(space)` - Box helpers and the JSON description `HeraEnv.spec()` is built
  from (``{'type', 'shape', 'dtype', 'low', 'high'}``; non-finite bounds become ``None`` so the
  description is strict JSON).
* `jsonable(x)` - numpy scalars / arrays / tuples -> plain Python (for info dicts and specs).

Nothing here imports Isaac or the HERA runtime.
"""
from __future__ import annotations

import json
import math
import unicodedata
from typing import Any, Dict, Optional, Sequence

import numpy as np
from gymnasium import spaces

JSON_KINDS = ('any', 'list', 'dict', 'optional_str', 'optional_dict', 'str_list', 'number')

# `sample()` draws from printable ASCII plus newline; `contains()` accepts any Unicode text (see UnicodeText).
# Gymnasium's `Text` default charset is alphanumeric only, which would reject "P1: Could you ...?".
TEXT_CHARSET = frozenset(chr(i) for i in range(32, 127)) | frozenset('\n\t')
MAX_TEXT_LENGTH = 16384
ALLOWED_CONTROL = frozenset('\n\t')


class JsonSpace(spaces.Space):
    """A JSON-serialisable value of a given kind (module docstring). `sample()` returns the empty value."""

    def __init__(self, kind: str = 'any', description: str = '', seed=None):
        if kind not in JSON_KINDS:
            raise ValueError(f'JsonSpace kind must be one of {JSON_KINDS}, got {kind!r}')
        self.kind = kind
        self.description = description
        super().__init__(shape=None, dtype=None, seed=seed)

    @property
    def is_np_flattenable(self):
        return False

    def sample(self, mask=None):
        return {'any': None, 'list': [], 'dict': {}, 'optional_str': None, 'optional_dict': None,
                'str_list': [], 'number': 0.0}[self.kind]

    def contains(self, x) -> bool:
        kind = self.kind
        if kind == 'list' and not isinstance(x, (list, tuple)):
            return False
        if kind == 'str_list' and not (isinstance(x, (list, tuple)) and all(isinstance(v, str) for v in x)):
            return False
        if kind == 'dict' and not isinstance(x, dict):
            return False
        if kind == 'optional_str' and not (x is None or isinstance(x, str)):
            return False
        if kind == 'optional_dict' and not (x is None or isinstance(x, dict)):
            return False
        if kind == 'number':
            return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) and math.isfinite(float(x))
        try:
            json.dumps(x, default=_strict_default)
        except (TypeError, ValueError):
            return False
        return True

    def __repr__(self):
        return f'JsonSpace({self.kind!r})'

    def __eq__(self, other):
        return isinstance(other, JsonSpace) and other.kind == self.kind


def _strict_default(o):
    if isinstance(o, (np.integer, np.floating, np.bool_)):
        return o.item()
    raise TypeError(f'{type(o).__name__} is not JSON serialisable')


class UnicodeText(spaces.Text):
    """`gymnasium.spaces.Text` whose `contains` accepts any Unicode string (any script, emoji) of the allowed
    length without control characters other than newline and tab (Unicode category C*: control, format,
    surrogate, private use, unassigned). A per-character charset over all of Unicode would be ~1.1 M
    entries; `sample()` still draws from `TEXT_CHARSET` (printable ASCII)."""

    def contains(self, x) -> bool:
        if not isinstance(x, str) or not self.min_length <= len(x) <= self.max_length:
            return False
        return all(c in ALLOWED_CONTROL or not unicodedata.category(c).startswith('C') for c in x)

    def __repr__(self) -> str:
        return f'UnicodeText({self.min_length}, {self.max_length})'

    def __eq__(self, other) -> bool:
        return isinstance(other, UnicodeText) and (other.min_length, other.max_length) == (self.min_length, self.max_length)


def text_space(max_length: int = MAX_TEXT_LENGTH) -> spaces.Text:
    return UnicodeText(max_length=max_length, min_length=0, charset=TEXT_CHARSET)


def box(low, high, shape=None, dtype=np.float32) -> spaces.Box:
    """Box with per-element or scalar bounds (`shape` inferred from array bounds)."""
    low = np.asarray(low, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    if shape is None:
        shape = np.broadcast(low, high).shape
    return spaces.Box(low=np.broadcast_to(low, shape).astype(dtype), high=np.broadcast_to(high, shape).astype(dtype),
                      shape=tuple(shape), dtype=dtype)


def _bound_list(values) -> Any:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 0:
        v = float(arr)
        return v if math.isfinite(v) else None
    flat = [float(v) if math.isfinite(float(v)) else None for v in arr.reshape(-1)]
    if all(v == flat[0] for v in flat) and arr.size > 16:
        return flat[0]  # a uniform bound of an image-sized box: one number
    return flat if arr.ndim == 1 else np.asarray(flat, dtype=object).reshape(arr.shape).tolist()


def describe_space(space: spaces.Space) -> Dict[str, Any]:
    """JSON description of a (nested) gymnasium space."""
    if isinstance(space, spaces.Dict):
        return {'type': 'dict', 'keys': {k: describe_space(v) for k, v in space.spaces.items()}}
    if isinstance(space, spaces.Box):
        return {'type': 'box', 'shape': list(space.shape), 'dtype': str(space.dtype),
                'low': _bound_list(space.low), 'high': _bound_list(space.high)}
    if isinstance(space, spaces.Discrete):
        return {'type': 'discrete', 'n': int(space.n), 'start': int(space.start), 'dtype': 'int64'}
    if isinstance(space, spaces.Text):
        return {'type': 'text', 'max_length': int(space.max_length), 'min_length': int(space.min_length),
                'charset': 'unicode (no control characters except newline / tab)' if isinstance(space, UnicodeText)
                else 'restricted'}
    if isinstance(space, JsonSpace):
        return {'type': 'json', 'kind': space.kind, 'description': space.description}
    return {'type': type(space).__name__}


def jsonable(x: Any) -> Any:
    """Plain-Python copy of `x` (numpy -> lists / scalars, tuples -> lists, non-finite floats kept)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def finite_or_none(values: Sequence[float]):
    return [float(v) if math.isfinite(float(v)) else None for v in values]


def check_json_roundtrip(data: Any) -> Optional[str]:
    """None when `data` survives a strict JSON round trip unchanged, else the reason."""
    try:
        text = json.dumps(data, allow_nan=False)
    except (TypeError, ValueError) as exc:
        return str(exc)
    return None if json.loads(text) == data else 'round trip changed the data'
