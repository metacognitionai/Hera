"""The case registry: one adapter module per case (``e01.py`` ... ``h10.py``, package ids), each defining a
`CaseAdapter` subclass named like the case (``class E07(CaseAdapter)``).

`adapter(case_id)` returns the case's adapter; `registry()` loads every case and raises when one is missing or
does not cover its mapping (`CaseAdapter.methods`), so a registry that loads covers all 40 cases and every unit.
"""
from __future__ import annotations

import importlib
from functools import lru_cache
from typing import Dict, List

from .. import spec
from ..adapter import CaseAdapter


@lru_cache(maxsize=None)
def adapter(case_id: str) -> CaseAdapter:
    case_id = spec.package_case(case_id)
    mod = importlib.import_module(f'{__name__}.{case_id.lower()}')
    cls = getattr(mod, case_id)
    inst = cls()
    if inst.case_id != case_id:
        raise ValueError(f'{mod.__name__}: case_id {inst.case_id!r} != {case_id!r}')
    inst.methods()      # every unit has a predicate
    return inst


def available() -> List[str]:
    out = []
    for c in spec.CASE_IDS:
        try:
            importlib.import_module(f'{__name__}.{c.lower()}')
        except ModuleNotFoundError:
            continue
        out.append(c)
    return out


def registry() -> Dict[str, CaseAdapter]:
    return {c: adapter(c) for c in spec.CASE_IDS}


def scheduling_roles() -> Dict[str, Dict[str, List[str]]]:
    """case -> {role: unit ids} for the scheduling breakdowns (dependency / resumption / deadline), from each
    adapter's optional ``SCHEDULING`` attribute."""
    out = {}
    for c in available():
        roles = getattr(adapter(c), 'SCHEDULING', None)
        if roles:
            out[c] = {k: list(v) for k, v in roles.items()}
    return out
