"""Load the HERA scoring specification from ``simulator/scoring_spec/`` or ``HERA_SCORING_PACKAGE``.

The manifest lists criteria and checksums for the 40 case mappings. Scoring uses the package
case IDs E07 and E09 for the episodes named E21 and E22 in the repository and run logs.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

ROOT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = Path(os.environ.get('HERA_SCORING_PACKAGE', ROOT / 'scoring_spec'))
CASES_DIR = PACKAGE_ROOT / 'cases'
MANIFEST_PATH = PACKAGE_ROOT / 'manifest.json'
CAPABILITIES_PATH = PACKAGE_ROOT / 'checkpoint_capabilities.json'

PROTOCOL = 'hera-scoring-1.0'
CASE_IDS: Tuple[str, ...] = tuple(f'{p}{i:02}' for p, n in (('E', 15), ('M', 15), ('H', 10)) for i in range(1, n + 1))
TIERS = {'E': 'easy', 'M': 'medium', 'H': 'hard'}
UNIT_ARRAYS = (('goal', 'goal_units'), ('process', 'process_units'), ('event', 'event_units'),
               ('diagnostic', 'diagnostic_units'))

REPO_CASE = {'E07': 'E21', 'E09': 'E22'}
PACKAGE_CASE = {v: k for k, v in REPO_CASE.items()}


def package_case(case: str) -> str:
    """The package's id of a case named by its repository id (E21 -> E07), or the id itself."""
    return PACKAGE_CASE.get(case, case)


def repo_case(case: str) -> str:
    """The repository's id of a package case (E07 -> E21), or the id itself."""
    return REPO_CASE.get(case, case)


def tier(case_id: str) -> str:
    return TIERS[case_id[0]]


def mapping(case_id: str) -> Dict[str, Any]:
    """Return a fresh copy of the case's scoring rules."""
    return json.loads((CASES_DIR / f'{case_id}.json').read_text(encoding='utf-8'))


def units(case_id: str) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """Yield each canonical unit with its kind in mapping order."""
    m = mapping(case_id)
    for kind, key in UNIT_ARRAYS:
        for u in m.get(key, []):
            yield kind, u


@lru_cache(maxsize=None)
def unit_index(case_id: str) -> Dict[str, Tuple[str, Dict[str, Any]]]:
    return {u['id']: (kind, u) for kind, u in units(case_id)}


@lru_cache(maxsize=None)
def manifest() -> Dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))


source_manifest = manifest


def criteria(case_id: str) -> List[Dict[str, Any]]:
    """Return the case's criteria in manifest order."""
    for case in manifest()['cases']:
        if case['case_id'] == case_id:
            return [dict(item) for item in case['criteria']]
    raise KeyError(case_id)


@lru_cache(maxsize=None)
def criterion_units(case_id: str) -> Dict[str, List[str]]:
    """criterion id -> the canonical unit ids citing it (aliases and views, not extra weights)."""
    out: Dict[str, List[str]] = {c['id']: [] for c in criteria(case_id)}
    for _, u in units(case_id):
        for cid in u['source_criteria']:
            out.setdefault(cid, []).append(u['id'])
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_hashes() -> Dict[str, str]:
    """Hash the manifest and the checkpoint capability assignments for run reports."""
    return {path.name: _sha256(path) for path in (MANIFEST_PATH, CAPABILITIES_PATH)}


def source_files_changed() -> List[str]:
    """List missing or modified case files in manifest order."""
    changed = []
    for case in manifest()['cases']:
        path = PACKAGE_ROOT / case['path']
        if not path.is_file() or _sha256(path) != case['sha256']:
            changed.append(case['path'])
    return changed
