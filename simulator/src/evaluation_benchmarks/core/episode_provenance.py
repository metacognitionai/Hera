"""Immutable episode configuration evidence shared by runtime and offline scoring.

The JSON is stored as a string so CaseLog's numeric display rounding cannot alter
the configuration or invalidate its digest. It is privileged evaluator evidence,
never part of the policy observation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping
import uuid


def configuration_record(config: Mapping[str, Any]) -> dict:
    value = json.dumps(config, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return {'configuration_json': value,
            'configuration_sha256': hashlib.sha256(value.encode('utf-8')).hexdigest()}


def archive_smoke_report(report: Mapping[str, Any], latest: Path) -> Path:
    """Preserve both previous and new audit evidence before updating its latest alias."""
    def atomic_write(path, encoded):
        temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
        try:
            temporary.write_text(encoded)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def archive(value):
        encoded = json.dumps(value, sort_keys=True, indent=1, default=str) + '\n'
        digest = hashlib.sha256(encoded.encode()).hexdigest()[:12]
        folder = latest.parent / 'history' / f'{value["episode"]}@{value["scene_id"]}'
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / f'{value["run"]}_{digest}_smoke.json'
        if not destination.exists():
            atomic_write(destination, encoded)
        return destination

    if latest.exists():
        archive(json.loads(latest.read_text()))
    destination = archive(report)
    latest.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(latest, json.dumps(report, indent=1, default=str) + '\n')
    return destination


def recorded_configuration(start: Mapping[str, Any]):
    """The verified snapshot, or None for legacy records without one. Corrupt evidence raises."""
    value = start.get('configuration_json')
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError('episode_start.configuration_json must be a JSON string')
    expected = hashlib.sha256(value.encode('utf-8')).hexdigest()
    if start.get('configuration_sha256') != expected:
        raise ValueError('episode_start configuration digest does not match the recorded snapshot')
    config = json.loads(value)
    if not isinstance(config, dict):
        raise ValueError('episode_start configuration snapshot must be an object')
    return config


# Authoring notes and validation bookkeeping do not invalidate a trajectory.
_METADATA = {'eval_v2', 'reference_validation', 'nav_audit', 'title', 'notes', 'description', 'planned_at',
             'reference_run', 'reference_s', 'horizon_rule', 'horizon_base_s',
             'reference_variants', 'reference_branch', 'reach_report', 'planned_s', 'route_repair'}


def dependency_value(value, path=()):
    """Reference dependencies, excluding wording and passive assertions.

    A changed request remains visible in the immutable run snapshot, but wording
    alone does not change an already measured path. Likewise, deleting obsolete
    say/expect assertions while retaining every movement needs an offline fixture
    check, not a new path measurement. Trigger conditions are always retained.
    """
    if isinstance(value, dict):
        if path == ('reference_rollout',):
            steps = []
            for step in value.get('steps', []):
                if step.get('do') in ('say', 'expect'):
                    continue
                if step.get('do') == 'leg':
                    step = {'do': 'leg', 'route': value.get('legs', {}).get(step.get('name'))}
                steps.append(dependency_value(step, path + ('steps',)))
            return {'robot': value.get('robot'), 'steps': steps}
        return {key: dependency_value(item, path + (key,)) for key, item in value.items()
                if not str(key).startswith('_') and key not in _METADATA
                and not (not path and key == 'nav_text')
                and not (path == ('reference_rollout', 'steps') and key in {'rest_yaw_deg', 'grasp_state'})
                and not (path[:2] == ('dialogue', 'utterances') and key == 'text')}
    if isinstance(value, list):
        return [dependency_value(item, path) for item in value]
    return value


def changed_configuration_sections(recorded, current):
    """Top-level semantic differences, excluding build notes and provenance-only stamps."""
    old, new = dependency_value(recorded), dependency_value(current)
    return sorted(key for key in set(old) | set(new) if old.get(key) != new.get(key))
