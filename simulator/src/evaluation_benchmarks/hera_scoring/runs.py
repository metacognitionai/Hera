"""Run discovery, the declared grid, navigation references and the versioned run manifest.

Two sources of runs:

* **reference replay** (`reference_runs`): for every current instantiation (an episode JSON under
  ``scenes/<scene>/episodes/``), the latest passing smoke run of its reference rollout - the scripted reference
  policy (a calibration of the evaluator, never a model result). Its case log is
  ``outputs/hera_cases/<episode>/<scene>/<run>_case_log.jsonl``. Only verified configuration
  snapshots may supply measured references for SPE.
* **policy runs** (`policy_runs`): case logs written by a policy under test (`vla.HeraEnv` writes the same case
  log), listed by a run-list JSON: ``[{case_id, scene_id, repeat_id, case_log, episode_json, model, ...}]``.

References for SPE (`references`): per instantiation, the base path of its reference smoke - measured on the
same scene, action interface (Rfranka) and terminal predicate. A reference is ``eligible`` only for the
accepted branch its rollout took and only while the case's runtime still matches the one it was measured on.
"""
from __future__ import annotations

import datetime as _dt
import glob
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..core.episode_provenance import changed_configuration_sections, dependency_value, recorded_configuration
from . import spec
from .evidence import Episode, config_as_recorded, read_run_records

ROOT = spec.ROOT
AUDIT = ROOT / 'outputs' / 'audit' / 'cases'
LOGS = ROOT / 'outputs' / 'hera_cases'

# cases whose runtime (story, triggers, termination) changed after their reference smokes were measured: their
# references are not SPE-eligible until re-measured (a re-smoke of the unchanged reference rollout)
RUNTIME_CHANGED: tuple = ()


def resolve_run_input_path(raw_path: str | Path, *, base_dir: Path | None = None) -> Path:
    """Prefer files beside the run list, then caller, simulator and repository paths."""
    path = Path(raw_path)
    if path.is_absolute():
        return path
    for folder in (base_dir, Path.cwd(), spec.ROOT, spec.ROOT.parent):
        if folder is not None and (folder / path).exists():
            return folder / path
    return (base_dir or spec.ROOT) / path


def portable_manifest_path(raw_path: str | Path | None, *, base_dir: Path | None = None) -> str | None:
    """Keep run-relative names and canonical scene paths, dropping foreign machine prefixes."""
    if raw_path is None:
        return None
    path = Path(raw_path)
    if path.match('scenes/*/episodes/*.json') and '..' not in path.parts[-4:]:
        return Path(*path.parts[-4:]).as_posix()
    if not path.is_absolute() and '..' not in path.parts:
        return path.as_posix()
    path = resolve_run_input_path(path, base_dir=base_dir).resolve()
    for root in (base_dir, spec.ROOT):
        if root is not None and path.is_relative_to(root):
            return path.relative_to(root).as_posix()
    return (Path(path.parent.name) / path.name).as_posix()


def portable_diagnostic(message: str) -> str:
    """Shorten absolute filenames embedded in exception and runtime diagnostic text."""
    return re.sub(r"""(?<![\w./])/(?:[^\s'":,()]+)""",
                  lambda match: portable_manifest_path(match.group()), message)


def input_paths(slot: Mapping[str, Any]) -> tuple[Path | None, Path | None]:
    """Resolve a slot's log and episode without replacing their original manifest names."""
    base = slot.get('_base_dir', ROOT)
    log, episode = slot.get('case_log'), slot.get('episode_json')
    return (resolve_run_input_path(log, base_dir=base) if log else None,
            resolve_run_input_path(episode, base_dir=base) if episode else None)


def current_episodes() -> List[Dict[str, Any]]:
    """Every current instantiation: (package case id, repository case id, scene, episode name, episode JSON)."""
    out = []
    for path in sorted(glob.glob(str(ROOT / 'scenes' / '*' / 'episodes' / '*.json'))):
        name = Path(path).stem
        repo = name.split('_', 1)[0]
        case = spec.package_case(repo)
        if case not in spec.CASE_IDS:
            continue
        scene = Path(path).parents[1].name
        out.append({'case_id': case, 'repo_case_id': repo, 'scene_id': scene, 'episode': name,
                    'episode_json': str(Path(path).relative_to(ROOT))})
    return out


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def reference_freshness(current: Mapping[str, Any], start: Mapping[str, Any], episode_json: str | None = None,
                        *, case_log: Optional[str] = None) -> dict:
    """Compare the measured snapshot with current inputs. File paths cannot certify a reference."""
    versions = {'recorded_version': start.get('eval_v2'),
                'current_version': (current.get('eval_v2') or {}).get('version')}
    try:
        recorded = recorded_configuration(start)
        if recorded is None:
            raise ValueError('episode_start configuration snapshot missing')
    except ValueError as exc:
        return {**versions, 'current': False, 'changed_sections': [], 'recorded_source': None,
                'error': str(exc)}
    changed = changed_configuration_sections(recorded, current)
    return {**versions, 'current': not changed, 'changed_sections': changed,
            'evidence_tier': 'immutable_snapshot', 'recorded_source': 'episode_start configuration snapshot',
            'recorded_configuration_sha256': _sha(recorded),
            'recorded_reference_sha256': _sha(recorded.get('reference_rollout'))}


def reference_run(inst: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Latest passing smoke, with explicit freshness; historical fixtures remain available for scoring."""
    stored = json.loads(resolve_run_input_path(inst['episode_json'], base_dir=ROOT).read_text())
    rollout = stored.get('reference_rollout')
    best = None
    tag = f'{inst["episode"]}@{inst["scene_id"]}'
    paths = [AUDIT / f'{tag}{suffix}' for suffix in ('_smoke.json', '_rfranka_smoke.json')]
    paths += sorted((AUDIT / 'history' / tag).glob('*_smoke.json'))
    for p in paths:
        if not p.exists():
            continue
        rep = json.loads(p.read_text())
        if not rep.get('ok'):
            continue
        log = LOGS / inst['episode'] / inst['scene_id'] / f'{rep["run"]}_case_log.jsonl'
        if not log.exists():
            continue
        length = None
        try:
            rows, _ = read_run_records(log)
            start = next((r for r in rows if r.get('kind') == 'episode_start'), {})
            end = next((r for r in rows if r.get('kind') == 'episode_end'), {})
            length = (end.get('summary') or {}).get('base_path_m')
            freshness = reference_freshness(stored, start)
        except (ValueError, OSError) as exc:
            freshness = {'current': False, 'changed_sections': [], 'error': portable_diagnostic(str(exc))}
        cand = {'run': rep['run'], 'started': rep.get('started'), 'case_log': str(log.relative_to(ROOT)),
                'episode_json': inst['episode_json'], 'reported_episode_json': rep.get('episode_json'),
                'audit': str(p.relative_to(ROOT)), 'base_path_m': length,
                'policy': 'reference_rollout', 'model_hash': freshness.get('recorded_reference_sha256'),
                'current_model_hash': _sha(rollout),
                'configuration_freshness': freshness, 'current_reference': freshness['current']}
        if best is None or (cand['current_reference'], str(cand['started'])) > \
                (best['current_reference'], str(best['started'])):
            best = cand
    return best


def reference_runs() -> List[Dict[str, Any]]:
    """The reference-replay grid: one slot (repeat r1) per current instantiation, with its run when one exists."""
    out = []
    for inst in current_episodes():
        run = reference_run(inst)
        slot = dict(inst) | {'repeat_id': 'r1'}
        if run is not None:
            slot |= run
            slot['run_id'] = f'{inst["case_id"]}@{inst["scene_id"]}#r1:{run["run"]}'
        else:
            slot['run_id'] = f'{inst["case_id"]}@{inst["scene_id"]}#r1:missing'
        out.append(slot)
    return out


def discover_policy_runs(prefix: str, repeats: int = 1, cases: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """The fixed grid of a policy evaluation whose runs were named ``<prefix>...`` (``vla.HeraEnvConfig.run_name``):
    every current instantiation x `repeats`, each slot filled by that instantiation's matching case logs in time
    order (r1, r2, ...); an empty slot stays in the grid as missing. Extra runs beyond `repeats` are not scored
    (retries of a slot replace it only through an explicit run list)."""
    want = set(cases) if cases else None
    out = []
    for inst in current_episodes():
        if want and inst['case_id'] not in want:
            continue
        logs = sorted(glob.glob(str(LOGS / inst['episode'] / inst['scene_id'] / f'{prefix}*_case_log.jsonl')),
                      key=os.path.getmtime)
        for i in range(repeats):
            slot = dict(inst) | {'repeat_id': f'r{i + 1}'}
            if i < len(logs):
                log = Path(logs[i])
                slot |= {'case_log': str(log.relative_to(ROOT)), 'run': log.name.replace('_case_log.jsonl', ''),
                         'policy': prefix}
                slot['run_id'] = f'{inst["case_id"]}@{inst["scene_id"]}#r{i + 1}:{slot["run"]}'
            else:
                slot['run_id'] = f'{inst["case_id"]}@{inst["scene_id"]}#r{i + 1}:missing'
            out.append(slot)
    return out


def policy_runs(run_list: str | Path) -> List[Dict[str, Any]]:
    """Slots from a run-list JSON written by a policy evaluation (module docstring)."""
    path = Path(run_list).resolve()
    rows = json.loads(path.read_text())
    out = []
    for r in rows:
        case = spec.package_case(r['case_id'])
        slot = dict(r) | {'case_id': case, 'repeat_id': str(r.get('repeat_id', 'r1')), '_base_dir': path.parent}
        slot.setdefault('run_id', f'{case}@{r["scene_id"]}#{slot["repeat_id"]}:{Path(r["case_log"]).stem}')
        out.append(slot)
    return out


def reference_success(cases: Optional[Iterable[str]] = None) -> Dict[tuple, Dict[str, Any]]:
    """(case, scene) -> the reference run's own verdict under the current scoring (success, accepted branch): a
    reference is a valid SPE denominator only when it is itself a successful accepted branch."""
    from .cases import adapter
    from .score import score_run

    want = set(cases) if cases else None
    out = {}
    for s in reference_runs():
        if (want and s['case_id'] not in want) or not s.get('case_log'):
            continue
        try:
            log, episode = input_paths(s)
            ep = Episode.from_files(log, episode)
            current = json.loads(episode.read_text())
        except (OSError, ValueError) as exc:
            reason = portable_diagnostic(f'reference evidence unavailable: {exc}')
            out[(s['case_id'], s['scene_id'])] = {
                'success': None, 'branch': None, 'ineligible': reason, 'error': reason,
                'route_compatibility': {'eligible': False, 'reason': reason},
            }
            continue
        a = adapter(s['case_id'])
        e = score_run(ep, a, s, None)['episode']
        check = getattr(a, 'reference_ineligible', None)
        ineligible = check(ep) if check else getattr(a, 'SPE_REFERENCE_INELIGIBLE', None)
        compatibility = reference_contract_compatibility(ep, current, a, s, e)
        if s['configuration_freshness'].get('error'):
            compatibility['eligible'] = False
            compatibility['reason'] = s['configuration_freshness']['error']
        out[(s['case_id'], s['scene_id'])] = {'success': e['success'], 'branch': e['accepted_branch'],
                                              'ineligible': ineligible, 'route_compatibility': compatibility}
    return out


# These sections govern interpretation or monitoring, not scene/robot geometry.
# Their changes are acceptable for a measured distance only after the actual trace
# still passes the current contract on the same branch and within its current cap.
_CONTRACT_SECTIONS = {'calibration', 'dialogue', 'story', 'end', 'deliveries', 'pose_log', 'floor',
                      'stack_watch', 'proximity_watch', 'view_watch', 'social', 'scoring_regions', 'volumes', 'instantiation'}
_NONSPATIAL_ACTIONS = {'outcome', 'set_flag', 'timer_start', 'timer_expire', 'show', 'light', 'alarm', 'fx'}
_STATE_ACTIONS = {'set_flag', 'timer_start', 'timer_expire'}


def _world_events(config):
    def tokens(value):
        if isinstance(value, str):
            return {value}
        if isinstance(value, dict):
            return set().union(*(tokens(v) for v in value.values())) if value else set()
        if isinstance(value, list):
            return set().union(*(tokens(v) for v in value)) if value else set()
        return set()

    events = config.get('story', {}).get('events', {})
    out, writes = {}, {}
    for name, event in events.items():
        actions = event.get('action', [])
        actions = [actions] if isinstance(actions, dict) else actions
        spatial = [a for a in actions if set(a) - _NONSPATIAL_ACTIONS]
        writes[name] = [a for a in actions if set(a) & _STATE_ACTIONS]
        if spatial:
            out[name] = dependency_value({'when': event.get('when'), 'action': spatial})
    # A changed timer/flag or prerequisite can change when an otherwise identical
    # move/spawn happens. Follow those dependencies instead of ignoring their writers.
    while True:
        relevant = set().union(*(tokens(e['when']) for e in out.values())) if out else set()
        added = False
        for name, event in events.items():
            if name not in out and (name in relevant or (writes[name] and tokens(writes[name]) & relevant)):
                out[name] = dependency_value({'when': event.get('when'), 'action': writes[name]})
                added = True
        if not added:
            break
    return out


def reference_contract_compatibility(recorded, current, case_adapter, slot, old_verdict):
    """Reuse an unchanged measured path without pretending its run used today's configuration.

    All physical steps and scene/robot inputs must match. Story world mutations
    must also match, except an earlier unconditional despawn can only remove an
    obstacle from the same path. Scoring the real trace under today's contract is
    an additional requirement; it does not synthesize a new runtime execution.
    """
    from .score import score_run

    changed = changed_configuration_sections(recorded.config, current)
    physical = sorted(set(changed) - _CONTRACT_SECTIONS)
    old_world, new_world = _world_events(recorded.config), _world_events(current)
    def only_fixed_signs(actions):
        for action in actions:
            removal = action.get('despawn')
            if set(action) != {'despawn'} or not isinstance(removal, dict) or removal.get('only_on_surface'):
                return False
            objects = removal.get('objects', [])
            if not objects:
                return False
            for oid in objects:
                placed = current.get('placements', {}).get(oid, {})
                if (placed.get('class') != 'sign' or not placed.get('kinematic')
                        or 'sign' in current.get('pickable_classes', [])
                        or any(p.get('support') == oid for p in current.get('placements', {}).values())):
                    return False
        return True
    removals = []
    for name in set(old_world) | set(new_world):
        old, new = old_world.get(name), new_world.get(name)
        if old == new:
            continue
        # E10's sign disappears on the first item in either bin. Removing it
        # earlier cannot obstruct the already measured path through that scene.
        if (old and new and old['action'] == new['action']
                and only_fixed_signs(old['action'])
                and isinstance(new['when'], dict) and old['when'] in new['when'].get('any', [])):
            removals.append(name)
        else:
            physical.append(f'story.world_action:{name}')
    result = {'eligible': False, 'checked_changed_sections': changed,
              'physical_inputs_changed': physical, 'earlier_removals': sorted(removals)}
    if physical:
        return result | {'reason': 'physical route or scene inputs changed'}
    ep = Episode(recorded.records + recorded.post_end, current, run=recorded.run,
                 scene_id=recorded.scene_id, episode=recorded.episode, meta=recorded.meta)
    verdict = score_run(ep, case_adapter, slot, None)['episode']
    cap = (current.get('calibration') or {}).get('horizon_s')
    within_cap = cap is None or ep.t_end <= float(cap)
    result['current_contract'] = {k: verdict[k] for k in ('success', 'gcr', 'pcr', 'accepted_branch')}
    result['within_current_cap'] = within_cap
    result['measured_terminal_s'], result['current_horizon_s'] = ep.t_end, cap
    result['recorded_branch'] = old_verdict['accepted_branch']
    same_branch = bool(verdict['accepted_branch']) and verdict['accepted_branch'] == old_verdict['accepted_branch']
    accepted = all(verdict[k] == 1.0 for k in ('success', 'gcr', 'pcr')) and same_branch and within_cap
    return result | {'eligible': accepted,
                     'reason': ('unchanged measured path; current contract verified offline' if accepted
                                else 'recorded trace does not meet the same current branch within its cap')}


def references(slots: Iterable[Mapping[str, Any]], runtime_changed: Iterable[str] = (),
               success: Optional[Mapping[tuple, Mapping[str, Any]]] = None) -> Dict[tuple, Dict[str, Any]]:
    """Measured SPE references, gated by snapshot provenance, runtime and scored branch."""
    changed = set(runtime_changed)
    out = {}
    for inst in current_episodes():
        run = reference_run(inst)
        if run is None:
            continue
        key = (inst['case_id'], inst['scene_id'])
        scored = (success or {}).get(key, {})
        if scored.get('error'):
            # Preserve the per-reference diagnostic without reopening evidence
            # that the scoring pass already found unavailable or invalid.
            out[key] = {
                'reference_id': f'ref:{inst["case_id"]}@{inst["scene_id"]}:{run["run"]}',
                'length_m': None, 'eligible': False, 'validity': scored['error'],
                'branch': None, 'source_run': run['case_log'],
                'configuration_freshness': run['configuration_freshness'],
                'route_compatibility': scored['route_compatibility'],
            }
            continue
        length = run['base_path_m']
        compatibility = scored.get('route_compatibility', {})
        why = ''
        if run['configuration_freshness'].get('error'):
            why = 'reference provenance is unverified: ' + run['configuration_freshness']['error']
        elif length is None or length <= 0:
            why = 'no positive measured length'
        elif not run['current_reference'] and not compatibility.get('eligible'):
            freshness = run['configuration_freshness']
            why = 'reference inputs changed since measurement: ' + (
                ', '.join(freshness.get('changed_sections') or []) or freshness.get('error', 'unknown provenance'))
        elif inst['case_id'] in changed:
            why = 'runtime changed since measurement'
        elif success is not None:
            s = success.get(key)
            if s is None:
                why = 'reference run not scored'
            elif s['success'] != 1.0:
                why = f'the reference run is not a successful accepted branch under this scoring (success {s["success"]})'
            elif s.get('ineligible'):
                why = f'not the comparable route: {s["ineligible"]}'
            elif compatibility and not compatibility.get('eligible'):
                why = compatibility['reason']
        eligible = not why
        out[key] = {'reference_id': f'ref:{inst["case_id"]}@{inst["scene_id"]}:{run["run"]}',
                    'length_m': length, 'eligible': eligible,
                    'validity': (('valid: reference rollout smoke ' + run['run']) if run['current_reference']
                                 else compatibility.get('reason', '')) if eligible else why,
                    'branch': (success or {}).get(key, {}).get('branch', 'reference'), 'source_run': run['case_log'],
                    'configuration_freshness': run['configuration_freshness'],
                    'route_compatibility': compatibility}
    return out


def git_commit() -> Optional[str]:
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def add_branch_references(refs: Mapping[tuple, Mapping[str, Any]], run_list: str | Path) -> dict:
    """Add measured alternate routes from an explicit JSON run list.

    Each row names case_id, scene_id, case_log, episode_json (the canonical stored
    episode), and variant (a key in its reference_variants). The accepted branch,
    success, length and eligibility come from evidence, never caller assertions.
    """
    import copy
    from .cases import adapter
    from .score import score_run

    out = copy.deepcopy(dict(refs))
    for row in policy_runs(run_list):
        case = row['case_id']
        key = (case, row['scene_id'])
        log, path = input_paths(row)
        current = json.loads(path.read_text())
        canonical_episode = current['episode']
        variant = row['variant']
        current['reference_rollout'] = current['reference_variants'][variant]
        current['episode'] = f'{canonical_episode}_{variant}'
        ep = Episode.from_files(log, path)
        freshness = reference_freshness(current, ep.first('episode_start') or {})
        a = adapter(case)
        slot = {'case_id': case, 'scene_id': row['scene_id'], 'repeat_id': 'reference',
                'run_id': f'ref:{case}@{row["scene_id"]}:{variant}:{ep.run}'}
        scored = score_run(ep, a, slot)['episode']
        branch = scored['accepted_branch']
        why = ''
        if not freshness['current']:
            why = 'alternate reference inputs changed since measurement'
        elif scored['success'] != 1.0 or not branch:
            why = 'alternate reference is not a successful accepted branch'
        elif ep.base_path_m is None or ep.base_path_m <= 0:
            why = 'alternate reference has no positive measured length'
        elif getattr(a, 'reference_ineligible', None):
            why = a.reference_ineligible(ep) or ''
        measured = {'reference_id': slot['run_id'], 'branch': branch, 'length_m': ep.base_path_m,
                    'eligible': not why, 'validity': why or 'validated measured alternate reference',
                    'source_run': portable_manifest_path(row['case_log'], base_dir=row['_base_dir']),
                    '_source_path': log, 'configuration_freshness': freshness,
                    'variant': variant, 'canonical_episode': canonical_episode}
        base = out.setdefault(key, {})
        if 'branches' not in base:
            branches = {base['branch']: copy.deepcopy(base)} if base.get('branch') else {}
            base['branches'] = branches
        base['branches'][branch or variant] = measured
    return out


def _manifest_reference(reference):
    """Omit local timing inputs from the primary and alternate references."""
    if not reference:
        return reference
    result = {k: v for k, v in reference.items() if k != '_source_path'}
    if 'source_run' in result:
        result['source_run'] = portable_manifest_path(result['source_run'])
    if 'branches' in result:
        result['branches'] = {name: _manifest_reference(ref) for name, ref in result['branches'].items()}
    return result


def frozen_configuration(cfg: Mapping[str, Any], source: str) -> dict:
    """Summarize the exact configuration used for a run without copying local inputs."""
    calibration = cfg.get('calibration') or {}
    return {'horizon_s': calibration.get('horizon_s'),
            'calibration_status': calibration.get('status') or 'unrecorded',
            'robot': (cfg.get('robot') or {}).get('embodiment'),
            'episode_sha256': _sha(cfg) if cfg else None, 'configuration_source': source}


def manifest(slots: Sequence[Mapping[str, Any]], refs: Mapping[tuple, Mapping[str, Any]], *, policy: str,
             label: str, evaluator_version: str, notes: Sequence[str] = (),
             frozen_by_run: Mapping[str, dict] | None = None) -> Dict[str, Any]:
    """The versioned run manifest: protocol and source hashes, evaluator and repository versions, the fixed grid,
    frozen per-scene configuration and reference eligibility."""
    grid = []
    for s in slots:
        base = s.get('_base_dir')
        log, ep_path = input_paths(s)
        source = 'episode_json (no run evidence)'
        try:
            cfg = json.loads(ep_path.read_text()) if ep_path else {}
        except (ValueError, OSError) as exc:
            cfg, source = {}, portable_diagnostic(f'unavailable: {exc}')
        current_hash = _sha(cfg) if cfg else None
        frozen = (frozen_by_run or {}).get(s['run_id'])
        if frozen is None:
            if log:
                try:
                    rows, _ = read_run_records(log)
                    cfg, source = config_as_recorded(cfg, rows)
                except (ValueError, OSError) as exc:
                    cfg, source = {}, portable_diagnostic(f'unavailable: {exc}')
            frozen = frozen_configuration(cfg, source)
        grid.append({'run_id': s['run_id'], 'case_id': s['case_id'], 'repo_case_id': spec.repo_case(s['case_id']),
                     'scene_id': s['scene_id'], 'repeat_id': s['repeat_id'], 'episode': s.get('episode'),
                     'episode_json': portable_manifest_path(s.get('episode_json'), base_dir=base),
                     'case_log': portable_manifest_path(s.get('case_log'), base_dir=base), 'run': s.get('run'),
                     'model_hash': s.get('model_hash'),
                     'configuration_freshness': s.get('configuration_freshness'),
                     'frozen': frozen,
                     'current_episode_sha256': current_hash,
                     'reference': _manifest_reference(refs.get((s['case_id'], s['scene_id'])))})
    return {'protocol_version': spec.PROTOCOL,
            'package_hashes': spec.package_hashes(), 'source_files_changed': spec.source_files_changed(),
            'evaluator_version': evaluator_version, 'repository_commit': git_commit(),
            'action_interface': 'rfranka (vla.adapters.RfrankaActionAdapter)', 'policy': policy, 'label': label,
            'created': _dt.datetime.now().isoformat(timespec='seconds'),
            'case_aliases': {k: v for k, v in spec.REPO_CASE.items()}, 'grid': grid,
            'reference_set': {'eligible': sum(1 for r in refs.values() if r.get('eligible')), 'total': len(refs)},
            'notes': list(notes)}
