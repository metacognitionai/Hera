"""Simulator-free selection, transfer inventory and result bookkeeping for the public entrance.

Use the scoring registry, not filenames alone: E07/E09 are stored as E21/E22.
Asset roots are explicit here so selection/help never freeze an environment override at import.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

from ..hera_scoring import runs, spec

ROOT = spec.ROOT
TIER_ALIASES = {'e': 'E', 'easy': 'E', 'm': 'M', 'medium': 'M', 'h': 'H', 'hard': 'H'}


def tokens(values):
    return [v.strip() for item in values or () for v in item.split(',') if v.strip()]


def select_episodes(*, cases=None, tiers=None, scenes=None):
    rows = runs.current_episodes()
    wanted = {spec.package_case(c.upper()) for c in tokens(cases)}
    unknown = wanted - set(spec.CASE_IDS)
    if unknown:
        raise ValueError(f'unknown case IDs: {sorted(unknown)}')
    tier_tokens = [v.lower() for v in tokens(tiers)]
    invalid = set(tier_tokens) - set(TIER_ALIASES) - {'all'}
    if invalid:
        raise ValueError(f'unknown tiers: {sorted(invalid)}; use easy medium hard or all')
    letters = set('EMH') if not tier_tokens or 'all' in tier_tokens else {TIER_ALIASES[t] for t in tier_tokens}
    scene_ids = {f'kujiale_{s.zfill(4)}' if s.isdigit() else s for s in tokens(scenes)}
    unknown_scenes = scene_ids - {r['scene_id'] for r in rows}
    if unknown_scenes:
        raise ValueError(f'unknown benchmark scenes: {sorted(unknown_scenes)}')
    selected = [dict(r, registered_episode=f'{r["episode"]}@{r["scene_id"]}') for r in rows
                if (not wanted or r['case_id'] in wanted) and r['case_id'][0] in letters
                and (not scene_ids or r['scene_id'] in scene_ids)]
    if not selected:
        raise ValueError('selection is empty (case, tier and scene filters intersect)')
    missing = wanted - {r['case_id'] for r in selected}
    if missing:
        raise ValueError(f'filters exclude requested cases: {sorted(missing)}')
    missing_scenes = scene_ids - {r['scene_id'] for r in selected}
    if missing_scenes:
        raise ValueError(f'filters exclude requested scenes: {sorted(missing_scenes)}')
    return sorted(selected, key=lambda r: ('EMH'.index(r['case_id'][0]), r['case_id'], r['scene_id']))


def transfer_paths(rows, *, include_raw=False):
    """Conservative directory bundle, preserving relative USD/texture/animation references."""
    paths = ['Objects', 'Robots', 'VLNVerse/VLNVerse_annotations']
    for scene in sorted({r['scene_id'] for r in rows}):
        folders = ['HERA_scenes', 'scene_summary']
        if include_raw:
            folders.append('VLNVerse_scenes')
        paths.extend(f'VLNVerse/{folder}/{scene}' for folder in folders)
    return paths


def preflight(rows, asset_root):
    """Cheap layout check; USD dependency/material validation is a separate, explicit operation."""
    root = Path(asset_root)
    required = {'Objects', 'Robots/rfranka/rfranka.usda', 'Robots/ridgeback_franka/ridgeback_franka.usd'}
    for row in rows:
        cfg = json.loads((ROOT / row['episode_json']).read_text())
        scene = root / 'VLNVerse/HERA_scenes' / row['scene_id']
        required.add(str(scene.relative_to(root) / cfg['scene']))
        required.add(f'VLNVerse/VLNVerse_scenes/{row["scene_id"]}')
        for person in cfg.get('characters', {}).values():
            if isinstance(person, dict) and person.get('asset'):
                required.add(str(scene.relative_to(root) / person['asset']))
    missing = sorted(p for p in required if not (root / p).exists())
    return {'asset_root': str(root), 'instances': len(rows), 'ok': not missing,
            'missing': missing, 'scope': 'required entry files/directories; not USD composition or simulation'}


def transfer_inventory(rows, asset_root, *, include_raw=False):
    root = Path(asset_root)
    entries, escaping_links, excludes = [], [], []
    for rel in transfer_paths(rows, include_raw=include_raw):
        folder = root / rel
        size = count = 0
        for parent, dirs, names in os.walk(folder):
            # Never follow directory symlinks silently into data not included in the bundle.
            for name in dirs + names:
                p = Path(parent) / name
                if p.is_symlink():
                    if p.resolve() == p.parent.resolve():
                        # Redundant self-loop in the source library: exclude from the archive,
                        # never follow it or edit the source assets.
                        excludes.append(str(p.relative_to(root)))
                    else:
                        escaping_links.append(str(p.relative_to(root)))
            for name in names:
                p = Path(parent) / name
                if p.is_file():
                    count += 1
                    size += p.stat().st_size
        entries.append({'path': rel, 'exists': folder.is_dir(), 'files': count, 'bytes': size})
    return {'schema': 'hera-asset-transfer-v1', 'asset_root': str(root), 'instances': rows,
            'entries': entries, 'bytes': sum(e['bytes'] for e in entries),
            'includes_raw_scenes': include_raw, 'archive_excludes': excludes,
            'symlinks_requiring_review': escaping_links,
            'ok': all(e['exists'] for e in entries) and not escaping_links}


def audit_usd(rows, asset_root):
    """Read only: inspect authored USD asset paths throughout the conservative transfer bundle.

    Requires pxr but never SimulationApp. Built-in MDL search names need Kit and are reported
    separately. Source-library warnings may concern unused objects; they are not physical test results.
    """
    from pxr import UsdUtils

    root = Path(asset_root).resolve()
    issues, search_paths = [], set()
    unreal_export_paths = 0
    allowed_roots = (root, (root / 'VLNVerse/VLNVerse_scenes').resolve())
    count = 0
    for rel in transfer_paths(rows, include_raw=True):
        if rel.startswith('VLNVerse/scene_summary') or rel.endswith('VLNVerse_annotations'):
            continue
        for path in sorted((root / rel).rglob('*')):
            if path.suffix.lower() not in ('.usd', '.usda', '.usdc'):
                continue
            count += 1
            try:
                refs = set(sum(UsdUtils.ExtractExternalReferences(str(path)), []))
            except Exception as exc:
                issues.append({'layer': str(path.relative_to(root)), 'kind': 'unreadable', 'error': str(exc)})
                continue
            for ref in sorted(refs):
                record = {'layer': str(path.relative_to(root)), 'asset': ref}
                if ref.startswith(('/Game/', '/Engine/')):
                    # Unreal renderer sourceAsset identifiers retained by VLNVerse exports;
                    # they are not local USD filesystem dependencies in Isaac.
                    unreal_export_paths += 1
                elif ref.startswith('/') or ':' in ref.split('/')[0]:
                    issues.append(dict(record, kind='absolute_or_remote'))
                elif ref.endswith('.mdl') and '/' not in ref:
                    search_paths.add(ref)
                else:
                    # USD package members resolve within the .usdz, not as host directories.
                    target = (path.parent / ref.split('[', 1)[0]).resolve()
                    if not any(target.is_relative_to(allowed) for allowed in allowed_roots):
                        issues.append(dict(record, kind='outside_bundle_root'))
                    elif not target.exists():
                        issues.append(dict(record, kind='missing'))
    return {'scope': 'authored paths in transfer USD layers; no rendering/physics', 'layers': count,
            'ok': not issues, 'issues': issues, 'kit_mdl_search_paths': sorted(search_paths),
            'unreal_export_identifiers': unreal_export_paths}


def link_raw_scenes(asset_root, raw_root, rows):
    """Reuse an existing download without changing it or replacing an existing destination."""
    source = Path(raw_root).expanduser().resolve()
    missing = sorted({r['scene_id'] for r in rows if not (source / r['scene_id']).is_dir()})
    if missing:
        raise ValueError(f'raw-scene root must contain kujiale_* directories; missing {missing}')
    destination = Path(asset_root) / 'VLNVerse/VLNVerse_scenes'
    if destination.exists() or destination.is_symlink():
        if destination.resolve() != source:
            raise ValueError(f'{destination} already exists and points elsewhere; nothing replaced')
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(source, target_is_directory=True)
    return {'raw_scene_root': str(source), 'link': str(destination)}


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def reference_evidence_paths():
    """Conservative evaluator-side handoff; no caches or model inputs."""
    paths = {'outputs/hera_cases', 'outputs/audit', 'outputs/rfranka_rollouts',
             'outputs/pipeline', 'outputs/hera_scoring'}
    def visit(value):
        if isinstance(value, dict):
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, str) and value.startswith('outputs/') and '\n' not in value:
            path = Path(value)
            if (ROOT / path).is_file() and not any(path.is_relative_to(parent) for parent in paths):
                paths.add(path.as_posix())
    for path in (ROOT / 'docs/validation').rglob('*.json'):
        visit(json.loads(path.read_text()))
    return sorted(p for p in paths if (ROOT / p).exists())


def trial_result(returncode, result_path, case_log):
    """Process completion is distinct from task success. Missing/malformed evidence is a failure."""
    try:
        result = json.loads(Path(result_path).read_text())
        episodes = result['episodes']
        status = episodes[0]['status'] if len(episodes) == 1 else None
        complete = (returncode == 0 and not result.get('aborted') and len(episodes) == 1
                    and not episodes[0].get('error') and Path(case_log).is_file() and Path(case_log).stat().st_size > 0
                    and status in ('terminated', 'truncated', 'time_limit', 'max_inferences'))
        return {'execution': 'completed' if complete else 'failed', 'returncode': returncode,
                'policy_status': status, 'error': result.get('aborted') or episodes[0].get('error')}
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        return {'execution': 'failed', 'returncode': returncode, 'error': str(exc)}


def run_worker(command, *, cwd, env):
    """Guard cancellation/timeout cleanup against timeout's nested process groups.

    Track descendants while alive so even reparented telemetry helpers can be cleaned up.
    psutil.Process binds PID plus creation time, preventing PID-reuse kills.
    """
    import psutil

    child = subprocess.Popen(command, cwd=cwd, env=env)
    owner = psutil.Process(child.pid)
    descendants = set()
    try:
        while True:
            try:
                descendants.update(owner.children(recursive=True))
            except psutil.NoSuchProcess:
                pass
            code = child.poll()
            if code is not None:
                return code
            time.sleep(1)
    finally:
        # Stop descendants before the wrapper releases its lock. Do not target the
        # external model server or other unrelated simulator sessions.
        owned = list(descendants)
        for process in owned:
            try:
                process.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(owned, timeout=5)
        for process in alive:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(alive, timeout=5)
        try:
            owner.terminate()
            owner.wait(timeout=5)
        except psutil.NoSuchProcess:
            pass
        except psutil.TimeoutExpired:
            owner.kill()
        child.wait()
