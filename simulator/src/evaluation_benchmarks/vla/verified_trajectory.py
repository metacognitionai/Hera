"""Private immutable native motor trajectories for the explicit assisted comparator.

This module has no simulator imports. Packages are built offline from one qualified
source stream per case; operation ranges address that stream, never other clips.
Historical source qualification is NOT validation of replay in the current runtime.
"""
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

PROTOCOL = 'hera.assisted-trajectory-skills/v2'
PACKAGE_SCHEMA = 'hera.verified-native-trajectory/v4'
INDEX_SCHEMA = 'hera.assisted-trajectory-index/v1'
ARM = tuple(f'panda_joint{i}' for i in range(1, 8))
JOINTS = ARM + ('head_pan', 'head_tilt')
OPERATIONS = ('pick', 'place', 'operate')
STATES = ('open', 'closed')


class TrajectoryError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def need(value, code, message):
    if not value:
        raise TrajectoryError(code, message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def finite(values, count):
    return (isinstance(values, (list, tuple)) and len(values) == count
            and all(type(v) in (int, float) and math.isfinite(v) for v in values))


def identifier(value):
    return isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 _:.-]{0,159}', value) is not None


@dataclass(frozen=True)
class MotorRow:
    physics_step: int
    source_step: int | None
    base: tuple
    joints: tuple
    gripper_mode: str
    gripper_value: float
    gripper_target: float
    match_closed_drive: bool = False
    finger_drive_targets: tuple = (0.,0.)

    def native_action(self):
        return {"base_velocity": list(self.base),
                "joint_targets": {**dict(zip(JOINTS,self.joints)), "gripper": self.gripper_target}}



@dataclass(frozen=True)
class Operation:
    source_step: int
    operation: str
    object_id: str
    destination_id: str | None
    state: str | None
    start: int
    stop: int
    effect: int
    entry_base: tuple
    entry_joints: tuple
    entry_held_object: str | None
    object_start: tuple | None
    object_end: tuple | None
    entry_gripper_control: tuple

    @property
    def key(self):
        return self.operation, self.object_id, self.destination_id, self.state


@dataclass(frozen=True)
class Trajectory:
    episode: str
    sha256: str
    rows: tuple
    operations: tuple
    source_trace_sha256: str
    source_revision: str
    source_episode_sha256: str
    source_joint_names: tuple


def decode_package(content, expected_hash, episode):
    need(digest(content) == expected_hash, 'package_hash', 'Private trajectory package hash mismatch')
    try:
        d = json.loads(gzip.decompress(content))
    except (ValueError, OSError, EOFError) as exc:
        raise TrajectoryError('package_format', 'Unreadable private trajectory package') from exc
    need(d.get('schema') == PACKAGE_SCHEMA and d.get('episode') == episode,
         'package_identity', 'Wrong trajectory schema or case identity')
    need(d.get('physics_hz') == 120 and d.get('joint_names') == list(JOINTS),
         'package_controls', 'Only original 120 Hz RFranka absolute controls are supported')
    need(d.get('source_qualified') is True and d.get('current_runtime_verified') is False,
         'package_provenance', 'Package must distinguish qualified source from unprobed current replay')
    rows = []
    previous = None
    for v in d.get('rows', []):
        need(isinstance(v, list) and len(v) == 9 and type(v[0]) is int
             and (v[1] is None or type(v[1]) is int) and finite(v[2], 3) and finite(v[3], 9)
             and v[4] in ('position', 'force', 'preload') and type(v[5]) in (int, float)
             and math.isfinite(v[5]) and type(v[6]) in (int,float) and math.isfinite(v[6]) and 0<=v[6]<=.04 and type(v[7]) is bool and (not v[7] or v[4]=='force') and finite(v[8],2)
             and (v[4]!='position' or all(0<=x<=.04 for x in v[8])), 'package_row', 'Invalid native motor row')
        need(previous is None or v[0] == previous + 1, 'source_gap', 'Native source rows must be contiguous')
        need((v[4] == 'position' and 0 <= v[5] <= .04) or (v[4] != 'position' and 0 < v[5] <= 20),
             'gripper_control', 'Unsupported source gripper command')
        rows.append(MotorRow(v[0], v[1], tuple(v[2]), tuple(v[3]), v[4], v[5], v[6], v[7],tuple(v[8]))); previous = v[0]
    need(bool(rows), 'package_empty', 'Empty private trajectory')
    operations = []
    occupied = set()
    for op in d.get('operations', []):
        need(op.get('operation') in OPERATIONS and identifier(op.get('object_id')),
             'operation_binding', 'Invalid exact operation binding')
        kind, dest, state = op['operation'], op.get('destination_id'), op.get('state')
        need((identifier(dest) if kind == 'place' else dest is None)
             and (state in STATES if kind == 'operate' else state is None),
             'operation_binding', 'Invalid operation destination or desired state')
        start, stop, effect, source = (op.get(k) for k in ('start_row', 'stop_row', 'effect_row', 'source_step'))
        need(all(type(x) is int for x in (start, stop, effect, source)) and 0 <= start <= effect < stop <= len(rows),
             'operation_range', 'Invalid contiguous operation range')
        need(all(rows[i].source_step == source for i in range(start, stop))
             and not occupied.intersection(range(start, stop)), 'operation_range', 'Range crosses source operation boundaries')
        occupied.update(range(start, stop))
        need(finite(op.get('entry_base_wxyz'), 7) and finite(op.get('entry_joints'), 9),
             'entry_state', 'Missing measured native entry state')
        for key in ('object_start', 'object_end'):
            need(op.get(key) is None if kind == 'operate' else finite(op.get(key), 3), 'entry_state', 'Missing source object state')
        control=op.get('entry_gripper_control')
        need(isinstance(control,dict) and control.get('mode') in
             ('finite_force_position_drive','bounded_closing_effort','implicit_spring_preload'),
             'entry_state','Missing recorded native finger controller entry')
        for k in ('commanded_per_finger_force_n','applied_joint_effort_n','commanded_preload_n','ramped_preload_n'):
            need(control.get(k) is None or type(control[k]) in (int,float) and math.isfinite(control[k]),
                 'entry_state','Nonfinite finger controller entry')
        operations.append(Operation(source, kind, op['object_id'], dest, state, start, stop, effect,
            tuple(op['entry_base_wxyz']), tuple(op['entry_joints']), op.get('entry_held_object'),
            tuple(op['object_start']) if op.get('object_start') is not None else None,
            tuple(op['object_end']) if op.get('object_end') is not None else None, tuple(sorted(control.items()))))
    need(bool(operations), 'package_empty', 'No qualified manipulation ranges')
    need(len({o.source_step for o in operations}) == len(operations), 'operation_range', 'Duplicate source operation')
    return Trajectory(episode, expected_hash, tuple(rows), tuple(operations), d['source']['trace_sha256'],
                      d['source']['revision'], d['source']['episode_sha256'], tuple(d['source']['joint_names']))


def episode_identifier(value):
    return isinstance(value, str) and re.fullmatch(
        r'[A-Za-z0-9][A-Za-z0-9_-]{0,159}@[A-Za-z0-9][A-Za-z0-9_-]{0,159}', value) is not None


def sha256_identifier(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def validate_episode_entries(entries, case_count):
    """Validate exact membership, without inferring cases from a mutable checkout."""
    need(type(case_count) is int and 1 <= case_count <= 80
         and isinstance(entries, list) and len(entries) == case_count
         and all(isinstance(row, dict) and episode_identifier(row.get('episode')) for row in entries),
         'index_cases', 'A private trajectory index requires 1 to 80 distinct exact episodes and a matching count')
    need(len({row['episode'] for row in entries}) == case_count,
         'index_cases', 'Duplicate episode in private trajectory index')
    return entries


def reference_records(document):
    """Select active source records only after validating declared source membership."""
    need(isinstance(document, dict) and isinstance(document.get('episodes'), list)
         and all(isinstance(row, dict) and episode_identifier(row.get('episode'))
                 for row in document['episodes']), 'index_cases', 'Invalid source episode index')
    records = document['episodes']
    need(len({row['episode'] for row in records}) == len(records),
         'index_cases', 'Duplicate episode in source index')
    if 'case_count' in document:
        need(type(document['case_count']) is int and document['case_count'] == len(records),
             'index_cases', 'Source case count does not match its episodes')
    active = [row for row in records if row.get('split', 'active') == 'active']
    counts = document.get('counts')
    if counts is not None:
        need(isinstance(counts, dict), 'index_cases', 'Invalid source split counts')
        if 'active' in counts:
            need(type(counts['active']) is int and counts['active'] == len(active),
                 'index_cases', 'Source active count does not match its episodes')
    return validate_episode_entries(active, len(active))


def package_relative_path(value):
    need(isinstance(value, str) and value and '\x00' not in value and '\\' not in value,
         'package_path', 'Private package path must be a relative file path')
    relative = Path(value)
    need(not relative.is_absolute() and '..' not in relative.parts and relative.parts
         and value not in ('.', ''), 'package_path', 'Private package path must be relative to index')
    return relative


def validate_index(index):
    need(isinstance(index, dict) and index.get('schema') == INDEX_SCHEMA,
         'index_cases', 'Wrong private trajectory index schema')
    entries = validate_episode_entries(index.get('episodes'), index.get('case_count'))
    need(sha256_identifier(index.get('source_index_sha256')),
         'source_index_hash', 'Explicit SHA-256 binding to source index is required')
    for row in entries:
        package_relative_path(row.get('file'))
        need(sha256_identifier(row.get('sha256')) and type(row.get('bytes')) is int and row['bytes'] > 0,
             'package_hash', 'Private package hash and positive byte count are required')
    return entries


def load_case(index_path, index_sha256, episode):
    """Load only from an explicitly pinned portable 1-to-80-case private index."""
    path = Path(index_path).resolve()
    need(sha256_identifier(index_sha256), 'index_hash', 'Explicit SHA-256 of private index is required')
    content = path.read_bytes()
    need(digest(content) == index_sha256, 'index_hash', 'Private trajectory index hash mismatch')
    try:
        index = json.loads(content)
    except (ValueError, UnicodeError) as exc:
        raise TrajectoryError('index_format', 'Unreadable private trajectory index') from exc
    entries = validate_index(index)
    matches = [r for r in entries if r['episode'] == episode]
    need(len(matches) == 1, 'case_unavailable', 'No exact private trajectory for this episode')
    row = matches[0]; relative = package_relative_path(row['file'])
    package = (path.parent / relative).resolve()
    need(package.is_relative_to(path.parent), 'package_path', 'Private package escapes index directory')
    payload = package.read_bytes()
    need(len(payload) == row['bytes'], 'package_hash', 'Private package size mismatch')
    return decode_package(payload, row['sha256'], episode)
