"""Local, interruptible manipulation skills for the explicit assisted M14 condition.

The planner requests an operation on an observed object. Each RPC advances exactly
one ordinary control interval. Operation clips contain only private motor commands
from independent verified interaction segments. They contain no storyline or route.
"""
import gzip
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from ..core.assets import REPO_ROOT

EPISODE = 'M14_blue_mug@kujiale_0056'
PROTOCOL = 'hera.assisted-object-skills/v1'
SKILL = 'object_skill'
MAX_LOCAL_APPROACH_M = 1.25
MAX_ALIGN_SECONDS = 24.0
MAX_PICK_CALIBRATION_DISTANCE_M = 0.22
BLOCKED_RAW = {'grasp', 'release', 'place_in_container', 'deliver', 'handover', SKILL}
ARM = tuple(f'panda_joint{i}' for i in range(1, 8))
STOW = [0.0, -0.3, 0.0, -2.6, 0.0, 2.3, 0.785398]
CLIP_SHA = '560ae7de0e18ea091e741d27d54cd45c458b36589c6abbe187074422d7eb75fd'


@lru_cache(maxsize=1)
def local_clips():
    content = (Path(REPO_ROOT) / 'config/assisted_object_skills/m14_0056.json.gz').read_bytes()
    if hashlib.sha256(content).hexdigest() != CLIP_SHA:
        raise ValueError('Assisted local control clips differ from the verified release')
    data = json.loads(gzip.decompress(content))
    if data['episode'] != EPISODE or data['physics_hz'] != 120 or tuple(data['joints']) != ARM:
        raise ValueError('Unexpected assisted local control format')
    return data['clips']


def identifier(value):
    return isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 _:.-]{0,159}', value) is not None


def request_key(cmd):
    op, oid, dest = cmd.get('operation'), cmd.get('object_id'), cmd.get('destination_id')
    allowed = {'type', 'operation', 'object_id'} | ({'destination_id'} if op == 'place' else set())
    if (cmd.get('type') != SKILL or set(cmd) != allowed or op not in ('pick', 'place', 'operate')
            or not identifier(oid) or (op == 'place' and not identifier(dest))):
        raise ValueError('Expected a named pick, place or operate request')
    return op, oid, dest


def wrapped(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw(q):
    w, x, y, z = q
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


class ObjectSkillExecutor:
    def __init__(self, clips=None):
        self.clips = local_clips() if clips is None else clips
        self.place_clips = [c for c in self.clips if c['operation']=='place']
        self.visible_destinations = set()
        self.visible_cameras = set()
        self.visible_frame = None
        self.key = None
        self.last_audit = None
        self.status = 'rejected'
        self.phase = 'idle'

    def _visible_supports(self, ctx, cameras):
        from .visible_receptacles import visible_supports
        return visible_supports(ctx, self.place_clips, cameras, MAX_LOCAL_APPROACH_M)

    def observe_targets(self, ctx, cameras):
        self.visible_cameras = set(cameras)
        self.visible_destinations = self._visible_supports(ctx, self.visible_cameras)
        self.visible_frame = ctx.step
        return [{'destination_id':name,'operation':'place'} for name in sorted(self.visible_destinations)]

    def cancel(self):
        self.key = None

    def _reject(self, reason):
        self.status, self.reason = 'rejected', reason

    def _start(self, ctx, key):
        op, oid, dest = key
        self.key, self.status, self.phase, self.reason = key, 'running', 'align', None
        self.index = self.align_ticks = self.open_ticks = self.max_open_ticks = 0
        self.effect_applied = False
        world = ctx.runtime.world
        visible = {str(o.get('object_id', o.get('id'))) for o in world.known_objects()}
        if op in ('pick', 'operate') and oid not in visible:
            return self._reject('target unavailable')
        if op == 'place' and (ctx.grasp.held_object_id != oid or not ctx.grasp.joint_attached(oid)):
            return self._reject('requested object is not attached')
        if op == 'pick' and ctx.grasp.held_object_id:
            return self._reject('hand is occupied')
        if op == 'place':
            target_name = dest.lower().replace(' ', '_')
            # Admission and observation share the positive, first-hit geometry check.
            # A guessed name cannot distinguish unobserved targets from absent ones.
            if (self.visible_frame != ctx.step or target_name not in self.visible_destinations
                    or target_name not in self._visible_supports(ctx, self.visible_cameras)):
                return self._reject('placement destination unavailable')
        choices = [c for c in self.clips if c['operation'] == op]
        if op == 'pick':
            obj = ctx.registry.get(oid)
            if obj is None or not obj.pickable or obj.semantic_class != 'mug':
                return self._reject('target unavailable')
            pos = world.object_position(oid)
            if pos is None or not all(math.isfinite(v) for v in pos):
                return self._reject('target unavailable')
            choices = sorted(choices, key=lambda c: math.dist(pos, c['object_start']))
            if not choices or math.dist(pos, choices[0]['object_start']) > MAX_PICK_CALIBRATION_DISTANCE_M:
                return self._reject('no local grasp approach')
        else:
            target_name = dest.lower().replace(' ', '_') if op == 'place' else oid
            choices = [c for c in choices if c['target'] == target_name]
        if not choices:
            return self._reject('no local interaction approach')
        self.clip = choices[0]
        base_xyz, _ = world.robot_pose()
        if math.dist(base_xyz[:2], self.clip['entry_base'][:2]) > MAX_LOCAL_APPROACH_M:
            return self._reject('move closer to the interaction')
        if op == 'operate' and world.appliance_state(oid) == 'open':
            return self._reject('appliance is already operated')

    def _align(self, ctx, adapter):
        target = self.clip['entry_base']
        pos, theta = ctx.runtime.world.robot_pose()
        dx, dy = target[0]-pos[0], target[1]-pos[1]
        da = wrapped(yaw(target[3:])-theta)
        close = math.hypot(dx, dy) <= 0.008 and abs(da) <= 0.015
        self.align_ticks += 1
        if self.align_ticks * ctx.dt > MAX_ALIGN_SECONDS:
            self._reject('local approach obstructed')
            return {}
        c, s = math.cos(theta), math.sin(theta)
        gain = min(1.35, 0.22 / max(math.hypot(dx, dy), 0.001))
        motion = [gain*(c*dx+s*dy), gain*(-s*dx+c*dy), max(-0.55,min(0.55,1.5*da))]
        first_q = self.clip['rows'][0][1]
        goal = first_q if close else STOW if self.key[0] != 'place' else first_q
        if close and max(abs(adapter.measured(ctx)[j]-v) for j,v in zip(ARM, first_q)) < 0.09:
            self.phase = 'execute'
        return {'base': motion, 'joints': dict(zip(ARM, goal))}

    def _effect(self, ctx):
        op, oid, dest = self.key
        if op == 'pick':
            # Legacy manager rechecks object pickability, current finger distance and
            # scenario access before creating a fixed joint at the present relative pose.
            result = ctx.grasp.magic_grasp(oid)
            ok = result.ok and ctx.grasp.joint_attached(oid)
        elif op == 'place':
            pos = ctx.runtime.world.object_position(oid)
            goal = self.clip['object_end']
            if not ctx.grasp.joint_attached(oid) or math.dist(pos[:2], goal[:2]) > 0.20:
                return self._reject('object out of placement range')
            result = ctx.grasp.magic_release(tag='object_skill_place')
            ok = result.ok and ctx.grasp.held_object_id is None
        else:
            # The press is a measured native drive path. Never write the appliance
            # state, a workflow flag, a story event or a score to implement operate.
            return
        if not ok:
            return self._reject('physical interaction was refused')
        self.effect_applied = True

    def _command(self, ctx, adapter):
        if self.status != 'running':
            return {}
        if self.phase == 'align':
            return self._align(ctx, adapter)
        if self.index == self.clip['effect_tick']:
            self._effect(ctx)
        if self.status != 'running':
            return {}
        base, arm, per_finger = self.clip['rows'][self.index]
        self.index += 1
        return {'base':base, 'joints':dict(zip(ARM, arm)), 'gripper':adapter.gripper_opening(per_finger)}

    def _after_tick(self, ctx):
        if self.status != 'running' or self.phase != 'execute':
            return
        op, oid, dest = self.key
        world = ctx.runtime.world
        if op == 'operate':
            self.open_ticks = self.open_ticks + 1 if world.appliance_state(oid) == 'open' else 0
            self.max_open_ticks = max(self.open_ticks, self.max_open_ticks)
        if self.index < len(self.clip['rows']):
            return
        if op == 'pick':
            ok = self.effect_applied and ctx.grasp.joint_attached(oid)
        elif op == 'place':
            pos, goal = world.object_position(oid), self.clip['object_end']
            ok = (self.effect_applied and ctx.grasp.held_object_id is None and world.object_released(oid)
                  and math.dist(pos[:2], goal[:2]) < 0.16 and abs(pos[2]-goal[2]) < 0.18)
        else:
            ok = self.max_open_ticks >= 3
        self.status, self.phase = 'succeeded' if ok else 'rejected', 'verify'
        if not ok:
            self.reason = 'requested effect was not observed'

    def step(self, ctx, adapter, cmd, substeps):
        try:
            key = request_key(cmd)
        except ValueError:
            self.cancel()
            key = tuple(str(cmd.get(k, ''))[:160] for k in ('operation', 'object_id', 'destination_id'))
            self.phase = 'validate'
            self._reject('invalid object skill arguments')
            adapter.reset(ctx)
        else:
            if key != self.key or self.status != 'running':
                adapter.reset(ctx)
                self._start(ctx, key)
        op, oid, dest = key
        feedback = {}
        for _ in range(substeps):
            action = self._command(ctx, adapter)
            parsed = adapter.parse(action, 'joint')
            feedback = dict(adapter.begin(ctx, parsed, 'joint', ctx.dt) or {})
            if not ctx.tick(**adapter.tick_kwargs(ctx)):
                raise RuntimeError('Assisted object controller failed to advance physics')
            self._after_tick(ctx)
        feedback.update(adapter.finish(ctx) or {})
        ack = {'type': SKILL, 'operation': op, 'object_id': oid, 'skill_status':self.status,
               'ok':self.status != 'rejected', 'phase':self.phase}
        if dest:
            ack['destination_id'] = dest
        if self.reason:
            ack['reason'] = self.reason
        # Public command receipt goes via the normal channel. The small private
        # audit links observed effects and the exact clip to the scorable case log.
        audit_key = (key, self.phase, self.status, getattr(self, 'effect_applied', False))
        if self.last_audit != audit_key:
            self.last_audit = audit_key
            private = dict(ack, holding_basis='usd_fixed_joint', clip_sha256=CLIP_SHA,
                           clip_ticks_issued=getattr(self, 'index', 0),
                           attachment_observed=ctx.grasp.joint_attached(oid),
                           appliance_open_ticks=getattr(self, 'max_open_ticks', 0))
            ctx.event_log.log('assisted_object_skill', **private)
            case_log = getattr(ctx.runtime, 'case_log', None)
            if case_log is not None:
                case_log.log('assisted_object_skill', **private)
        return ack, feedback
