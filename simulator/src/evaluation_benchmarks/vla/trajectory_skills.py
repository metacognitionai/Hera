"""Assisted execution of exact contiguous ranges of one pinned native case stream."""
import math
from .verified_trajectory import ARM, JOINTS, PROTOCOL, STATES, MotorRow, TrajectoryError, identifier, load_case
from .object_skills import wrapped, yaw

SKILL = 'object_skill'
BLOCKED_RAW = {'grasp','release','place_in_container','deliver','handover',SKILL}
MAX_LOCAL_APPROACH_M = 1.25
MAX_OBJECT_ENTRY_ERROR_M = .06
MAX_ALIGN_SECONDS = 30.
BASE_ENTRY_TOLERANCE_M = .008
YAW_ENTRY_TOLERANCE_RAD = .015
JOINT_ENTRY_TOLERANCE_RAD = .02


def request_key(cmd):
    op, oid, dest, state = (cmd.get(k) for k in ('operation','object_id','destination_id','state'))
    expected = {'type','operation','object_id'} | ({'destination_id'} if op=='place' else set()) | ({'state'} if op=='operate' else set())
    if (set(cmd)!=expected or cmd.get('type')!=SKILL or op not in ('pick','place','operate')
            or not identifier(oid) or (op=='place' and not identifier(dest))
            or (op=='operate' and state not in STATES)):
        raise TrajectoryError('invalid_arguments','Expected an exact named manipulation subinstruction')
    return op,oid,dest,state


class VerifiedTrajectoryExecutor:
    def __init__(self, trajectory, *, index_sha256):
        self.trajectory = trajectory; self.index_sha256 = index_sha256
        self.key = None; self.status = 'rejected'; self.phase = 'idle'; self.reason = None; self.error_code = None
        self.visible_frame = None; self.visible_cameras = set(); self.visible_destinations = set(); self.last_audit = None
        self.diagnostic_started=False;self.diagnostic_disabled=False;self.diagnostic_cursor=0
        self.uncertain = False
        self.paused = None
        self.last_physics_steps = 0
        self.operation = None; self.index = 0; self.effect_applied = False; self.align_ticks = 0; self.issued = None

    @classmethod
    def from_index(cls, path, sha256, episode):
        return cls(load_case(path,sha256,episode),index_sha256=sha256)

    def _visible(self, ctx, cameras):
        from .trajectory_visibility import visible_destinations
        return visible_destinations(ctx,self.trajectory.operations,cameras,MAX_LOCAL_APPROACH_M)

    def observe_targets(self, ctx, cameras):
        self.visible_cameras=set(cameras);self.visible_destinations=self._visible(ctx,self.visible_cameras);self.visible_frame=ctx.step
        return [{'destination_id':name,'operation':'place'} for name in sorted(self.visible_destinations)]

    def _live_state(self, ctx, adapter):
        position,theta=ctx.runtime.world.robot_pose()
        return dict(position=tuple(position),theta=theta,joints=dict(adapter.measured(ctx)),
                    held=ctx.grasp.held_object_id,controller=ctx.robot.gripper_control_state(),
                    object_position=ctx.runtime.world.object_position(self.operation.object_id) if self.operation else None)

    def cancel(self, ctx=None, adapter=None):
        # A direct control row suspends, rather than rewinds, the exact selected range.
        if self.status=='running' and self.key is not None and ctx is not None and adapter is not None:
            self.paused=dict(key=self.key,phase=self.phase,state=self._live_state(ctx,adapter))
        self.key=None;self.status='rejected';self.phase='cancelled';self.error_code='trajectory_cancelled'
        self.reason='trajectory suspended by direct control; resume requires unchanged measured state'

    def _resume(self, ctx, adapter, key):
        old=self.paused['state'];new=self._live_state(ctx,adapter)
        same=(new['held']==old['held'] and math.dist(new['position'],old['position'])<=BASE_ENTRY_TOLERANCE_M
              and abs(wrapped(new['theta']-old['theta']))<=YAW_ENTRY_TOLERANCE_RAD
              and all(j in new['joints'] and j in old['joints'] and math.isfinite(new['joints'][j])
                      and abs(new['joints'][j]-old['joints'][j])<=JOINT_ENTRY_TOLERANCE_RAD for j in JOINTS))
        if old['object_position'] is not None:
            same=bool(same and new['object_position'] is not None
                      and math.dist(new['object_position'],old['object_position'])<=MAX_OBJECT_ENTRY_ERROR_M)
        current_control=getattr(ctx.robot,'gripper_control_state',lambda:None)()
        same=bool(same and current_control is not None and self._controller_matches(old['controller'],current_control))
        self.key=key
        if not same:
            self._reject('resume_state_incompatible','partial trajectory cannot resume after incompatible intervening motion')
            return
        self.status='running';self.phase=self.paused['phase'];self.reason=None;self.error_code=None;self.paused=None

    def _reject(self, code, reason):
        self.status='rejected';self.error_code=code;self.reason=reason

    def _compatible(self, ctx, op):
        world=ctx.runtime.world;position,_=world.robot_pose()
        if not all(math.isfinite(x) for x in position[:2]) or math.dist(position[:2],op.entry_base[:2])>MAX_LOCAL_APPROACH_M:
            return False
        if ctx.grasp.held_object_id!=op.entry_held_object:
            return False
        if op.operation=='pick':
            current=world.object_position(op.object_id)
            if current is None or not all(math.isfinite(v) for v in current) or math.dist(current,op.object_start)>MAX_OBJECT_ENTRY_ERROR_M:
                return False
        return True

    def _start(self, ctx, key):
        self.paused=None
        self.key=key;self.status='running';self.phase='admit';self.reason=None;self.error_code=None
        self.operation=None;self.index=0;self.align_ticks=0;self.effect_applied=False;self.open_ticks=0;self.max_open_ticks=0
        op,oid,dest,state=key;world=ctx.runtime.world
        visible={str(o.get('object_id',o.get('id'))) for o in world.known_objects()}
        if op in ('pick','operate') and oid not in visible:
            return self._reject('target_unavailable','target unavailable in public recognition')
        if op=='pick':
            obj=ctx.registry.get(oid)
            if obj is None or not obj.pickable or ctx.grasp.held_object_id is not None:
                return self._reject('entry_hold_mismatch','pick needs a recognized pickable object and an empty hand')
        elif op=='place':
            if ctx.grasp.held_object_id!=oid or not ctx.grasp.joint_attached(oid):
                return self._reject('entry_hold_mismatch','requested object is not attached')
            if self.visible_frame!=ctx.step or dest not in self.visible_destinations or dest not in self._visible(ctx,self.visible_cameras):
                return self._reject('destination_unavailable','placement destination unavailable in current camera')
        exact=[candidate for candidate in self.trajectory.operations if candidate.key==key]
        compatible=[candidate for candidate in exact if self._compatible(ctx,candidate)]
        if not compatible:
            return self._reject('entry_incompatible','no exact source operation is compatible with the current local state')
        if len(compatible)!=1:
            return self._reject('entry_ambiguous','multiple exact source ranges match; no nearest-range fallback is permitted')
        self.operation=compatible[0];self.index=self.operation.start;self.phase='align'
        if op=='operate' and world.appliance_state(oid)==state:
            return self._reject('already_in_requested_state','appliance is already in requested state')

    @staticmethod
    def _controller_matches(expected,current):
        if current.get('mode')!=expected.get('mode'):return False
        keys={'bounded_closing_effort':('commanded_per_finger_force_n','applied_joint_effort_n'),
              'implicit_spring_preload':('commanded_preload_n','ramped_preload_n')}.get(expected.get('mode'),())
        return all(type(current.get(k)) in (int,float) and math.isfinite(current[k])
                   and type(expected.get(k)) in (int,float) and abs(current[k]-expected[k])<=.2 for k in keys)

    def prepare_native_action(self, ctx, row):
        """Called only by the private DemoContext tick branch, before its unchanged physics/hooks."""
        if self.status!='running' or self.issued is None or self.trajectory.rows[self.issued] is not row:
            raise RuntimeError('Private motor row is not the admitted current trajectory cursor')
        action=row.native_action()
        limits=ctx.robot.joint_limits()
        if any(name not in limits or not limits[name][0]<=value<=limits[name][1]
               for name,value in action['joint_targets'].items()):
            raise TrajectoryError('source_control_bounds','Source motor target exceeds the bound runtime limits')
        if row.gripper_mode=='position':
            ctx.robot.command_gripper(2*row.gripper_value)
            ctx.robot.command_verified_finger_targets(row.finger_drive_targets)
        elif row.gripper_mode=='force':ctx.robot.command_gripper_force(row.gripper_value,match_closed_drive=row.match_closed_drive)
        else:ctx.robot.command_gripper_preload(row.gripper_value)
        return action

    def _align(self, ctx, adapter):
        op=self.operation;world=ctx.runtime.world;position,theta=world.robot_pose()
        dx,dy=op.entry_base[0]-position[0],op.entry_base[1]-position[1];angle=wrapped(yaw(op.entry_base[3:])-theta)
        measured=adapter.measured(ctx)
        if not all(j in measured and math.isfinite(measured[j]) for j in JOINTS):
            self._reject('entry_measurement_invalid','entry alignment needs finite measured joints');return {}
        self.align_ticks+=1
        if self.align_ticks*ctx.dt>MAX_ALIGN_SECONDS:
            self._reject('entry_alignment_timeout','bounded physical entry alignment did not converge');return {}
        close=math.hypot(dx,dy)<=BASE_ENTRY_TOLERANCE_M and abs(angle)<=YAW_ENTRY_TOLERANCE_RAD
        qclose=max(abs(measured[j]-q) for j,q in zip(JOINTS,op.entry_joints))<=JOINT_ENTRY_TOLERANCE_RAD
        if close and qclose:
            # Admission is rechecked after real motion; no source object pose is ever injected.
            if not self._compatible(ctx,op):
                self._reject('entry_changed','object or hold state changed during entry alignment');return {}
            control=getattr(ctx.robot,'gripper_control_state',lambda:None)()
            if control is None or not self._controller_matches(dict(op.entry_gripper_control),control):
                self._reject('entry_controller_incompatible','native finger mode or effort ramp differs from recorded entry');return {}
            self.phase='execute';return self._next_source_row(ctx,adapter)
        c,s=math.cos(theta),math.sin(theta);gain=min(1.35,.22/max(math.hypot(dx,dy),.001))
        return {'base':[gain*(c*dx+s*dy),gain*(-s*dx+c*dy),max(-.55,min(.55,1.5*angle))],
                'joints':dict(zip(JOINTS,op.entry_joints))}

    def _effect(self, ctx):
        op=self.operation;oid=op.object_id
        if op.operation=='pick':
            result=ctx.grasp.magic_grasp(oid);ok=result.ok and ctx.grasp.joint_attached(oid)
        elif op.operation=='place':
            current=ctx.runtime.world.object_position(oid)
            if current is None or not ctx.grasp.joint_attached(oid) or math.dist(current[:2],op.object_end[:2])>.20:
                self._reject('release_range','object is outside source release neighborhood');return
            result=ctx.grasp.magic_release(tag='verified_trajectory_place');ok=result.ok and ctx.grasp.held_object_id is None
        else:return
        if not ok:self._reject('assisted_effect_refused','range-gated assisted attachment or release refused')
        else:self.effect_applied=True

    def _next_source_row(self, ctx, adapter):
        op=self.operation
        if self.index>=op.stop:return {}
        row=self.trajectory.rows[self.index];self.issued=self.index;self.index+=1
        return row

    def _command(self, ctx, adapter):
        self.issued=None
        if self.status!='running':return {}
        if self.phase=='align':return self._align(ctx,adapter)
        return self._next_source_row(ctx,adapter)

    def after_native_physics(self, ctx, row):
        # Runs after contact observation, before scheduler/runtime/witness post-tick capture.
        if self.status=='running' and self.operation is not None and self.issued==self.operation.effect:
            self._effect(ctx)

    def _after_tick(self, ctx):
        if self.status!='running' or self.issued is None:return
        op=self.operation
        if self.status!='running':return
        if op.operation=='operate':
            self.open_ticks=self.open_ticks+1 if ctx.runtime.world.appliance_state(op.object_id)==op.state else 0
            self.max_open_ticks=max(self.max_open_ticks,self.open_ticks)
        if self.index<op.stop:return
        if op.operation=='pick':ok=self.effect_applied and ctx.grasp.joint_attached(op.object_id)
        elif op.operation=='place':
            current=ctx.runtime.world.object_position(op.object_id)
            ok=(self.effect_applied and ctx.grasp.held_object_id is None and ctx.runtime.world.object_released(op.object_id)
                and current is not None and math.dist(current[:2],op.object_end[:2])<.16 and abs(current[2]-op.object_end[2])<.18)
        else:ok=self.max_open_ticks>=3
        self.phase='verify'
        if ok:self.status='succeeded'
        else:self._reject('effect_not_observed','requested physical effect was not observed after the exact source range')

    def diagnostic_receipt(self):
        """Private operator evidence; caller must gate it on probe-only config."""
        return dict(trajectory_package_sha256=self.trajectory.sha256,private_index_sha256=self.index_sha256,
                    source_row_next=self.index,source_row_issued=self.issued,
                    source_step=self.operation.source_step if self.operation else None,
                    source_row_start=self.operation.start if self.operation else None,
                    source_row_stop=self.operation.stop if self.operation else None,
                    effect_applied=self.effect_applied,phase=self.phase,status=self.status,
                    uncertain=self.uncertain,prefix_disabled=self.diagnostic_disabled)

    def disable_diagnostic_prefix(self):
        self.diagnostic_disabled=True

    def diagnostic_prefix_step(self, ctx, adapter, substeps, *, starting_at_reset, should_stop=None):
        """Private probe setup: original beginning through first manipulation, at most8ticks."""
        limit=min(o.start for o in self.trajectory.operations)
        self.last_physics_steps=0
        reason=None
        if self.diagnostic_disabled or self.uncertain or (not self.diagnostic_started and not starting_at_reset):
            reason='diagnostic prefix is unavailable after other control or uncertain execution'
        elif ctx.grasp.held_object_id is not None:
            reason='diagnostic prefix requires an empty hand'
        elif not self.diagnostic_started:
            self.diagnostic_started=True;self.diagnostic_cursor=0;self.operation=None
            self.status='running';self.phase='diagnostic_prefix';self.key=('diagnostic_prefix',None,None,None)
        feedback={}
        if reason is None:
            for _ in range(min(int(substeps),8,limit-self.diagnostic_cursor)):
                if should_stop is not None and should_stop():
                    reason='native episode ended';break
                self.issued=self.diagnostic_cursor;self.index=self.issued+1
                row=self.trajectory.rows[self.issued]
                try:
                    if not ctx.tick(assisted_motor_row=row):
                        raise RuntimeError('diagnostic prefix did not confirm native physics')
                except BaseException:
                    self.uncertain=True;self.diagnostic_disabled=True;raise
                self.diagnostic_cursor+=1;self.last_physics_steps+=1
                if hasattr(adapter,'goals'):adapter.goals.update(row.native_action()['joint_targets'])
                if should_stop is not None and should_stop():
                    reason='native episode ended';break
        completed=reason is None and self.diagnostic_cursor==limit
        if reason or completed:
            self.diagnostic_disabled=True;self.key=None;self.status='rejected' if reason else 'succeeded'
        ack=dict(type='diagnostic_trajectory_prefix',ok=reason is None,
                 status='rejected' if reason else 'completed' if completed else 'running',
                 confirmed_native_ticks=self.last_physics_steps,total_prefix_native_ticks=self.diagnostic_cursor,
                 prefix_limit_native_ticks=limit)
        if reason:ack['reason']=reason
        ctx.event_log.log('assisted_diagnostic_prefix',**ack,trajectory_package_sha256=self.trajectory.sha256,
                          private_index_sha256=self.index_sha256,diagnostic_only=True)
        feedback.update(adapter.finish(ctx) or {})
        return ack,feedback

    def step(self, ctx, adapter, cmd, substeps, *, should_stop=None):
        self.disable_diagnostic_prefix()
        try:key=request_key(cmd)
        except TrajectoryError as exc:
            self.cancel();key=tuple(str(cmd.get(k,''))[:160] for k in ('operation','object_id','destination_id','state'))
            self.phase='validate';self._reject(exc.code,str(exc));adapter.reset(ctx)
        else:
            if self.uncertain:
                self._reject('outcome_uncertain','previous native dispatch outcome is unknown; reset required')
            elif self.paused is not None and self.paused['key']==key:
                adapter.reset(ctx);self._resume(ctx,adapter,key)
            elif key!=self.key or self.status!='running':
                adapter.reset(ctx);self._start(ctx,key)
        if self.uncertain:self._reject('outcome_uncertain','previous native dispatch outcome is unknown; reset required')
        feedback={};self.last_physics_steps=0
        for _ in range(substeps):
            if self.status!='running':break
            if should_stop is not None and should_stop():
                self._reject('native_end','native episode ended');break
            action=self._command(ctx,adapter)
            if self.status!='running':break
            if isinstance(action,MotorRow):
                try:
                    advanced=ctx.tick(assisted_motor_row=action)
                except TrajectoryError as exc:
                    self.index-=1;self.issued=None;self._reject(exc.code,str(exc));break
                except BaseException:
                    self.uncertain=True;self._reject('outcome_uncertain','native dispatch did not settle; reset required')
                    ctx.event_log.log('assisted_object_skill_uncertain',trajectory_package_sha256=self.trajectory.sha256,
                        source_row_issued=self.issued,confirmed_native_ticks_this_control=self.last_physics_steps)
                    raise
                # Keep subsequent public/idle commands continuous with the actual submitted targets.
                if hasattr(adapter,'goals'):adapter.goals.update(action.native_action()['joint_targets'])
                feedback={'assisted_native_motor_row':True}
            else:
                parsed=adapter.parse(action,'joint')
                feedback=dict(adapter.begin(ctx,parsed,'joint',ctx.dt) or {})
                try:advanced=ctx.tick(**adapter.tick_kwargs(ctx))
                except BaseException:
                    self.uncertain=True;self._reject('outcome_uncertain','native alignment dispatch did not settle; reset required')
                    raise
            if not advanced:
                self.uncertain=True;self._reject('outcome_uncertain','native dispatch did not confirm a physics step; reset required')
                raise RuntimeError('Assisted trajectory failed to advance physics')
            self.last_physics_steps+=1
            if should_stop is not None and should_stop():
                self._reject('native_end','native episode ended');break
            self._after_tick(ctx)
        feedback.update(adapter.finish(ctx) or {})
        op,oid,dest,state=key
        ack={'type':SKILL,'operation':op,'object_id':oid,'skill_status':self.status,'ok':self.status!='rejected','phase':self.phase}
        if dest:ack['destination_id']=dest
        if state:ack['state']=state
        if self.reason:ack['reason']=self.reason
        if self.error_code:ack['error_code']=self.error_code
        audit_key=(key,self.phase,self.status,self.effect_applied,self.index,self.align_ticks)
        if self.last_audit!=audit_key:
            self.last_audit=audit_key;selected=self.operation
            private=dict(ack,holding_basis='usd_fixed_joint',trajectory_package_sha256=self.trajectory.sha256,
                clip_sha256=self.trajectory.sha256,private_index_sha256=self.index_sha256,
                source_trace_sha256=self.trajectory.source_trace_sha256,source_revision=self.trajectory.source_revision,
                source_operation=selected.source_step if selected else None,
                source_row_start=selected.start if selected else None,source_row_stop=selected.stop if selected else None,
                source_rows_issued=self.index-selected.start if selected else 0,
                entry_alignment_native_ticks=self.align_ticks,confirmed_native_ticks_this_control=self.last_physics_steps,
                attachment_observed=ctx.grasp.joint_attached(oid),current_runtime_preverified=False)
            ctx.event_log.log('assisted_object_skill',**private)
            case_log=getattr(ctx.runtime,'case_log',None)
            if case_log is not None:case_log.log('assisted_object_skill',**private)
        return ack,feedback
