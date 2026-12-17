"""Explicit assisted attachment, isolated from the native contact baseline."""
from .grasp import GraspResult
from .legacy_joint_grasp import GraspManager as HistoricalGrasp


class AssistedGrasp(HistoricalGrasp):
    """Keep the legacy fixed joint and the independent native finger sensor distinct."""

    def __init__(self, ctx, contacts, contact_paths, tool_offset):
        self.native_contacts = contacts
        super().__init__(ctx.stage, ctx.registry, eef_body_path=ctx.eef_body_path,
                         eef_offset=tool_offset, carry_offset=tool_offset,
                         proximity_threshold=ctx.args.threshold, reach_mode='sphere',
                         reach_metric=ctx.args.reach_metric, rigid_body_lookup=ctx.handles,
                         joint_path=f'/World/env_{ctx.task.env_id}/hera_assisted_grasp_joint',
                         event_log=ctx.event_log, robot_prim_path=ctx.robot_prim_path,
                         eef_contact_prims=contact_paths, keep_colliders=True, snap_to_carry=False)

    def idle_contact_targets(self):
        # The native fingers still sense and contact objects before selection.
        # Filter only the robot/selected object pair for the duration of its joint.
        return []

    def joint_attached(self, oid):
        if not oid or self.held_object_id != oid:
            return False
        from pxr import UsdPhysics
        prim = self._stage.GetPrimAtPath(self.joint_path)
        obj = self.registry.get(oid)
        if not prim or obj is None or not prim.IsA(UsdPhysics.FixedJoint):
            return False
        joint = UsdPhysics.Joint(prim)
        targets = ([str(p) for p in joint.GetBody0Rel().GetTargets()],
                   [str(p) for p in joint.GetBody1Rel().GetTargets()])
        return targets == ([self.eef_body_path], [obj.anchor_path()])

    def update(self):
        self.native_contacts.update()
        return super().update()

    def get_state(self):
        info = super().get_state()
        observed = self.native_contacts.get_state()
        attached = self.joint_attached(self.held_object_id)
        present = bool(self._stage.GetPrimAtPath(self.joint_path))
        consistent = attached if self.held_object_id else not present
        info.update(interaction_mode='assisted_fixed_joint', holding_basis='usd_fixed_joint',
                    assisted_attachment=attached, assisted_joint_present=present,
                    observation_valid=observed['observation_valid'] and consistent,
                    observation_frame=observed['observation_frame'],
                    bilateral_contact_ids=observed['bilateral_contact_ids'],
                    unobservable_contact_ids=observed['unobservable_contact_ids'])
        return info

    def reset(self):
        if self.held_object_id:
            self.magic_release(tag='reset')
        self.native_contacts.reset()

    def grasp(self, *args, **kwargs):
        return GraspResult(False, 'use the explicit object skill', status='rejected')

    def release(self, *, tag='intentional', **unused):
        # Runtime teardown and authored story actions may release the active hold.
        result = self.magic_release(tag=tag)
        return GraspResult(result.ok, result.reason, result.object_id, status='released' if result.ok else 'rejected')


def observed_attachment(grasp, state, oid):
    # Never infer assisted ownership merely from a command, sensor flag or object ID.
    return (isinstance(grasp, AssistedGrasp) and oid is not None
            and state.get('interaction_mode') == 'assisted_fixed_joint'
            and state.get('held_object_id') == oid and state.get('assisted_attachment') is True
            and grasp.joint_attached(oid))
