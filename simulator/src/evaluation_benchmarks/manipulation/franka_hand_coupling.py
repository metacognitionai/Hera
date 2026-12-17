"""Native position coupling of the original opposed, single-axis Panda finger joints.

The kinematics URDF specifies q_right=q_left. PhysX's native joint relation is
q_target + gearing*q_reference + offset=0. Coupling is internal to the robot;
it has no mechanism for binding objects or scoring a grasp.
"""
import math


def configure_source_hand(stage, root, version):
    from pxr import Gf,PhysxSchema,Usd,UsdPhysics
    if version not in ('source_independent_v1','panda_native_mimic_v1'):
        raise ValueError('Unknown finger kinematics version')
    names=['panda_finger_joint1','panda_finger_joint2'];bodies=['panda_leftfinger','panda_rightfinger']
    joints=[];parent_axes=[];parent_origins=[]
    for name,body in zip(names,bodies):
        found=[p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.GetName()==name]
        if len(found)!=1 or not found[0].IsA(UsdPhysics.PrismaticJoint):raise ValueError('Missing original single-axis finger joint')
        j=UsdPhysics.PrismaticJoint(found[0]);path=str(j.GetPath())
        if ([str(p) for p in j.GetBody0Rel().GetTargets()]!=[root+'/panda_hand'] or
            [str(p) for p in j.GetBody1Rel().GetTargets()]!=[root+'/'+body] or
            not math.isclose(float(j.GetLowerLimitAttr().Get()),0.,abs_tol=1e-8) or
            not math.isclose(float(j.GetUpperLimitAttr().Get()),.040,abs_tol=1e-7)):
            raise ValueError('Unexpected finger bodies or prismatic travel')
        if any('mimic' in token.lower() for token in found[0].GetAppliedSchemas()):raise ValueError('Cannot replace existing hardware coupling')
        axis=str(j.GetAxisAttr().Get())
        if axis not in ('X','Y','Z'):raise ValueError('Missing original prismatic axis')
        basis=[0.,0.,0.];basis['XYZ'.index(axis)]=1.
        world_in_parent=j.GetLocalRot0Attr().Get().GetNormalized().Transform(Gf.Vec3f(*basis))
        vector=list(map(float,world_in_parent));side=len(joints)
        if max(abs(a-b) for a,b in zip(vector,(0.,1. if side==0 else -1.,0.)))>1e-5:
            raise ValueError('Unexpected source finger axis in palm frame')
        parent_axes.append(vector);parent_origins.append(list(map(float,j.GetLocalPos0Attr().Get())))
        joints.append(j)
    if max(abs(a-b) for a,b in zip(*parent_origins))>1e-6:
        raise ValueError('Original jaws do not share a palm origin')
    schemas=lambda:[list(j.GetPrim().GetAppliedSchemas()) for j in joints]
    report=dict(profile=version,original_joint_paths=[str(j.GetPath()) for j in joints],
                before_schemas=schemas(),position_relation=None,parent_axes=parent_axes,parent_origins_m=parent_origins)
    if version=='panda_native_mimic_v1':
        with Usd.EditContext(stage,stage.GetSessionLayer()):
            # Single-DOF prismatic axis is determined by the source joint. The
            # rotX instance is the installed 110.1.13 native single-DOF convention.
            m=PhysxSchema.PhysxMimicJointAPI.Apply(joints[1].GetPrim(),UsdPhysics.Tokens.rotX)
            if not m:raise ValueError('Installed native mimic schema unavailable')
            m.CreateReferenceJointRel().SetTargets([joints[0].GetPath()])
            m.CreateGearingAttr().Set(-1.);m.CreateOffsetAttr().Set(0.)
            if (m.GetReferenceJointRel().GetTargets()!=[joints[0].GetPath()] or
                    m.GetGearingAttr().Get()!=-1. or m.GetOffsetAttr().Get()!=0.):
                raise ValueError('Native hand schema did not resolve to the intended opposite finger')
            report['position_relation']='q_right - q_left = 0'
    report['after_schemas']=schemas()
    return report
