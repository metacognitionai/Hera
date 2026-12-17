"""Check the complete source scene before an apartment can host a physical rollout."""
from pathlib import Path


def inspect_apartment(scene):
    from pxr import Usd, UsdPhysics

    stage=Usd.Stage.Open(str(scene))
    if not stage or not stage.GetDefaultPrim():
        raise ValueError(f'Missing apartment root in {scene}')
    errors=stage.GetCompositionErrors()
    if errors:
        raise ValueError(f'{scene}: {len(errors)} USD composition errors; first: {errors[0]}')
    architecture=stage.GetDefaultPrim().GetChild('Meshes')
    if not architecture:
        raise ValueError(f'{scene}: apartment geometry is missing')
    count=sum(1 for prim in Usd.PrimRange(architecture,Usd.TraverseInstanceProxies())
              if prim.HasAPI(UsdPhysics.CollisionAPI)
              and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False)
    if count==0:
        raise ValueError(f'{scene}: the apartment contains no active collision shapes')
    return {'scene':str(Path(scene)),'active_architecture_colliders':count,
            'composed_layers':sum(not layer.anonymous for layer in stage.GetUsedLayers())}
