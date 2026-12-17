"""Register policy RGB-D to one reset/step state; retain privileged calibration only on the server."""
from __future__ import annotations
from hashlib import sha256
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
from .camera_capture_alignment import synchronized_capture, PHYSICAL_CAMERA_SYNC as PROFILE
from .camera_evidence import frame_calibration

RENDERS_PER_BATCH = 3
ROLES = ('head_rgbd', 'gripper_rgbd')


def _json(value):
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def image_sha(value):
    a=np.ascontiguousarray(value)
    return sha256(memoryview(a)).hexdigest()


def read_policy_frame(env, *, reset, pose_reader=None):
    from ..scenario.perception import CameraModel
    ctx, cfg = env.ctx, env.config
    root=Path(env.log_file).with_suffix('.camera-alignment')/f'reset-{env._reset_count:03d}'
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/'attempts.jsonl'
    camera_paths={k:ctx.robot.sensors[k].path for k in cfg.cameras}
    def current_pose(k):
        if pose_reader is not None:return pose_reader(k)
        return CameraModel(prim_path=camera_paths[k],stage=ctx.stage).pose()
    def clock():return int(ctx.step),int(env.backend.native_physics_clock(ctx))
    clock_before=clock()
    # Magic/story mutations can occur after the final physics step. Camera
    # matrices alone cannot prove those object transforms reached the renderer.
    # Native backends publish and verify them without consuming another tick.
    state_sync = None
    sync = getattr(env.backend, 'synchronize_render_state', None)
    sync_started = time.perf_counter()
    if callable(sync):
        try:
            state_sync = sync(ctx)
            if not isinstance(state_sync, dict) or state_sync.get('verified') is not True:
                raise RuntimeError('native render state was not verified')
            if clock() != clock_before:
                raise RuntimeError('physics advanced during native render state synchronization')
        except Exception as exc:
            failure = getattr(exc, 'receipt', {'error': str(exc)})
            with (root/'state-sync-failures.jsonl').open('a') as f:
                f.write(json.dumps({'reset_index': env._reset_count,
                                    'clock': clock_before, 'state_sync': failure},
                                   default=_json, allow_nan=False)+'\n')
            raise
        finally:
            timing = getattr(env, '_runtime_timing', None)
            if isinstance(timing, dict):
                timing['native_render_state_sync_ms'] = (time.perf_counter()-sync_started)*1000
    state_verifications = []
    def verify_state():
        if state_sync is None:
            return
        verify = getattr(env.backend, 'verify_render_state', None)
        try:
            if not callable(verify):
                raise RuntimeError('native backend has no post-render state verifier')
            check = verify(ctx, state_sync)
            if not isinstance(check, dict) or check.get('verified') is not True:
                raise RuntimeError('post-render native state was not verified')
            state_verifications.append(check)
        except Exception as exc:
            failure = getattr(exc, 'receipt', {'error': str(exc)})
            with (root/'state-sync-failures.jsonl').open('a') as f:
                f.write(json.dumps({'reset_index': env._reset_count,
                                    'clock': clock_before, 'post_render': True,
                                    'state_sync': failure},
                                   default=_json, allow_nan=False)+'\n')
            raise
        finally:
            timing = getattr(env, '_runtime_timing', None)
            if isinstance(timing, dict):
                timing['native_render_state_verification_ms'] = sum(
                    float(x.get('elapsed_ms', 0.)) for x in state_verifications)
    # Reset's renderer history may contain the previous episode. Flush only the
    # renderer, on the same clock; the final reads still require the native gate.
    warmups=int(cfg.reset_settle_syncs) if reset else 0
    renders=0
    for _ in range(warmups):
        renders+=env.backend.render(ctx,cfg,cfg.cameras)
        if clock()!=clock_before:raise RuntimeError('physics advanced while warming physical policy cameras')
        verify_state()
    def read():
        nonlocal renders
        before=clock()[1];count=env.backend.render(ctx,cfg,cfg.cameras);renders+=count
        sensors=env._read_cameras();cal={};digests={}
        verify_state()
        for k in cfg.cameras:
            data=sensors[k];rgba=np.asarray(data.get('rgba'))
            if rgba.ndim==3 and rgba.shape[-1]>=3 and rgba.dtype==np.uint8:
                digests[k]=image_sha(rgba[...,:3])
            if data.get('valid') is True and k in digests:
                cal[k]=frame_calibration(data,rgba.shape,camera_paths[k],lambda k=k:current_pose(k))
            else:cal[k]={'valid':False,'error':'missing valid uint8 RGB or sensor input'}
            if cfg.include_depth:
                depth=np.asarray(data.get('depth'))
                if (depth.dtype.kind!='f' or depth.shape not in (rgba.shape[:2],(*rgba.shape[:2],1))
                        or depth.ndim<2):
                    cal[k]={**cal[k],'valid':False,'error':'missing or unregistered native depth shape'}

        return (sensors,cal),dict(physics_before=before,physics_after=clock()[1],render_batches=count,
              rgb_uint8_sha256=digests,policy_cameras={k:{q:c[q]for q in ('valid','error','maximum_probe_error_px')if q in c}for k,c in cal.items()})
    def preserve(payload, trial):
        sensors,cal=payload
        entry={**trial,'reset_index':env._reset_count,'warmup_batches':warmups,'calibration':cal,
               'native_state_sync':state_sync,'native_state_verifications':list(state_verifications)}
        if not trial['aligned']:
            folder=root/f"unaligned-{clock_before[0]:09}-{trial['number']:02}"
            folder.mkdir(exist_ok=False)
            for k in trial['rgb_uint8_sha256']:
                Image.fromarray(np.asarray(sensors[k]['rgba'])[...,:3]).save(folder/(k+'.png'))
            if cfg.include_depth:
                np.savez_compressed(folder/'depths.npz',**{k:d['depth'] for k,d in sensors.items() if d.get('depth') is not None})
            entry['retained_unaligned_attempt']=folder.name
        with manifest.open('a') as f:f.write(json.dumps(entry,default=_json,allow_nan=False)+'\n')
    (sensors,_),attempts=synchronized_capture(clock=clock,read=read,preserve=preserve)
    if clock()!=clock_before:raise RuntimeError('physics advanced after registering policy cameras')
    # Isaac can restart its native counter on reset even when the HERA context
    # counter continues. A timestamp from either absolute counter alone is
    # therefore not elapsed time in the new episode.
    if reset:
        env._camera_reset_origin=(env._reset_count,*clock_before)
    origin=getattr(env,'_camera_reset_origin',None)
    if (origin is None or origin[0]!=env._reset_count or clock_before[0]-origin[1]<0
            or clock_before[0]-origin[1]!=clock_before[1]-origin[2]):
        raise RuntimeError('camera clocks disagree about time elapsed since this reset')
    meta=dict(reset_start_episode_step=origin[1],reset_start_native_physics_step=origin[2],policy=PROFILE,episode_step=clock_before[0],native_physics_step=clock_before[1],
              native_physics_hz=float(cfg.physics_hz),attempts=len(attempts),reset_index=env._reset_count,
              independent_rgb_exposure_timestamp=False,registered=True)
    return sensors,renders,meta


def bind_returned_observation(env, meta, obs):
    """Digest the actual resized/rotated images and depth arrays handed to the policy."""
    if (int(env.ctx.step),int(env.backend.native_physics_clock(env.ctx)))!=(meta['episode_step'],meta['native_physics_step']):
        raise RuntimeError('physics clock changed during online observation assembly')
    # The existing scenario/message clock can label the beginning of the last
    # integration interval. Keep that value verbatim, alongside the independently
    # measured physics endpoint, instead of assigning the images its older time.
    data={**meta,'sim_time_s':float(obs['sim_time']),
          'episode_physics_time_s':(meta['episode_step']-meta['reset_start_episode_step'])/meta['native_physics_hz'],
          'rgb_sha256':{k:image_sha(a)for k,a in obs['images'].items()}}
    if 'depth'in obs:data['depth_sha256']={k:image_sha(a)for k,a in obs['depth'].items()}
    folder=Path(env.log_file).with_suffix('.camera-alignment')/f'reset-{env._reset_count:03d}'
    with (folder/'accepted.jsonl').open('a') as f:f.write(json.dumps(data,allow_nan=False)+'\n')
    return data
