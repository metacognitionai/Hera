"""Admit calibrated render-only observations while the native physics clock stays fixed."""
from __future__ import annotations

MAX_CAPTURE_ATTEMPTS = 3
PHYSICAL_CAMERA_SYNC = 'current_native_pinhole_v1'
CAMERA_SYNC = ('orchestrator', 'distinct', 'render', PHYSICAL_CAMERA_SYNC)


class FrameAlignmentError(RuntimeError):
    def __init__(self,reason,attempts):
        super().__init__(reason)
        self.attempts=attempts


def synchronized_capture(*,clock,read,preserve,max_attempts=MAX_CAPTURE_ATTEMPTS):
    """read() returns (payload, attempt metadata); preserve() commits its evidence.

    Synchronization is based on current raw CameraParams versus independent USD
    landmarks, never on the RGB pixels changing. An unchanging valid view passes.
    """
    if type(max_attempts) is not int or not 1<=max_attempts<=MAX_CAPTURE_ATTEMPTS:
        raise ValueError('invalid bounded camera retry limit')
    original=clock();attempts=[]
    for n in range(1,max_attempts+1):
        before=clock()
        if before!=original:raise FrameAlignmentError('physics advanced between camera alignment attempts',attempts)
        payload,measurement=read()
        after=clock()
        same_clock=original==before==after and measurement['physics_before']==measurement['physics_after']==original[1]
        attempt=dict(measurement,number=n,episode_step=before[0],native_physics_step=before[1],clock_unchanged=same_clock)
        attempt['aligned']=same_clock and bool(attempt['policy_cameras']) and all(
            bool(data.get('valid')) for data in attempt['policy_cameras'].values())
        preserve(payload,attempt);attempts.append(attempt)
        if clock()!=original or not same_clock:raise FrameAlignmentError('camera capture changed the original physics clock',attempts)
        if attempt['aligned']:return payload,attempts
    raise FrameAlignmentError(f'camera matrices did not align with the current robot pose in {len(attempts)} render-only attempts',attempts)
