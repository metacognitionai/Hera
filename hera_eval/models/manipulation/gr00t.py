"""GR00T N1.7 (the `nvidia/GR00T-N1.7-DROID` checkpoint) behind the manipulation skills: HERA_MANIPULATOR=gr00t. The attempt is
`manipulator.Manipulator`'s; this file holds only what differs from pi0.5.

The server (`servers/manipulation/gr00t/serve.py`, run in an Isaac-GR00T environment) speaks the OpenPI websocket
protocol, so the client is the one pi0.5 uses. What the checkpoint is given and what it answers is
read from its own `processor_config.json` (embodiment `oxe_droid_relative_eef_relative_joint`):

* sent: one exterior image (as `exterior_image_1_left`: the left exterior camera of `hera_eval/models/manipulation/exterior.py`
  with HERA_MANIPULATOR_CAMERAS=droid, else the head image) and the wrist image, one frame each, 180 x 320 as
  NVIDIA's DROID client sends them; the state `joint_position` (7 rad), `gripper_position` (closure,
  0 open .. 1 closed) and `eef_9d`; and the sentence. `eef_9d` is the pose of the arm's flange in the
  frame of the arm's own base: position (m) and the first two rows of its rotation matrix, turned by
  the constant matrix the checkpoint was trained with (Isaac-GR00T `droid_frame.py`). It is computed
  here from the seven joint angles alone, so nothing but the arm's own state is in it.
* answered: 40 steps at DROID's 15 Hz. The checkpoint predicts joint positions relative to the
  joint positions it was sent, normalised by its `statistics.json`; its own processor undoes the
  normalisation and adds the state back (`decode_action`), so the server returns absolute joint
  angles in radians and the gripper closure. The relative end-effector pose it also predicts is
  not used. The first PREFIX_STEPS rows are executed as joint targets, then the model is asked
  again, as with pi0.5.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping

from hera_eval.models.manipulation import pi05
from hera_eval.models.manipulation.manipulator import ARM, CONTROL_HZ, Model

IMAGE_SIZE = (180, 320)         # as Isaac-GR00T examples/DROID/main_gr00t.py sends them (aspect kept, padded)
PREFIX_STEPS = 8                # control steps executed of each 40-step chunk before asking again
# The Franka chain from the arm base to the flange (panda_link8): each joint turns about z after this
# fixed offset (m) and roll (rad) from the link before it; the flange is 0.107 m along the last z.
CHAIN = ((0.0, 0.0, 0.333, 0.0), (0.0, 0.0, 0.0, -math.pi / 2), (0.0, -0.316, 0.0, math.pi / 2),
         (0.0825, 0.0, 0.0, math.pi / 2), (-0.0825, 0.384, 0.0, -math.pi / 2), (0.0, 0.0, 0.0, math.pi / 2),
         (0.088, 0.0, 0.0, math.pi / 2))
FLANGE_M = 0.107
DROID_EEF_ROTATION_CORRECT = ((0, 0, -1), (-1, 0, 0), (0, 1, 0))     # Isaac-GR00T gr00t/data/state_action/droid_frame.py


def flange_pose(joints):
    """(position, 3x3 rotation) of the flange in the arm base frame, from seven joint angles."""
    import numpy as np
    pose = np.eye(4)
    for (x, y, z, roll), angle in zip(CHAIN, joints):
        step = np.eye(4)
        cr, sr, ca, sa = math.cos(roll), math.sin(roll), math.cos(angle), math.sin(angle)
        step[:3, :3] = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]) @ np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
        step[:3, 3] = (x, y, z)
        pose = pose @ step
    return pose[:3, 3] + FLANGE_M * pose[:3, 2], pose[:3, :3]


def eef_9d(joints):
    """The checkpoint's `eef_9d` state: flange position and six numbers of its rotation."""
    import numpy as np
    position, rotation = flange_pose(joints)
    return np.concatenate([position, (rotation @ np.asarray(DROID_EEF_ROTATION_CORRECT, dtype=np.float64))[:2].reshape(6)]).astype(np.float32)


def request(obs: Mapping[str, Any], instruction: str, resize) -> Dict[str, Any]:
    """Everything the model is sent for one inference: pi0.5's request and the flange pose."""
    sent = pi05.request(obs, instruction, resize)
    sent["observation/eef_9d"] = eef_9d(sent["observation/joint_position"])
    return sent


def rows(response: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The control rows for the first PREFIX_STEPS actions of a predicted chunk: seven joint angles
    (radians) as targets, and a gripper closure that counts as closed above 0.5."""
    return [{"joints": {name: float(row[i]) for i, name in enumerate(ARM)}, "gripper": 0.0 if row[7] > 0.5 else 1.0}
            for row in pi05.chunk_of(response["actions"])[:PREFIX_STEPS]]


GR00T = Model("gr00t", {"control_hz": CONTROL_HZ}, "joint", request, rows, PREFIX_STEPS, IMAGE_SIZE,
              (("head", "observation/exterior_image_1_left"), ("wrist", "observation/wrist_image_left")),
              exteriors=1, exterior_size=(320, 180))
