"""Animated HERA characters (MECH.md sections 1 and 5; DESIGN.md 2.3).

* `retarget` - offline Biped -> Reallusion retargeting and CPU skinning (bake/audit only).
* `clips` - baked clip library, pose blending, seat-height leg IK, partial FK (runtime, numpy).
* `controller` - `CharacterController`, `Seat`, `SeatRegistry`, `CharacterDirector`, `CharacterConfig`.
* `clearance` - voxelised furniture and pose penetration checks (offline audit).
* `selfclearance` - hands/forearms vs the character's own legs/torso, and the bake-time shoulder
  correction that clears them (`ArmClearance`).

Everything imports without Kit; pxr is imported lazily where a stage is touched.
"""

from .clips import ClipLibrary, Pose
from .controller import (STATES, CharacterConfig, CharacterController, CharacterDirector, Seat, SeatRegistry,
                         se2_compose, wrap_angle)

__all__ = ['STATES', 'CharacterConfig', 'CharacterController', 'CharacterDirector', 'ClipLibrary', 'Pose', 'Seat',
           'SeatRegistry', 'se2_compose', 'wrap_angle']
