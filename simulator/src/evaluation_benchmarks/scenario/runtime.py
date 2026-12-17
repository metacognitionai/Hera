"""Episode runtime protocol: how a scenario plugs into the shared case-demo runtime.

`manipulation.demo.DemoContext` owns the simulator, the robot, the object/appliance registries,
the grasp manager and the event scheduler. An `EpisodeRuntime` adds everything an episode needs on
top of that (characters, dialogue and the message outbox, social actions, task bookkeeping and the
evaluator, visibility-gated discovery, container transport, handovers) through five hooks that
`DemoContext` calls:

* ``setup(ctx)`` once, after the registries, grasp manager and scheduler exist and after
  ``CaseDefinition.setup_events`` ran, before the ``demo_start`` log record;
* ``on_tick(ctx, state, fired)`` every control step, right after ``scheduler.update`` (so
  termination is evaluated after this update's scheduled messages were processed, MECH §7);
* ``reset(ctx)`` inside ``DemoContext.reset_case_state``, after ``scene_restore.restore()`` and the
  appliance reset, before the scheduler is re-armed;
* ``act(ctx, action) -> dict`` for every structured action (knock, say, handover, grasp, place,
  operate, ...), returning a policy-facing acknowledgement;
* ``observation(ctx) -> dict`` for the policy-facing observation (sensor data, delivered messages,
  action results, known objects). Privileged state never goes here (MECH §1).

``status()`` and ``summary()`` are privileged (operator panel, evaluator report).
``operator_keys()`` lets an episode add teleop key bindings ({'Y': 'knock', 'KEY_5': 'ask_entry', ...},
carb key names); the demo maps a key press to ``act(ctx, {'type': <action>})``. The keyboard observes
keys without consuming them, so pick keys without an Isaac Sim bare-key hotkey (F focus, P parent,
H hide, Q/W/E/R/S toolbar tools, UP select parent).

The base class implements every hook as a no-op so an episode overrides only what it needs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


class EpisodeRuntime:
    """Base class (all hooks optional)."""

    name: str = 'episode'

    def setup(self, ctx) -> None:
        return None

    def on_tick(self, ctx, state, fired: List[str]) -> None:
        return None

    def reset(self, ctx) -> None:
        return None

    def act(self, ctx, action: Dict[str, Any]) -> Dict[str, Any]:
        return {'ok': False, 'error': 'unsupported_action', 'type': action.get('type')}

    def handles(self, action_type: str) -> bool:
        """True when `act` implements `action_type` (the demo routes those actions here)."""
        return False

    def observation(self, ctx) -> Dict[str, Any]:
        return {}

    def status(self) -> Dict[str, Any]:
        return {}

    def summary(self) -> Dict[str, Any]:
        return {}

    def done(self) -> bool:
        return False

    def operator_keys(self) -> Dict[str, str]:
        return {}

    def panel_actions(self) -> List[str]:
        """Action names the operator panel should offer as buttons (e.g. 'knock', 'say:ask_entry')."""
        return []

    def close(self, ctx) -> None:
        return None

    def after_reset(self, ctx) -> None:
        """Called by `DemoContext` at the end of its setup and of every `reset_case_state`, before the
        episode clock starts (the first `on_tick`). A skill sub-episode applies its reset-time preset
        here (eval-modes design §7.1); the default does nothing."""
        return None

    def reconfigure(self, ctx=None, **changes):
        """Switch the evaluation configuration between episodes (``skill``, ``social_mode``,
        ``auto_ack``; `HeraEnv.reset(options=...)` calls it before the reset). Returns the runtime to use
        from now on (it may be a new object, installed as ``ctx.runtime``). The default supports no change."""
        if any(v is not None for v in changes.values()):
            raise ValueError(f'{type(self).__name__} cannot reconfigure {sorted(changes)}')
        return self


def call_hook(runtime: Optional[EpisodeRuntime], name: str, *args, **kwargs):
    """Call `runtime.<name>(...)` when a runtime is installed; returns None otherwise."""
    if runtime is None:
        return None
    return getattr(runtime, name)(*args, **kwargs)
