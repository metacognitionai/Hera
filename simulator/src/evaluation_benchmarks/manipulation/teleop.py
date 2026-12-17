"""Configurable keyboard input, teleop sessions and viewport helpers for the case demos.

* `CartesianTarget` / `TeleopSession`: base-relative 6-DoF tool target (Ridgeback + Franka, PINK IK).
* `JointTarget` / `RfrankaJointSession`: bounded joint targets for scripted Franka motion.
  The session shares the Cartesian session's timeline, enable and reset lifecycle.
* `TeleopKeyboard(action_keys=..., hold_keys=...)`: held movement keys and one-shot actions;
  `merge_action_keys` combines the case, embodiment and episode bindings deterministically. A bound
  key that is also one of Kit's selection hotkeys (`KIT_SELECTION_HOTKEYS`: H hide, UP select parent,
  P parent, DEL delete) clears the stage selection when it goes down, so Kit's action finds nothing
  to act on.
* `EventPanel`: operator window (timeline, controls, appliances, injected events, episode action
  buttons, a message inbox with acknowledge buttons and, for joint-space robots, a live joint readout).
* `ChaseCamera` / `ViewportCameras`: a session-layer viewport camera that follows the robot base and
  switching the viewport among it and the robot's own camera prims (at each sensor's aspect, locked
  against Kit navigation), plus Kit's own free camera for camera mode.

pxr/omni/carb imports are deferred so the module imports before SimulationApp starts.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation


class CartesianTarget:
    """Keep a tool target in the arm-base frame so it travels with the base.

    The target cannot accumulate more than max_lead meters beyond the measured
    tool, preventing a large stored motion after pushing against an obstacle.
    """

    def __init__(self, base_pose, tool_pose, max_lead=0.08, max_orientation_lead_deg=15.0):
        self.max_lead = float(max_lead)
        self.max_orientation_lead_deg = float(max_orientation_lead_deg)
        self._tilt_lock = None
        self._free_axis_local = None
        self.reset(base_pose, tool_pose)

    def reset(self, base_pose, tool_pose):
        base_p, base_q = base_pose
        tool_p, tool_q = tool_pose
        base_r = Rotation.from_quat(base_q, scalar_first=True)
        self.position = base_r.inv().apply(np.asarray(tool_p) - base_p)
        self.rotation = base_r.inv() * Rotation.from_quat(tool_q, scalar_first=True)
        self._apply_tilt_lock()

    @property
    def tilt_locked(self):
        return self._tilt_lock is not None

    @property
    def free_axis_local(self):
        return None if self._free_axis_local is None else self._free_axis_local.copy()

    def set_tilt_lock(self, enabled, free_axis_local=None):
        """Level-carry lock. Without `free_axis_local`: freeze the tool's pitch/roll (base frame)
        at the current target; only yaw and translation remain commandable (a rigidly attached
        upright object stays level because the hand does). With `free_axis_local` — a unit vector
        in the tool frame, the pinch line of a torque-limited pinch — rotation about that line is
        also allowed, since it cannot tilt the object (the pinch drive levels it); the lock then
        only keeps the pinch line horizontal, which is what blocks roll."""
        self._tilt_lock = self.rotation if enabled else None
        self.set_free_axis(free_axis_local if enabled else None)

    def set_free_axis(self, free_axis_local):
        if free_axis_local is None:
            self._free_axis_local = None
            return
        axis = np.asarray(free_axis_local, dtype=float)
        norm = np.linalg.norm(axis)
        self._free_axis_local = None if norm < 1e-9 else axis / norm
        self._apply_tilt_lock()

    def _filter_rotation(self, rotation):
        """Commanded angular velocity (base frame) reduced to what the lock allows."""
        rotation = np.asarray(rotation, dtype=float)
        if self._tilt_lock is None:
            return rotation
        allowed = np.array([0.0, 0.0, rotation[2]])
        if self._free_axis_local is not None:
            axis = self.rotation.apply(self._free_axis_local)
            axis[2] = 0.0
            norm = np.linalg.norm(axis)
            if norm > 1e-9:
                axis /= norm
                allowed = allowed + axis * float(np.dot(rotation[:2], axis[:2]))
        return allowed

    def _apply_tilt_lock(self):
        if self._tilt_lock is None:
            return
        if self._free_axis_local is None:
            # Keep only the heading change about the base z-axis relative to the locked tilt
            # (intrinsic ZYX: the outermost rotation is the yaw about the base z-axis).
            yaw = (self.rotation * self._tilt_lock.inv()).as_euler('ZYX')[0]
            self.rotation = Rotation.from_euler('z', yaw) * self._tilt_lock
            return
        # Pinch line horizontal: remove the roll about the axis perpendicular to it (the smallest
        # rotation that brings the line back into the horizontal plane); yaw and pitch about the
        # line are left as they are.
        axis = self.rotation.apply(self._free_axis_local)
        flat = np.array([axis[0], axis[1], 0.0])
        norm = np.linalg.norm(flat)
        if norm < 1e-9 or abs(axis[2]) < 1e-9:
            return
        flat /= norm
        correction, _ = Rotation.align_vectors([flat], [axis])
        self.rotation = correction * self.rotation

    def advance(self, translation, rotation, dt, base_pose, tool_pose):
        base_p, base_q = base_pose
        base_r = Rotation.from_quat(base_q, scalar_first=True)
        measured = base_r.inv().apply(np.asarray(tool_pose[0]) - base_p)
        self.position += np.asarray(translation) * dt
        delta = self.position - measured
        distance = np.linalg.norm(delta)
        if distance > self.max_lead:
            self.position = measured + delta * self.max_lead / distance
        rotation = self._filter_rotation(rotation)
        self.rotation = Rotation.from_rotvec(rotation * dt) * self.rotation
        # Also bound the stored orientation error (default 15 degrees).
        measured_r = base_r.inv() * Rotation.from_quat(tool_pose[1], scalar_first=True)
        error = (self.rotation * measured_r.inv()).as_rotvec()
        angle = np.linalg.norm(error)
        max_angle = np.deg2rad(self.max_orientation_lead_deg)
        if angle > max_angle:
            self.rotation = Rotation.from_rotvec(error * max_angle / angle) * measured_r
        self._apply_tilt_lock()
        return base_p + base_r.apply(self.position), (base_r * self.rotation).as_quat(scalar_first=True)


def carb_key_name(name):
    """`carb.input.KeyboardInput` attribute for a key name: letters/words upper-cased, a bare digit
    '1' -> 'KEY_1' (carb has no attribute named '1')."""
    text = str(name).strip().upper()
    if len(text) == 1 and text.isdigit():
        return f'KEY_{text}'
    return text


def _carb_key(keys, name):
    attr = carb_key_name(name)
    try:
        return getattr(keys, attr)
    except AttributeError:
        raise ValueError(f'unknown key {name!r} (no carb.input.KeyboardInput.{attr})') from None


def merge_action_keys(*maps, hold_keys=()):
    """Combine one-shot key bindings, earliest map first: a key already bound keeps its action (the
    case actions G/R/B/V/N/H/X/T/Esc stay stable whatever an embodiment or episode adds) and a key
    that is a held movement key of the embodiment is never bound (it would both move the robot and
    fire). Returns `(merged, conflicts)`; `conflicts` lists what was dropped and why, so the demo can
    say so instead of silently shadowing a binding."""
    hold = {carb_key_name(k) for k in hold_keys}
    merged, owners, conflicts = {}, {}, []
    for mapping in maps:
        for key, action in (mapping or {}).items():
            name = carb_key_name(key)
            if name in hold:
                conflicts.append({'key': key, 'action': action, 'reason': 'held_movement_key'})
                continue
            if name in owners:
                kept = merged[owners[name]]
                if kept != action:
                    conflicts.append({'key': key, 'action': action, 'kept': kept, 'reason': 'already_bound'})
                continue
            owners[name] = key
            merged[key] = action
    return merged, conflicts


# Bare-key Kit hotkeys that act on the stage selection (isaacsim.gui.menu edit_menu.py, Isaac Sim
# 6.0.1; registered global, no window filter): H toggles the visibility of the selected prims, UP
# selects their parent, P parents them (needs two), DEL deletes them. TeleopKeyboard observes keys
# without consuming them, so after a viewport click H (home the arm) used to hide the clicked prim,
# and a few UP presses (wrist pitch) climbed the selection up to /World. Kit's hotkey trigger
# (omni.kit.hotkeys.core trigger.py) only queues the key in its carb callback and runs the action
# from the app's asyncio loop, i.e. after every carb keyboard callback has returned; clearing the
# selection in our callback leaves the queued action nothing to act on. F (frame the selection, or
# the whole stage when nothing is selected) moves the active viewport camera either way, so it is not
# in this list; the demo simply does not bind it (docs/kujiale0228/dev_log.md, runtime fix stream).
KIT_SELECTION_HOTKEYS = ('H', 'UP', 'P', 'DEL')


def clear_stage_selection(usd_context=None) -> bool:
    """Deselect every prim in the (default) USD context. Returns True if something was selected.
    Never raises: a missing Kit (headless tests) means there is no selection to clear."""
    try:
        if usd_context is None:
            import omni.usd

            usd_context = omni.usd.get_context()
        selection = usd_context.get_selection()
        if not selection.get_selected_prim_paths():
            return False
        clear = getattr(selection, 'clear_selected_prim_paths', None)
        if callable(clear):
            clear()
        else:
            selection.set_selected_prim_paths([], False)
        return True
    except Exception:
        return False


#: Shift keys scale every axis to 30 % when included in the embodiment's hold keys.
FINE_KEYS = frozenset({'LEFT_SHIFT', 'RIGHT_SHIFT'})


class TeleopKeyboard:
    """Event-driven held keys and one-shot actions, released on shutdown.

    `hold_keys` (default `HOLD_KEYS`, the Ridgeback set) are the movement keys read from device
    state every poll; `action_keys` ({key: action}, default `DEFAULT_ACTIONS`) fire once per press.
    Key names are carb names ('W', 'UP', 'PAGE_UP', 'LEFT_SHIFT', ...) or digits ('1').

    A bound key (held or one-shot) that is also in `selection_keys` (default `KIT_SELECTION_HOTKEYS`)
    calls `clear_selection()` (default `clear_stage_selection`) synchronously when it goes down, so
    Kit's own hotkey on that key, which runs later, finds no selection; `selection_clears` counts it."""

    DEFAULT_ACTIONS = {'G': 'grasp', 'R': 'release', 'B': 'put_back', 'V': 'deliver',
                       'X': 'resync', 'T': 'toggle', 'ESCAPE': 'quit'}
    HOLD_KEYS = ('W', 'S', 'A', 'D', 'Q', 'E', 'I', 'K', 'J', 'L', 'U', 'O',
                 'UP', 'DOWN', 'LEFT', 'RIGHT', 'Z', 'C', 'LEFT_SHIFT')

    def __init__(self, action_keys=None, on_space=None, hold_keys=None, clear_selection=None,
                 selection_keys=KIT_SELECTION_HOTKEYS):
        import carb
        import omni.appwindow

        self._appwindow = omni.appwindow
        self._input = carb.input.acquire_input_interface()
        self._types = carb.input.KeyboardEventType
        keys = carb.input.KeyboardInput
        self.hold_keys = tuple(self.HOLD_KEYS if hold_keys is None else hold_keys)
        self.action_keys = dict(action_keys or self.DEFAULT_ACTIONS)
        self._hold = {_carb_key(keys, n): n for n in self.hold_keys}
        self._actions = {_carb_key(keys, n): v for n, v in self.action_keys.items()}
        bound = {carb_key_name(n) for n in (*self.hold_keys, *self.action_keys)}
        # only keys the demo binds: an unbound H stays Kit's own hotkey, with its usual meaning
        self.selection_keys = tuple(n for n in selection_keys if carb_key_name(n) in bound)
        self._selection_inputs = {_carb_key(keys, n) for n in self.selection_keys}
        self._clear_selection = clear_selection or clear_stage_selection
        self.selection_clears = 0
        # Observe the existing Isaac Play/Pause key without binding or consuming it.
        self._space_key, self._on_space = keys.SPACE, on_space
        self.pressed = set()
        self.pending = []
        self._subscription = None
        self._motion_enabled = True
        self._blocked = set()
        self._actions_down = set()
        self._subscribe()

    def close(self):
        if self._subscription is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._subscription)
            self._subscription = None
        self.pressed.clear()

    def _subscribe(self):
        if self._subscription is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._subscription)
        self._keyboard = self._appwindow.get_default_app_window().get_keyboard()
        self._subscription = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_event)

    def set_motion_enabled(self, enabled):
        self._motion_enabled = bool(enabled)
        self.pressed.clear()
        # Camera navigation keys must be released before they can move the robot.
        self._blocked = {key for key in self._hold if self._input.get_keyboard_value(self._keyboard, key) > 0}

    def _on_event(self, event, *args):
        if (event.type == self._types.KEY_PRESS and event.input == getattr(self, '_space_key', None)
                and self._on_space):
            self._on_space()
        if event.type in (self._types.KEY_PRESS, self._types.KEY_REPEAT):
            if event.input in getattr(self, '_selection_inputs', ()):
                # before Kit's queued hotkey on the same key runs (see KIT_SELECTION_HOTKEYS)
                if self._clear_selection():
                    self.selection_clears += 1
            if event.input in self._actions and event.type == self._types.KEY_PRESS:
                if event.input not in self._actions_down:
                    self.pending.append(self._actions[event.input])
                    self._actions_down.add(event.input)
            elif event.input in self._hold and self._motion_enabled and event.input not in self._blocked:
                self.pressed.add(self._hold[event.input])
        elif event.type == self._types.KEY_RELEASE:
            self.pressed.discard(self._hold.get(event.input))
            self._blocked.discard(event.input)
            self._actions_down.discard(event.input)
        return True

    def poll(self):
        if self._appwindow.get_default_app_window().get_keyboard() != self._keyboard:
            self._subscribe()
            self.set_motion_enabled(self._motion_enabled)
            self._actions_down.clear()
        # Read device state instead of guessing release from missing repeats or
        # periodically replacing a healthy event subscription.
        down = {key for key in self._hold if self._input.get_keyboard_value(self._keyboard, key) > 0}
        self._blocked.intersection_update(down)
        self.pressed = {self._hold[key] for key in down - self._blocked} if self._motion_enabled else set()
        self._actions_down = {key for key in self._actions_down
                              if self._input.get_keyboard_value(self._keyboard, key) > 0}
        result, self.pending = self.pending, []
        return result

    def axes(self, pairs):
        scale = 0.3 if self.pressed & FINE_KEYS else 1.0  # either Shift: fine motion
        return scale * np.array([float((a in self.pressed) - (b in self.pressed)) for a, b in pairs])


# omni.ui's default font has no glyphs for typographic punctuation: the Kit 110 panel drew '?' for the
# em dash of its own title and would do the same inside SCRIPT.md utterances ("Not yet—I'm in here").
_UI_ASCII = str.maketrans({'\u2014': '--', '\u2013': '-', '\u2018': "'", '\u2019': "'", '\u201c': '"',
                           '\u201d': '"', '\u2026': '...', '\u00a0': ' '})


def format_readout(readout):
    """Panel readout of the joints, tool height and nearest pickable object."""
    if not readout:
        return 'Robot: no sample yet'
    joints = dict(readout.get('joints') or {})

    def angle(name, label):
        return f'{label} {math.degrees(float(joints[name])):+.0f} deg' if joints.get(name) is not None else None

    lines = []
    if joints.get('gripper') is not None:
        lines.append(f"Gripper {float(joints['gripper']):.3f} m")
    head = [p for p in (angle('head_pan', 'pan'), angle('head_tilt', 'tilt')) if p]
    if head:
        lines.append('Head ' + '  '.join(head))
    tool_z, height = readout.get('tool_z'), readout.get('tool_height_m')
    line = 'Tool z ?' if tool_z is None else f'Tool z {float(tool_z):.3f} m'
    if height is not None:
        line += f', {float(height):.3f} m above the surface below'
    elif readout.get('tool_height_checked'):
        line += ', nothing below within 2 m'
    lines.append(line)
    nearest = dict(readout.get('nearest') or {})
    if nearest.get('object_id'):
        flags = []
        if nearest.get('known') is not None:
            flags.append('seen' if nearest['known'] else 'not seen yet')
        flags.append('in reach: G' if nearest.get('in_reach') else 'out of reach')
        scope = 'privileged ' if nearest.get('privileged') else ''
        lines.append(f"Nearest {scope}pickable: {nearest['object_id']} {float(nearest['distance_m']):.3f} m "
                     f"({', '.join(flags)})")
    else:
        lines.append('Nearest pickable: none' + (' seen yet' if nearest.get('known') is False else ''))
    return '\n'.join(lines)


class EventPanel:
    """Explicit operator event controls, independent of viewport shortcuts.

    Button callbacks only queue requests. The simulation loop dispatches them
    through the existing event API at a known simulation step.
    """

    INBOX_HEIGHT = 170
    WIDTH = 400
    MARGIN = 12  # from the right edge of the main window (over the Stage/Property column)
    TOP = 60     # below the menu bar and the viewport toolbar

    @staticmethod
    def ui_text(text):
        """`text` with typographic punctuation replaced by ASCII stand-ins the panel font can draw."""
        return str(text).translate(_UI_ASCII)

    @classmethod
    def placement(cls, main_width, main_height):
        """(x, y, height) for the panel: along the right edge of the main window, over the Stage /
        Property column, full height (the default placement was the window centre, covering half of
        the viewport; the content scrolls if it is taller). None when the main window size is
        unknown (headless)."""
        if not main_width or not main_height or main_width < cls.WIDTH + 2 * cls.MARGIN:
            return None
        return (float(main_width - cls.WIDTH - cls.MARGIN), float(cls.TOP),
                float(max(200, main_height - cls.TOP - 2 * cls.MARGIN)))

    READOUT_HEIGHT = 96  # five 18 px lines (format_readout)

    def __init__(self, events=None, appliances=None, title='Benchmark events', runtime_actions=None, inbox=False,
                 readout=False, status_label='Print status', view_actions=None, say_box=False):
        """`events`: names of scheduled injected events to expose with a *Fire now* override;
        `appliances`: ids of articulated objects whose open/close state is displayed and which
        can be operated from the panel (same gate as the hotkey); `runtime_actions`: episode action
        names (`EpisodeRuntime.panel_actions()`, e.g. 'knock', 'say:ask_entry') offered as buttons;
        `inbox`: show the delivered-message inbox (what the policy was told) with an *Ack* button
        per message; `readout`: a live robot state block (`set_readout`, `format_readout`: joint
        values, tool height, nearest pickable); `status_label`: the status button's text (an episode
        marks it as a privileged debug dump); `view_actions`: {action: label} view toggles shown as a
        'View' section (e.g. 'view:follow' -> 'Follow robot (0)'), their state set with
        `set_view_states`; `say_box`: a text field and *Say* button for the robot's own free-text speech (queued as
        ``{'type': 'say', 'text': ...}``, the blueprint cases' dialogue channel). The defaults reproduce the room
        0003/0004 panel."""
        import omni.ui as ui

        self._pending = []
        self._held_object_id = None
        self._simulation_state = 'playing'
        self._event_buttons = {}
        self._event_labels = {}
        self._appliance_labels = {}
        self._appliance_buttons = {}
        self._runtime_buttons = {}
        self._messages, self._message_ids = [], []
        self._inbox_label = self._inbox_frame = None
        self._last_action_label = None
        self._readout_label = None
        self._view_buttons, self._view_labels = {}, dict(view_actions or {})
        events = list(events or [])
        appliances = list(appliances or [])
        runtime_actions = list(runtime_actions or [])
        height = 330 + 30 * len(events) + 30 * len(appliances)
        if runtime_actions:
            height += 30 + 30 * len(runtime_actions) + 44
        if inbox:
            height += 30 + self.INBOX_HEIGHT
        if readout:
            height += 6 + self.READOUT_HEIGHT
        if self._view_labels:
            height += 30 + 30 * len(self._view_labels)
        self._say_field = None
        if say_box:
            height += 30 + 64
        placement = None
        try:
            placement = self.placement(ui.Workspace.get_main_window_width(), ui.Workspace.get_main_window_height())
        except Exception:
            placement = None
        position = {} if placement is None else {'position_x': placement[0], 'position_y': placement[1]}
        self._window = ui.Window(self.ui_text(title), width=self.WIDTH, height=height if placement is None else placement[2],
                                 flags=ui.WINDOW_FLAGS_NO_CLOSE, **position)
        with self._window.frame:
            with ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF), \
                    ui.VStack(spacing=6, height=0):
                self._control_label = ui.Label('Robot controls: ON', word_wrap=True)  # carries the view/mouse hint
                self._toggle_button = ui.Button('Fly mode (T)', height=32, clicked_fn=self.request_toggle)
                self._timeline_label = ui.Label('Simulation running', height=22)
                self._resume_button = ui.Button('Simulation running', height=32, enabled=False,
                                                clicked_fn=self.request_resume)
                ui.Button(self.ui_text(status_label), height=26, clicked_fn=self.request_status)
                if self._view_labels:
                    ui.Label('View:', height=22)
                for action, label in self._view_labels.items():
                    self._view_buttons[action] = ui.Button(self.ui_text(label), height=26,
                                                           clicked_fn=lambda a=action: self.request_action(a))
                self._held_label = ui.Label('Held object: none', height=22)
                self._tilt_label = ui.Label('Level carry: off', height=22)
                if readout:
                    self._readout_label = ui.Label('Robot: (waiting for the first sample)',
                                                   height=self.READOUT_HEIGHT, word_wrap=True)
                self._slip_button = ui.Button('Inject slip', height=32, enabled=False, clicked_fn=self.request_slip)
                for name in appliances:
                    with ui.HStack(height=26, spacing=6):
                        self._appliance_labels[name] = ui.Label(f'{name}: unknown', width=ui.Fraction(1.4))
                        self._appliance_buttons[name] = ui.Button(
                            f'Open/close {name}', width=ui.Fraction(1),
                            clicked_fn=lambda n=name: self.request_operate(n))
                if events:
                    ui.Label('Injected events (operator override):', height=22)
                for name in events:
                    with ui.HStack(height=26, spacing=6):
                        self._event_labels[name] = ui.Label(f'{name}: armed', width=ui.Fraction(1.4))
                        self._event_buttons[name] = ui.Button(
                            'Fire now', width=ui.Fraction(1), clicked_fn=lambda n=name: self.request_fire(n))
                if runtime_actions:
                    ui.Label('Episode actions:', height=22)
                for action in runtime_actions:
                    self._runtime_buttons[action] = ui.Button(
                        self.action_label(action), height=26, clicked_fn=lambda a=action: self.request_action(a))
                if say_box:  # the robot says something in its own words (the dialogue channel)
                    ui.Label('Robot says (free text):', height=22)
                    with ui.HStack(height=28):
                        self._say_field = ui.StringField()
                        ui.Button('Say', width=60, clicked_fn=self.request_say)
                if runtime_actions or say_box:  # the result of the last episode action / an operator hint
                    self._last_action_label = ui.Label('Last action: none', height=40, word_wrap=True)
                if inbox:
                    self._inbox_label = ui.Label('Messages: none pending', height=22)
                    with ui.ScrollingFrame(height=self.INBOX_HEIGHT):
                        self._inbox_frame = ui.Frame(build_fn=self._build_inbox)
                if not runtime_actions:
                    ui.Label('F remains viewport focus. No event hotkey.', height=22)
                ui.Label('Space is Isaac Play/Pause; T changes input mode.', height=22)

    # -- episode actions and message inbox ----------------------------------------------------

    def set_view_states(self, states):
        """{action: bool} -> the view buttons read 'label: ON/OFF'."""
        for action, on in (states or {}).items():
            button = self._view_buttons.get(action)
            if button is not None:
                button.text = self.ui_text(f'{self._view_labels[action]}: {"ON" if on else "OFF"}')

    @staticmethod
    def action_label(action):
        kind, _, arg = str(action).partition(':')
        text = kind.replace('_', ' ')
        return f'{text}: {arg.replace("_", " ")}' if arg else text

    @staticmethod
    def format_message(message):
        """One inbox line: '[12.4 s] P2: <text>' (sim time, speaker id, text)."""
        sim_time = message.get('sim_time')
        stamp = f'[{float(sim_time):.1f} s] ' if isinstance(sim_time, (int, float)) else ''
        return EventPanel.ui_text(f"{stamp}{message.get('speaker_id', '?')}: {message.get('text', '')}")

    def request_action(self, action):
        if self._simulation_state == 'playing' and action not in self._pending:
            self._pending.append(action)

    def request_say(self):
        """Queue the text field's content as the robot's speech and clear the field."""
        if self._say_field is None or self._simulation_state != 'playing':
            return
        text = str(self._say_field.model.get_value_as_string() or '').strip()
        if text:
            self._pending.append({'type': 'say', 'text': text})
            self._say_field.model.set_value('')

    def request_ack(self, message_id):
        # Acknowledging a message is bookkeeping, not motion: allowed in any timeline state.
        action = f'ack:{message_id}'
        if action not in self._pending:
            self._pending.append(action)

    def set_messages(self, messages):
        """Show `messages` (policy-facing envelopes: message_id, sim_time, speaker_id, text, ...).
        Rebuilds the inbox only when the set of pending ids changed. Returns True if it did."""
        messages = [dict(m) for m in (messages or [])]
        ids = [m.get('message_id') for m in messages]
        if ids == getattr(self, '_message_ids', None):
            return False
        self._messages, self._message_ids = messages, ids
        label = getattr(self, '_inbox_label', None)
        if label is not None:
            label.text = f'Messages: {len(messages)} pending' if messages else 'Messages: none pending'
        frame = getattr(self, '_inbox_frame', None)
        if frame is not None:
            frame.rebuild()
        return True

    def _build_inbox(self):
        import omni.ui as ui

        with ui.VStack(spacing=4, height=0):
            if not self._messages:
                ui.Label('(no pending messages)', height=20)
            for message in self._messages:
                with ui.HStack(height=0, spacing=6):
                    ui.Label(self.format_message(message), word_wrap=True, width=ui.Fraction(1))
                    ui.Button('Ack', width=44, height=24,
                              clicked_fn=lambda i=message.get('message_id'): self.request_ack(i))

    def request_fire(self, name):
        action = f'fire:{name}'
        if self._simulation_state == 'playing' and action not in self._pending:
            self._pending.append(action)

    def request_operate(self, name):
        action = f'operate:{name}'
        if self._simulation_state == 'playing' and action not in self._pending:
            self._pending.append(action)

    def set_event_states(self, states):
        """`states`: {event name: 'armed' | 'fired' | 'disabled' | ...}."""
        for name, state in states.items():
            label = getattr(self, '_event_labels', {}).get(name)
            if label is not None:
                label.text = f'{name}: {state}'
            button = getattr(self, '_event_buttons', {}).get(name)
            if button is not None:
                button.enabled = state == 'armed' and self._simulation_state == 'playing'

    def set_appliance_states(self, states):
        """`states`: {appliance id: human-readable state string}."""
        for name, state in states.items():
            label = getattr(self, '_appliance_labels', {}).get(name)
            if label is not None:
                label.text = f'{name}: {state}'

    def set_readout(self, readout):
        """Show a robot readout (`DemoContext.robot_readout()` dict, or preformatted text).
        Returns the text shown (None when the panel has no readout block)."""
        label = getattr(self, '_readout_label', None)
        if label is None:
            return None
        text = readout if isinstance(readout, str) else format_readout(readout)
        label.text = self.ui_text(text)
        return label.text

    def set_tilt_lock(self, enabled, pinch=False):
        label = getattr(self, '_tilt_label', None)
        if label is not None:
            if enabled and pinch:
                label.text = 'Level carry: ON (roll locked; pitch turns the hand about the pinch line)'
            else:
                label.text = 'Level carry: ON (pitch/roll keys ignored)' if enabled else 'Level carry: off'

    def request_resume(self):
        if self._simulation_state != 'playing' and 'resume' not in self._pending:
            self._pending.append('resume')

    def request_status(self):
        if 'status' not in self._pending:
            self._pending.append('status')

    def request_toggle(self):
        if 'toggle' not in self._pending:
            self._pending.append('toggle')

    def set_control_state(self, enabled, simulation_state='playing'):
        self._simulation_state = simulation_state
        self._control_label.text = ('Robot controls: ON (the mouse moves the view: RMB look, Alt+LMB orbit, '
                                    'MMB pan, wheel zoom)' if enabled else
                                    'Robot controls: OFF (fly mode: hold RMB + W/A/S/D/Q/E, '
                                    'wheel while RMB held = fly speed)')
        self._toggle_button.text = 'Fly mode (T)' if enabled else 'Enable robot controls (T)'
        running = simulation_state == 'playing'
        self._timeline_label.text = ('Simulation running' if running
                                     else f'SIMULATION {simulation_state.upper()}: motion unavailable')
        self._timeline_label.style = {'color': 0xFFFFFFFF if running else 0xFF55BBFF}
        self._resume_button.text = {'playing': 'Simulation running', 'paused': 'Resume simulation',
                                    'stopped': 'Start simulation (Stop reset the scene)'}[simulation_state]
        self._resume_button.enabled = not running
        self.set_held_object(self._held_object_id)
        for button in getattr(self, '_appliance_buttons', {}).values():
            button.enabled = running
        for button in getattr(self, '_runtime_buttons', {}).values():
            button.enabled = running

    def request_slip(self):
        if self._simulation_state == 'playing' and self._held_object_id is not None and 'slip' not in self._pending:
            self._pending.append('slip')
            self._slip_button.enabled = False

    def set_last_action(self, text):
        if self._last_action_label is not None:
            self._last_action_label.text = self.ui_text(f'Last action: {text}')

    def set_held_object(self, object_id):
        self._held_object_id = object_id
        self._held_label.text = f'Held object: {object_id or "none"}'
        self._slip_button.enabled = (self._simulation_state == 'playing' and
                                    object_id is not None and 'slip' not in self._pending)

    def poll(self):
        actions, self._pending = self._pending, []
        return actions

    def close(self):
        self._pending.clear()
        self._window.destroy()


class TeleopSession:
    """Motion mode and target lifecycle shared by the demo and runtime tests."""

    def __init__(self, robot, keyboard=None, panel=None):
        self.robot, self.keyboard, self.panel = robot, keyboard, panel
        self.enabled = True
        self.simulation_state = 'playing'
        self._stopped = False
        self.target = CartesianTarget(robot.get_robot_ik_base().get_world_pose(), robot.tool_pose())

    def resync(self):
        self.robot.hold_arm()
        self.target.reset(self.robot.get_robot_ik_base().get_world_pose(), self.robot.tool_pose())

    @property
    def tilt_locked(self):
        return self.target.tilt_locked

    def set_tilt_lock(self, enabled, free_axis_local=None):
        """Level-carry mode: freeze pitch/roll of the tool target (see CartesianTarget), or, with
        `free_axis_local` (the hand-frame pinch line of a torque-limited pinch), only keep that line
        horizontal so pitch about it stays commandable.

        Engaging it first resynchronises the target with the *measured* hand pose, because that is
        the orientation the held object was levelled against; the stored target may lead it by up
        to the 15 degree clamp."""
        if bool(enabled) == self.target.tilt_locked:
            if enabled:
                self.target.set_free_axis(free_axis_local)
            return
        if enabled:
            self.target.reset(self.robot.get_robot_ik_base().get_world_pose(), self.robot.tool_pose())
        self.target.set_tilt_lock(bool(enabled), free_axis_local)
        if self.panel:
            self.panel.set_tilt_lock(self.target.tilt_locked, pinch=self.target.free_axis_local is not None)

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)
        if self.keyboard:
            self.keyboard.set_motion_enabled(self.enabled and self.simulation_state == 'playing')
        if self.simulation_state == 'playing':
            self.resync()
        if self.panel:
            self.panel.set_control_state(self.enabled, self.simulation_state)

    def sync_timeline(self, state):
        if state != self.simulation_state:
            self.simulation_state = state
            if state == 'stopped':
                self._stopped = True
            if state == 'paused' and not self._stopped:
                # Pause keeps tensors valid. Cancel pre-pause drive targets so
                # the first resumed frame cannot replay a movement key.
                self.robot.apply_action({'base_velocity': [0.0, 0.0, 0.0]})
                self.robot.hold_arm()
            if state == 'playing':
                if self._stopped:
                    self.robot.post_reset()
                    self._stopped = False
                self.resync()
            if self.keyboard:
                self.keyboard.set_motion_enabled(self.enabled and state == 'playing')
            if self.panel:
                self.panel.set_control_state(self.enabled, state)
        return state == 'playing'

    def resume(self, runner):
        """Explicit panel request; T and ordinary motion keys never unpause."""
        import omni.timeline

        self.sync_timeline(runner.simulation_state)
        if self.simulation_state != 'playing':
            timeline = omni.timeline.get_timeline_interface()
            timeline.play()
            timeline.commit()
            # Play after Stop must initialize physics before post_reset/poses.
            runner.simulation_app.update()
        return self.sync_timeline(runner.simulation_state)

    def action(self, dt, base=(0, 0, 0), translation=(0, 0, 0), rotation=(0, 0, 0)):
        if not self.enabled or self.simulation_state != 'playing':
            return {'base_velocity': [0.0, 0.0, 0.0]}
        tp, tq = self.target.advance(translation, rotation, dt,
                                     self.robot.get_robot_ik_base().get_world_pose(), self.robot.tool_pose())
        return {'base_velocity': base, 'arm_ik': [tp - self.robot.articulation.offset, tq]}


# ----------------------------------------------------------------------
# joint-space teleop
# ----------------------------------------------------------------------

def logical_joint_state(state, names):
    """Return the measured positions of the requested logical joints."""
    state = state or {}
    return {name: float(state[name]) for name in names if name in state}


class JointTarget:
    """Joint-space target integration: `advance(rates, dt, measured)` adds rate x dt per joint,
    clamps each target to within `max_lead` of the measured joint and then to the joint limits,
    and returns the targets."""

    def __init__(self, measured, limits, max_lead, joints=None):
        self.limits = {k: (float(lo), float(hi)) for k, (lo, hi) in (limits or {}).items()}
        self.max_lead = {k: float(v) for k, v in (max_lead or {}).items()}
        self.joints = tuple(joints) if joints else None
        self.positions = {}
        self.reset(measured)

    def _clamp(self, name, value, measured=None):
        value = float(value)
        if measured is not None and name in self.max_lead:
            lead = self.max_lead[name]
            value = min(max(value, float(measured) - lead), float(measured) + lead)
        low, high = self.limits.get(name, (-math.inf, math.inf))
        return min(max(value, low), high)

    def reset(self, measured):
        measured = dict(measured or {})
        names = self.joints or tuple(measured)
        self.positions = {n: self._clamp(n, measured[n]) for n in names if n in measured}

    def advance(self, rates, dt, measured):
        rates, measured = dict(rates or {}), dict(measured or {})
        for name in self.positions:
            rate = float(rates.get(name, 0.0))
            self.positions[name] = self._clamp(name, self.positions[name] + rate * float(dt), measured.get(name))
        return dict(self.positions)


class RfrankaJointSession(TeleopSession):
    """Drive the seven arm joints, head pan and tilt, and gripper through bounded targets."""

    holonomic = True

    def __init__(self, robot, keyboard=None, panel=None):
        self.robot, self.keyboard, self.panel = robot, keyboard, panel
        self.enabled = True
        self.simulation_state = 'playing'
        self._stopped = False
        self._tilt_locked = False
        self.joints = tuple(robot.servo_joints)
        self.limits = robot.joint_limits()
        self.max_lead = dict.fromkeys(self.joints, math.radians(15.0))
        self.max_lead['gripper'] = 0.02
        self.target = JointTarget(self.measured(), self.limits, self.max_lead, joints=self.joints)
        self.last_rates = {}

    def measured(self):
        return logical_joint_state(self.robot.joint_state(), self.joints)

    def resync(self):
        self.robot.hold_arm()
        self.target.reset(self.measured())

    def finish_homing(self, pose=None):
        """Keep the commanded home pose so measured joints can settle within tolerance."""
        if not pose:
            self.resync()
            return
        self.target.reset({**self.measured(), **{k: float(v) for k, v in dict(pose).items() if k in self.joints}})

    @property
    def tilt_locked(self):
        return self._tilt_locked

    def set_tilt_lock(self, enabled, free_axis_local=None):
        # The Franka planner handles level carry. A joint-space session keeps all joints commandable.
        self._tilt_locked = bool(enabled)

    def action(self, dt, base=(0, 0, 0), translation=(0, 0, 0), rotation=(0, 0, 0), joint_rates=None):
        if not self.enabled or self.simulation_state != 'playing':
            return {'base_velocity': [0.0, 0.0, 0.0]}
        rates = {name: float(rate) for name, rate in (joint_rates or {}).items()}
        targets = self.target.advance(rates, dt, self.measured())
        base = np.asarray(base, dtype=float).reshape(3)
        self.last_rates = {k: v for k, v in rates.items() if v}
        return {'base_velocity': base.tolist(), 'joint_targets': targets}


def rfranka_joint_session(robot, keyboard=None, panel=None):
    """Use Cartesian control with a keyboard and joint control for scripted runs."""
    if keyboard is not None:
        return TeleopSession(robot, keyboard, panel)
    return RfrankaJointSession(robot, keyboard, panel)


# ----------------------------------------------------------------------
# viewport cameras
# ----------------------------------------------------------------------

def _yaw_of(q):
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def chase_eye_target(position, yaw, distance=1.4, lateral=0.0, height=1.5, look_ahead=0.5, look_lateral=0.0,
                     look_height=0.6):
    """Eye and look-at points of a camera behind a base at `position` facing `yaw` (rad):
    `distance` behind, `lateral` to the left (negative = right), `height` above the base origin;
    it looks at a point `look_ahead` in front, `look_lateral` left, `look_height` up."""
    p = np.asarray(position, dtype=float).reshape(3)
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    eye = p - distance * forward + lateral * left + height * up
    target = p + look_ahead * forward + look_lateral * left + look_height * up
    return eye, target


def physx_first_hit(exclude_prefixes=(), raycaster=None):
    """`first_hit(origin, direction, distance) -> float | None`: distance of the first collider hit
    along a ray, skipping hits whose body or collider lies under one of `exclude_prefixes` (the robot
    itself, characters). A thin adapter over `scenario.geometry.PhysxRaycaster`, the one filtered
    raycast of every HERA scene query (knock line of sight, perception, lidar, this chase camera), so
    the ignore rule is the same everywhere; `raycaster` (any `geometry.Raycaster`) replaces it in
    tests. Sim-only with the default raycaster (omni.physx, fetched on the first cast)."""
    from ..scenario.geometry import PhysxRaycaster

    caster = raycaster if raycaster is not None else PhysxRaycaster()
    prefixes = tuple(str(p).rstrip('/') for p in exclude_prefixes if p)
    distance_of = getattr(caster, 'distance', None)

    def first_hit(origin, direction, distance):
        if callable(distance_of):
            found = distance_of(origin, direction, distance, prefixes)
            return None if found is None else float(found)
        hit = caster.cast(origin, direction, distance, prefixes)
        return None if hit is None else float(hit.distance)

    return first_hit


class ChaseCamera:
    """Session-layer viewport camera that follows the robot base (updated every `update_every`
    control steps; the heading is low-pass filtered so turning in place does not whip the view).

    With `first_hit` (see `physx_first_hit`) the camera is kept on the robot's side of walls and
    doors: the segment from the look-at point back to the desired eye is ray cast and the eye is
    pulled in to `wall_margin` in front of the first hit (never closer than `min_distance`), the
    usual third-person-camera collision rule - kujiale's hallways are narrower than the offset."""

    def __init__(self, stage, path='/World/hera_chase_camera', update_every=4, yaw_smoothing=0.35,
                 focal_length=14.0, clipping=(0.03, 1000.0), first_hit=None, wall_margin=0.15, min_distance=0.35,
                 **offsets):
        from pxr import Gf, UsdGeom

        from .grasp import _session_edits

        self.stage, self.path = stage, path
        self.update_every = max(1, int(update_every))
        self.yaw_smoothing = float(yaw_smoothing)
        self.first_hit = first_hit
        self.wall_margin, self.min_distance = float(wall_margin), float(min_distance)
        self.offsets = dict(offsets)
        self._yaw = None
        self.eye = self.target = None
        self.occluded = False
        with _session_edits(stage):
            camera = UsdGeom.Camera.Define(stage, path)
            camera.CreateClippingRangeAttr(Gf.Vec2f(*clipping))
            camera.CreateFocalLengthAttr(float(focal_length))
            self._op = camera.MakeMatrixXform()

    def update(self, base_pose, step=None, force=False):
        if not force and step is not None and step % self.update_every:
            return False
        from pxr import Gf

        from .grasp import _session_edits

        position, orientation = base_pose
        yaw = _yaw_of(orientation)
        if self._yaw is None or force:
            self._yaw = yaw
        else:
            error = math.atan2(math.sin(yaw - self._yaw), math.cos(yaw - self._yaw))
            self._yaw += self.yaw_smoothing * error
        self.eye, self.target = chase_eye_target(position, self._yaw, **self.offsets)
        self.eye, self.occluded = self.unoccluded_eye(self.eye, self.target)
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*self.eye), Gf.Vec3d(*self.target), Gf.Vec3d(0, 0, 1))
        with _session_edits(self.stage):
            self._op.Set(view.GetInverse())
        return True


    def unoccluded_eye(self, eye, target):
        """(eye, occluded): `eye` moved towards `target` in front of the first collider between them."""
        return unoccluded_eye(eye, target, self.first_hit, self.wall_margin, self.min_distance)


def unoccluded_eye(eye, target, first_hit, wall_margin=0.15, min_distance=0.35):
    """(eye, occluded): `eye` moved towards `target` to `wall_margin` in front of the first collider
    between them (never closer than `min_distance`); unchanged without `first_hit` (`physx_first_hit`).
    The chase cameras' third-person collision rule."""
    if first_hit is None:
        return eye, False
    offset = np.asarray(eye, dtype=float) - np.asarray(target, dtype=float)
    length = float(np.linalg.norm(offset))
    if length < 1e-9:
        return eye, False
    direction = offset / length
    hit = first_hit(target, direction, length + wall_margin)
    if hit is None or hit >= length + wall_margin:
        return eye, False
    distance = max(min(length, hit - wall_margin), min_distance)
    return np.asarray(target, dtype=float) + direction * distance, True


def mouse_buttons_down():
    """True while any mouse button is held over Kit's main window (a viewport drag in progress)."""
    import carb.input
    import omni.appwindow

    mouse = omni.appwindow.get_default_app_window().get_mouse()
    iface = carb.input.acquire_input_interface()
    buttons = (carb.input.MouseInput.LEFT_BUTTON, carb.input.MouseInput.RIGHT_BUTTON, carb.input.MouseInput.MIDDLE_BUTTON)
    return any(iface.get_mouse_value(mouse, b) > 0 for b in buttons)


class KitCameraState:
    """Minimal adapter over `omni.kit.viewport.utility.camera_state.ViewportCameraState` (numpy in/out),
    so `FollowCamera` can be unit-tested with a fake. Moves go through Kit's own commands, the same ones
    its camera manipulator uses, so they compose with the operator's mouse navigation."""

    def __init__(self, path, viewport):
        self.path, self.viewport = path, viewport

    def _state(self):
        from omni.kit.viewport.utility.camera_state import ViewportCameraState

        return ViewportCameraState(self.path, self.viewport)

    def eye_target(self):
        state = self._state()
        return np.array(state.position_world, dtype=float), np.array(state.target_world, dtype=float)

    def place(self, eye, target):
        """Camera at `eye` looking at `target` (Kit's up axis, no roll)."""
        from pxr import Gf

        state = self._state()
        state.set_position_world(Gf.Vec3d(*(float(v) for v in eye)), False)
        state.set_target_world(Gf.Vec3d(*(float(v) for v in target)), True)

    def translate(self, delta):
        """Move the camera and its centre of interest by `delta`, keeping the orientation."""
        from pxr import Gf

        state = self._state()
        target = np.array(state.target_world, dtype=float) + np.asarray(delta, dtype=float)
        state.set_target_world(Gf.Vec3d(*(float(v) for v in target)), False)


class FollowCamera:
    """Kit's own perspective camera (`/OmniverseKit_Persp`) following the robot base, with full viewport
    mouse navigation: right-drag look, Alt + left-drag orbit, middle-drag pan, scroll zoom.

    The rigid `ChaseCamera` re-authors its own session-layer camera every few steps. A mouse drag on it
    had no visible effect: Kit writes navigation of cameras other than /OmniverseKit_* into the root
    layer, which the chase camera's session opinion shadows. So the operator could never choose an
    angle, which also made the view useless for recording (user report, 2026-09-30). This camera is the
    one Kit's manipulator navigates. Each update applies only the base's motion since the last applied
    update to the camera's *current* eye and centre of interest: the translation, plus a
    `yaw_follow`-weighted share of the base's yaw change, rotated about the base. The angle and distance
    the operator chose are kept while the robot drives.

    Updates pause while a mouse button is held: Kit rebuilds the camera from the pose where the drag
    began, so a move applied mid-drag would be lost. The base motion then catches up after the release.
    Updates also pause while `enabled` is False. `enable()` re-anchors at the current base pose, so the
    view does not jump when following resumes.

    `ViewportCameras` keeps following off unless the operator switches it on (`set_follow`): by default
    view 1 is a static camera that only the mouse moves (user request 2026-09-30, recording a scene from
    a fixed spot while the robot approaches). The camera is still seeded behind the robot at start and
    by `ViewportCameras.recenter`."""

    def __init__(self, viewport=None, path=None, update_every=4, yaw_follow=0.35, camera_state=None,
                 buttons_down=None, first_hit=None, wall_margin=0.15, min_distance=0.35, **offsets):
        path = path or FREE_CAMERA_PATH
        self.first_hit = first_hit  # `physx_first_hit`: `seed` places the eye in front of walls
        self.wall_margin, self.min_distance = float(wall_margin), float(min_distance)
        self.path = path
        self.update_every = max(1, int(update_every))
        self.yaw_follow = float(np.clip(yaw_follow, 0.0, 1.0))
        self.offsets = dict(offsets)
        self._camera = camera_state or KitCameraState(path, viewport)
        self._buttons_down = buttons_down or mouse_buttons_down
        self.enabled = True
        self._anchor = None  # (base position (3,), anchor yaw) of the last applied update
        self.eye = self.target = None
        self.last_error = None

    def seed(self, base_pose):
        """Put the camera at the chase offset behind the base (`chase_eye_target`), pulled in front of the
        first wall between the base and that eye (`unoccluded_eye`, with `first_hit`), and anchor there.
        Without the pull-in the start view of kujiale_0228 was the back of a living-room wall."""
        position, orientation = base_pose
        position = np.asarray(position, dtype=float)
        yaw = _yaw_of(orientation)
        eye, target = (np.asarray(v, dtype=float) for v in chase_eye_target(position, yaw, **self.offsets))
        self.eye, self.target = unoccluded_eye(eye, target, self.first_hit, self.wall_margin, self.min_distance)[0], target
        self._camera.place(self.eye, self.target)
        self._anchor = (position.copy(), yaw)

    def enable(self, enabled=True):
        self.enabled = bool(enabled)
        self._anchor = None  # re-anchor on the next update: resuming never moves the view

    def update(self, base_pose, step=None, force=False):
        if not self.enabled:
            return False
        if not force and step is not None and step % self.update_every:
            return False
        position, orientation = base_pose
        position = np.asarray(position, dtype=float)
        yaw = _yaw_of(orientation)
        if self._anchor is None:
            self._anchor = (position.copy(), yaw)
            return False
        try:
            if self._buttons_down():
                return False  # a drag in progress: keep the anchor, catch up after the release
        except Exception:
            pass
        anchor_position, anchor_yaw = self._anchor
        yaw_error = math.atan2(math.sin(yaw - anchor_yaw), math.cos(yaw - anchor_yaw))
        if abs(yaw_error) <= 1e-4:
            dyaw = 0.0
        elif abs(yaw_error) < 1e-2:
            dyaw = yaw_error  # finish the last hundredth of a radian instead of creeping towards it
        else:
            dyaw = self.yaw_follow * yaw_error
        delta = position - anchor_position
        if float(np.linalg.norm(delta)) < 1e-5 and dyaw == 0.0:
            return False
        try:
            if dyaw == 0.0:
                self._camera.translate(delta)
            else:
                eye, target = self._camera.eye_target()
                c, s = math.cos(dyaw), math.sin(dyaw)
                rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                self._camera.place(position + rotation @ (eye - anchor_position),
                                   position + rotation @ (target - anchor_position))
        except Exception as exc:  # the viewport or camera went away: stop following, keep the demo running
            self.last_error = repr(exc)
            self.enabled = False
            return False
        self._anchor = (position.copy(), anchor_yaw + dyaw)
        try:
            self.eye, self.target = self._camera.eye_target()
        except Exception:
            pass
        return True


def find_camera_prims(stage, root_path, names):
    """{role: camera prim path} for `names` ({role: prim name or root-relative path}) under
    `root_path`, searching through instance proxies (robot links are often instanced). Roles whose
    camera does not exist are left out."""
    from pxr import Usd, UsdGeom

    found, wanted = {}, {}
    for role, name in (names or {}).items():
        if '/' in name:
            prim = stage.GetPrimAtPath(f'{root_path}/{name}')
            if prim and prim.IsValid() and prim.IsA(UsdGeom.Camera):
                found[role] = str(prim.GetPath())
        else:
            wanted.setdefault(name, role)
    root = stage.GetPrimAtPath(root_path)
    if wanted and root and root.IsValid():
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            role = wanted.get(prim.GetName())
            if role is not None and role not in found and prim.IsA(UsdGeom.Camera):
                found[role] = str(prim.GetPath())
    return found


CAMERA_LOCK_ATTRIBUTE = 'omni:kit:cameraLock'
# Kit's own perspective camera. Kit's camera manipulator writes navigation into the session layer only
# for the /OmniverseKit_* cameras (omni.kit.manipulator.camera usd_camera_manipulator._get_target_layer);
# on any other camera it writes to the edit target (the root layer), where a session-layer opinion
# such as the chase camera's matrix shadows it: orbit/fly on the chase view had no visible effect.
FREE_CAMERA_PATH = '/OmniverseKit_Persp'
FREE_ROLE = 'free'
DEFAULT_VIEWPORT_RESOLUTION = (1280, 720)
# Kit's fly-mode speed (RMB + W/A/S/D/Q/E). While the robot is driven, W/A/S/D are robot keys, so an
# operator who holds RMB to look around while driving would also fly the camera. Kit reads the setting
# as `value or 1`, so 0 means "default", not "off": a tiny positive speed disables flying and keeps
# RMB look. The operator's own speed is restored in camera mode (T) and at shutdown.
FLY_SPEED_SETTING = '/persistent/app/viewport/camMoveVelocity'
ROBOT_MODE_FLY_SPEED = 1e-6


def viewport_resolution_for(sensor_resolution, bound=DEFAULT_VIEWPORT_RESOLUTION):
    """Viewport render resolution with the sensor's aspect that fits in `bound` (even sizes).

    The viewport renders through the sensor prim with that prim's horizontal aperture across its own
    width, so at the fixed 16:9 viewport a portrait head camera (360 x 640, 42.5 deg across the 360 px)
    showed only a central band of what the policy image contains. With the sensor's aspect the
    viewport shows the sensor's full field of view: head (360, 640) -> (404, 720), nav (480, 300) ->
    (1152, 720), gripper (640, 360) -> (1280, 720)."""
    width, height = (float(v) for v in sensor_resolution)
    if width <= 0 or height <= 0:
        raise ValueError(f'sensor resolution must be positive, got {sensor_resolution}')
    scale = min(float(bound[0]) / width, float(bound[1]) / height)
    return (max(2, int(round(width * scale / 2.0)) * 2), max(2, int(round(height * scale / 2.0)) * 2))


def lock_viewport_cameras(stage, paths):
    """Author `omni:kit:cameraLock = True` (session layer) on the camera prims `paths`, which Kit's
    viewport camera manipulator honours (no tumble / look / pan / zoom / fly: viewport_camera_manipulator.py).
    Used on the robot's sensor prims when the viewport looks through them, so a stray mouse drag or
    scroll cannot re-author the sensor mount that HeraCamera and the visibility tracker read. It does
    not stop Kit's F (frame, FramePrimsCommand ignores the lock). Returns the paths locked."""
    from pxr import Sdf

    from .grasp import _session_edits

    locked = []
    with _session_edits(stage):
        for path in paths:
            prim = stage.GetPrimAtPath(str(path))
            if not prim or not prim.IsValid() or prim.IsInstanceProxy():
                continue  # nothing to author on (an instance proxy cannot hold an opinion)
            attribute = prim.GetAttribute(CAMERA_LOCK_ATTRIBUTE)
            if not attribute:
                attribute = prim.CreateAttribute(CAMERA_LOCK_ATTRIBUTE, Sdf.ValueTypeNames.Bool)
            attribute.Set(True)
            locked.append(str(path))
    return locked


def seed_kit_camera(path, eye, target, viewport):
    """Put Kit's camera `path` at `eye` looking at `target` with Kit's own helper (it also sets the
    camera's centre of interest, so orbit turns about `target`)."""
    from omni.kit.viewport.utility.camera_state import ViewportCameraState
    from pxr import Gf

    state = ViewportCameraState(path, viewport)
    state.set_position_world(Gf.Vec3d(*(float(v) for v in eye)), False)
    state.set_target_world(Gf.Vec3d(*(float(v) for v in target)), True)


class ViewportCameras:
    """Switch the active viewport among named cameras ({role: prim path}); `chase` (optional
    ChaseCamera, moved by `update`, or a `FollowCamera`, which moves only while `follow_on`).

    `resolutions` ({role: (w, h)}) sets the viewport render resolution per role (a robot sensor's
    aspect, `viewport_resolution_for`); other roles get `default_resolution` (None: leave it).
    `enter_free()` switches to Kit's free camera (`free_camera`, `/OmniverseKit_Persp`) seeded from the
    chase camera's eye and target (else from the active camera's pose), for camera mode; `leave_free()`
    returns to the role that was active before. `seed_camera(path, eye, target, viewport)` places the
    free camera (default `seed_kit_camera`; tests pass a recorder)."""

    def __init__(self, cameras, chase=None, viewport=None, resolutions=None, default_resolution=None,
                 free_camera=FREE_CAMERA_PATH, seed_camera=None, settings=None):
        self.cameras = dict(cameras)
        self.chase = chase
        self._viewport = viewport
        self.resolutions = {k: tuple(int(x) for x in v) for k, v in (resolutions or {}).items()}
        self.default_resolution = None if default_resolution is None else tuple(int(x) for x in default_resolution)
        self.free_camera = free_camera
        self._seed_camera = seed_camera or seed_kit_camera
        self._settings = settings
        self._user_fly_speed = None
        self._resume_role = None
        self.last_error = None
        self.active = None
        # Whether view 1 follows the robot (`FollowCamera`). Off by default: the view stays where the
        # operator put it until they move it or switch following on (user request 2026-09-30: film P2
        # entering the bathroom from the hallway end while the robot approaches).
        self.follow_on = False

    @property
    def follow(self):
        """The `FollowCamera` behind the 'chase' role, or None (rigid `ChaseCamera` or no chase view)."""
        return self.chase if isinstance(self.chase, FollowCamera) else None

    # -- Kit fly speed (see FLY_SPEED_SETTING) -------------------------------------------------------
    def _get_settings(self):
        if self._settings is None:
            import carb.settings

            self._settings = carb.settings.get_settings()
        return self._settings

    def _robot_mode_fly(self):
        """Robot control: no camera flight, so W/A/S/D with RMB held drive the robot only."""
        if self.follow is None:
            return
        try:
            settings = self._get_settings()
            current = settings.get(FLY_SPEED_SETTING)
            if current is not None and float(current) > 10 * ROBOT_MODE_FLY_SPEED:
                self._user_fly_speed = float(current)
            settings.set(FLY_SPEED_SETTING, ROBOT_MODE_FLY_SPEED)
        except Exception as exc:
            self.last_error = repr(exc)

    def _restore_fly(self):
        """Camera mode / shutdown: the operator's own fly speed back (Kit's default when none was seen)."""
        if self.follow is None:
            return
        try:
            settings = self._get_settings()
            if self._user_fly_speed is not None:
                settings.set(FLY_SPEED_SETTING, self._user_fly_speed)
            elif float(settings.get(FLY_SPEED_SETTING) or 0.0) <= 10 * ROBOT_MODE_FLY_SPEED:
                settings.set(FLY_SPEED_SETTING, 1.0)
        except Exception as exc:
            self.last_error = repr(exc)

    def close(self):
        self._restore_fly()

    def roles(self):
        return tuple(self.cameras)

    def _get_viewport(self):
        if self._viewport is None:
            from omni.kit.viewport.utility import get_active_viewport

            self._viewport = get_active_viewport()
        return self._viewport

    def _set_resolution(self, viewport, role):
        resolution = self.resolutions.get(role, self.default_resolution)
        if resolution is not None and tuple(getattr(viewport, 'resolution', ()) or ()) != resolution:
            viewport.resolution = resolution

    def switch(self, role):
        path = self.cameras.get(role)
        if path is None:
            return False
        viewport = self._get_viewport()
        if viewport is None:
            return False
        viewport.camera_path = path
        self._set_resolution(viewport, role)
        self.active = role
        if self.follow is not None:
            self._apply_follow()
            self._robot_mode_fly()
        return True

    def _apply_follow(self):
        """Follow only while view 1 is shown, following is on and the operator is not flying."""
        follow = self.follow
        if follow is None:
            return
        want = bool(self.follow_on) and self.active == 'chase'
        if want != follow.enabled:
            follow.enable(want)  # enabling re-anchors: following starts from wherever the view is (no jump)

    def set_follow(self, on):
        """Switch view 1's following on or off (showing view 1 when turning it on). Returns the state."""
        if self.follow is None:
            return False
        self.follow_on = bool(on)
        if self.follow_on and self.active not in ('chase', FREE_ROLE):
            self.switch('chase')
        self._apply_follow()
        return self.follow_on

    def toggle_follow(self):
        return self.set_follow(not self.follow_on)

    def recenter(self, base_pose):
        """Put view 1 back at its chase offset behind the robot (showing view 1). The one move of the
        navigable view 1 that is not the operator's mouse: it happens only when asked for (1 again on
        view 1, or the panel button). False without a `FollowCamera` (the rigid chase view is always
        behind the robot)."""
        follow = self.follow
        if follow is None:
            return False
        if self.active != 'chase' and not self.switch('chase'):
            return False
        try:
            follow.seed(base_pose)
        except Exception as exc:
            self.last_error = repr(exc)
            return False
        return True

    def _current_eye_target(self, viewport):
        """Eye and a point 2 m ahead of the camera the viewport looks through (USD cameras look along -Z)."""
        from pxr import Gf, Usd, UsdGeom

        prim = viewport.stage.GetPrimAtPath(str(viewport.camera_path))
        matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        eye = matrix.Transform(Gf.Vec3d(0, 0, 0))
        ahead = matrix.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized()
        return list(eye), list(eye + 2.0 * ahead)

    def enter_free(self, eye=None, target=None):
        """Look through the free camera (camera mode). True when the viewport now uses it.

        With a `FollowCamera` view 1 already is Kit's free camera: camera mode (fly mode) shows view 1
        where the operator left it, stops any following and restores the fly speed. It is never re-seeded,
        also not from a robot view: the angle set up for a recording survives a look through the head
        camera. `eye`/`target` place the free camera explicitly."""
        if self.active == FREE_ROLE:
            return True
        viewport = self._get_viewport()
        if viewport is None or not self.free_camera:
            return False
        follow = self.follow
        if follow is not None and eye is None and target is None:
            self._resume_role = self.active
            viewport.camera_path = self.free_camera
            self._set_resolution(viewport, FREE_ROLE)
            self.active = FREE_ROLE
            self._apply_follow()  # flying: never follow
            self._restore_fly()
            return True
        try:
            if eye is None or target is None:
                if self.chase is not None and self.chase.eye is not None and self.active == 'chase':
                    eye, target = self.chase.eye, self.chase.target
                else:
                    eye, target = self._current_eye_target(viewport)
            self._seed_camera(self.free_camera, eye, target, viewport)
        except Exception as exc:  # no Kit camera helper / no free camera prim: stay where we are
            self.last_error = repr(exc)
            return False
        self._resume_role = self.active
        viewport.camera_path = self.free_camera
        self._set_resolution(viewport, FREE_ROLE)
        self.active = FREE_ROLE
        if follow is not None:
            self._apply_follow()
            self._restore_fly()
        return True

    def leave_free(self):
        """Back to the role active before `enter_free` (False when not in the free view)."""
        if self.active != FREE_ROLE:
            return False
        role = self._resume_role if self._resume_role in self.cameras else next(iter(self.cameras), None)
        self._resume_role = None
        return bool(role) and self.switch(role)

    def update(self, base_pose, step=None, force=False):
        if self.chase is None or (self.follow is not None and self.active == FREE_ROLE):
            return False
        return self.chase.update(base_pose, step=step, force=force)


# ----------------------------------------------------------------------
# picture-in-picture robot cameras
# ----------------------------------------------------------------------

def robot_sensor_entry(obs):
    """The `sensors` dict of the robot in an observation ({robot: {..., 'sensors': {...}}} or
    {..., 'sensors': {...}}), or {}."""
    if not isinstance(obs, dict):
        return {}
    if isinstance(obs.get('sensors'), dict):
        return obs['sensors']
    for value in obs.values():
        if isinstance(value, dict) and isinstance(value.get('sensors'), dict):
            return value['sensors']
    return {}


def sensor_rgba(sensors, name):
    """(H, W, 4) uint8 contiguous RGBA of camera sensor `name` in `sensors`, or None while it has no
    frame (the first rendered frames after a reset are empty; `valid` False)."""
    data = sensors.get(name) if isinstance(sensors, dict) else None
    if not isinstance(data, dict) or data.get('valid') is False:
        return None
    image = data.get('rgba')
    if image is None:
        image = data.get('rgb')
    image = None if image is None else np.asarray(image)
    if image is None or image.ndim != 3 or image.size == 0:
        return None
    if image.shape[2] == 3:
        image = np.concatenate([image, np.full(image.shape[:2] + (1,), 255, dtype=image.dtype)], axis=2)
    return np.ascontiguousarray(image.astype(np.uint8, copy=False))


class RobotCameraWindow:
    """Picture-in-picture window with what the robot's cameras see, next to the main viewport.

    The images are the robot's own sensor frames (`HeraCamera` RGB, the images a policy receives),
    copied into `omni.ui` byte-image providers every `update_every` control steps. No extra render
    product is created. The window floats over the lower-left corner of the viewport and can be moved,
    resized or toggled with `set_visible`."""

    LABEL_HEIGHT = 16
    CHROME = (16, 44)  # window frame + title bar + label row (px, logical)

    def __init__(self, cameras, title='Robot cameras', update_every=6, image_height=None, labels=None,
                 aspects=None, max_viewport_fraction=0.3):
        import omni.ui as ui

        self.cameras = dict(cameras)  # {role: sensor name}
        self.update_every = max(1, int(update_every))
        self.labels = dict(labels or {})
        # width / height per role (the sensor resolutions); portrait head, landscape gripper by default
        self.aspects = {role: float((aspects or {}).get(role, 9 / 16 if role == 'head' else 16 / 9)) for role in self.cameras}
        self._providers = {role: ui.ByteImageProvider() for role in self.cameras}
        self._sizes = {}
        self.frames = {role: 0 for role in self.cameras}  # frames shown per camera (tests read it)
        viewport = None
        try:
            viewport = ui.Workspace.get_window('Viewport')
        except Exception:
            viewport = None
        if image_height is None:
            # small enough to leave the viewport centre free for mouse navigation (a first, larger window
            # sat under the centre and took the probe's RMB / Alt+LMB drags)
            height = float(viewport.height) if viewport is not None and viewport.height > 0 else 600.0
            image_height = max(120.0, min(220.0, max_viewport_fraction * height))
        self.image_height = float(image_height)
        widths = {role: int(round(self.image_height * self.aspects[role])) for role in self.cameras}
        width = sum(widths.values()) + 8 * (len(widths) - 1) + self.CHROME[0]
        height = self.image_height + self.LABEL_HEIGHT + self.CHROME[1]
        position = {}
        if viewport is not None:
            # the viewport's bottom-left corner, clear of the axis gizmo and the unit label row
            position = {'position_x': float(viewport.position_x) + 12.0,
                        'position_y': float(viewport.position_y + viewport.height) - height - 36.0}
        self._window = ui.Window(title, width=width, height=height, **position)
        with self._window.frame:
            with ui.HStack(spacing=8):
                for role in self.cameras:
                    with ui.VStack(width=widths[role], spacing=0):
                        ui.Label(self.labels.get(role, role), height=self.LABEL_HEIGHT)
                        ui.ImageWithProvider(self._providers[role], width=widths[role], height=self.image_height,
                                             fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)
        self.visible = True

    def update(self, obs, step, robot_sensors=None):
        """Show the cameras' latest frames from observation `obs` (a camera missing there is read from
        `robot_sensors`, {name: sensor}, when given). Returns how many images were refreshed."""
        if not self.visible or (step is not None and step % self.update_every):
            return 0
        sensors = robot_sensor_entry(obs)
        shown = 0
        for role, name in self.cameras.items():
            image = sensor_rgba(sensors, name)
            if image is None and robot_sensors and name in robot_sensors and name not in sensors:
                try:
                    image = sensor_rgba({name: robot_sensors[name].get_data()}, name)
                except Exception:
                    image = None
            if image is None:
                continue
            h, w = image.shape[:2]
            self._providers[role].set_data_array(image, [w, h])
            self._sizes[role] = (w, h)
            self.frames[role] += 1
            shown += 1
        return shown

    def set_visible(self, visible):
        self.visible = bool(visible)
        self._window.visible = self.visible
        return self.visible

    def toggle(self):
        return self.set_visible(not self.visible)

    def close(self):
        try:
            self._window.destroy()
        except Exception:
            pass

