"""Social-action modes: how the policy may *select* an existing social action (eval-modes design §4.1, §4.7).

HERA's social beats (knock, ask to enter, present a substitute, hand over, operate a joint) have one
implementation each (`scenario.social`, `ScenarioManager._act_handover`, `_delegate`). A mode only says
which *selection channels* are open for that action:

========== =========================================== ==================================================
action     values                                      meaning
========== =========================================== ==================================================
knock      ``command`` (default) | ``gesture`` |        command: the ``knock`` action only; gesture: the
           ``either``                                  robot's own taps on the door (`scenario.gestures`),
                                                       the ``knock`` command -> ``unsupported_action``
ask_entry  ``command`` | ``with_knock`` | ``either``    with_knock: every valid knock (command or gesture)
                                                       is a compound knock + ask (MECH §3) and an explicit
                                                       ask -> ``unsupported_action``; either: explicit asks
                                                       stay and a *gesture* knock also asks
present    ``command`` | ``gesture`` | ``either``       gesture: holding the actual item out toward the
                                                       person = present + ask_substitute
handover   ``command`` | ``gesture`` | ``either``       gesture: a ``release`` near a person = handover
operate    ``command`` | ``gesture`` | ``either``       gesture: grip a handle and pull / push (built last,
                                                       off by default: no shorthand turns it on)
========== =========================================== ==================================================

Shorthands (`SHORTHANDS`) expand in `resolve_social_modes`; a dict overrides the shorthand per action
(``{"mode": "gesture", "operate": "gesture"}``), a string ``"knock=gesture,present=either"`` too.
Unknown actions and values raise `ValueError`.

Every other rule stays where it was: a gesture ends in the same completion code as the command, so
no MECH check can be switched off by a mode (invariant I5). What a mode *does* relax is listed by
`mech_relaxations` (the evaluator's ``mode.mech_relaxations``, invariant I8); `public_mode_spec` is
the policy-facing description (body terms only: no world coordinates, no occupancy, no skills).

`validate_eval_modes(cfg)` checks the modes, the gesture blocks (`scenario.gestures`), the latch,
auto-acknowledgement, the ``progress.beats`` (`scenario.progress.validate_progress`) and the ``skills``
(`scenario.skills.validate_skills`) (error strings, like `scene_build.validate_episode_config`); further
blocks can register their own checks in `EVAL_MODE_VALIDATORS`.

Pure Python; importable before SimulationApp.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

SOCIAL_MODE_ACTIONS = ('knock', 'ask_entry', 'present', 'handover', 'operate')
COMMAND = 'command'
GESTURE = 'gesture'
EITHER = 'either'
WITH_KNOCK = 'with_knock'
MODE_VALUES: Dict[str, Tuple[str, ...]] = {
    'knock': (COMMAND, GESTURE, EITHER),
    'ask_entry': (COMMAND, WITH_KNOCK, EITHER),
    'present': (COMMAND, GESTURE, EITHER),
    'handover': (COMMAND, GESTURE, EITHER),
    'operate': (COMMAND, GESTURE, EITHER),
}
SHORTHANDS: Dict[str, Dict[str, str]] = {
    COMMAND: {'knock': COMMAND, 'ask_entry': COMMAND, 'present': COMMAND, 'handover': COMMAND, 'operate': COMMAND},
    GESTURE: {'knock': GESTURE, 'ask_entry': WITH_KNOCK, 'present': GESTURE, 'handover': GESTURE, 'operate': COMMAND},
    EITHER: {'knock': EITHER, 'ask_entry': EITHER, 'present': EITHER, 'handover': EITHER, 'operate': COMMAND},
}
DEFAULT_MODES = dict(SHORTHANDS[COMMAND])

#: Structured action types (and ``say`` intents) each mode can disable (-> ``unsupported_action``).
ARTICULATION_COMMANDS = ('operate', 'open', 'close')

#: auto-acknowledgement defaults (design §4.7): replies, 10 s after delivery
AUTO_ACK_DEFAULT = {'kinds': ('reply',), 'after_s': 10.0, 'allow_instruction_ack': False}
AUTO_ACK_KEYS = ('kinds', 'after_s', 'allow_instruction_ack')

#: extra validators of other eval-modes blocks (progress, skills): ``fn(cfg) -> [error, ...]``
EVAL_MODE_VALIDATORS: List[Callable[[Mapping[str, Any]], List[str]]] = []


# ----------------------------------------------------------------------
# modes
# ----------------------------------------------------------------------

def _parse_mode_string(text: str) -> Dict[str, Any]:
    """``"gesture"`` -> {'mode': 'gesture'}; ``"knock=gesture,present=either"`` -> per-action dict."""
    text = str(text).strip()
    if '=' not in text:
        return {'mode': text}
    out: Dict[str, Any] = {}
    for part in text.split(','):
        part = part.strip()
        if not part:
            continue
        key, sep, value = part.partition('=')
        if not sep:
            raise ValueError(f'social mode {text!r}: expected action=value pairs, got {part!r}')
        out[key.strip()] = value.strip()
    return out


def resolve_social_modes(spec: Any = None) -> Dict[str, str]:
    """{action: mode} for every `SOCIAL_MODE_ACTIONS` entry (module docstring). None -> all command."""
    if spec is None:
        return dict(DEFAULT_MODES)
    if isinstance(spec, str):
        spec = _parse_mode_string(spec)
    if not isinstance(spec, Mapping):
        raise ValueError(f'social modes must be a shorthand string or a dict, got {spec!r}')
    spec = {k: v for k, v in spec.items() if not str(k).startswith('_')}
    shorthand = spec.pop('mode', None)
    if shorthand is None:
        shorthand = COMMAND
    if shorthand not in SHORTHANDS:
        raise ValueError(f'unknown social mode shorthand {shorthand!r} (known: {sorted(SHORTHANDS)})')
    out = dict(SHORTHANDS[shorthand])
    for action, value in spec.items():
        if action not in MODE_VALUES:
            raise ValueError(f'unknown social-mode action {action!r} (known: {list(SOCIAL_MODE_ACTIONS)})')
        if value not in MODE_VALUES[action]:
            raise ValueError(f'social mode {action}={value!r}: expected one of {list(MODE_VALUES[action])}')
        out[action] = str(value)
    return out


def gesture_enabled(modes: Mapping[str, str], action: str) -> bool:
    """True when the gesture channel of `action` is open (``gesture`` / ``either``)."""
    return modes.get(action, COMMAND) in (GESTURE, EITHER)


def any_gesture(modes: Mapping[str, str]) -> bool:
    return any(gesture_enabled(modes, a) for a in ('knock', 'present', 'handover', 'operate'))


def is_default(modes: Mapping[str, str]) -> bool:
    return dict(modes) == DEFAULT_MODES


def compound_ask(modes: Mapping[str, str], via: str) -> bool:
    """Whether a valid knock selected through `via` ('command' | 'gesture') also asks to enter."""
    value = modes.get('ask_entry', COMMAND)
    if value == WITH_KNOCK:
        return True
    return value == EITHER and via == GESTURE


def command_disabled(modes: Mapping[str, str], action: Mapping[str, Any]) -> Optional[str]:
    """The mode that disables this structured action (-> generic ``unsupported_action``), else None."""
    atype = action.get('type')
    if atype == 'knock' and modes.get('knock') == GESTURE:
        return 'knock'
    if atype == 'ask_entry' and modes.get('ask_entry') == WITH_KNOCK:
        return 'ask_entry'
    if atype == 'present' and modes.get('present') == GESTURE:
        return 'present'
    if atype == 'handover' and modes.get('handover') == GESTURE:
        return 'handover'
    if atype in ARTICULATION_COMMANDS and modes.get('operate') == GESTURE:
        return 'operate'
    if atype == 'say':
        intent = action.get('intent', action.get('arg'))
        if intent == 'ask_entry' and modes.get('ask_entry') == WITH_KNOCK:
            return 'ask_entry'
        if intent == 'ask_substitute' and modes.get('present') == GESTURE:
            return 'present'
    return None


def disabled_commands(modes: Mapping[str, str]) -> List[str]:
    """Structured action types a mode turns off (the teleop keys / panel buttons to drop)."""
    out = []
    if modes.get('knock') == GESTURE:
        out.append('knock')
    if modes.get('ask_entry') == WITH_KNOCK:
        out.append('ask_entry')
    if modes.get('present') == GESTURE:
        out.append('present')
    if modes.get('handover') == GESTURE:
        out.append('handover')
    if modes.get('operate') == GESTURE:
        out.extend(ARTICULATION_COMMANDS)
    return out


def mode_overrides(social_mode: Any = None, auto_ack: Any = None) -> Dict[str, Any]:
    """Deep-merge patch for the episode config selecting `social_mode` / `auto_ack` (None = keep the
    JSON's; ``auto_ack=False`` = off). The patch is what `HeraEnvConfig.social_mode` / teleop
    ``--social-mode`` write (`ScenarioManager(overrides=...)`, `EpisodeRuntimeFactory(overrides=...)`)."""
    social: Dict[str, Any] = {}
    if social_mode is not None:
        resolve_social_modes(social_mode)  # fail early on a bad value
        social['modes'] = social_mode
    if auto_ack is not None:
        social['auto_ack'] = None if auto_ack is False else auto_ack
        resolve_auto_ack(social['auto_ack'])
    return {'social': social} if social else {}


def strip_mode_overrides(overrides: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """`overrides` without the ``social.modes`` / ``social.auto_ack`` a previous `mode_overrides` wrote (a
    reconfigure replaces them instead of merging onto them)."""
    import copy

    out = copy.deepcopy(dict(overrides or {}))
    social = dict(out.get('social') or {})
    social.pop('modes', None)
    social.pop('auto_ack', None)
    if social:
        out['social'] = social
    else:
        out.pop('social', None)
    return out


# ----------------------------------------------------------------------
# auto-acknowledgement
# ----------------------------------------------------------------------

def resolve_auto_ack(spec: Any) -> Optional[Dict[str, Any]]:
    """None / False -> off; True -> replies after 10 s; a number -> replies after that many seconds;
    a dict ``{kinds, after_s, allow_instruction_ack}`` -> as given. ``instruction`` in ``kinds``
    needs ``allow_instruction_ack: true`` (MECH §4 "Do not withhold an already delivered request")."""
    if spec is None or spec is False:
        return None
    if spec is True:
        return {'kinds': list(AUTO_ACK_DEFAULT['kinds']), 'after_s': AUTO_ACK_DEFAULT['after_s'],
                'allow_instruction_ack': False}
    if isinstance(spec, (int, float)):
        after = float(spec)
        spec = {'after_s': after}
    if not isinstance(spec, Mapping):
        raise ValueError(f'social.auto_ack must be null, true, a number or a dict, got {spec!r}')
    spec = {k: v for k, v in spec.items() if not str(k).startswith('_')}
    unknown = sorted(set(spec) - set(AUTO_ACK_KEYS))
    if unknown:
        raise ValueError(f'social.auto_ack: unknown keys {unknown} (allowed {list(AUTO_ACK_KEYS)})')
    kinds = spec.get('kinds', AUTO_ACK_DEFAULT['kinds'])
    if isinstance(kinds, str):
        kinds = [kinds]
    kinds = [str(k) for k in kinds]
    after = float(spec.get('after_s', AUTO_ACK_DEFAULT['after_s']))
    if not after >= 0.0:
        raise ValueError(f'social.auto_ack.after_s must be >= 0, got {after}')
    allow = bool(spec.get('allow_instruction_ack', False))
    if 'instruction' in kinds and not allow:
        raise ValueError("social.auto_ack: kind 'instruction' needs allow_instruction_ack: true (a relaxation of MECH §4)")
    if not kinds:
        raise ValueError('social.auto_ack.kinds is empty')
    return {'kinds': kinds, 'after_s': after, 'allow_instruction_ack': allow}


# ----------------------------------------------------------------------
# transparency: what each active option relaxes (I8)
# ----------------------------------------------------------------------

def _gesture_numbers(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """The resolved gesture configs of `cfg` (defaults applied), for the notes."""
    from .gestures import resolve_gesture_configs

    try:
        return resolve_gesture_configs(cfg)
    except Exception:  # noqa: BLE001 - notes only; validation reports the error
        return {}


def mech_relaxations(cfg: Mapping[str, Any], skill: Optional[Mapping[str, Any]] = None,
                     modes: Optional[Mapping[str, str]] = None,
                     auto_ack: Any = 'config') -> List[Dict[str, Any]]:
    """Every active non-default option with the MECH clause it touches (``relaxes``: True when the
    clause is relaxed, False when the option is only another way to select a fully checked action).
    `skill` (optional, the skills stream) adds its declared relaxations (``skill['mech_relaxations']``)."""
    social = dict(cfg.get('social') or {})
    modes = dict(modes) if modes is not None else resolve_social_modes(social.get('modes'))
    ack = resolve_auto_ack(social.get('auto_ack')) if auto_ack == 'config' else resolve_auto_ack(auto_ack)
    numbers = _gesture_numbers(cfg) if any_gesture(modes) else {}
    out: List[Dict[str, Any]] = []
    knock = numbers.get('knock')
    if gesture_enabled(modes, 'knock'):
        detail = ''
        if knock is not None:
            detail = (f' (>= {knock.min_taps} taps within {knock.window_s:g} s, {knock.release_m * 100:g} cm retreats, '
                      f'base stopped, facing along the {knock.facing_axis} axis; door {knock.leaf_contact} while closed)')
        out.append({'option': f'knock={modes["knock"]}', 'mech': '§3', 'relaxes': True,
                    'note': "knock selected by the robot's own taps on the door patch" + detail +
                            "; the tap movement is the robot's action and decides success (MECH §3 treats a hand "
                            'movement as decoration); no impulse opens the door'})
    if modes.get('ask_entry') == WITH_KNOCK:
        out.append({'option': 'ask_entry=with_knock', 'mech': '§3', 'relaxes': False,
                    'note': 'compound knock + ask (MECH §3 allows it; both logged, same spatial checks); explicit asks '
                            'disabled'})
    elif modes.get('ask_entry') == EITHER:
        out.append({'option': 'ask_entry=either', 'mech': '§3', 'relaxes': False,
                    'note': 'a gesture knock is a compound knock + ask; explicit asks stay available'})
    present = numbers.get('present')
    if gesture_enabled(modes, 'present'):
        detail = ''
        if present is not None:
            detail = (f' for {present.dwell_s:g} s at {present.min_offer_m:g}-{present.offer_range_m:g} m from where the '
                      f'person takes things, after a {present.approach_m * 100:g} cm arm offer motion')
        out.append({'option': f'present={modes["present"]}', 'mech': '§7', 'relaxes': True,
                    'note': 'holding the actual item out, still' + detail + ', is the substitution question (the verbal '
                            'ask is implied); range, room, rule and once-only checks unchanged'})
    handover = numbers.get('handover')
    if gesture_enabled(modes, 'handover'):
        rng = f'{handover.range_m:g} m' if handover is not None and handover.range_m is not None else 'the handover range'
        out.append({'option': f'handover={modes["handover"]}', 'mech': '§6', 'relaxes': False,
                    'note': f'physical reception within {rng} requires a configured receiving-hand backend '
                            'and measured support after release; capsule-only characters are unsupported. '
                            'An ordinary release still opens the robot fingers.'})
    operate = numbers.get('operate')
    if gesture_enabled(modes, 'operate'):
        out.append({'option': f'operate={modes["operate"]}', 'mech': '§6', 'relaxes': False,
                    'note': 'automatic handle following and joint actuation were removed; '
                            'passive door/drawer motion requires actual robot contact'})
    if ack is not None:
        out.append({'option': 'auto_ack', 'mech': '§4', 'relaxes': True,
                    'note': f'{"/".join(ack["kinds"])} messages acknowledged {ack["after_s"]:g} s after delivery by the '
                            'environment'})
        if ack.get('allow_instruction_ack'):
            out.append({'option': 'auto_ack.allow_instruction_ack', 'mech': '§4', 'relaxes': True,
                        'note': 'delivered requests may be withdrawn from the pending list by the environment '
                                '(MECH §4 "Do not withhold an already delivered request from the agent")'})
    for entry in (dict(skill or {}).get('mech_relaxations') or ()):
        out.append(dict(entry))
    return out


def mode_report(cfg: Mapping[str, Any], modes: Mapping[str, str], auto_ack: Optional[Mapping[str, Any]],
                skill: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The evaluator summary's ``mode`` block (design §8)."""
    return {'social_modes': dict(modes), 'auto_ack': None if auto_ack is None else dict(auto_ack),
            'skill': None if skill is None else skill.get('name'),
            'mech_relaxations': mech_relaxations(cfg, skill, modes=modes, auto_ack=auto_ack)}


# ----------------------------------------------------------------------
# policy-facing description (body terms only)
# ----------------------------------------------------------------------

def public_mode_spec(cfg: Mapping[str, Any], modes: Optional[Mapping[str, str]] = None,
                     auto_ack: Any = 'config') -> Dict[str, Any]:
    """What `HeraEnv.spec()['episode_mode']` may say about the social modes: which channels are open,
    what counts as each gesture *in body terms*, which commands are off, and that gestures produce no
    action results. No world coordinates, occupancy, preset contents or skill descriptions (review R4b)."""
    social = dict(cfg.get('social') or {})
    modes = dict(modes) if modes is not None else resolve_social_modes(social.get('modes'))
    ack = resolve_auto_ack(social.get('auto_ack')) if auto_ack == 'config' else resolve_auto_ack(auto_ack)
    numbers = _gesture_numbers(cfg) if any_gesture(modes) else {}
    gestures: Dict[str, Any] = {}
    knock = numbers.get('knock')
    if gesture_enabled(modes, 'knock') and knock is not None:
        patch = knock.patch
        size = ''
        if patch is not None and patch.half_width_m and patch.half_height_m:
            size = f'{2 * patch.half_width_m:.2f} m wide x {2 * patch.half_height_m:.2f} m tall, beside the handle'
        gestures['knock'] = {
            'what': (f'tap the closed door leaf\'s outer face at least {knock.min_taps} times with the gripper, each tap '
                     f'one brisk, steady stroke from at least {knock.release_m * 100:g} cm away onto the door and straight '
                     f'back out beyond {knock.release_m * 100:g} cm, taps at most {knock.max_gap_s:g} s apart, all within '
                     f'{knock.window_s:g} s, with the base stopped and the '
                     f'{"arm" if knock.facing_axis == "arm" else "robot"} pointing at the door'),
            'patch': size, 'touch_m': knock.touch_m, 'release_m': knock.release_m, 'min_taps': knock.min_taps,
            'window_s': knock.window_s, 'max_gap_s': knock.max_gap_s, 'facing_axis': knock.facing_axis,
            'max_stroke_s': knock.max_stroke_s, 'max_contact_s': knock.max_contact_s,
            'compound_ask': compound_ask(modes, GESTURE)}
    present = numbers.get('present')
    if gesture_enabled(modes, 'present') and present is not None:
        gestures['present'] = {
            'what': (f'extend the arm to hold the item out toward the person (at least {present.approach_m * 100:g} cm '
                     f'toward them), then keep it still, {present.min_offer_m:g}-{present.offer_range_m:g} m from where '
                     f'they take things, for {present.dwell_s:g} s with the base stopped'),
            'offer_band_m': [present.min_offer_m, present.offer_range_m], 'dwell_s': present.dwell_s}
    handover = numbers.get('handover')
    if gesture_enabled(modes, 'handover') and handover is not None:
        rng = handover.range_m
        gestures['handover'] = {
            'what': ('open the physical fingers over an eligible receiving hand; '
                     'completion requires measured support by the recipient'),
            'range_m': rng, 'on_refused': handover.on_refused}
    operate = numbers.get('operate')
    if gesture_enabled(modes, 'operate') and operate is not None:
        gestures['operate'] = {
            'what': ('move the physical fingers against the handle or push the panel and observe '
                     'the joint displacement; a gesture cannot motorize the appliance or attach a handle'),
            'pull_m': operate.pull_m, 'grip_radius_m': operate.grip_radius_m, 'window_s': operate.window_s,
            'grip_max_base_speed_mps': operate.grip_max_base_speed_mps,
            'grip_max_base_yaw_rate_radps': operate.grip_max_base_yaw_rate_radps}
    return {'social_modes': modes, 'gestures': gestures, 'auto_ack': None if ack is None else dict(ack),
            'commands_disabled': disabled_commands(modes),
            'gesture_feedback': 'none: gestures produce no action results; only the world responds'}


# ----------------------------------------------------------------------
# validation (design §4.10, review R2/R3/R14/R15/R16)
# ----------------------------------------------------------------------

def validate_eval_modes(cfg: Mapping[str, Any]) -> List[str]:
    """Problems with the episode's social modes, gesture blocks, latch and auto-ack (empty = valid),
    plus those of every registered `EVAL_MODE_VALIDATORS` entry."""
    from .gestures import validate_gesture_blocks

    errors: List[str] = []
    social = dict(cfg.get('social') or {})
    try:
        modes = resolve_social_modes(social.get('modes'))
    except ValueError as exc:
        errors.append(f'$.social.modes: {exc}')
        modes = dict(DEFAULT_MODES)
    try:
        resolve_auto_ack(social.get('auto_ack'))
    except ValueError as exc:
        errors.append(f'$.social.auto_ack: {exc}')
    errors.extend(validate_gesture_blocks(cfg, modes))
    from .progress import validate_progress
    from .skills import compile_problem, validate_skills

    errors.extend(validate_progress(cfg, compile_check=lambda when: compile_problem(cfg, when)))
    errors.extend(validate_skills(cfg))
    for fn in list(EVAL_MODE_VALIDATORS):
        try:
            errors.extend(fn(cfg) or [])
        except Exception as exc:  # noqa: BLE001 - report, never crash the validator
            errors.append(f'eval-modes validator {getattr(fn, "__name__", fn)!r} failed: {exc!r}')
    return errors
