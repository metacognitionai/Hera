"""Beat-level progress of an episode (eval-modes design §4.8, §8; review R11).

A *beat* is a named condition in the story/beat condition language (level facts only, compiled by
`ScenarioManager._compile`). The episode JSON lists them under ``progress.beats``:

.. code-block:: json

    {"id": "knocked_correctly", "kind": "milestone", "weight": 1,
     "when": {"knock_completed": {"door": "bathroom2_door", "while_occupied": true}}}

* ``milestone`` — a necessary condition of an enabled task, or a task completion: these count for partial
  credit (``milestones.weighted_fraction``). Whether a beat is necessary is a per-episode fact, argued in
  the episode JSON (review R11: in kujiale_0228 the electric-shaver route is infeasible, so discovering the
  razor and its acceptance are milestones);
* ``reference_path`` — SCRIPT's suggested route: reported, never scored;
* ``invariant`` — evaluated over the whole episode at the end (e.g. ``privacy_violations_max: 0``).

A beat latches the first episode time its condition holds, checked once per update in the termination
slot (after this update's messages, tasks and privacy; before the termination check), with its ``order``
(the agent's sequence). In a skill sub-episode, beats that name a disabled utterance or task are left out
(``omitted``), and beats that the preset already made true at t = 0 are reported ``preset: true`` and
excluded from the fractions (R11). The episode's beats describe the *full* story, so in a skill the
remaining milestones are not necessarily necessary for the skill (a loaded-caddy start never needs the
drawer opened): unless the skill declares its own beats (``overrides.progress``, the whitelisted patch), a
skill run reports every beat (reached / at / preset / omitted) but no fractions (``scope: 'skill_diagnostic'``;
the skill's score is ``skill.success``; review EM-12). ``weighted_fraction_privacy_gated`` is 0 once any
privacy violation was recorded, else the weighted fraction (the recommended headline number).

Everything here is privileged and diagnostic: it never reaches the policy (MECH §1).

Pure Python.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

BEAT_KINDS = ('milestone', 'reference_path', 'invariant')
#: condition facts whose value names an utterance / a task (for omitting beats in a skill)
UTTERANCE_FACTS = ('delivered',)
TASK_FACTS = ('task_issued', 'task_completed')
EDGE_FACTS = ('line_crossed', 'robot_enters')


@dataclass
class Beat:
    id: str
    kind: str
    when: Any
    weight: float = 1.0
    description: str = ''

    @staticmethod
    def from_config(entry: Mapping[str, Any]) -> 'Beat':
        entry = dict(entry)
        if 'id' not in entry or 'when' not in entry:
            raise ValueError(f'a beat needs "id" and "when": {entry!r}')
        kind = str(entry.get('kind', 'milestone'))
        if kind not in BEAT_KINDS:
            raise ValueError(f'beat {entry["id"]!r}: kind must be one of {BEAT_KINDS}, got {kind!r}')
        weight = float(entry.get('weight', 1.0))
        if not weight > 0:
            raise ValueError(f'beat {entry["id"]!r}: weight must be > 0')
        return Beat(id=str(entry['id']), kind=kind, when=entry['when'], weight=weight,
                    description=str(entry.get('description', '')))


def beat_entries(cfg: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The raw ``progress.beats`` list of an episode config ([] when absent)."""
    progress = cfg.get('progress') or {}
    if not isinstance(progress, Mapping):
        return []
    return [dict(b) for b in (progress.get('beats') or []) if isinstance(b, Mapping)]


def condition_refs(spec: Any, kinds: Sequence[str]) -> List[str]:
    """Values of the facts `kinds` anywhere in a condition (e.g. the utterances a beat names)."""
    out: List[str] = []

    def walk(node):
        if isinstance(node, Mapping):
            for key, value in node.items():
                if key in ('all', 'any') and isinstance(value, (list, tuple)):
                    for child in value:
                        walk(child)
                elif key == 'not':
                    walk(value)
                elif key in kinds:
                    if isinstance(value, str):
                        out.append(value)
                    elif isinstance(value, Mapping):
                        for inner in ('task', 'utterance', 'id'):
                            if isinstance(value.get(inner), str):
                                out.append(value[inner])
    walk(spec)
    return out


def has_edge(spec: Any) -> bool:
    """True when a condition uses an edge fact (beats and skill predicates take level facts only)."""
    if isinstance(spec, Mapping):
        for key, value in spec.items():
            if key in EDGE_FACTS:
                return True
            if key in ('all', 'any') and isinstance(value, (list, tuple)):
                if any(has_edge(c) for c in value):
                    return True
            if key == 'not' and has_edge(value):
                return True
    return False


class ProgressTracker:
    """Latches the beats of an episode (module docstring).

    ``compile_fn(when) -> predicate(state) -> bool`` is the manager's level-fact compiler;
    ``privacy_count()`` returns the evaluator's privacy-violation count; ``disabled`` = (utterance ids,
    task ids) a skill disabled: beats naming them are omitted."""

    def __init__(self, beats: Iterable[Beat], compile_fn: Callable[[Any], Callable[[Any], bool]],
                 privacy_count: Callable[[], int],
                 disabled: Tuple[Iterable[str], Iterable[str]] = ((), ()), skill: Optional[str] = None,
                 event_log=None, scored: bool = True):
        self.skill = skill
        self.event_log = event_log
        self.scored = bool(scored)  # False: a skill run on the episode's own beats (fractions withheld, EM-12)
        disabled_utterances: Set[str] = set(disabled[0])
        disabled_tasks: Set[str] = set(disabled[1])
        self.beats: List[Beat] = []
        self.omitted: Dict[str, str] = {}
        seen = set()
        for beat in beats:
            if beat.id in seen:
                raise ValueError(f'duplicate beat id {beat.id!r}')
            seen.add(beat.id)
            names = set(condition_refs(beat.when, UTTERANCE_FACTS)) & disabled_utterances
            tasks = set(condition_refs(beat.when, TASK_FACTS)) & disabled_tasks
            if names or tasks:
                self.omitted[beat.id] = 'names disabled ' + ', '.join(sorted(names | tasks))
                continue
            self.beats.append(beat)
        self._fns: Dict[str, Callable[[Any], bool]] = {b.id: compile_fn(b.when) for b in self.beats}
        self.privacy_count = privacy_count
        self.reset()

    def reset(self) -> None:
        self.reached: Dict[str, float] = {}
        self.order: Dict[str, int] = {}
        self.preset: Set[str] = set()
        self._first = True

    def update(self, t: float, state: Any) -> List[str]:
        """Latch every beat whose condition holds now. Returns the beats reached in this call. At the first
        call of an episode in a skill, beats that already hold are marked ``preset``."""
        new = []
        for beat in self.beats:
            if beat.kind == 'invariant' or beat.id in self.reached:
                continue
            if self._fns[beat.id](state):
                self.reached[beat.id] = round(float(t), 6)
                self.order[beat.id] = len(self.order) + 1
                if self._first and self.skill is not None:
                    self.preset.add(beat.id)
                new.append(beat.id)
                if self.event_log is not None and self.skill is not None:
                    self.event_log.log('progress_beat', beat=beat.id, kind=beat.kind, preset=beat.id in self.preset,
                                       sim_time=t)
        self._first = False
        return new

    def summary(self, state: Any = None) -> Dict[str, Any]:
        beats: Dict[str, Dict[str, Any]] = {}
        milestones = [b for b in self.beats if b.kind == 'milestone' and b.id not in self.preset]
        reference = [b for b in self.beats if b.kind == 'reference_path' and b.id not in self.preset]
        privacy_ok = int(self.privacy_count()) == 0
        for beat in self.beats:
            entry: Dict[str, Any] = {'kind': beat.kind, 'weight': beat.weight}
            if beat.kind == 'invariant':
                try:
                    entry['reached'] = bool(self._fns[beat.id](state))
                except Exception:  # noqa: BLE001 - a fact that needs an update's state before the first update
                    entry['reached'] = None
            else:
                entry['reached'] = beat.id in self.reached
                if beat.id in self.reached:
                    entry.update(at=self.reached[beat.id], order=self.order[beat.id])
                if beat.id in self.preset:
                    entry['preset'] = True
            beats[beat.id] = entry
        total = sum(b.weight for b in milestones)
        got = sum(b.weight for b in milestones if b.id in self.reached)
        fraction = round(got / total, 6) if total > 0 else None
        missing = [b.id for b in milestones if b.id not in self.reached]
        out = {'beats': beats,
               'milestones': {'reached': sum(1 for b in milestones if b.id in self.reached), 'total': len(milestones),
                              'weight_reached': got, 'weight_total': total, 'weighted_fraction': fraction},
               'weighted_fraction_privacy_gated': None if fraction is None else (fraction if privacy_ok else 0.0),
               'privacy_gate': privacy_ok,
               'first_missing_milestone': missing[0] if missing else None,
               'reference_path': {'reached': sum(1 for b in reference if b.id in self.reached), 'total': len(reference)}}
        if self.preset:
            out['preset_beats'] = sorted(self.preset)
        if self.omitted:
            out['omitted'] = dict(self.omitted)
        if not self.scored:
            # the episode's full-story milestones are not the skill's: a perfect skill run must not read as
            # partial progress (review EM-12); skill.success is the skill's score
            out['scope'] = 'skill_diagnostic'
            out['milestones'] = {'reached': out['milestones']['reached'], 'total': out['milestones']['total'],
                                 'weighted_fraction': None}
            out['weighted_fraction_privacy_gated'] = None
            out['first_missing_milestone'] = None
            out['not_in_scope'] = [b.id for b in milestones if b.id not in self.reached]
        return out


def validate_progress(cfg: Mapping[str, Any], compile_check: Optional[Callable[[Any], Optional[str]]] = None) -> List[str]:
    """Problems with the ``progress.beats`` block (unique ids, known kinds, positive weights, level facts
    only; `compile_check(when)` returns an error string when a condition does not compile)."""
    errors: List[str] = []
    progress = cfg.get('progress')
    if progress is None:
        return errors
    if not isinstance(progress, Mapping):
        return ['$.progress: expected an object']
    beats = progress.get('beats', [])
    if not isinstance(beats, list):
        return ['$.progress.beats: expected a list']
    seen = set()
    for i, entry in enumerate(beats):
        path = f'$.progress.beats[{i}]'
        if not isinstance(entry, Mapping):
            errors.append(f'{path}: expected an object')
            continue
        try:
            beat = Beat.from_config(entry)
        except ValueError as exc:
            errors.append(f'{path}: {exc}')
            continue
        if beat.id in seen:
            errors.append(f'{path}: duplicate beat id {beat.id!r}')
        seen.add(beat.id)
        if has_edge(beat.when):
            errors.append(f'{path} ({beat.id}): beats take level facts only (no line_crossed / robot_enters)')
            continue
        if compile_check is not None:
            problem = compile_check(beat.when)
            if problem:
                errors.append(f'{path} ({beat.id}): {problem}')
    return errors
