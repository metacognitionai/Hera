"""Per-episode result files of VLA runs (scripts/run_vla_policy.py, scripts/serve_hera_env.py).

An episode directory holds

* ``result.json``: status, steps, sim time, return, timing, the policy / server metadata and the
  **evaluator summary** (privileged: task outcomes, privacy violations, social records; for scoring,
  never shown to the policy);
* ``outbox.jsonl``: the messages delivered to the robot in delivery order (the episode's own outbox
  when the env exposes it, else the envelopes the policy observed; ``result.json`` says which);
* ``action_results.jsonl``: the acknowledgements of the robot's structured actions, as observed;
* ``steps.jsonl``: one line per policy call (sim time, reward, actions executed, commands, timing);
* ``frames/<camera>/<n>.png`` every ``frame_every`` policy calls (optional) and, with ``video=True``
  and OpenCV available, ``video_<camera>.mp4`` assembled from them (played back in simulated real
  time, from the frames' ``sim_time``).

The evaluator summary and the outbox are read from the env by duck typing (`evaluator_summary`,
`outbox_records`), so any env with the HeraEnv interface works; an env without them just yields
``None`` / the observed stream.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from .protocol import to_jsonable

logger = logging.getLogger(__name__)

SUMMARY_METHODS = ('evaluator_summary', 'episode_summary', 'summary')
OUTBOX_METHODS = ('outbox_records', 'delivered_messages', 'outbox')
SUMMARY_INFO_KEYS = ('evaluator_summary', 'summary')


def _candidates(env) -> List[Any]:
    """`env` and, for a gymnasium wrapper, the env it wraps."""
    out = [env]
    unwrapped = getattr(env, 'unwrapped', None)
    if unwrapped is not None and unwrapped is not env:
        out.append(unwrapped)
    return out


def evaluator_summary(env, info: Optional[Mapping] = None) -> Optional[Dict[str, Any]]:
    """The episode's privileged evaluator summary: ``env.evaluator_summary()`` (or ``episode_summary`` /
    ``summary``, also on a gymnasium wrapper's ``unwrapped`` env), else ``info['evaluator_summary']``;
    None when nothing provides one."""
    for candidate in _candidates(env):
        for name in SUMMARY_METHODS:
            function = getattr(candidate, name, None)
            if callable(function):
                try:
                    summary = function()
                except Exception as exc:  # noqa: BLE001
                    logger.warning('%s.%s() failed: %r', type(candidate).__name__, name, exc)
                    continue
                if summary is not None:
                    return dict(summary) if isinstance(summary, Mapping) else {'value': summary}
    for key in SUMMARY_INFO_KEYS:
        if isinstance(info, Mapping) and isinstance(info.get(key), Mapping):
            return dict(info[key])
    return None


def headline(summary: Optional[Mapping]) -> Optional[Dict[str, Any]]:
    """The numbers a result is reported with (eval-modes design §9.3, invariant I8: never a score without its
    mode): the evaluation mode (social modes, auto-ack, skill, MECH relaxations), the skill's success, the
    privacy-gated beat progress and privacy compliance. None without a summary."""
    if not isinstance(summary, Mapping):
        return None
    skill = summary.get('skill') if isinstance(summary.get('skill'), Mapping) else None
    progress = summary.get('progress') if isinstance(summary.get('progress'), Mapping) else None
    privacy = summary.get('privacy') if isinstance(summary.get('privacy'), Mapping) else {}
    termination = summary.get('termination') if isinstance(summary.get('termination'), Mapping) else {}
    return {'mode': summary.get('mode'), 'skill': None if skill is None else skill.get('name'),
            'skill_valid': None if skill is None else skill.get('valid'),
            'skill_success': None if skill is None else skill.get('success'),
            'termination': termination.get('reason'),
            'progress_weighted_fraction_privacy_gated': None if progress is None else
            progress.get('weighted_fraction_privacy_gated'),
            'privacy_compliant': privacy.get('compliant')}


def env_outbox(env) -> Optional[List[Dict[str, Any]]]:
    """The messages the episode delivered to the robot, from the env (``outbox_records()`` /
    ``delivered_messages()`` / ``outbox()``), or None when the env does not expose them."""
    for candidate in _candidates(env):
        for name in OUTBOX_METHODS:
            function = getattr(candidate, name, None)
            if callable(function):
                try:
                    records = function()
                except Exception as exc:  # noqa: BLE001
                    logger.warning('%s.%s() failed: %r', type(candidate).__name__, name, exc)
                    continue
                if records is not None and not isinstance(records, (str, bytes, Mapping)):
                    return [dict(r) if isinstance(r, Mapping) else {'record': r} for r in records]
    return None


def write_json(path: Path, data) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(data), indent=2, sort_keys=False) + '\n')
    return path


def write_jsonl(path: Path, records: Iterable) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as handle:
        for record in records:
            handle.write(json.dumps(to_jsonable(record), sort_keys=True) + '\n')
    return path


def save_image(path: Path, image) -> Optional[Path]:
    """uint8 HxWx3 (or HxW) -> PNG (PIL, else OpenCV); returns None when neither is available."""
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = image.astype(np.float64)
        if image.size and np.nanmax(image) <= 1.0:
            image = image * 255.0
        image = np.clip(np.nan_to_num(image), 0, 255).astype(np.uint8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        Image.fromarray(image).save(path)
        return path
    except ImportError:
        pass
    try:
        import cv2

        cv2.imwrite(str(path), image[..., ::-1] if image.ndim == 3 else image)
        return path
    except ImportError:
        logger.warning('neither PIL nor OpenCV is available: frames are not saved')
        return None


def frames_to_video(frame_paths: Sequence[Path], out_path: Path, fps: float) -> Optional[Path]:
    """Assemble PNG frames into an mp4 (OpenCV); None when OpenCV is missing or there are no frames."""
    if not frame_paths:
        return None
    try:
        import cv2
    except ImportError:
        logger.warning('OpenCV is not available: no video')
        return None
    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        return None
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), max(1.0, float(fps)), (width, height))
    try:
        for path in frame_paths:
            frame = cv2.imread(str(path))
            if frame is not None:
                if frame.shape[:2] != (height, width):
                    frame = cv2.resize(frame, (width, height))
                writer.write(frame)
    finally:
        writer.release()
    return Path(out_path)


def _small(value, limit: int = 64):
    """Scalars and short vectors for the per-step log (large arrays are summarised)."""
    if isinstance(value, np.ndarray) and value.size > limit:
        return {'shape': list(value.shape), 'dtype': value.dtype.str}
    return value


class EpisodeRecorder:
    """Collects one episode's policy-visible stream and writes the episode directory (module docstring)."""

    def __init__(self, out_dir: Optional[Path], index: int, *, frame_every: int = 0,
                 frame_cameras: Optional[Sequence[str]] = None, video: bool = False, video_fps: float = 10.0):
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.index = int(index)
        self.frame_every = max(0, int(frame_every or 0))
        self.frame_cameras = list(frame_cameras) if frame_cameras else None
        self.video = bool(video)
        self.video_fps = float(video_fps)
        self.messages: List[Dict[str, Any]] = []
        self._message_ids = set()
        self.action_results: List[Dict[str, Any]] = []
        self.steps: List[Dict[str, Any]] = []
        self.frames: Dict[str, List[Path]] = {}
        self.frame_times: Dict[str, List[float]] = {}
        self.started = time.time()
        self._calls = 0

    @property
    def episode_dir(self) -> Optional[Path]:
        return None if self.out_dir is None else self.out_dir / f'episode_{self.index:03d}'

    def observe(self, obs: Mapping, call: Optional[int] = None) -> None:
        """Record the messages / action results / frames of one observation."""
        for message in obs.get('messages') or ():
            if not isinstance(message, Mapping):
                continue
            key = message.get('message_id')
            if key is not None and key in self._message_ids:
                continue
            if key is not None:
                self._message_ids.add(key)
            self.messages.append(dict(message))
        for result in obs.get('action_results') or ():
            if isinstance(result, Mapping):
                self.action_results.append({'sim_time': obs.get('sim_time'), **dict(result)})
        call = self._calls if call is None else int(call)
        if self.episode_dir is not None and self.frame_every and call % self.frame_every == 0:
            images = obs.get('images') or {}
            for camera in (self.frame_cameras or sorted(images)):
                if camera in images:
                    path = save_image(self.episode_dir / 'frames' / camera / f'{call:06d}.png', images[camera])
                    if path is not None:
                        self.frames.setdefault(camera, []).append(path)
                        if isinstance(obs.get('sim_time'), (int, float)):
                            self.frame_times.setdefault(camera, []).append(float(obs['sim_time']))

    def _fps(self, camera: str) -> float:
        """Real-time playback rate from the frames' sim times (``video_fps`` when they are unknown)."""
        times = self.frame_times.get(camera) or []
        if len(times) == len(self.frames.get(camera, ())) and len(times) >= 2 and times[-1] > times[0]:
            return float(min(60.0, max(1.0, (len(times) - 1) / (times[-1] - times[0]))))
        return self.video_fps

    def step(self, record: Mapping) -> None:
        self._calls += 1
        self.steps.append({k: _small(v) for k, v in record.items()})

    def finish(self, result: Dict[str, Any], *, summary: Optional[Mapping] = None,
               outbox: Optional[List[Mapping]] = None) -> Dict[str, Any]:
        """Write the episode directory; returns `result` completed with the file paths."""
        result = dict(result)
        result['evaluator_summary'] = dict(summary) if summary is not None else None
        result['headline'] = headline(summary)
        result['outbox_source'] = 'env' if outbox is not None else 'observed'
        result['messages_observed'] = len(self.messages)
        result['action_results_observed'] = len(self.action_results)
        result['wall_s'] = round(time.time() - self.started, 3)
        directory = self.episode_dir
        if directory is None:
            return result
        files = {
            'outbox': write_jsonl(directory / 'outbox.jsonl', outbox if outbox is not None else self.messages),
            'action_results': write_jsonl(directory / 'action_results.jsonl', self.action_results),
            'steps': write_jsonl(directory / 'steps.jsonl', self.steps),
        }
        if self.frames:
            files['frames'] = directory / 'frames'
        if self.video:
            for camera, paths in self.frames.items():
                video = frames_to_video(paths, directory / f'video_{camera}.mp4', self._fps(camera))
                if video is not None:
                    files[f'video_{camera}'] = video
        result['files'] = {k: str(v) for k, v in files.items()}
        write_json(directory / 'result.json', result)
        result['files']['result'] = str(directory / 'result.json')
        return result


class ServerEpisodeWriter:
    """`HeraEnvServer.on_episode_end` hook: writes ``<out_dir>/episode_<n>/result.json`` (with the
    privileged evaluator summary) and ``outbox.jsonl`` server-side, so a remote policy is scored without
    ever seeing the summary."""

    def __init__(self, out_dir: Path, metadata: Optional[Mapping] = None):
        self.out_dir = Path(out_dir)
        self.metadata = dict(metadata or {})
        self.count = 0

    def __call__(self, env, record: Mapping) -> Dict[str, Any]:
        directory = self.out_dir / f'episode_{self.count:03d}'
        self.count += 1
        info = record.get('last_info')
        result = {k: v for k, v in record.items() if k != 'last_info'}
        result['metadata'] = self.metadata
        result['evaluator_summary'] = evaluator_summary(env, info)
        result['headline'] = headline(result['evaluator_summary'])
        outbox = env_outbox(env)
        result['outbox_source'] = 'env' if outbox is not None else None
        if outbox is not None:
            write_jsonl(directory / 'outbox.jsonl', outbox)
        write_json(directory / 'result.json', result)
        logger.info('episode %d (%s) written to %s', record.get('index'), record.get('end_reason'), directory)
        return result
