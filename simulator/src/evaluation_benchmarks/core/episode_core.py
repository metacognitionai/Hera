"""Run an episode against a live or injected context without an interactive event loop."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..manipulation import magic_backend  # noqa: F401  registers the built-in factories without loading the sim
from ..manipulation.backend import (
    ALL_MAGIC, BACKENDS, BackendActionResult, ManipulationBackend,
)


@dataclass(frozen=True)
class EpisodeCoreConfig:
    """Episode identifier and launch settings for a case that has already been built."""

    episode: str
    manipulation_mode: str = ALL_MAGIC
    headless: bool = True
    rendering_interval: int = 1
    extra_args: tuple[str, ...] = ()


class EpisodeCore:
    """One context and its manipulation backend.

    Use `from_case` to boot the simulator. For an existing context, pass it directly
    with an optional backend. Otherwise the context's installed backend is reused,
    or the registered factory receives `ctx=context`.
    """

    def __init__(self, context: Any, config: EpisodeCoreConfig | None = None, *,
                 backend: ManipulationBackend | None = None):
        installed = getattr(context, 'manipulation_backend', None)
        if backend is None:
            backend = installed
        if config is None:
            config = EpisodeCoreConfig(
                episode=getattr(getattr(context, 'case', None), 'name', ''),
                manipulation_mode=getattr(context, 'manipulation_mode', getattr(backend, 'mode', ALL_MAGIC)),
                headless=getattr(getattr(context, 'args', None), 'headless', True),
            )
        if backend is None:
            backend = self.resolve_backend(config.manipulation_mode, ctx=context)
        if not isinstance(backend, ManipulationBackend):
            raise TypeError(f'{type(backend).__name__} does not satisfy ManipulationBackend')
        if backend.mode != config.manipulation_mode:
            raise ValueError(f'backend mode {backend.mode!r} does not match {config.manipulation_mode!r}')
        self.config = config
        self._context = context
        self._closed = False
        # A context with an installer owns the active backend, including later replacements.
        install = getattr(context, 'install_manipulation_backend', None)
        self._standalone_backend = None
        if callable(install):
            if backend is not installed:
                install(backend)
        else:
            self._standalone_backend = backend

    @classmethod
    def from_case(cls, case: Any, config: EpisodeCoreConfig) -> EpisodeCore:
        """Boot a case with the same initial settle and motion controller as headless evaluation."""
        if config.manipulation_mode != ALL_MAGIC:
            raise ValueError(f'Expected {ALL_MAGIC}, got {config.manipulation_mode!r}')

        from ..manipulation.demo import create_context, parse_args

        # The demo parser requires a step limit in headless mode. Here the caller drives tick().
        argv = ['--headless', '--steps', '1', '--quiet'] if config.headless else []
        args = parse_args(case, [*argv, *config.extra_args, '--manipulation-mode', config.manipulation_mode])
        ctx = create_context(args, case, headless=config.headless, rendering_interval=config.rendering_interval)
        try:
            ctx.settle(60)
            ctx.control = ctx.embodiment.make_teleop(ctx.robot, None, None)
            return cls(ctx, config)
        except BaseException:
            ctx.close(exit_code=1)
            raise

    @classmethod
    def resolve_backend(cls, mode: str, **kwargs: Any) -> ManipulationBackend:
        """Create a registered backend."""
        return BACKENDS.create(mode, **kwargs)

    @property
    def context(self) -> Any:
        return self._context

    @property
    def backend(self) -> ManipulationBackend:
        if self._standalone_backend is not None:
            return self._standalone_backend
        return self.context.manipulation_backend

    @property
    def manipulation_mode(self) -> str:
        return self.config.manipulation_mode

    @property
    def headless(self) -> bool:
        return self.config.headless

    @property
    def closed(self) -> bool:
        return self._closed

    def _require_open(self) -> None:
        if self.closed:
            raise RuntimeError('the episode core is closed')

    def prepare(self) -> list[Any]:
        self._require_open()
        return self.backend.prepare_bodies()

    def tick(self, *args: Any, **kwargs: Any) -> Any:
        self._require_open()
        return self.context.tick(*args, **kwargs)

    def _sync_carry(self, result: BackendActionResult) -> BackendActionResult:
        """Keep the motion controller's carry posture in sync as DemoContext.act does."""
        sync = getattr(self.context, 'sync_carry_mode', None)
        if result.status == 'completed' and callable(sync):
            sync()
        return result

    def grasp(self, object_id: str | None = None, **kwargs: Any) -> BackendActionResult:
        self._require_open()
        return self._sync_carry(self.backend.grasp(object_id=object_id, **kwargs))

    def release(self, **kwargs: Any) -> BackendActionResult:
        self._require_open()
        return self._sync_carry(self.backend.release(**kwargs))

    def place(self, target: str, position: Any = None, **kwargs: Any) -> BackendActionResult:
        self._require_open()
        return self._sync_carry(self.backend.place(target, position=position, **kwargs))

    def operate(self, appliance_id: str, action: str, **kwargs: Any) -> BackendActionResult:
        self._require_open()
        return self.backend.operate(appliance_id, action, **kwargs)

    def state(self) -> dict[str, Any]:
        """Combine context status with the backend's authoritative manipulation fields."""
        self._require_open()
        return {**self.context.status(), **self.backend.get_state()}

    def reset(self) -> None:
        self._require_open()
        # A live timeline reset restores physics and resets the installed backend
        # inside reset_case_state, before the runtime applies its starting preset.
        timeline_reset = getattr(self.context, 'timeline_reset', None)
        if callable(timeline_reset):
            result = timeline_reset()
            if result['playing_state'] != 'playing':
                raise RuntimeError(f"timeline did not return to playing after reset: {result['playing_state']!r}")
        else:
            self.backend.reset()
            self.context.reset_case_state()

    def close(self) -> None:
        if not self.closed:
            self._closed = True
            self.context.close()
