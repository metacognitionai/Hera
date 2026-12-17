"""Scenario mechanisms for HERA episodes (MECH.md): message outbox and dialogue, social actions
(knock / say), characters and seat occupancy, visibility-gated discovery, container transport,
handover, task bookkeeping and the episode evaluator.

Submodules import pxr/omni lazily, so the package is importable before SimulationApp starts.
The shared contracts are `scenario.runtime.EpisodeRuntime` (hooks into `manipulation.demo`) and
`scenario.geometry` (zones, crossings, scene queries).
"""


def __getattr__(name):
    """Expose the old episodes registry without scanning scenes on every scenario import."""
    if name in {'EPISODES', 'EPISODE_KWARGS', 'episode_kwargs', 'build_episode_case'}:
        from . import episode_registry
        return getattr(episode_registry, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
