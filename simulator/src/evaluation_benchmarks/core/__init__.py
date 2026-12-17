"""Shared scene, asset, evidence and episode lifecycle utilities."""

__all__ = ['EpisodeCore', 'EpisodeCoreConfig']


def __getattr__(name):
    # Offline asset and evidence tools must not initialize the manipulation backend.
    if name in __all__:
        from . import episode_core
        return getattr(episode_core, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
