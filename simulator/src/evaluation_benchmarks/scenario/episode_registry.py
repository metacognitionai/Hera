"""Episode builders and their default arguments. VLA plugins can add builders at runtime."""
from importlib import import_module

from .blueprint_case import list_case_episodes

EPISODE_KWARGS = {name: {'episode_json': path} for name, path in list_case_episodes().items()}
EPISODES = dict.fromkeys(EPISODE_KWARGS, f'{__package__}.blueprint_case')


def episode_kwargs(name: str) -> dict:
    """Return a copy so one run's options never change another's defaults."""
    return dict(EPISODE_KWARGS.get(name, {}))


def build_episode_case(name: str, **kwargs):
    """Build a registered case with any caller overrides applied."""
    if name not in EPISODES:
        raise KeyError(f'unknown episode {name!r}; registered: {sorted(EPISODES)}')
    return import_module(EPISODES[name]).build_case(**{**episode_kwargs(name), **kwargs})
