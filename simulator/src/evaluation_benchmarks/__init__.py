"""HERA simulator packages and lazy compatibility imports for the former flat layout."""

from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.util import find_spec, spec_from_loader
from pathlib import Path
import sys


_ALIASES = {
    f'{__name__}.{name}': f'{__name__}.{package}.{name}'
    for package, names in {
        'core': (
            'apartment_physics', 'asset_provenance', 'assets', 'episode_provenance', 'evidence',
            'initialization_profiles', 'runtime_fingerprint', 'scene_audit', 'scene_build',
            'scene_lighting', 'sim_startup', 'texture_localization',
        ),
        'robots': ('head_optics', 'planning_progress', 'run_control'),
        'vla': ('camera_capture_alignment', 'camera_evidence'),
    }.items()
    for name in names
}
_EPISODES = f'{__name__}.episodes'
_ALIASES[_EPISODES] = f'{__name__}.scenario'
_EPISODE_MODULES = {'blueprint_case': 'blueprint_case', 'occupied_bathroom': 'skill_case'}
_ALIASES.update({f'{_EPISODES}.{old}': f'{__name__}.scenario.{new}' for old, new in _EPISODE_MODULES.items()})


class _AliasFinder(MetaPathFinder, Loader):
    """Resolve only the historical names, leaving canonical imports to Python."""

    _hera_alias_package = __name__

    def find_spec(self, fullname, path=None, target=None):
        if fullname in _ALIASES:
            return spec_from_loader(fullname, self, is_package=fullname == _EPISODES)
        return None

    # runpy (python -m evaluation_benchmarks.assets) needs the original file and code.
    # This runs under the import lock, so never import the target package here.
    def get_filename(self, fullname):
        relative = _ALIASES[fullname].removeprefix(f'{__name__}.')
        path = Path(__file__).parent.joinpath(*relative.split('.'))
        return str(path / '__init__.py' if fullname == _EPISODES else path.with_suffix('.py'))

    def get_code(self, fullname):
        spec = find_spec(_ALIASES[fullname])
        return spec.loader.get_code(spec.name)

    def create_module(self, spec):
        canonical = import_module(_ALIASES[spec.name])
        if spec.name == _EPISODES:
            # Bind children before importlib publishes the parent. Otherwise a
            # concurrent dotted import can execute the same module a second time.
            for old in _EPISODE_MODULES:
                alias = f'{_EPISODES}.{old}'
                child = import_module(_ALIASES[alias])
                setattr(canonical, old, child)
                sys.modules[alias] = child
        spec.loader_state = canonical
        # Returning the canonical object would overwrite its __spec__ on import.
        return None

    def exec_module(self, module):
        sys.modules[module.__name__] = module.__spec__.loader_state


if not any(getattr(finder, '_hera_alias_package', None) == __name__ for finder in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())


def __getattr__(name):
    fullname = f'{__name__}.{name}'
    if fullname in _ALIASES:
        return import_module(fullname)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
