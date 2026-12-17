# Resolve directories from the caller's working directory before any script changes it.
cache_name=hera-servers
HERA_MODELS=$(realpath -m -- "${HERA_MODELS:-./models}") || return 1
HERA_CACHE=$(realpath -m -- "${HERA_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/$cache_name}") || return 1
export HERA_MODELS HERA_CACHE
