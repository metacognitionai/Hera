#!/bin/bash
# setup.sh : (a worker) build the Isaac-GR00T environment for the GR00T N1.7 DROID server on the local disk.
# Needs no Hugging Face login: the checkpoint and its backbone are read from $HERA_MODELS (download.sh).
set -euo pipefail
source "$(dirname "$0")/../../paths.sh"
L=$HERA_CACHE/groot; REV=3b49067943eb1ab2eb2203b93d461c4390c78da3
mkdir -p "$L"; cd "$L"
export GIT_LFS_SKIP_SMUDGE=1 UV_CACHE_DIR=$L/cache/uv UV_PYTHON_INSTALL_DIR=$L/python
[ -x "$L/tools/uv/bin/uv" ] || python3 -m pip install --disable-pip-version-check --target "$L/tools/uv" "uv==0.8.24"
UV=$L/tools/uv/bin/uv
if [ ! -e Isaac-GR00T/.git ]; then mkdir -p Isaac-GR00T; git init -q Isaac-GR00T; fi
git -C Isaac-GR00T cat-file -e "$REV^{commit}" 2>/dev/null || git -C Isaac-GR00T fetch --quiet --depth=1 https://github.com/NVIDIA/Isaac-GR00T.git $REV
git -C Isaac-GR00T checkout --quiet --detach $REV
cd Isaac-GR00T
UV_PROJECT_ENVIRONMENT=$L/env PYTHONPATH=$L/tools/uv "$UV" sync --frozen --no-dev --python 3.12
# the server speaks the OpenPI websocket protocol the simulator already has a client for
PYTHONPATH=$L/tools/uv "$UV" pip install --python "$L/env/bin/python" "websockets==15.0.1" "msgpack==1.1.0"
echo SETUP_DONE
