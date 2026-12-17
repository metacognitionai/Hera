#!/bin/bash
# setup.sh : (a worker) build the OpenPI/JAX environment for the pi05_droid server on the local disk.
set -euo pipefail
source "$(dirname "$0")/../../paths.sh"
L=$HERA_CACHE/vla; REV=215abfb217dbac7d5f1273282331b9b1866c0479
mkdir -p "$L"; cd "$L"
export GIT_LFS_SKIP_SMUDGE=1 UV_CACHE_DIR=$L/cache/uv UV_PYTHON_INSTALL_DIR=$L/python
[ -x "$L/tools/uv/bin/uv" ] || python3 -m pip install --disable-pip-version-check --target "$L/tools/uv" "uv==0.8.24"
UV=$L/tools/uv/bin/uv
if [ ! -e openpi/.git ]; then mkdir -p openpi; git init -q openpi; fi
git -C openpi cat-file -e "$REV^{commit}" 2>/dev/null || git -C openpi fetch --quiet --depth=1 https://github.com/Physical-Intelligence/openpi.git $REV
git -C openpi checkout --quiet --detach $REV
cd openpi
echo "793488b5a55bb87200db90a61fd0af51922b686d94e1da4f4c587ab119b37d74  uv.lock" | sha256sum -c -
UV_PROJECT_ENVIRONMENT=$L/pi05 PYTHONPATH=$L/tools/uv "$UV" sync --frozen --no-dev --python 3.11
mkdir -p "$L/openpi-data/big_vision"
cp -n "$HERA_MODELS/pi05_droid/6f93a067aecc4cd4/openpi-data/big_vision/paligemma_tokenizer.model" "$L/openpi-data/big_vision/"
echo SETUP_DONE
