#!/bin/bash
# setup.sh : (on a worker) build the cosmos-framework/PyTorch environment for the
# Cosmos3-Edge-Policy-DROID policy server on the local disk. Same pins as the earlier campaign
# (its extra package list is extra-requirements.txt beside this script). Needs network for GitHub and the package indexes only.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../paths.sh"
L=$HERA_CACHE/cosmos; REV=50e883466491abacdcb69843e1e026479d927a95
WAN_REV=921dbaf3f1674a56f47e83fb80a34bac8a8f203e
mkdir -p "$L"; cd "$L"
export GIT_LFS_SKIP_SMUDGE=1 UV_CACHE_DIR=$L/cache/uv UV_PYTHON_INSTALL_DIR=$L/python
[ -x "$L/tools/uv/bin/uv" ] || python3 -m pip install --disable-pip-version-check --target "$L/tools/uv" "uv==0.11.29"
UV=$L/tools/uv/bin/uv; export PYTHONPATH=$L/tools/uv
if [ ! -e cosmos-framework/.git ]; then mkdir -p cosmos-framework; git init -q cosmos-framework; fi
git -C cosmos-framework cat-file -e "$REV^{commit}" 2>/dev/null || git -C cosmos-framework fetch --quiet --depth=1 https://github.com/NVIDIA/cosmos-framework.git $REV
git -C cosmos-framework checkout --quiet --detach $REV
cd cosmos-framework
UV_PROJECT_ENVIRONMENT=$L/env "$UV" sync --frozen --no-default-groups --group cu130-torch213 --group policy-server --python 3.13.7
"$UV" pip install --no-deps --python "$L/env/bin/python" -r "$HERE/extra-requirements.txt"
UV_PROJECT_ENVIRONMENT=$L/env-hf "$UV" sync --project cosmos_framework/utils/hf_cli --frozen --no-default-groups --python 3.13.7
# The Wan 2.2 VAE the framework asks the Hugging Face cache for: bound to the shared copy, no download.
repo=$L/cache/hf/hub/models--Wan-AI--Wan2.2-TI2V-5B
mkdir -p "$repo/snapshots/$WAN_REV" "$repo/refs"
ln -sfn "$HERA_MODELS/Wan2.2-TI2V-5B/$WAN_REV/Wan2.2_VAE.pth" "$repo/snapshots/$WAN_REV/Wan2.2_VAE.pth"
echo -n $WAN_REV > "$repo/refs/main"
echo SETUP_DONE
