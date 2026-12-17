#!/bin/bash
# setup.sh : (a worker) the NavGPT-3 server environment on the local disk, with the package versions of
# the environment the model was first served from (requirements.txt beside this file).
set -euo pipefail
source "$(dirname "$0")/../../paths.sh"
HERE=$(cd "$(dirname "$0")" && pwd)
E=$HERA_CACHE/navgpt3-env
PYTHON=${HERA_VENV_PYTHON:-python3}     # any Python 3.12 with venv
[ -x "$E/bin/python" ] || "$PYTHON" -m venv "$E"
"$E/bin/pip" install -q --disable-pip-version-check --extra-index-url https://download.pytorch.org/whl/cu124 -r "$HERE/requirements.txt"
"$E/bin/python" -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
echo SETUP_DONE
