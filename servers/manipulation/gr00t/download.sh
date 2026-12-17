#!/bin/bash
# download.sh : (controller) fetch the gated backbone nvidia/Cosmos-Reason2-2B to the shared disk, in the
# hub-cache layout the GR00T code loads it from by name. The Hugging Face token is read from
# ~/.hera-hf-token when this runs and is written nowhere. (The GR00T-N1.7-DROID checkpoint itself
# is public and already under $HERA_MODELS/GR00T-N1.7-DROID.)
set -euo pipefail
source "$(dirname "$0")/../../paths.sh"
T=$HERA_CACHE/groot-hf
[ -d "$T/huggingface_hub" ] || python3 -m pip install -q --disable-pip-version-check --target "$T" "huggingface_hub==0.36.0"
HF_TOKEN=$(cat ~/.hera-hf-token) HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH=$T python3 - <<'PY'
import os
from huggingface_hub import snapshot_download
print(snapshot_download("nvidia/Cosmos-Reason2-2B", revision="9ce19a195e423419c349abfc86fd07178b230561",
                        cache_dir=os.path.join(os.environ["HERA_MODELS"], "Cosmos-Reason2-2B", "hub")))
PY
echo DOWNLOAD_DONE
