#!/bin/bash
# setup_streamvln.sh : (worker) everything the StreamVLN server needs, on the worker-local disk.
#   the authors code at a pinned commit (github.com/InternRobotics/StreamVLN, e48f6ff), the public
#   checkpoint the released evaluation script names (Hugging Face
#   mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln, revision 1a96b9d; not gated, no
#   token is used) and its vision tower (google/siglip-so400m-patch14-384), all first downloaded to
#   the shared disk by download.sh, and a Python 3.10 environment with the versions of the authors
#   requirements.txt that inference imports (habitat and training-only packages are left out).
# Run it on the worker; start the server with servers/server.sh start streamvln afterwards.
set -euo pipefail
source "$(dirname "$0")/../../paths.sh"
SHARED=${STREAMVLN_SHARED:-$HERA_MODELS/StreamVLN}
D=$HERA_CACHE/streamvln
COMMIT=e48f6ff7e9201d93aae003e8f64b04c00cec13bc
M=StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln
mkdir -p "$D"
[ -d "$D/source/.git" ] || git clone -q "$SHARED/source" "$D/source"
git -C "$D/source" checkout -q $COMMIT
rsync -a "$SHARED/$M" "$SHARED/siglip-so400m-patch14-384" "$D/"
[ -x "$D/env/bin/python" ] || virtualenv -q -p python3.10 "$D/env"
P=("$D/env/bin/pip" install -q --disable-pip-version-check)
"${P[@]}" torch==2.1.2 torchvision==0.16.2 transformers==4.45.1 tokenizers==0.20.3 accelerate==0.28.0 \
  safetensors==0.5.3 sentencepiece==0.1.99 einops==0.6.1 einops-exts==0.0.4 timm==1.0.15 \
  open-clip-torch==2.32.0 numpy==1.26.1 pillow==11.2.1 requests==2.32.4
V=$("$D/env/bin/python" -c "import sys; print(f\"cp{sys.version_info.major}{sys.version_info.minor}\")")
# The released evaluation loads the model with flash attention; the published wheel is used so that
# nothing is compiled. Without it the server is started with --attention sdpa (the same arithmetic).
"${P[@]}" "https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8+cu122torch2.1cxx11abiFALSE-$V-$V-linux_x86_64.whl" \
  || echo "flash-attn wheel not installed: serve with --attention sdpa"
"$D/env/bin/python" -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
"$D/env/bin/python" -c "import flash_attn; print(\"flash_attn\", flash_attn.__version__)" || true
echo SETUP_DONE
