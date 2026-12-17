#!/bin/bash
# setup_omninav.sh : (worker) the OmniNav server environment, source and weights on the local disk.
# The shared disk holds what download fetched without credentials:
#   $HERA_MODELS/OmniNav_Flow     https://www.modelscope.ai/models/chongchongjj/OmniNav_Flow (Flow Matching checkpoint)
#   $HERA_MODELS/OmniNav-source   https://github.com/amap-cvlab/OmniNav at e8b4859
# Package versions follow the source (requirements-docker.txt, README: torch >= 2.6.0, flash-attn 2.7.4.post1);
# torch is 2.6.0 so that the published flash-attn wheel fits and nothing is compiled. transformers is the
# modified copy inside the source (train_code/transformers-main), which holds the model class.
set -euo pipefail
source "$(dirname "$0")/../../paths.sh"
C=$HERA_CACHE/omninav; E=$C/env
mkdir -p "$C"
rsync -a --delete --exclude .git "$HERA_MODELS/OmniNav-source/" "$C/source/"
rsync -a "$HERA_MODELS/OmniNav_Flow/" "$C/OmniNav_Flow/"
[ -x "$E/bin/python" ] || "${HERA_VENV_PYTHON:-python3}" -m venv "$E"
P=("$E/bin/pip" install -q --disable-pip-version-check)
"${P[@]}" --extra-index-url https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0
"${P[@]}" accelerate==1.6.0 "numpy<2" opencv-python-headless==4.11.0.86 pillow==11.2.1 qwen-vl-utils==0.0.11 \
   safetensors==0.5.3 scipy==1.13.1 sentencepiece tqdm==4.67.1 diffusers==0.33.1 imageio
"${P[@]}" -e "$C/source/train_code/transformers-main"
V=$("$E/bin/python" -c "import sys; print(f\"cp{sys.version_info.major}{sys.version_info.minor}\")")
"${P[@]}" "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-$V-$V-linux_x86_64.whl" \
  || echo "flash-attn wheel not installed: serve with --attention sdpa"
"$E/bin/python" -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
"$E/bin/python" -c "import flash_attn; print(\"flash_attn\", flash_attn.__version__)" || true
echo SETUP_DONE
