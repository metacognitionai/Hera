#!/bin/bash
# setup_navid.sh : (worker) everything the NaVid server needs, on the worker-local disk.
#   the authors evaluation code at a pinned commit (github.com/jzhzhang/NaVid-VLN-CE, which holds
#   the model code in navid/), the public weights (Hugging Face Jzzhang/NaVid, revision 1f96dbd,
#   folder navid-7b-full-224-video-fps-1-grid-2-r2r-rxr-training-split; not gated, no token is
#   used) and the EVA-ViT-G vision encoder, all first downloaded to the shared disk, and a
#   Python 3.10 environment with the package versions of the authors requirements.txt that
#   inference imports (the simulator, serving and training packages are left out).
# Run it on the worker; start the server with servers/navigation/navid/serve.py afterwards.
set -euo pipefail
source "$(dirname "$0")/../../paths.sh"
SHARED=${NAVID_SHARED:-$HERA_MODELS/NaVid}
EVA=${NAVID_EVA:-$HERA_MODELS/Uni-NaVid/eva_vit_g.pth}     # the same file for both models
D=$HERA_CACHE/navid
COMMIT=ce2f804
mkdir -p "$D"
if [ ! -d "$D/source/.git" ]; then
  if [ -d "$SHARED/source/.git" ]; then git clone -q "$SHARED/source" "$D/source"
  else git clone -q https://github.com/jzhzhang/NaVid-VLN-CE.git "$D/source"; fi
fi
git -C "$D/source" checkout -q $COMMIT
# The checkpoint names its encoder and image processor by paths relative to the source folder.
mkdir -p "$D/source/model_zoo"
rsync -a "$EVA" "$D/source/model_zoo/"
rsync -a "$SHARED/navid-7b-full-224-video-fps-1-grid-2-r2r-rxr-training-split" "$D/source/model_zoo/"
[ -x "$D/env/bin/python" ] || virtualenv -q -p python3.10 "$D/env"
"$D/env/bin/pip" install -q --disable-pip-version-check torch==2.0.1 torchvision==0.15.2 transformers==4.31.0 \
  tokenizers==0.13.3 accelerate==0.21.0 sentencepiece==0.1.99 einops==0.6.1 einops-exts==0.0.4 timm==0.6.13 \
  "numpy<2" pillow protobuf==3.20.3
"$D/env/bin/python" -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
echo SETUP_DONE
