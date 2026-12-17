#!/bin/bash
# setup_uninavid.sh : (worker) everything the Uni-NaVid server needs, on the worker-local disk.
#   the authors code at a pinned commit, the public weights (Hugging Face Jzzhang/Uni-NaVid,
#   revision 0437222, folder uninavid-7b-full-224-video-fps-1-grid-2; not gated, no token is
#   used) and the EVA-ViT-G vision encoder, both first downloaded to the shared disk, and a
#   Python 3.10 environment with the package versions of the authors pyproject.toml that
#   inference imports (training-only packages are left out).
# Run it on the worker; start the server with servers/navigation/uninavid/serve.py afterwards.
set -euo pipefail
source "$(dirname "$0")/../../paths.sh"
SHARED=${UNINAVID_SHARED:-$HERA_MODELS/Uni-NaVid}
D=$HERA_CACHE/uninavid
COMMIT=79ef5ea3fea14c205342d1ab070563d84c7a966a
mkdir -p "$D"
if [ ! -d "$D/source/.git" ]; then
  if [ -d "$SHARED/source/.git" ]; then git clone -q "$SHARED/source" "$D/source"
  else git clone -q https://github.com/jzhzhang/Uni-NaVid.git "$D/source"; fi
fi
git -C "$D/source" checkout -q $COMMIT
# The checkpoint names its encoder and image processor by paths relative to the source folder.
mkdir -p "$D/source/model_zoo"
rsync -a "$SHARED/eva_vit_g.pth" "$D/source/model_zoo/"
rsync -a "$SHARED/uninavid-7b-full-224-video-fps-1-grid-2" "$D/source/model_zoo/"
[ -x "$D/env/bin/python" ] || virtualenv -q -p python3.10 "$D/env"
"$D/env/bin/pip" install -q --disable-pip-version-check torch==2.0.1 torchvision==0.15.2 transformers==4.31.0 \
  tokenizers==0.13.3 accelerate==0.21.0 sentencepiece==0.1.99 einops==0.6.1 einops-exts==0.0.4 timm==0.6.13 \
  "numpy<2" pillow protobuf==3.20.3
"$D/env/bin/python" -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
echo SETUP_DONE
