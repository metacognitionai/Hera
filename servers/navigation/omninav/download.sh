#!/bin/bash
# download.sh : (controller) the public OmniNav Flow Matching checkpoint and the official source, no credentials.
# Weights: https://www.modelscope.ai/models/chongchongjj/OmniNav_Flow (linked from the official README).
set -euo pipefail
source "$(dirname "$0")/../../paths.sh"
D=$HERA_MODELS/OmniNav_Flow; S=$HERA_MODELS/OmniNav-source
mkdir -p "$D"
for f in README.md added_tokens.json chat_template.json config.json configuration.json generation_config.json merges.txt model.safetensors.index.json preprocessor_config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  curl -fsSL -C - --retry 5 -o "$D/$f" "https://www.modelscope.ai/models/chongchongjj/OmniNav_Flow/resolve/master/$f"
done
[ -d "$S/.git" ] || git clone -q https://github.com/amap-cvlab/OmniNav.git "$S"
git -C "$S" checkout -q e8b485953c6555e841a3283c3e3a4f7d8d0f24c3
ls -l "$D"; sha256sum "$D"/*.safetensors
echo DOWNLOAD_DONE
