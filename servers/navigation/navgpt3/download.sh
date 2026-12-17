#!/bin/bash
# fetch_navgpt3.sh : download the public NavGPT3-8B model from Hugging Face to the shared disk.
set -eu
source "$(dirname "$0")/../../paths.sh"
REPO=Metacognition-AI/NavGPT3-8B
DEST=$HERA_MODELS/NavGPT3-8B
mkdir -p "$DEST"
for f in LICENSE LICENSE-Apache-2.0 NOTICE README.md added_tokens.json chat_template.jinja config.json generation_config.json \
         merges.txt model.safetensors.index.json preprocessor_config.json special_tokens_map.json tokenizer.json \
         tokenizer_config.json video_preprocessor_config.json vocab.json \
         model-00001-of-00004.safetensors model-00002-of-00004.safetensors model-00003-of-00004.safetensors model-00004-of-00004.safetensors; do
  curl -sSL --fail --retry 5 -C - -o "$DEST/$f" "https://huggingface.co/$REPO/resolve/main/$f" || echo "FAILED $f"
done
ls -la "$DEST"
echo done
