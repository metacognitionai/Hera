#!/bin/bash
# Public, ungated files only; no credentials are sent (plain wget, no token).
# StreamVLN checkpoint for the VLN-CE benchmarks (Hugging Face
# mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln, revision 1a96b9d) and its
# vision tower (google/siglip-so400m-patch14-384, named by the checkpoint config).
set -eu
source "$(dirname "$0")/../../paths.sh"
D=$HERA_MODELS/StreamVLN
M=StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln
R=https://huggingface.co/mengwei0427/$M/resolve/1a96b9d37a45b28d1acf3135d0bda3a39803b264
mkdir -p "$D/$M"
cd "$D/$M"
for f in README.md added_tokens.json config.json generation_config.json merges.txt model.safetensors.index.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json model-00001-of-00004.safetensors model-00002-of-00004.safetensors model-00003-of-00004.safetensors model-00004-of-00004.safetensors; do
  wget -q -c "$R/$f" -O "$f" &
done
wait
ls -l "$D/$M"
echo DONE
# The vision tower the checkpoint config names; the model class builds it from these files and the
# checkpoint then overwrites its weights (google/siglip-so400m-patch14-384, public, revision 9fdffc5).
S=$D/siglip-so400m-patch14-384
mkdir -p "$S"; cd "$S"
for f in config.json preprocessor_config.json model.safetensors; do
  wget -q -c "https://huggingface.co/google/siglip-so400m-patch14-384/resolve/9fdffc58afc957d1a03a25b10dba0329ab15c2a3/$f" -O "$f" &
done
wait
ls -l "$S"
echo DONE2
