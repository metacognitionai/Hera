#!/bin/bash
# Public, ungated files only; no credentials are sent (plain wget, no token).
set -eu
source "$(dirname "$0")/../../paths.sh"
R=https://huggingface.co/Jzzhang/NaVid/resolve/1f96dbdc5c24594220395beeb447cbee728a84a9
D=$HERA_MODELS/NaVid
M=navid-7b-full-224-video-fps-1-grid-2-r2r-rxr-training-split
mkdir -p "$D/$M"
cd "$D/$M"
for f in added_tokens.json config.json generation_config.json pytorch_model.bin.index.json special_tokens_map.json tokenizer.model tokenizer_config.json pytorch_model-00002-of-00002.bin pytorch_model-00001-of-00002.bin; do
  wget -q -c "$R/$M/$f" -O "$f" &
done
cd "$D"
wget -q -c "$R/README.md" -O README.hf.md &
[ -d source/.git ] || git clone -q https://github.com/jzhzhang/NaVid-VLN-CE.git source
wait
ls -l "$D" "$D/$M"
echo DONE
