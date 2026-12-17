#!/bin/bash
# Public, ungated files only; no credentials are sent (plain wget, no token).
set -eu
source "$(dirname "$0")/../../paths.sh"
R=https://huggingface.co/Jzzhang/Uni-NaVid/resolve/0437222534b2a19abeb20710bfd53c44c5bf3dd4
D=$HERA_MODELS/Uni-NaVid
M=uninavid-7b-full-224-video-fps-1-grid-2
mkdir -p "$D/$M" "$D/test_cases"
cd "$D/$M"
for f in added_tokens.json config.json generation_config.json pytorch_model.bin.index.json special_tokens_map.json tokenizer.model tokenizer_config.json pytorch_model-00002-of-00002.bin pytorch_model-00001-of-00002.bin; do
  wget -q -c "$R/$M/$f" -O "$f" &
done
cd "$D"
wget -q -c https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth -O eva_vit_g.pth &
wget -q -c "$R/README.md" -O README.hf.md &
wait
ls -l "$D" "$D/$M"
echo DONE
