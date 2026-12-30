#!/usr/bin/env bash
# Download a supported model with plain curl.
#
#   scripts/download_model.sh [granite|moonlight] [target_dir]
#
#   granite   ibm-granite/granite-3.1-1b-a400m-instruct   (Apache-2.0, ~2.7 GB)
#             -> models/granite-moe
#   moonlight moonshotai/Moonlight-16B-A3B-Instruct        (MIT, ~32 GB)
#             -> models/moonlight
#
# Files already present are skipped, so an interrupted download can be resumed
# by running the script again (a partial file is re-fetched with curl -C -).
set -euo pipefail
MODEL="${1:-granite}"
case "$MODEL" in
  granite)
    REPO="ibm-granite/granite-3.1-1b-a400m-instruct"
    DIR="${2:-models/granite-moe}"
    FILES="config.json generation_config.json tokenizer.json tokenizer_config.json
           special_tokens_map.json added_tokens.json model.safetensors"
    ;;
  moonlight)
    REPO="moonshotai/Moonlight-16B-A3B-Instruct"
    DIR="${2:-models/moonlight}"
    FILES="config.json generation_config.json tokenizer_config.json tiktoken.model
           model.safetensors.index.json"
    for i in $(seq 1 27); do FILES="$FILES model-$i-of-27.safetensors"; done
    ;;
  *) echo "unknown model '$MODEL' (expected granite or moonlight)" >&2; exit 1 ;;
esac
mkdir -p "$DIR"
for f in $FILES; do
  if [ -s "$DIR/$f" ] && [ ! -e "$DIR/$f.part" ]; then
    echo "have $f"; continue
  fi
  echo "downloading $f"
  touch "$DIR/$f.part"
  curl -fL --retry 3 -C - -o "$DIR/$f" "https://huggingface.co/$REPO/resolve/main/$f"
  rm -f "$DIR/$f.part"
done
echo "model ready in $DIR"
