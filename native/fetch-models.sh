#!/bin/sh
set -eu
cd "$(dirname "$0")"
base=https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-coreml/resolve/7dd20fe6b1797d35f5e3307e8b1732d9a178edfe
while read -r hash path; do
    if [ -f "$path" ] && echo "$hash  $path" | shasum -a 256 -c - >/dev/null 2>&1; then continue; fi
    case "$path" in
      models/lid.176.ftz) url=https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz ;;
      models/*) url="$base/${path#models/}" ;;
      *) exit 1 ;;
    esac
    mkdir -p "$(dirname "$path")"
    curl -fsSL --retry 3 "$url" -o "$path.part"
    if [ "$path" = models/Encoder_v2.mlmodelc/model.mil ]; then
        swift patch-model.swift "$path.part" "$path.part"
    fi
    echo "$hash  $path.part" | shasum -a 256 -c -
    mv "$path.part" "$path"
done < MODELS.sha256
shasum -a 256 -c MODELS.sha256
