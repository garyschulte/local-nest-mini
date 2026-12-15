#!/bin/bash
# Convert one of FUTO's ACFT Whisper fine-tunes to whisper.cpp's ggml format.
# FUTO publishes them only as Hugging Face safetensors. ACFT models are tuned
# for the shortened --audio-ctx window the assistant uses, and stock models can
# loop or repeat words there.
#
# Run it inside the image, from the repo root (needs network access):
#   docker run --rm -v "$PWD:/repo" localhost/local-nest-mini:jetson \
#     bash /repo/host/convert-futo-stt.sh base.en
# Writes models/stt/futo-<size>.bin. Sizes: tiny.en base.en small.en tiny base small.
# The converter gets its own throwaway environment (CPU torch, numpy,
# transformers) under the temp dir: Piper's environment has no torch, and the
# container is thrown away afterwards, so none of it reaches the image.
set -euo pipefail

size=${1:-base.en}
case "$size" in
  tiny.en|base.en|small.en|tiny|base|small) ;;
  *) echo "usage: $0 [tiny.en|base.en|small.en|tiny|base|small]" >&2; exit 2 ;;
esac

repo=$(cd "$(dirname "$0")/.." && pwd)
out="$repo/models/stt/futo-$size.bin"
work=$(mktemp -d)
trap 'find "$work" -delete' EXIT
mkdir -p "$work/model" "$work/whisper/whisper/assets" "$work/out" "$(dirname "$out")"

hf="https://huggingface.co/futo-org/acft-whisper-$size/resolve/main"
for f in config.json generation_config.json vocab.json added_tokens.json model.safetensors; do
  curl -fL --retry 3 -o "$work/model/$f" "$hf/$f"
done
# The converter takes the mel filterbank from an openai/whisper checkout.
curl -fL --retry 3 -o "$work/whisper/whisper/assets/mel_filters.npz" \
  https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/mel_filters.npz

# torch from the CPU-only index (an aarch64 wheel, no CUDA download), the rest from PyPI.
uv venv --quiet --python 3.12 "$work/venv"
uv pip install --quiet --python "$work/venv/bin/python" \
  --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu'
uv pip install --quiet --python "$work/venv/bin/python" numpy transformers
"$work/venv/bin/python" /opt/whisper/convert-h5-to-ggml.py "$work/model" "$work/whisper" "$work/out"
mv "$work/out/ggml-model.bin" "$out"

echo "Wrote $out. Test transcription:"
whisper-cli -m "$out" -f /opt/whisper/jfk.wav -nt -np -bs 1 -bo 1
