#!/bin/sh
# Run after uv sync --locked --extra build and activation.
set -eu
edge() { python -m edgebench "$@"; }
edge faultsense "${1:?Pass a prepared FaultSense checkout}"
edge digits
for mode in scratch distilled tuned; do
    edge train "$mode"
done
for model in fault/cnn fault/scratch fault/distilled fault/tuned digits/resnet18; do
    edge export "$model"
    edge quantize "$model" static
done
edge export fault/pruned
edge export fault/gru
edge quantize fault/gru dynamic
for model in fault/cnn/fp32 fault/cnn/static fault/gru/dynamic digits/resnet18/fp32 digits/resnet18/static; do
    edge profile "$model"
done
edge profile fault/cnn/fp32 --graph disable_all
edge benchmark configs/native.toml native
edge report native work/reports/native
