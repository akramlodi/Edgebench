#!/bin/sh
# Run after reproduce.sh. Repeats the compression study for the published seed.
set -eu
edge() { python -m edgebench "$@"; }
edge finetune fault/cnn cnn-ft
edge prune digits/resnet18 pruned
edge finetune digits/pruned pruned-ft --epochs 20 --lr 0.0003 --device auto
edge finetune digits/resnet18 resnet18-ft --epochs 20 --lr 0.0003 --device auto
edge distill digits/resnet18-ft student-kd --student examples.students:image_cnn --lr 0.003
edge distill digits/resnet18-ft student --student examples.students:image_cnn --lr 0.003 --alpha 0
edge export digits/pruned
for model in fault/cnn-ft digits/student digits/student-kd; do
    edge export "$model"
    edge quantize "$model" static
done
for model in digits/resnet18-ft digits/pruned-ft; do
    edge export "$model" --atol 0.001
    edge quantize "$model" static
done
edge benchmark configs/compression.toml compression
edge report compression work/reports/compression
