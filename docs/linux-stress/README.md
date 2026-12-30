# linux-stress measurements

Linux-6.8.0-117-generic-aarch64-with-glibc2.41 · 3 repetitions · 17 of 17 configurations complete.

The table uses worst repetition P95, P99, peak RSS and deadline miss rate. P50 and throughput are repetition means. IDs match [summary](summary.json) and [individual trials](trials.json).

Teal represents ORT FP32, orange static QDQ, magenta dynamic and purple PyTorch. Diamonds mark non-dominated stable batch-one candidates within each resource and pressure setting. Overlapping points share coordinates on these projections.

## digits

![Trade-offs](digits.png)

Frontier IDs [11, 13, 15, 16]

| ID | Configuration | Accuracy | Macro F1 | MiB | RSS MiB | P50 ms | P95 ms | P99 ms | Samples/s | Miss % |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | resnet18 fp32 1c 256MiB | 0.9444 | 0.9444 | 42.64552 | 113.0 | 4.95945 | 5.41430 | 6.28673 | 198 | 41.450 |
| 11 | resnet18 static 1c 256MiB | 0.9593 | 0.9590 | 10.78148 | 92.6 | 0.80502 | 0.88319 | 1.02445 | 1199 | 0.050 |
| 12 | resnet18 fp32 2t 2c 256MiB | 0.9444 | 0.9444 | 42.64552 | 112.9 | 2.72420 | 3.05125 | 3.73402 | 357 | 0.250 |
| 13 | resnet18 static 2t 2c 256MiB | 0.9593 | 0.9590 | 10.78148 | 92.8 | 0.60179 | 0.74198 | 1.29586 | 1560 | 0.050 |
| 14 | resnet18 fp32 4t 4c 256MiB | 0.9444 | 0.9444 | 42.64552 | 113.0 | 1.84741 | 2.59973 | 3.35788 | 516 | 0.100 |
| 15 | resnet18 static 4t 4c 256MiB | 0.9593 | 0.9590 | 10.78148 | 92.8 | 0.47663 | 0.74620 | 1.01600 | 1923 | 0.000 |
| 16 | resnet18 static 1c 512MiB | 0.9593 | 0.9590 | 10.78148 | 93.2 | 0.80312 | 0.84357 | 0.91470 | 1210 | 0.002 |

## fault

![Trade-offs](fault.png)

Frontier IDs [0, 1, 2, 4, 5, 6, 7, 8, 9]

| ID | Configuration | Accuracy | Macro F1 | MiB | RSS MiB | P50 ms | P95 ms | P99 ms | Samples/s | Miss % |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | tuned fp32 1c 256MiB | 0.9497 | 0.9496 | 0.01109 | 67.7 | 0.00894 | 0.01021 | 0.02229 | 49144 | 0.014 |
| 1 | tuned static 1c 256MiB | 0.9388 | 0.9350 | 0.00867 | 68.3 | 0.00953 | 0.01042 | 0.01233 | 48847 | 0.008 |
| 2 | cnn fp32 1c 256MiB | 0.9270 | 0.9264 | 0.02691 | 67.7 | 0.01396 | 0.01562 | 0.02212 | 40595 | 0.020 |
| 3 | cnn static 1c 256MiB | 0.9270 | 0.9260 | 0.01314 | 68.5 | 0.01192 | 0.01517 | 0.01854 | 43772 | 0.004 |
| 4 | tuned fp32 1c 256MiB busy | 0.9497 | 0.9496 | 0.01109 | 67.7 | 0.00954 | 0.01146 | 0.01383 | 23557 | 0.040 |
| 5 | tuned fp32 1c 256MiB busy +128MiB | 0.9497 | 0.9496 | 0.01109 | 67.4 | 0.00940 | 0.01087 | 0.01287 | 23876 | 0.030 |
| 6 | tuned static 1c 256MiB busy | 0.9388 | 0.9350 | 0.00867 | 68.4 | 0.00981 | 0.01158 | 0.01379 | 23389 | 0.038 |
| 7 | tuned static 1c 256MiB busy +128MiB | 0.9388 | 0.9350 | 0.00867 | 68.4 | 0.00999 | 0.01171 | 0.01337 | 23112 | 0.026 |
| 8 | tuned fp32 2t 2c 256MiB | 0.9497 | 0.9496 | 0.01109 | 67.8 | 0.00893 | 0.01117 | 0.01217 | 46810 | 0.016 |
| 9 | tuned fp32 4t 4c 256MiB | 0.9497 | 0.9496 | 0.01109 | 67.9 | 0.00912 | 0.01696 | 0.02025 | 46728 | 0.008 |
