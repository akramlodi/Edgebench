# linux-recommended measurements

Linux-6.8.0-117-generic-aarch64-with-glibc2.41 · 3 repetitions · 15 of 17 configurations complete.

The table uses worst repetition P95, P99, peak RSS and deadline miss rate. P50 and throughput are repetition means. IDs match [summary](summary.json) and [individual trials](trials.json).

Teal represents ORT FP32, orange static QDQ, magenta dynamic and purple PyTorch. Diamonds mark non-dominated stable batch-one candidates within each resource and pressure setting. Overlapping points share coordinates on these projections.

## digits

![Trade-offs](digits.png)

![Comparisons](digits-comparisons.png)

Latency markers and bars show mean P50. Whiskers span the fastest and slowest repetition.

Frontier IDs [8, 9, 10, 11, 12, 13, 15, 16]

| ID | Configuration | Accuracy | Macro F1 | MiB | RSS MiB | P50 ms | P95 ms | P99 ms | Samples/s | Miss % |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | student fp32 1c 256MiB | 0.9556 | 0.9563 | 0.09368 | 68.9 | 0.09289 | 0.10101 | 0.10676 | 9215 | 0.020 |
| 9 | student static 1c 256MiB | 0.9556 | 0.9563 | 0.03191 | 69.7 | 0.05299 | 0.05942 | 0.06584 | 15128 | 0.000 |
| 10 | pruned-ft static 1c 256MiB | 0.9704 | 0.9706 | 2.75508 | 76.2 | 0.30824 | 0.32360 | 0.35620 | 3054 | 0.020 |
| 11 | resnet18-ft static 1c 256MiB | 0.9926 | 0.9927 | 10.78146 | 92.6 | 0.81114 | 0.84636 | 0.97925 | 1191 | 0.020 |
| 12 | student static 1c 256MiB busy | 0.9556 | 0.9563 | 0.03191 | 70.2 | 0.05496 | 0.06325 | 0.06851 | 7156 | 0.110 |
| 13 | student static 1c 256MiB busy +128MiB | 0.9556 | 0.9563 | 0.03191 | 70.1 | 0.05490 | 0.06296 | 0.07930 | 7134 | 0.130 |
| 15 | student static 1c 32MiB | 0.9556 | 0.9563 | 0.03191 | 69.3 | 0.05410 | 0.06429 | 0.07101 | 12751 | 0.020 |
| 16 | student static 1c 48MiB | 0.9556 | 0.9563 | 0.03191 | 69.7 | 0.05335 | 0.06138 | 0.07255 | 14199 | 0.020 |

### Startup, pipeline and CPU

Repetition means, except worst pipeline P95 and worst memory overhead. Load and cold start exclude process launch and library imports. Cold start is the time through the first prediction.

| ID | Configuration | Parameters | Load ms | Cold start ms | Preprocess ms | Model mean ± SD ms | Postprocess ms | Pipeline P95 ms | CPU % | Overhead MiB |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | student fp32 1c 256MiB | 24,346 | 2.05 | 2.34 | 0.0068 | 0.0968 ± 0.2136 | 0.0045 | 0.1127 | 98 | 36.1 |
| 9 | student static 1c 256MiB | 24,346 | 26.60 | 26.90 | 0.0066 | 0.0545 ± 0.0431 | 0.0045 | 0.0710 | 98 | 36.8 |
| 10 | pruned-ft static 1c 256MiB | 2,801,450 | 10.68 | 11.29 | 0.0072 | 0.3148 ± 0.2280 | 0.0050 | 0.3367 | 98 | 43.4 |
| 11 | resnet18-ft static 1c 256MiB | 11,181,642 | 68.58 | 69.79 | 0.0090 | 0.8226 ± 0.1327 | 0.0074 | 0.8667 | 99 | 59.8 |
| 12 | student static 1c 256MiB busy | 24,346 | 2.45 | 2.69 | 0.0162 | 0.1094 ± 1.6349 | 0.0137 | 0.0764 | 49 | 37.4 |
| 13 | student static 1c 256MiB busy +128MiB | 24,346 | 2.66 | 2.92 | 0.0128 | 0.1169 ± 1.7494 | 0.0100 | 0.0763 | 49 | 37.3 |
| 15 | student static 1c 32MiB | 24,346 | 2.59 | 2.83 | 0.0173 | 0.0558 ± 0.0445 | 0.0050 | 0.1180 | 90 | 36.5 |
| 16 | student static 1c 48MiB | 24,346 | 2.77 | 3.01 | 0.0106 | 0.0552 ± 0.0452 | 0.0046 | 0.0741 | 93 | 36.8 |

## fault

![Trade-offs](fault.png)

![Comparisons](fault-comparisons.png)

Latency markers and bars show mean P50. Whiskers span the fastest and slowest repetition.

Frontier IDs [0, 1, 2, 3, 4, 6, 7]

| ID | Configuration | Accuracy | Macro F1 | MiB | RSS MiB | P50 ms | P95 ms | P99 ms | Samples/s | Miss % |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | cnn-ft fp32 1c 256MiB | 0.9765 | 0.9764 | 0.02691 | 67.5 | 0.01396 | 0.01583 | 0.01971 | 38539 | 0.030 |
| 1 | cnn-ft static 1c 256MiB | 0.9740 | 0.9742 | 0.01313 | 68.6 | 0.01186 | 0.01333 | 0.01754 | 43529 | 0.006 |
| 2 | tuned fp32 1c 256MiB | 0.9497 | 0.9496 | 0.01109 | 67.7 | 0.00897 | 0.01029 | 0.01313 | 50433 | 0.008 |
| 3 | cnn-ft fp32 1c 256MiB busy | 0.9765 | 0.9764 | 0.02691 | 67.6 | 0.01454 | 0.01696 | 0.02042 | 18649 | 0.036 |
| 4 | cnn-ft fp32 1c 256MiB busy +128MiB | 0.9765 | 0.9764 | 0.02691 | 67.6 | 0.01446 | 0.01671 | 0.02088 | 18731 | 0.066 |
| 6 | cnn-ft fp32 1c 32MiB | 0.9765 | 0.9764 | 0.02691 | 65.9 | 0.01389 | 0.01875 | 0.02334 | 35274 | 0.080 |
| 7 | cnn-ft fp32 1c 48MiB | 0.9765 | 0.9764 | 0.02691 | 65.9 | 0.01386 | 0.01642 | 0.02155 | 39835 | 0.020 |

### Startup, pipeline and CPU

Repetition means, except worst pipeline P95 and worst memory overhead. Load and cold start exclude process launch and library imports. Cold start is the time through the first prediction.

| ID | Configuration | Parameters | Load ms | Cold start ms | Preprocess ms | Model mean ± SD ms | Postprocess ms | Pipeline P95 ms | CPU % | Overhead MiB |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | cnn-ft fp32 1c 256MiB | 6,894 | 1.70 | 1.90 | 0.0038 | 0.0146 ± 0.0714 | 0.0072 | 0.0282 | 96 | 34.7 |
| 1 | cnn-ft static 1c 256MiB | 6,894 | 2.90 | 3.14 | 0.0040 | 0.0121 ± 0.0070 | 0.0066 | 0.0262 | 98 | 35.7 |
| 2 | tuned fp32 1c 256MiB | 2,686 | 2.12 | 2.36 | 0.0034 | 0.0095 ± 0.0751 | 0.0065 | 0.0215 | 97 | 34.9 |
| 3 | cnn-ft fp32 1c 256MiB busy | 6,894 | 1.91 | 2.13 | 0.0075 | 0.0295 ± 0.8578 | 0.0158 | 0.0295 | 49 | 34.8 |
| 4 | cnn-ft fp32 1c 256MiB busy +128MiB | 6,894 | 2.20 | 2.45 | 0.0098 | 0.0299 ± 0.8669 | 0.0128 | 0.0285 | 49 | 34.8 |
| 6 | cnn-ft fp32 1c 32MiB | 6,894 | 1.92 | 2.15 | 0.0071 | 0.0148 ± 0.0260 | 0.0066 | 0.0308 | 87 | 33.1 |
| 7 | cnn-ft fp32 1c 48MiB | 6,894 | 27.14 | 27.37 | 0.0039 | 0.0143 ± 0.0127 | 0.0065 | 0.0294 | 103 | 33.1 |

## Failed configurations

| ID | Configuration | Failed repetitions | First error |
|---:|:---|---:|:---|
| 5 | fault cnn-ft fp32 1c 24MiB | 3 of 3 | OOM killed exit status 137 |
| 14 | digits student static 1c 24MiB | 3 of 3 | OOM killed exit status 137 |
