# linux-stress measurements

Linux-6.8.0-117-generic-aarch64-with-glibc2.41 · 3 repetitions · 17 of 17 configurations complete.

The table uses worst repetition P95, P99, peak RSS and deadline miss rate. P50 and throughput are repetition means. IDs match [summary](summary.json) and [individual trials](trials.json).

Teal represents ORT FP32, orange static QDQ, magenta dynamic and purple PyTorch. Diamonds mark non-dominated stable batch-one candidates within each resource and pressure setting. Overlapping points share coordinates on these projections.

## digits

![Trade-offs](digits.png)

![Comparisons](digits-comparisons.png)

Latency markers and bars show mean P50. Whiskers span the fastest and slowest repetition.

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

### Startup, pipeline and CPU

Repetition means, except worst pipeline P95 and worst memory overhead. Load and cold start exclude process launch and library imports. Cold start is the time through the first prediction.

| ID | Configuration | Parameters | Load ms | Cold start ms | Preprocess ms | Model mean ± SD ms | Postprocess ms | Pipeline P95 ms | CPU % | Overhead MiB |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | resnet18 fp32 1c 256MiB | 11,181,642 | 54.95 | 60.67 | 0.0151 | 5.0212 ± 0.3363 | 0.0165 | 5.4719 | 100 | 80.1 |
| 11 | resnet18 static 1c 256MiB | 11,181,642 | 42.93 | 44.07 | 0.0094 | 0.8166 ± 0.1073 | 0.0075 | 0.9134 | 100 | 59.8 |
| 12 | resnet18 fp32 2t 2c 256MiB | 11,181,642 | 60.24 | 64.46 | 0.0141 | 2.7723 ± 0.3062 | 0.0137 | 3.0862 | 200 | 80.1 |
| 13 | resnet18 static 2t 2c 256MiB | 11,181,642 | 39.52 | 40.44 | 0.0113 | 0.6213 ± 0.1144 | 0.0090 | 0.7795 | 200 | 60.0 |
| 14 | resnet18 fp32 4t 4c 256MiB | 11,181,642 | 41.79 | 46.10 | 0.0164 | 1.9134 ± 0.2763 | 0.0151 | 2.6637 | 399 | 80.2 |
| 15 | resnet18 static 4t 4c 256MiB | 11,181,642 | 28.50 | 30.37 | 0.0108 | 0.5012 ± 0.0736 | 0.0089 | 0.7806 | 399 | 60.0 |
| 16 | resnet18 static 1c 512MiB | 11,181,642 | 19.13 | 20.25 | 0.0080 | 0.8107 ± 0.0530 | 0.0069 | 0.8610 | 100 | 60.4 |

## fault

![Trade-offs](fault.png)

![Comparisons](fault-comparisons.png)

Latency markers and bars show mean P50. Whiskers span the fastest and slowest repetition.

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

### Startup, pipeline and CPU

Repetition means, except worst pipeline P95 and worst memory overhead. Load and cold start exclude process launch and library imports. Cold start is the time through the first prediction.

| ID | Configuration | Parameters | Load ms | Cold start ms | Preprocess ms | Model mean ± SD ms | Postprocess ms | Pipeline P95 ms | CPU % | Overhead MiB |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | tuned fp32 1c 256MiB | 2,686 | 1.84 | 2.05 | 0.0038 | 0.0095 ± 0.0592 | 0.0066 | 0.0222 | 99 | 34.9 |
| 1 | tuned static 1c 256MiB | 2,686 | 2.39 | 2.59 | 0.0038 | 0.0097 ± 0.0119 | 0.0066 | 0.0215 | 99 | 35.5 |
| 2 | cnn fp32 1c 256MiB | 6,894 | 2.01 | 2.23 | 0.0035 | 0.0142 ± 0.0078 | 0.0065 | 0.0269 | 100 | 34.8 |
| 3 | cnn static 1c 256MiB | 6,894 | 26.60 | 26.82 | 0.0035 | 0.0122 ± 0.0049 | 0.0068 | 0.0276 | 99 | 35.7 |
| 4 | tuned fp32 1c 256MiB busy | 2,686 | 1.85 | 2.06 | 0.0068 | 0.0193 ± 0.6878 | 0.0156 | 0.0231 | 49 | 34.8 |
| 5 | tuned fp32 1c 256MiB busy +128MiB | 2,686 | 18.70 | 18.99 | 0.0070 | 0.0205 ± 0.7407 | 0.0133 | 0.0227 | 49 | 34.6 |
| 6 | tuned static 1c 256MiB busy | 2,686 | 3.02 | 3.28 | 0.0065 | 0.0200 ± 0.7084 | 0.0148 | 0.0239 | 49 | 35.6 |
| 7 | tuned static 1c 256MiB busy +128MiB | 2,686 | 19.77 | 20.01 | 0.0058 | 0.0214 ± 0.7516 | 0.0147 | 0.0242 | 49 | 35.6 |
| 8 | tuned fp32 2t 2c 256MiB | 2,686 | 7.90 | 8.11 | 0.0039 | 0.0098 ± 0.1176 | 0.0072 | 0.0243 | 196 | 35.0 |
| 9 | tuned fp32 4t 4c 256MiB | 2,686 | 5.46 | 5.69 | 0.0040 | 0.0098 ± 0.0043 | 0.0072 | 0.0355 | 204 | 35.1 |
