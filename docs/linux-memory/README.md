# linux-memory measurements

Linux-6.8.0-117-generic-aarch64-with-glibc2.41 · 3 repetitions · 10 of 18 configurations complete.

The table uses worst repetition P95, P99, peak RSS and deadline miss rate. P50 and throughput are repetition means. IDs match [summary](summary.json) and [individual trials](trials.json).

Teal represents ORT FP32, orange static QDQ, magenta dynamic and purple PyTorch. Diamonds mark non-dominated stable batch-one candidates within each resource and pressure setting. Overlapping points share coordinates on these projections.

## digits

![Trade-offs](digits.png)

![Comparisons](digits-comparisons.png)

Latency markers and bars show mean P50. Whiskers span the fastest and slowest repetition.

Frontier IDs [14, 15, 16, 17]

| ID | Configuration | Accuracy | Macro F1 | MiB | RSS MiB | P50 ms | P95 ms | P99 ms | Samples/s | Miss % |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | resnet18 fp32 1c 128MiB | 0.9444 | 0.9444 | 42.64552 | 112.7 | 4.96632 | 5.42778 | 7.36949 | 197 | 46.200 |
| 12 | resnet18 fp32 1c 160MiB | 0.9444 | 0.9444 | 42.64552 | 112.8 | 4.94312 | 5.38517 | 8.01871 | 198 | 34.600 |
| 14 | resnet18 static 1c 64MiB | 0.9593 | 0.9590 | 10.78148 | 92.4 | 0.80658 | 0.84621 | 0.87647 | 1198 | 0.200 |
| 15 | resnet18 static 1c 96MiB | 0.9593 | 0.9590 | 10.78148 | 92.4 | 0.80805 | 0.84618 | 0.86416 | 1202 | 0.000 |
| 16 | resnet18 static 1c 128MiB | 0.9593 | 0.9590 | 10.78148 | 92.4 | 0.80256 | 0.82303 | 0.84458 | 1205 | 0.200 |
| 17 | resnet18 static 1c 160MiB | 0.9593 | 0.9590 | 10.78148 | 92.4 | 0.80398 | 0.83633 | 0.86194 | 1195 | 0.000 |

### Startup, pipeline and CPU

Repetition means, except worst pipeline P95 and worst memory overhead. Load and cold start exclude process launch and library imports. Cold start is the time through the first prediction.

| ID | Configuration | Parameters | Load ms | Cold start ms | Preprocess ms | Model mean ± SD ms | Postprocess ms | Pipeline P95 ms | CPU % | Overhead MiB |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | resnet18 fp32 1c 128MiB | 11,181,642 | 25.89 | 31.38 | 0.0219 | 5.0438 ± 0.3101 | 0.0180 | 5.5057 | 100 | 79.9 |
| 12 | resnet18 fp32 1c 160MiB | 11,181,642 | 75.14 | 80.77 | 0.0203 | 5.0248 ± 0.3049 | 0.0170 | 5.4232 | 99 | 80.0 |
| 14 | resnet18 static 1c 64MiB | 11,181,642 | 71.88 | 73.06 | 0.0125 | 0.8142 ± 0.0900 | 0.0074 | 0.9043 | 101 | 59.6 |
| 15 | resnet18 static 1c 96MiB | 11,181,642 | 19.90 | 21.05 | 0.0137 | 0.8107 ± 0.0146 | 0.0072 | 0.8995 | 100 | 59.6 |
| 16 | resnet18 static 1c 128MiB | 11,181,642 | 46.26 | 47.47 | 0.0122 | 0.8099 ± 0.1107 | 0.0071 | 0.8827 | 100 | 59.6 |
| 17 | resnet18 static 1c 160MiB | 11,181,642 | 19.19 | 20.34 | 0.0128 | 0.8165 ± 0.1549 | 0.0070 | 0.8886 | 98 | 59.6 |

## fault

![Trade-offs](fault.png)

![Comparisons](fault-comparisons.png)

Latency markers and bars show mean P50. Whiskers span the fastest and slowest repetition.

Frontier IDs [2, 3, 6, 7]

| ID | Configuration | Accuracy | Macro F1 | MiB | RSS MiB | P50 ms | P95 ms | P99 ms | Samples/s | Miss % |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | tuned fp32 1c 32MiB | 0.9497 | 0.9496 | 0.01109 | 65.8 | 0.00929 | 0.01271 | 0.01821 | 30936 | 0.050 |
| 3 | tuned fp32 1c 48MiB | 0.9497 | 0.9496 | 0.01109 | 65.8 | 0.00894 | 0.01351 | 0.01621 | 48920 | 0.000 |
| 6 | tuned static 1c 32MiB | 0.9388 | 0.9350 | 0.00867 | 66.5 | 0.00944 | 0.01067 | 0.01325 | 41764 | 0.000 |
| 7 | tuned static 1c 48MiB | 0.9388 | 0.9350 | 0.00867 | 66.7 | 0.00949 | 0.01301 | 0.01800 | 47465 | 0.000 |

### Startup, pipeline and CPU

Repetition means, except worst pipeline P95 and worst memory overhead. Load and cold start exclude process launch and library imports. Cold start is the time through the first prediction.

| ID | Configuration | Parameters | Load ms | Cold start ms | Preprocess ms | Model mean ± SD ms | Postprocess ms | Pipeline P95 ms | CPU % | Overhead MiB |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | tuned fp32 1c 32MiB | 2,686 | 1.86 | 2.07 | 0.0109 | 0.0195 ± 0.4423 | 0.0069 | 0.0273 | 62 | 33.0 |
| 3 | tuned fp32 1c 48MiB | 2,686 | 1.84 | 2.05 | 0.0040 | 0.0094 ± 0.0016 | 0.0066 | 0.0255 | 106 | 33.0 |
| 6 | tuned static 1c 32MiB | 2,686 | 2.39 | 2.61 | 0.0038 | 0.0097 ± 0.0013 | 0.0119 | 0.0215 | 75 | 33.7 |
| 7 | tuned static 1c 48MiB | 2,686 | 2.61 | 2.84 | 0.0041 | 0.0098 ± 0.0014 | 0.0067 | 0.0269 | 95 | 33.8 |

## Failed configurations

| ID | Configuration | Failed repetitions | First error |
|---:|:---|---:|:---|
| 0 | fault tuned fp32 1c 16MiB | 3 of 3 | OOM killed exit status 137 |
| 1 | fault tuned fp32 1c 24MiB | 3 of 3 | OOM killed exit status 137 |
| 4 | fault tuned static 1c 16MiB | 3 of 3 | OOM killed exit status 137 |
| 5 | fault tuned static 1c 24MiB | 3 of 3 | OOM killed exit status 137 |
| 8 | digits resnet18 fp32 1c 48MiB | 3 of 3 | OOM killed exit status 137 |
| 9 | digits resnet18 fp32 1c 64MiB | 3 of 3 | OOM killed exit status 137 |
| 10 | digits resnet18 fp32 1c 96MiB | 3 of 3 | OOM killed exit status 137 |
| 13 | digits resnet18 static 1c 48MiB | 3 of 3 | OOM killed exit status 137 |
