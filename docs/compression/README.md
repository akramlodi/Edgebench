# compression measurements

macOS-27.3-arm64-arm-64bit · 3 repetitions · 17 of 17 configurations complete.

The table uses worst repetition P95, P99, peak RSS and deadline miss rate. P50 and throughput are repetition means. IDs match [summary](summary.json) and [individual trials](trials.json).

Teal represents ORT FP32, orange static QDQ, magenta dynamic and purple PyTorch. Diamonds mark non-dominated stable batch-one candidates within each resource and pressure setting. Overlapping points share coordinates on these projections.

## digits

![Trade-offs](digits.png)

![Comparisons](digits-comparisons.png)

Latency markers and bars show mean P50. Whiskers span the fastest and slowest repetition.

Frontier IDs [9, 11, 12, 14, 15]

| ID | Configuration | Accuracy | Macro F1 | MiB | RSS MiB | P50 ms | P95 ms | P99 ms | Samples/s | Miss % |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | resnet18 fp32 | 0.9444 | 0.9444 | 42.64552 | 125.5 | 3.95328 | 4.16273 | 4.40295 | 250 | 100.000 |
| 7 | resnet18 static | 0.9593 | 0.9590 | 10.78148 | 89.7 | 0.74569 | 0.78925 | 0.96791 | 1303 | 0.950 |
| 8 | resnet18-ft fp32 | 0.9926 | 0.9927 | 42.64552 | 125.7 | 3.96105 | 4.19828 | 4.48198 | 249 | 100.000 |
| 9 | resnet18-ft static | 0.9926 | 0.9927 | 10.78146 | 89.8 | 0.74678 | 0.78472 | 0.86096 | 1308 | 0.200 |
| 10 | pruned fp32 | 0.1000 | 0.0182 | 10.68675 | 79.4 | 1.21443 | 1.29528 | 1.63411 | 803 | 100.000 |
| 11 | pruned-ft fp32 | 0.9778 | 0.9778 | 10.68675 | 79.5 | 1.21255 | 1.28922 | 1.42966 | 808 | 100.000 |
| 12 | pruned-ft static | 0.9704 | 0.9706 | 2.75508 | 71.4 | 0.27986 | 0.28950 | 0.30100 | 3425 | 0.000 |
| 13 | student fp32 | 0.9556 | 0.9563 | 0.09368 | 62.4 | 0.06847 | 0.07112 | 0.07425 | 12234 | 0.000 |
| 14 | student static | 0.9556 | 0.9563 | 0.03191 | 62.4 | 0.04978 | 0.05746 | 0.06046 | 16270 | 0.000 |
| 15 | student-kd fp32 | 0.9481 | 0.9491 | 0.09368 | 62.4 | 0.06876 | 0.07142 | 0.07492 | 12145 | 0.000 |
| 16 | student-kd static | 0.9407 | 0.9413 | 0.03191 | 62.7 | 0.05019 | 0.11421 | 0.14481 | 15523 | 0.000 |

### Startup, pipeline and CPU

Repetition means, except worst pipeline P95 and worst memory overhead. Load and cold start exclude process launch and library imports. Cold start is the time through the first prediction.

| ID | Configuration | Parameters | Load ms | Cold start ms | Preprocess ms | Model mean ± SD ms | Postprocess ms | Pipeline P95 ms | CPU % | Overhead MiB |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | resnet18 fp32 | 11,181,642 | 9.51 | 13.98 | 0.0121 | 3.9765 ± 0.0978 | 0.0126 | 4.2004 | 100 | 96.2 |
| 7 | resnet18 static | 11,181,642 | 13.86 | 14.99 | 0.0069 | 0.7544 ± 0.0578 | 0.0055 | 0.8109 | 100 | 60.4 |
| 8 | resnet18-ft fp32 | 11,181,642 | 9.66 | 14.10 | 0.0123 | 3.9907 ± 0.1417 | 0.0128 | 4.2364 | 100 | 96.3 |
| 9 | resnet18-ft static | 11,181,642 | 12.24 | 13.28 | 0.0069 | 0.7522 ± 0.0260 | 0.0052 | 0.8015 | 100 | 60.3 |
| 10 | pruned fp32 | 2,801,450 | 4.31 | 5.86 | 0.0087 | 1.2286 ± 0.1049 | 0.0070 | 1.3256 | 100 | 50.0 |
| 11 | pruned-ft fp32 | 2,801,450 | 4.20 | 5.74 | 0.0086 | 1.2214 ± 0.0742 | 0.0066 | 1.3136 | 100 | 50.2 |
| 12 | pruned-ft static | 2,801,450 | 7.79 | 8.29 | 0.0062 | 0.2808 ± 0.0041 | 0.0045 | 0.3012 | 100 | 42.1 |
| 13 | student fp32 | 24,346 | 1.71 | 1.96 | 0.0073 | 0.0686 ± 0.0014 | 0.0054 | 0.0843 | 100 | 33.2 |
| 14 | student static | 24,346 | 2.51 | 2.73 | 0.0061 | 0.0505 ± 0.0019 | 0.0045 | 0.0690 | 100 | 33.1 |
| 15 | student-kd fp32 | 24,346 | 1.68 | 1.92 | 0.0074 | 0.0690 ± 0.0021 | 0.0055 | 0.0846 | 100 | 33.0 |
| 16 | student-kd static | 24,346 | 2.43 | 2.66 | 0.0066 | 0.0526 ± 0.0095 | 0.0052 | 0.1428 | 99 | 33.2 |

## fault

![Trade-offs](fault.png)

![Comparisons](fault-comparisons.png)

Latency markers and bars show mean P50. Whiskers span the fastest and slowest repetition.

Frontier IDs [2, 3, 4, 5]

| ID | Configuration | Accuracy | Macro F1 | MiB | RSS MiB | P50 ms | P95 ms | P99 ms | Samples/s | Miss % |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | cnn fp32 | 0.9270 | 0.9264 | 0.02691 | 59.3 | 0.01667 | 0.01717 | 0.01925 | 33940 | 0.000 |
| 1 | cnn static | 0.9270 | 0.9260 | 0.01314 | 59.5 | 0.01090 | 0.01483 | 0.01642 | 47099 | 0.000 |
| 2 | cnn-ft fp32 | 0.9765 | 0.9764 | 0.02691 | 59.3 | 0.01658 | 0.01725 | 0.02142 | 34230 | 0.000 |
| 3 | cnn-ft static | 0.9740 | 0.9742 | 0.01313 | 59.5 | 0.01089 | 0.01142 | 0.01346 | 47441 | 0.000 |
| 4 | tuned fp32 | 0.9497 | 0.9496 | 0.01109 | 59.2 | 0.01140 | 0.01183 | 0.01221 | 41856 | 0.000 |
| 5 | tuned static | 0.9388 | 0.9350 | 0.00867 | 59.4 | 0.00894 | 0.00925 | 0.01017 | 52617 | 0.000 |

### Startup, pipeline and CPU

Repetition means, except worst pipeline P95 and worst memory overhead. Load and cold start exclude process launch and library imports. Cold start is the time through the first prediction.

| ID | Configuration | Parameters | Load ms | Cold start ms | Preprocess ms | Model mean ± SD ms | Postprocess ms | Pipeline P95 ms | CPU % | Overhead MiB |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | cnn fp32 | 6,894 | 1.73 | 1.92 | 0.0042 | 0.0168 ± 0.0023 | 0.0079 | 0.0298 | 100 | 30.1 |
| 1 | cnn static | 6,894 | 2.25 | 2.43 | 0.0034 | 0.0110 ± 0.0010 | 0.0064 | 0.0258 | 100 | 30.2 |
| 2 | cnn-ft fp32 | 6,894 | 1.73 | 1.91 | 0.0042 | 0.0166 ± 0.0007 | 0.0079 | 0.0297 | 100 | 30.0 |
| 3 | cnn-ft static | 6,894 | 2.17 | 2.35 | 0.0034 | 0.0110 ± 0.0011 | 0.0063 | 0.0217 | 100 | 30.2 |
| 4 | tuned fp32 | 2,686 | 1.72 | 1.91 | 0.0042 | 0.0114 ± 0.0006 | 0.0079 | 0.0243 | 100 | 29.8 |
| 5 | tuned static | 2,686 | 2.25 | 2.42 | 0.0034 | 0.0090 ± 0.0005 | 0.0063 | 0.0192 | 100 | 30.1 |
