# linux measurements

Linux-6.8.0-117-generic-aarch64-with-glibc2.41 · 3 repetitions · 28 of 28 configurations complete.

The table uses worst repetition P95, P99, peak RSS and deadline miss rate. P50 and throughput are repetition means. IDs match [summary](summary.json) and [individual trials](trials.json).

Teal represents ORT FP32, orange static QDQ, magenta dynamic and purple PyTorch. Diamonds mark non-dominated stable batch-one candidates within each resource and pressure setting. Overlapping points share coordinates on these projections.

## digits

![Trade-offs](digits.png)

![Comparisons](digits-comparisons.png)

Latency markers and bars show mean P50. Whiskers span the fastest and slowest repetition.

Frontier IDs [24, 25]

| ID | Configuration | Accuracy | Macro F1 | MiB | RSS MiB | P50 ms | P95 ms | P99 ms | Samples/s | Miss % |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | resnet18 static 1c 256MiB | 0.9593 | 0.9590 | 10.78148 | 92.4 | 0.82878 | 1.14080 | 1.77315 | 1137 | 0.100 |
| 25 | resnet18 static 1c 512MiB | 0.9593 | 0.9590 | 10.78148 | 92.6 | 0.81960 | 0.99777 | 1.47908 | 1162 | 0.000 |
| 26 | resnet18 fp32 1c 256MiB | 0.9444 | 0.9444 | 42.64552 | 112.7 | 5.06835 | 5.79847 | 9.31014 | 192 | 96.200 |
| 27 | resnet18 fp32 1c 512MiB | 0.9444 | 0.9444 | 42.64552 | 112.8 | 5.03458 | 5.61182 | 6.27042 | 195 | 74.300 |

### Startup, pipeline and CPU

Repetition means, except worst pipeline P95 and worst memory overhead. Load and cold start exclude process launch and library imports. Cold start is the time through the first prediction.

| ID | Configuration | Parameters | Load ms | Cold start ms | Preprocess ms | Model mean ± SD ms | Postprocess ms | Pipeline P95 ms | CPU % | Overhead MiB |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | resnet18 static 1c 256MiB | 11,181,642 | 23.37 | 24.61 | 0.0157 | 0.8540 ± 0.1071 | 0.0106 | 1.2004 | 100 | 59.6 |
| 25 | resnet18 static 1c 512MiB | 11,181,642 | 21.96 | 23.16 | 0.0120 | 0.8390 ± 0.0932 | 0.0094 | 1.0433 | 99 | 59.7 |
| 26 | resnet18 fp32 1c 256MiB | 11,181,642 | 30.55 | 36.06 | 0.0193 | 5.1693 ± 0.7509 | 0.0210 | 5.8785 | 100 | 79.9 |
| 27 | resnet18 fp32 1c 512MiB | 11,181,642 | 29.05 | 34.77 | 0.0211 | 5.0901 ± 0.3633 | 0.0190 | 5.6955 | 100 | 80.0 |

## fault

![Trade-offs](fault.png)

![Comparisons](fault-comparisons.png)

Latency markers and bars show mean P50. Whiskers span the fastest and slowest repetition.

Frontier IDs [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]

| ID | Configuration | Accuracy | Macro F1 | MiB | RSS MiB | P50 ms | P95 ms | P99 ms | Samples/s | Miss % |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | cnn fp32 1c 256MiB | 0.9270 | 0.9264 | 0.02691 | 66.0 | 0.01403 | 0.01679 | 0.02175 | 38096 | 0.020 |
| 1 | cnn fp32 1c 512MiB | 0.9270 | 0.9264 | 0.02691 | 65.9 | 0.01407 | 0.01680 | 0.01975 | 38570 | 0.020 |
| 2 | cnn fp32 1c 1024MiB | 0.9270 | 0.9264 | 0.02691 | 65.9 | 0.01403 | 0.01713 | 0.02179 | 38979 | 0.020 |
| 3 | cnn fp32 2c 256MiB | 0.9270 | 0.9264 | 0.02691 | 65.9 | 0.01404 | 0.01542 | 0.01825 | 37728 | 0.020 |
| 4 | cnn fp32 2c 512MiB | 0.9270 | 0.9264 | 0.02691 | 66.0 | 0.01408 | 0.01758 | 0.02325 | 35737 | 0.020 |
| 5 | cnn fp32 2c 1024MiB | 0.9270 | 0.9264 | 0.02691 | 65.9 | 0.01399 | 0.01792 | 0.02433 | 34585 | 0.020 |
| 6 | cnn fp32 4c 256MiB | 0.9270 | 0.9264 | 0.02691 | 66.0 | 0.01396 | 0.01908 | 0.02358 | 39237 | 0.060 |
| 7 | cnn fp32 4c 512MiB | 0.9270 | 0.9264 | 0.02691 | 66.0 | 0.01439 | 0.03533 | 0.05796 | 37047 | 0.240 |
| 8 | cnn fp32 4c 1024MiB | 0.9270 | 0.9264 | 0.02691 | 65.9 | 0.01393 | 0.01738 | 0.02371 | 39807 | 0.060 |
| 9 | cnn static 1c 256MiB | 0.9270 | 0.9260 | 0.01314 | 66.8 | 0.01199 | 0.01433 | 0.01813 | 42133 | 0.020 |
| 10 | cnn static 1c 512MiB | 0.9270 | 0.9260 | 0.01314 | 66.8 | 0.01207 | 0.02979 | 0.04734 | 37787 | 0.400 |
| 11 | cnn static 1c 1024MiB | 0.9270 | 0.9260 | 0.01314 | 66.7 | 0.01190 | 0.01438 | 0.02317 | 35083 | 0.080 |
| 12 | cnn static 2c 256MiB | 0.9270 | 0.9260 | 0.01314 | 66.8 | 0.01182 | 0.01413 | 0.01638 | 36238 | 0.020 |
| 13 | cnn static 2c 512MiB | 0.9270 | 0.9260 | 0.01314 | 66.7 | 0.01194 | 0.01392 | 0.01838 | 40099 | 0.020 |
| 14 | cnn static 2c 1024MiB | 0.9270 | 0.9260 | 0.01314 | 66.8 | 0.01213 | 0.01500 | 0.02121 | 38279 | 0.000 |
| 15 | cnn static 4c 256MiB | 0.9270 | 0.9260 | 0.01314 | 66.8 | 0.01218 | 0.01550 | 0.03534 | 41090 | 0.220 |
| 16 | cnn static 4c 512MiB | 0.9270 | 0.9260 | 0.01314 | 66.8 | 0.01197 | 0.01550 | 0.03171 | 41932 | 0.080 |
| 17 | cnn static 4c 1024MiB | 0.9270 | 0.9260 | 0.01314 | 66.8 | 0.01190 | 0.01483 | 0.02079 | 43573 | 0.040 |
| 18 | cnn fp32 1c 256MiB busy | 0.9270 | 0.9264 | 0.02691 | 67.5 | 0.01461 | 0.01729 | 0.02108 | 18839 | 0.048 |
| 19 | cnn fp32 1c 256MiB busy +128MiB | 0.9270 | 0.9264 | 0.02691 | 67.7 | 0.01453 | 0.01804 | 0.04534 | 18000 | 0.262 |
| 20 | cnn static 1c 256MiB busy | 0.9270 | 0.9260 | 0.01314 | 68.4 | 0.01253 | 0.01663 | 0.05404 | 19508 | 0.358 |
| 21 | cnn static 1c 256MiB busy +128MiB | 0.9270 | 0.9260 | 0.01314 | 68.3 | 0.01254 | 0.01504 | 0.02675 | 20508 | 0.080 |
| 22 | cnn fp32 1c 256MiB +128MiB | 0.9270 | 0.9264 | 0.02691 | 67.7 | 0.01417 | 0.01817 | 0.05004 | 38545 | 0.236 |
| 23 | cnn static 1c 256MiB +128MiB | 0.9270 | 0.9260 | 0.01314 | 68.3 | 0.01192 | 0.01542 | 0.03133 | 42764 | 0.140 |

### Startup, pipeline and CPU

Repetition means, except worst pipeline P95 and worst memory overhead. Load and cold start exclude process launch and library imports. Cold start is the time through the first prediction.

| ID | Configuration | Parameters | Load ms | Cold start ms | Preprocess ms | Model mean ± SD ms | Postprocess ms | Pipeline P95 ms | CPU % | Overhead MiB |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | cnn fp32 1c 256MiB | 6,894 | 1.99 | 2.23 | 0.0046 | 0.0146 ± 0.0141 | 0.0066 | 0.0295 | 96 | 33.2 |
| 1 | cnn fp32 1c 512MiB | 6,894 | 26.01 | 26.26 | 0.0039 | 0.0147 ± 0.0242 | 0.0069 | 0.0289 | 95 | 33.1 |
| 2 | cnn fp32 1c 1024MiB | 6,894 | 25.60 | 25.88 | 0.0038 | 0.0148 ± 0.0206 | 0.0066 | 0.0293 | 96 | 33.1 |
| 3 | cnn fp32 2c 256MiB | 6,894 | 12.80 | 13.04 | 0.0037 | 0.0159 ± 0.1174 | 0.0066 | 0.0270 | 121 | 33.1 |
| 4 | cnn fp32 2c 512MiB | 6,894 | 2.12 | 2.37 | 0.0038 | 0.0177 ± 0.2296 | 0.0067 | 0.0304 | 92 | 33.1 |
| 5 | cnn fp32 2c 1024MiB | 6,894 | 3.40 | 3.64 | 0.0078 | 0.0144 ± 0.0024 | 0.0067 | 0.0317 | 124 | 33.1 |
| 6 | cnn fp32 4c 256MiB | 6,894 | 2.12 | 2.37 | 0.0038 | 0.0145 ± 0.0035 | 0.0067 | 0.0320 | 142 | 33.2 |
| 7 | cnn fp32 4c 512MiB | 6,894 | 2.49 | 2.74 | 0.0041 | 0.0155 ± 0.0054 | 0.0072 | 0.0610 | 158 | 33.1 |
| 8 | cnn fp32 4c 1024MiB | 6,894 | 2.16 | 2.41 | 0.0037 | 0.0144 ± 0.0029 | 0.0066 | 0.0292 | 165 | 33.1 |
| 9 | cnn static 1c 256MiB | 6,894 | 52.00 | 52.26 | 0.0043 | 0.0123 ± 0.0021 | 0.0067 | 0.0268 | 95 | 34.0 |
| 10 | cnn static 1c 512MiB | 6,894 | 2.91 | 3.18 | 0.0048 | 0.0140 ± 0.0463 | 0.0074 | 0.0567 | 94 | 34.0 |
| 11 | cnn static 1c 1024MiB | 6,894 | 2.51 | 2.75 | 0.0065 | 0.0125 ± 0.0120 | 0.0093 | 0.0273 | 80 | 33.9 |
| 12 | cnn static 2c 256MiB | 6,894 | 2.66 | 2.86 | 0.0038 | 0.0156 ± 0.2496 | 0.0085 | 0.0259 | 122 | 34.0 |
| 13 | cnn static 2c 512MiB | 6,894 | 18.85 | 19.08 | 0.0057 | 0.0122 ± 0.0021 | 0.0067 | 0.0261 | 126 | 33.9 |
| 14 | cnn static 2c 1024MiB | 6,894 | 14.71 | 14.93 | 0.0073 | 0.0124 ± 0.0020 | 0.0067 | 0.0281 | 113 | 34.0 |
| 15 | cnn static 4c 256MiB | 6,894 | 3.57 | 3.83 | 0.0041 | 0.0128 ± 0.0045 | 0.0070 | 0.0285 | 154 | 34.0 |
| 16 | cnn static 4c 512MiB | 6,894 | 2.56 | 2.78 | 0.0041 | 0.0125 ± 0.0033 | 0.0068 | 0.0292 | 165 | 34.0 |
| 17 | cnn static 4c 1024MiB | 6,894 | 2.40 | 2.60 | 0.0037 | 0.0122 ± 0.0022 | 0.0066 | 0.0274 | 180 | 34.0 |
| 18 | cnn fp32 1c 256MiB busy | 6,894 | 1.84 | 2.07 | 0.0083 | 0.0301 ± 0.8737 | 0.0136 | 0.0296 | 49 | 34.7 |
| 19 | cnn fp32 1c 256MiB busy +128MiB | 6,894 | 1.87 | 2.08 | 0.0089 | 0.0323 ± 0.9285 | 0.0139 | 0.0320 | 49 | 34.9 |
| 20 | cnn static 1c 256MiB busy | 6,894 | 2.62 | 2.87 | 0.0078 | 0.0272 ± 0.8330 | 0.0148 | 0.0323 | 50 | 35.6 |
| 21 | cnn static 1c 256MiB busy +128MiB | 6,894 | 2.41 | 2.63 | 0.0065 | 0.0254 ± 0.7869 | 0.0150 | 0.0278 | 50 | 35.5 |
| 22 | cnn fp32 1c 256MiB +128MiB | 6,894 | 2.31 | 2.59 | 0.0038 | 0.0149 ± 0.0436 | 0.0069 | 0.0328 | 99 | 34.8 |
| 23 | cnn static 1c 256MiB +128MiB | 6,894 | 2.57 | 2.79 | 0.0037 | 0.0125 ± 0.0186 | 0.0068 | 0.0280 | 99 | 35.5 |
