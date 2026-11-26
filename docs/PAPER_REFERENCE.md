# Published reference values

All numbers on this page were transcribed from the supplied final paper. The experiment runner and figure generator do not read this file. Use the [independent run](../results/study/benchmark/metrics.csv) for measurements from this repository.

## Main and per-domain comparisons

Values are percentages, except KiB/page and vector count. Columns T, A, F and M denote Text-Heavy, Table-Heavy, Figure-Heavy and Mixed-Practical. The reported macro values may differ from means of printed domain scores by rounding.

| Paper method | Vectors | KiB | Macro nDCG@5 | Recall@1 | T | A | F | M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full ColPali | 1030 | 257.50 | 85.65 | 71.25 | 82.65 | 78.83 | 91.13 | 89.97 |
| BiPali | 1 | .25 | 44.01 | 29.69 | 35.96 | 46.15 | 43.82 | 50.12 |
| DocPruner | 128 | 32 | 46.28 | 31.56 | 41.46 | 36.67 | 49.76 | 57.21 |
| Hierarchical pooling | 128 | 32 | 65.86 | 43.75 | 60.19 | 52.10 | 74.00 | 77.15 |
| Light-ColPali | 128 | 32 | 72.95 | 53.44 | 68.65 | 66.93 | 74.92 | 81.31 |
| Uniform spatial | 128 | 32 | 77.49 | 59.06 | 69.15 | 76.39 | 80.23 | 84.19 |
| ColParse | 128 | 32 | 81.70 | 65.31 | 82.90 | 74.65 | 81.81 | 87.45 |
| Node 1.1 | 128 | 32 | 74.66 | 58.75 | 70.15 | 64.26 | 81.35 | 82.90 |
| Node 1.2 | 128 | 32 | 83.10 | 66.88 | 77.80 | 78.07 | 87.13 | 89.40 |
| Node 2.1 | 128 | 32 | 84.55 | 69.69 | 81.87 | 80.21 | 88.90 | 87.22 |
| Final | 128 | 15.71 | 84.91 | 70.94 | 82.23 | 80.35 | 89.83 | 87.21 |
| Final | 96 | 11.73 | 80.10 | 65.94 | 75.76 | 75.12 | 83.96 | 85.59 |
| Final | 256 | 31.67 | 85.12 | 71.56 | 84.67 | 78.76 | 89.73 | 87.33 |

## Rate–distortion sweep from Table 5

| Method | 32 | 64 | 96 | 128 | 192 | 256 | 384 | 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DocPruner | 36.94 | 38.99 | 42.03 | 46.28 | 48.55 | 52.87 | 71.68 | 90.44 |
| Light-ColPali | 65.80 | 70.50 | 72.53 | 72.95 | 82.06 | 88.99 | 89.12 | 89.71 |
| Uniform | 52.79 | 67.29 | 77.14 | 77.49 | 81.75 | 83.42 | 87.98 | 87.81 |
| ColParse | 58.57 | 70.26 | 78.87 | 81.70 | 84.15 | 86.27 | 88.10 | 87.29 |
| Node 2.1 | 50.09 | 67.63 | 80.50 | 84.55 | 85.04 | 85.62 | 85.71 | 85.17 |
| Final | 50.14 | 67.46 | 80.10 | 84.91 | 85.27 | 85.12 | 85.42 | 84.34 |

Table 6 reports changes in macro nDCG@5 of −.36 without mixed precision, −1.81 for the earlier spatial-pooling node, −2.99 with linear area scaling, and −10.25 for the earlier no-register node. Naive allocation crashed. These historical nodes combine changes in precision, selection and register handling. The paper reports 99.4% register variance preservation but provides neither a variance estimator nor underlying samples. The one-sided ColParse gain is +3.20 points, 95% CI [.12,6.58], p=.0364. Values below .0001 for other baselines would require a different p-value convention from this repository's finite-sample correction.

The stated profile proportions for text-heavy pages include 56% text, 8% tables and 26% margins (92 spans/page); table-heavy includes 56% tables, 12% text and 23% margins (100 cell spans/page); figure-heavy includes 38% figures, 14% text, 9% captions and 33% background (74 entities/page). Mixed-practical specifies 18% tables, 26% text, 18% figures, 8% headings and 30% margins. The public adapter samples real images and does not manufacture these proportions or semantic spans.
