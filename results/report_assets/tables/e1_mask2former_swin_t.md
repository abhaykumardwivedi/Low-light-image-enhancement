| Method | Parameters | Images | mIoU (%) | 95% CI | Change vs none (points) | 95% CI of change | Significant | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| none | - | 300 | 27.6 | [25.5, 29.5] | - | - | - | - |
| gamma | gamma=0.8 | 300 | 27.8 | [25.6, 29.6] | +0.1 | [-0.4, 0.7] | no | 0.00401 |
| he | - | 300 | 26.7 | [24.6, 28.8] | -0.9 | [-2.8, 1.0] | no | 8.45e-06 |
| clahe | clip_limit=1, tile_grid=4 | 300 | 27.9 | [25.8, 30.0] | +0.3 | [-1.2, 2.2] | no | 0.000651 |
| gamma_clahe | clip_limit=1, gamma=0.7, tile_grid=4 | 300 | 29.4 | [27.0, 31.4] | +1.7 | [0.1, 3.5] | yes | 0.0755 |
| adaptive_gamma | max_gamma=1, min_gamma=0.25, target_mean=0.35 | 300 | 28.2 | [25.9, 30.0] | +0.5 | [-0.7, 1.5] | no | 0.000856 |
| agcwd | alpha=0.25 | 300 | 27.6 | [25.2, 29.3] | -0.1 | [-0.9, 0.5] | no | 0.00147 |
