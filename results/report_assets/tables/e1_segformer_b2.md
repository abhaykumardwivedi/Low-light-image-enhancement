| Method | Parameters | Images | mIoU (%) | 95% CI | Change vs none (points) | 95% CI of change | Significant | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| none | - | 300 | 28.2 | [25.4, 30.2] | - | - | - | - |
| gamma | gamma=0.8 | 300 | 28.3 | [25.7, 30.5] | +0.2 | [-0.3, 0.7] | no | 1.56e-06 |
| he | - | 300 | 26.1 | [23.4, 27.9] | -2.0 | [-3.4, -0.8] | yes | 7.94e-12 |
| clahe | clip_limit=1, tile_grid=4 | 300 | 28.1 | [25.4, 30.0] | -0.0 | [-0.6, 0.4] | no | 0.378 |
| gamma_clahe | clip_limit=1, gamma=0.7, tile_grid=4 | 300 | 28.8 | [26.0, 31.0] | +0.6 | [-0.1, 1.3] | no | 0.00228 |
| adaptive_gamma | max_gamma=1, min_gamma=0.25, target_mean=0.35 | 300 | 28.6 | [25.8, 30.8] | +0.4 | [-0.3, 1.2] | no | 8.43e-06 |
| agcwd | alpha=0.25 | 300 | 27.9 | [25.3, 30.1] | -0.2 | [-0.7, 0.3] | no | 0.018 |
