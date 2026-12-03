| Method | Parameters | Images | mIoU (%) | 95% CI | Change vs none (points) | 95% CI of change | Significant | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| none | - | 300 | 24.1 | [22.3, 25.8] | - | - | - | - |
| gamma | gamma=0.8 | 300 | 24.2 | [22.3, 25.9] | +0.1 | [-0.3, 0.5] | no | 0.109 |
| he | - | 300 | 20.9 | [19.3, 22.3] | -3.2 | [-4.2, -2.2] | yes | 2.03e-12 |
| clahe | clip_limit=1, tile_grid=4 | 300 | 23.3 | [21.5, 25.0] | -0.8 | [-1.3, -0.3] | yes | 0.000827 |
| gamma_clahe | clip_limit=1, gamma=0.7, tile_grid=4 | 300 | 23.9 | [21.9, 25.5] | -0.3 | [-0.9, 0.4] | no | 0.817 |
| adaptive_gamma | max_gamma=1, min_gamma=0.25, target_mean=0.35 | 300 | 24.2 | [22.3, 25.9] | +0.1 | [-0.4, 0.6] | no | 0.131 |
| agcwd | alpha=0.25 | 300 | 23.1 | [21.3, 24.7] | -1.0 | [-1.4, -0.6] | yes | 2.2e-08 |
