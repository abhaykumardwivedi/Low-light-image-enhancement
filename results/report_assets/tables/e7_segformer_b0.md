| Method | Parameters | Images | mIoU (%) | 95% CI | Change vs none (points) | 95% CI of change | Significant | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| none | - | 50 | 19.5 | [17.2, 21.9] | - | - | - | - |
| gamma | gamma=0.8 | 50 | 19.8 | [17.6, 21.8] | +0.3 | [-0.5, 0.8] | no | 0.0031 |
| clahe | clip_limit=1, tile_grid=4 | 50 | 19.8 | [17.0, 22.5] | +0.3 | [-0.9, 1.7] | no | 0.112 |
| gamma_clahe | clip_limit=1, gamma=0.7, tile_grid=4 | 50 | 20.4 | [17.7, 22.9] | +0.9 | [-0.4, 2.2] | no | 0.00507 |
| adaptive_gamma | max_gamma=1, min_gamma=0.25, target_mean=0.35 | 50 | 19.1 | [16.9, 21.1] | -0.4 | [-1.7, 0.7] | no | 0.0518 |
