| Method | Chosen parameters | mIoU on tuning split (%) |
|---|---|---|
| none | - | 23.5 |
| gamma | gamma=0.8 | 23.6 |
| he | - | 20.9 |
| clahe | clip_limit=1, tile_grid=4 | 23.1 |
| gamma_clahe | clip_limit=1, gamma=0.7, tile_grid=4 | 23.3 |
| adaptive_gamma | max_gamma=1, min_gamma=0.25, target_mean=0.35 | 23.4 |
| adaptive_gamma_clahe | max_gamma=1, min_gamma=0.25, target_mean=0.35, clip_limit=1, tile_grid=4 | (derived) |
| agcwd | alpha=0.25 | 22.7 |
