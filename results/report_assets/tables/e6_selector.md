| Strategy | mIoU (%) | 95% CI | Change vs none (points) | 95% CI of change | Methods chosen |
|---|---|---|---|---|---|
| none (no enhancement) | 24.1 | [22.3, 25.8] | - | - | none: 300 |
| best fixed (gamma) | 24.2 | [22.3, 25.9] | +0.1 | [-0.3, 0.5] | gamma: 300 |
| rule-based selector | 23.8 | [21.8, 25.4] | -0.4 | [-1.0, 0.3] | none: 5, adaptive_gamma_clahe: 295 |
| learned: decision tree | 24.1 | [22.2, 25.8] | -0.0 | [-0.1, 0.1] | none: 284, adaptive_gamma: 16 |
| learned: random forest | 24.2 | [22.3, 25.8] | +0.1 | [-0.1, 0.2] | none: 263, clahe: 11, gamma_clahe: 1, adaptive_gamma: 25 |
| oracle (upper bound) | 25.3 | [23.3, 27.1] | +1.2 | [0.8, 1.6] | none: 57, gamma: 34, clahe: 48, gamma_clahe: 60, adaptive_gamma: 58, adaptive_gamma_clahe: 43 |
