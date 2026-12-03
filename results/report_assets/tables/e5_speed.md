| Kind | Name | Device | Image size | Images | Median ms | 90th percentile ms |
|---|---|---|---|---|---|---|
| method | none | cpu | 2048x1024 | 300 | 0.55 | 0.59 |
| method | gamma | cpu | 2048x1024 | 300 | 3.57 | 5.39 |
| method | he | cpu | 2048x1024 | 300 | 40.85 | 63.05 |
| method | clahe | cpu | 2048x1024 | 300 | 51.76 | 84.13 |
| method | gamma_clahe | cpu | 2048x1024 | 300 | 59.69 | 97.19 |
| method | adaptive_gamma | cpu | 2048x1024 | 300 | 20.06 | 30.26 |
| method | agcwd | cpu | 2048x1024 | 300 | 15.44 | 20.86 |
| model | segformer_b0 | cuda | 2048x1024 | 10 | 43.40 | 47.46 |
| model | segformer_b2 | cuda | 2048x1024 | 10 | 119.07 | 123.34 |
| model | mask2former_swin_t | cuda | 2048x1024 | 10 | 187.88 | 195.35 |
