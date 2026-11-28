# Environment

Updated whenever packages are added or changed. Each experiment's `meta.json` also records the
library versions it actually used.

## Machine (development laptop)
- OS: Windows 11 Home Single Language (build 10.0.26300)
- CPU: AMD Ryzen 7 5800H (8 cores, 16 threads)
- RAM: 7.4 GB usable
- GPU: NVIDIA GeForce RTX 3060 Laptop GPU (plus AMD Radeon integrated graphics)
- Python: 3.12.10 (python.org build, installed with winget)

## Installed and tested on the laptop
| Package | Version | Since |
|---|---|---|
| numpy | 2.5.5 | M0 |
| PyYAML | 6.0.3 | M0 |
| pytest | 9.2.0 | M0 |
| ruff | 0.17.5 | M0 |
| opencv-python-headless | 5.1.0.95 | M1 |
| scipy | 1.18.1 | M4 |
| scikit-learn | 1.9.1 | M5 |
| joblib | 1.6.0 | M5 |
| matplotlib | 3.11.2 | M4 |
| tqdm | 4.70.1 | M4 |
| Pillow | 13.0.0 | M6 |
| streamlit | 1.67.0 (brings pandas 3.1.1) | M6 |

## Colab only
PyTorch, torchvision and transformers 5.23.0 are installed only on Google Colab (decision D15).
The Colab versions are recorded in each experiment's `meta.json` and in
`My Drive/lowlight-seg/results/colab_env_*.json`.
